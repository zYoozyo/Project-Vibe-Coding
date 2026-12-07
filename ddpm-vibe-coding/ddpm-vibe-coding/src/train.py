"""
train.py — Tahap 4: Training loop DDPM kondisional
==================================================
PIC   : Anggota 3 (Training Loop & Hyperparameter Tuning Engineer)
Tugas : melatih U-Net agar bisa menebak noise, mencatat metrik, dan menyimpan checkpoint.

Satu langkah training (Algoritma 1 di paper DDPM):
    1. Ambil batch gambar x0 dan label y.
    2. Pilih timestep acak t dan noise acak eps ~ N(0, I).
    3. Buat x_t = q_sample(x0, t, eps)                         <- Tahap 2
    4. Dengan peluang p_uncond, ganti label menjadi NULL        <- classifier-free guidance
    5. Model menebak noise: eps_pred = model(x_t, t, y)         <- Tahap 3
    6. Loss = MSE(eps_pred, eps), lalu backpropagation.

Keputusan desain:
- AdamW, learning rate 2e-4 dengan warmup 500 langkah. Warmup mencegah update
  terlalu besar di awal saat bobot masih acak.
- Mixed precision (AMP, fp16): GPU T4 punya Tensor Core untuk fp16, jadi satu
  langkah jauh lebih cepat dibanding fp32 (0,35 detik/langkah di uji Tahap 3).
  GradScaler mencegah gradien fp16 yang sangat kecil menjadi nol.
- Gradient clipping (norma 1,0) menjaga training tetap stabil.
- EMA (exponential moving average) bobot model dengan decay 0,999. Bobot EMA
  adalah rata-rata bergerak dari bobot selama training; sampel dari bobot EMA
  biasanya lebih halus. Bobot EMA inilah yang dipakai untuk sampling di Tahap 5.
- Validation loss dihitung dengan t dan noise yang SAMA setiap epoch (seed tetap),
  sehingga naik-turunnya benar-benar karena model, bukan karena keberuntungan acak.
- Checkpoint disimpan setiap epoch (last.pt) dan saat val loss EMA terbaik (best.pt),
  sehingga training bisa dilanjutkan kalau sesi Kaggle terputus.
"""
from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TrainConfig:
    epochs: int = 30
    lr: float = 2e-4
    weight_decay: float = 0.0
    warmup_steps: int = 500
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    p_uncond: float = 0.1          # peluang label diganti NULL (classifier-free guidance)
    use_amp: bool = True           # mixed precision fp16 (hanya aktif di GPU)
    ckpt_dir: str = "checkpoints"
    val_batches: Optional[int] = None   # None = seluruh data validasi
    seed: int = 42


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------
class EMA:
    """Salinan model yang bobotnya = rata-rata bergerak eksponensial bobot model asli."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        # ema = decay * ema + (1 - decay) * bobot_sekarang
        for ema_p, p in zip(self.shadow.parameters(), model.parameters()):
            ema_p.lerp_(p.detach(), 1.0 - self.decay)
        for ema_b, b in zip(self.shadow.buffers(), model.buffers()):
            ema_b.copy_(b)


# ---------------------------------------------------------------------------
# Loss & evaluasi
# ---------------------------------------------------------------------------
def diffusion_loss(model, diff, x0: torch.Tensor, y: torch.Tensor,
                   p_uncond: float) -> torch.Tensor:
    """MSE antara noise asli dan noise tebakan model (simple loss DDPM)."""
    t = diff.sample_timesteps(x0.shape[0], x0.device)
    noise = torch.randn_like(x0)
    x_t = diff.q_sample(x0, t, noise)
    y_in = model.drop_labels(y, p_uncond) if p_uncond > 0 else y
    pred = model(x_t, t, y_in)
    return F.mse_loss(pred.float(), noise)


@torch.no_grad()
def evaluate(model, diff, loader, device: torch.device, use_amp: bool,
             max_batches: Optional[int] = None, seed: int = 0) -> float:
    """Val loss dengan t dan noise tetap (seed sama) agar bisa dibandingkan antar epoch."""
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    total, n = 0.0, 0
    for i, (x0, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x0, y = x0.to(device, non_blocking=True), y.to(device, non_blocking=True)
        t = torch.randint(0, diff.timesteps, (x0.shape[0],), device=device, generator=g)
        noise = torch.randn(x0.shape, device=device, generator=g)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=use_amp and device.type == "cuda"):
            pred = model(diff.q_sample(x0, t, noise), t, y)
        total += F.mse_loss(pred.float(), noise, reduction="sum").item()
        n += noise.numel()
    return total / n


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------
def save_checkpoint(path: str, model, ema: EMA, opt, sched, scaler,
                    epoch: int, history: Dict, cfg: TrainConfig, diff) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "ema": ema.shadow.state_dict(),
        "opt": opt.state_dict(),
        "sched": sched.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,                       # jumlah epoch yang SUDAH selesai
        "history": history,
        "unet_cfg": asdict(model.cfg),
        "train_cfg": asdict(cfg),
        "diffusion": {"timesteps": diff.timesteps, "schedule": diff.schedule},
    }, path)


def load_checkpoint(path: str, device: torch.device) -> Dict:
    # weights_only=False: file ini buatan kita sendiri dan berisi dict konfigurasi
    return torch.load(path, map_location=device, weights_only=False)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train(model, diff, loaders, cfg: TrainConfig, device: torch.device,
          resume_path: Optional[str] = None):
    """Latih model. Mengembalikan (history, ema)."""
    torch.manual_seed(cfg.seed)
    use_amp = cfg.use_amp and device.type == "cuda"

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: min(1.0, (step + 1) / cfg.warmup_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = EMA(model, cfg.ema_decay)

    history = {"step_loss": [], "train_loss": [], "val_loss": [], "val_loss_ema": [],
               "lr": [], "epoch_time_s": []}
    start_epoch = 0
    best_val = math.inf

    if resume_path is not None and os.path.exists(resume_path):
        ckpt = load_checkpoint(resume_path, device)
        model.load_state_dict(ckpt["model"])
        ema.shadow.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        scaler.load_state_dict(ckpt["scaler"])
        history = ckpt["history"]
        start_epoch = ckpt["epoch"]
        best_val = min(history["val_loss_ema"], default=math.inf)
        print(f"Melanjutkan dari {resume_path}: {start_epoch} epoch sudah selesai.")

    steps_per_epoch = len(loaders.train)
    print(f"Training {cfg.epochs} epoch x {steps_per_epoch} langkah | AMP={use_amp} | "
          f"device={device}")
    print(f"{'epoch':>5} | {'train':>8} | {'val':>8} | {'val EMA':>8} | {'lr':>8} | waktu")

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        t0 = time.perf_counter()
        running = 0.0
        for x0, y in loaders.train:
            x0, y = x0.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = diffusion_loss(model, diff, x0, y, cfg.p_uncond)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Loss menjadi {loss.item()} di epoch {epoch + 1}, langkah "
                    f"{len(history['step_loss'])}. Coba turunkan lr atau matikan AMP.")

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)                  # agar clipping memakai gradien asli
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)

            loss_val = loss.item()
            history["step_loss"].append(loss_val)
            running += loss_val

        train_loss = running / steps_per_epoch
        val_loss = evaluate(model, diff, loaders.val, device, use_amp, cfg.val_batches)
        val_loss_ema = evaluate(ema.shadow, diff, loaders.val, device, use_amp, cfg.val_batches)
        elapsed = time.perf_counter() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_loss_ema"].append(val_loss_ema)
        history["lr"].append(opt.param_groups[0]["lr"])
        history["epoch_time_s"].append(elapsed)

        print(f"{epoch + 1:>5} | {train_loss:8.5f} | {val_loss:8.5f} | {val_loss_ema:8.5f} | "
              f"{history['lr'][-1]:8.1e} | {elapsed / 60:.1f} menit", flush=True)

        save_checkpoint(os.path.join(cfg.ckpt_dir, "last.pt"), model, ema, opt, sched,
                        scaler, epoch + 1, history, cfg, diff)
        if val_loss_ema < best_val:
            best_val = val_loss_ema
            save_checkpoint(os.path.join(cfg.ckpt_dir, "best.pt"), model, ema, opt, sched,
                            scaler, epoch + 1, history, cfg, diff)

        if epoch == start_epoch:
            sisa = (cfg.epochs - epoch - 1) * elapsed / 60
            print(f"      perkiraan sisa waktu: {sisa:.0f} menit", flush=True)

    return history, ema


def plot_history(history: Dict, path: Optional[str] = None, smooth: int = 100):
    """Kurva loss per langkah (dihaluskan) dan per epoch (train vs val vs val EMA)."""
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    s = np.asarray(history["step_loss"])
    ax[0].plot(s, alpha=0.25, label="per langkah")
    if len(s) >= smooth:
        ax[0].plot(np.arange(smooth - 1, len(s)),
                   np.convolve(s, np.ones(smooth) / smooth, mode="valid"),
                   label=f"rata-rata {smooth} langkah")
    ax[0].set(title="Loss training per langkah", xlabel="langkah", ylabel="MSE", yscale="log")
    ax[0].legend()

    ep = np.arange(1, len(history["train_loss"]) + 1)
    ax[1].plot(ep, history["train_loss"], "o-", label="train")
    ax[1].plot(ep, history["val_loss"], "s-", label="val")
    ax[1].plot(ep, history["val_loss_ema"], "^-", label="val (EMA)")
    ax[1].set(title="Loss per epoch", xlabel="epoch", ylabel="MSE")
    ax[1].legend()
    plt.tight_layout()
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        plt.savefig(path, dpi=150)
    plt.show()
