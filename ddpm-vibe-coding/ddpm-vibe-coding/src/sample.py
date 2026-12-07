"""
sample.py — Tahap 5: Reverse process (sampling) + classifier-free guidance
==========================================================================
PIC   : Anggota 1 + Anggota 3
Tugas : membuat gambar baru dari noise murni dengan model yang sudah dilatih.

Reverse process (Algoritma 2 di paper DDPM):
    x_T ~ N(0, I)
    untuk t = T-1, ..., 0:
        eps     = model(x_t, t, y)                                  tebakan noise
        x0_pred = (x_t - sqrt(1 - alpha_bar_t) * eps) / sqrt(alpha_bar_t)
        x0_pred = clamp(x0_pred, -1, 1)                             jaga tetap di rentang data
        mean    = c1_t * x0_pred + c2_t * x_t                       rata-rata posterior q(x_{t-1} | x_t, x0)
        x_{t-1} = mean + sqrt(posterior_variance_t) * z,  z ~ N(0, I)   (tanpa z di langkah terakhir)

Classifier-free guidance (Ho & Salimans, 2022):
    eps = (1 + w) * eps(x_t, t, y) - w * eps(x_t, t, NULL)
    w = 0  -> kondisional biasa; w makin besar -> ciri kelas makin kuat,
    tetapi variasi gambar berkurang. Kedua tebakan dihitung dalam SATU forward
    pass (batch digandakan) agar lebih cepat.

Clamp x0_pred ke [-1, 1] penting saat guidance dipakai, karena guidance
cenderung mendorong nilai piksel keluar dari rentang data.
"""
from __future__ import annotations

import glob
import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch


@torch.no_grad()
def guided_eps(model, x: torch.Tensor, t: torch.Tensor, y: Optional[torch.Tensor],
               guidance_scale: float) -> torch.Tensor:
    """Tebakan noise dengan classifier-free guidance."""
    if y is None:                      # unconditional murni
        return model(x, t, None)
    if guidance_scale == 0:
        return model(x, t, y)
    null = model.null_labels(x.shape[0], x.device)
    eps = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null]))
    eps_cond, eps_uncond = eps.chunk(2)
    return (1 + guidance_scale) * eps_cond - guidance_scale * eps_uncond


def posterior_coefs(diff) -> Tuple[torch.Tensor, torch.Tensor]:
    """Koefisien rata-rata posterior: mean = c1 * x0 + c2 * x_t."""
    ab, ab_prev = diff.alpha_bar, diff.alpha_bar_prev
    c1 = diff.betas * torch.sqrt(ab_prev) / (1.0 - ab)
    c2 = (1.0 - ab_prev) * torch.sqrt(diff.alphas) / (1.0 - ab)
    return c1, c2


@torch.no_grad()
def sample(model, diff, n: int, y: Optional[torch.Tensor] = None,
           guidance_scale: float = 3.0, image_size: int = 32, channels: int = 1,
           seed: Optional[int] = 0, snapshot_ts: Sequence[int] = (),
           use_amp: bool = True) -> Dict:
    """Hasilkan n gambar.

    Returns dict:
        "images"   : tensor (n, C, H, W) di [-1, 1]
        "snapshots": {t: x_t} untuk setiap t di snapshot_ts, ditambah {-1: hasil akhir}
    """
    model.eval()
    device = next(model.parameters()).device
    g = torch.Generator(device=device)
    if seed is not None:
        g.manual_seed(seed)
    if y is not None:
        y = y.to(device)
        assert y.shape == (n,), f"y harus berbentuk ({n},)"

    c1, c2 = posterior_coefs(diff)
    x = torch.randn((n, channels, image_size, image_size), generator=g, device=device)
    snapshots = {}
    amp = use_amp and device.type == "cuda"

    for i in reversed(range(diff.timesteps)):
        if i in snapshot_ts:
            snapshots[i] = x.detach().clamp(-1.0, 1.0).cpu()   # keadaan x_t sebelum langkah t
        t = torch.full((n,), i, device=device, dtype=torch.long)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            eps = guided_eps(model, x, t, y, guidance_scale)
        eps = eps.float()

        x0_pred = (x - diff.sqrt_one_minus_alpha_bar[i] * eps) / diff.sqrt_alpha_bar[i]
        x0_pred = x0_pred.clamp(-1.0, 1.0)
        mean = c1[i] * x0_pred + c2[i] * x
        if i > 0:
            z = torch.randn(x.shape, generator=g, device=device)
            x = mean + torch.sqrt(diff.posterior_variance[i]) * z
        else:
            x = mean

    if snapshot_ts:
        snapshots[-1] = x.detach().clamp(-1.0, 1.0).cpu()  # hasil akhir (x_0)
    return {"images": x.clamp(-1.0, 1.0).cpu(), "snapshots": snapshots}


def class_grid_labels(num_classes: int, per_class: int, device=None) -> torch.Tensor:
    """[0,0,...,0, 1,1,...,1, ...]: per_class gambar untuk setiap kelas, berurutan per baris."""
    return torch.arange(num_classes, device=device).repeat_interleave(per_class)


def find_checkpoint(name: str = "best.pt", subdir: str = "checkpoints") -> str:
    """Cari <subdir>/<name> di folder kerja dulu, lalu di input Kaggle (output versi lain).

    subdir membedakan model: "checkpoints" = schedule linear (Tahap 4),
    "checkpoints_cosine" = schedule cosine (Tahap 6).
    """
    pola = [os.path.join(subdir, name),
            os.path.join("/kaggle/input", "**", subdir, name)]
    for p in pola:
        found = sorted(glob.glob(p, recursive=True))
        if found:
            return found[0]
    raise FileNotFoundError(
        f"{subdir}/{name} tidak ditemukan di folder kerja maupun /kaggle/input. "
        "Jalankan training dulu atau tambahkan output versi training lewat "
        "Add Input -> Your Work.")


def load_ema_model(path: str, device: torch.device):
    """Bangun ulang U-Net dari konfigurasi di checkpoint lalu muat bobot EMA."""
    from src.model import UNet, UNetConfig
    from src.diffusion import GaussianDiffusion

    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = UNetConfig(**ckpt["unet_cfg"])
    model = UNet(cfg).to(device)
    model.load_state_dict(ckpt["ema"])
    model.eval()
    diff = GaussianDiffusion(**ckpt["diffusion"]).to(device)
    info = {"path": path, "epoch": ckpt["epoch"], "schedule": ckpt["diffusion"]["schedule"],
            "val_loss_ema": min(ckpt["history"]["val_loss_ema"])}
    return model, diff, info
