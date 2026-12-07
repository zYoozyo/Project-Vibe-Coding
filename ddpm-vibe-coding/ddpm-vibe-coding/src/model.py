"""
model.py — Tahap 3: U-Net kondisional + timestep embedding
==========================================================
PIC   : Anggota 1 (Prompt Engineer & LLM Navigator)
Tugas : jaringan eps_theta(x_t, t, y) yang menebak noise eps di dalam x_t.

Keputusan desain:
1. U-Net 4 level (32 -> 16 -> 8 -> 4), channel 64-128-128-128, sekitar 6,6 juta
   parameter. Cukup besar untuk Fashion-MNIST, cukup kecil untuk GPU T4.
   Gambar di-pad ke 32x32 di Tahap 1 justru agar bisa di-downsample 3 kali.
2. Timestep embedding sinusoidal (seperti positional encoding Transformer)
   lalu MLP. Model harus tahu t, karena di t kecil noise-nya tipis dan di t
   besar hampir semuanya noise: tugasnya berbeda jauh.
3. Kondisi kelas: label y (0..9) di-embed lalu DIJUMLAHKAN ke time embedding,
   sehingga setiap ResBlock menerima informasi "waktu + kelas" sekaligus.
4. Classifier-free guidance (Ho & Salimans, 2022): ada satu kelas tambahan
   NULL (indeks 10) yang artinya "tanpa kondisi". Saat training, sebagian label
   diganti NULL secara acak, jadi satu model belajar dua hal: kondisional dan
   unconditional. Saat sampling (Tahap 5) keduanya digabung untuk memperkuat kelas.
5. Self-attention hanya di resolusi 8x8 dan 4x4 (64 dan 16 token), karena biaya
   attention naik kuadratik terhadap jumlah piksel. Attention ditulis manual
   (softmax(QK^T / sqrt(d)) V) supaya mudah dijelaskan.
6. Konvolusi terakhir diinisialisasi nol: di awal training model menebak eps = 0,
   sehingga loss awal stabil di sekitar 1 dan tidak meledak.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class UNetConfig:
    in_channels: int = 1
    base_channels: int = 64
    channel_mult: Sequence[int] = (1, 2, 2, 2)   # level 32, 16, 8, 4
    num_res_blocks: int = 2
    attn_levels: Sequence[int] = (2,)            # level ke-2 = resolusi 8x8
    num_classes: int = 10                        # Fashion-MNIST
    dropout: float = 0.1
    groups: int = 32                             # GroupNorm

    @property
    def emb_dim(self) -> int:
        return self.base_channels * 4

    @property
    def null_class(self) -> int:
        """Indeks label 'tanpa kondisi' untuk classifier-free guidance."""
        return self.num_classes


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------
class SinusoidalTimeEmbedding(nn.Module):
    """t (B,) -> vektor (B, dim) dari sin dan cos dengan frekuensi bertingkat.

    Frekuensi rendah membedakan t yang berjauhan, frekuensi tinggi membedakan
    t yang berdekatan. Tidak ada parameter yang dilatih di sini.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("dim time embedding harus genap")
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) *
                          torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


# ---------------------------------------------------------------------------
# Blok penyusun
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    """Conv -> tambah embedding (waktu + kelas) -> Conv, dengan jalur residual."""

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int,
                 dropout: float, groups: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Sequential(nn.SiLU(), nn.Linear(emb_dim, out_ch))
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb_proj(emb)[:, :, None, None]   # (B, C) -> (B, C, 1, 1)
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Multi-head self-attention antar piksel: setiap piksel melihat semua piksel."""

    def __init__(self, ch: int, groups: int, num_heads: int = 4) -> None:
        super().__init__()
        if ch % num_heads != 0:
            raise ValueError("channel harus habis dibagi num_heads")
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(groups, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n, d = h * w, c // self.num_heads
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.num_heads, d, n)
        q, k, v = qkv.unbind(dim=1)                          # masing-masing (B, heads, d, N)
        scores = torch.einsum("bhdi,bhdj->bhij", q, k) / math.sqrt(d)   # (B, heads, N, N)
        attn = scores.softmax(dim=-1)
        out = torch.einsum("bhij,bhdj->bhdi", attn, v)        # (B, heads, d, N)
        out = out.reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


# ---------------------------------------------------------------------------
# U-Net
# ---------------------------------------------------------------------------
class UNet(nn.Module):
    def __init__(self, cfg: UNetConfig = UNetConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        base, emb, g = cfg.base_channels, cfg.emb_dim, cfg.groups
        chs = [base * m for m in cfg.channel_mult]
        for c in chs:
            if c % g != 0:
                raise ValueError(f"channel {c} harus habis dibagi groups={g}")

        # Embedding waktu dan kelas (+1 untuk kelas NULL)
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmbedding(base),
            nn.Linear(base, emb), nn.SiLU(), nn.Linear(emb, emb),
        )
        self.class_emb = nn.Embedding(cfg.num_classes + 1, emb)

        self.conv_in = nn.Conv2d(cfg.in_channels, base, 3, padding=1)

        # Encoder
        self.down = nn.ModuleList()
        skip_chs: List[int] = []
        c = base
        for i, co in enumerate(chs):
            blocks = nn.ModuleList()
            for _ in range(cfg.num_res_blocks):
                blocks.append(ResBlock(c, co, emb, cfg.dropout, g))
                c = co
            level = nn.ModuleDict({"res": blocks})
            if i in cfg.attn_levels:
                level["attn"] = SelfAttention(c, g)
            if i < len(chs) - 1:
                level["down"] = Downsample(c)
            self.down.append(level)
            skip_chs.append(c)

        # Bottleneck (resolusi 4x4)
        self.mid1 = ResBlock(c, c, emb, cfg.dropout, g)
        self.mid_attn = SelfAttention(c, g)
        self.mid2 = ResBlock(c, c, emb, cfg.dropout, g)

        # Decoder (urutan terbalik, dengan skip connection dari encoder)
        self.up = nn.ModuleList()
        for i in reversed(range(len(chs))):
            co = chs[i]
            level = nn.ModuleDict()
            if i < len(chs) - 1:
                level["up"] = Upsample(c)
            blocks = nn.ModuleList([ResBlock(c + skip_chs[i], co, emb, cfg.dropout, g)])
            c = co
            for _ in range(cfg.num_res_blocks - 1):
                blocks.append(ResBlock(c, co, emb, cfg.dropout, g))
            level["res"] = blocks
            if i in cfg.attn_levels:
                level["attn"] = SelfAttention(c, g)
            self.up.append(level)

        self.norm_out = nn.GroupNorm(g, c)
        self.conv_out = nn.Conv2d(c, cfg.in_channels, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    # -- label untuk classifier-free guidance --------------------------------
    def null_labels(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.full((batch_size,), self.cfg.null_class, dtype=torch.long, device=device)

    def drop_labels(self, y: torch.Tensor, p_uncond: float) -> torch.Tensor:
        """Ganti label dengan NULL secara acak (peluang p_uncond). Dipakai saat training."""
        mask = torch.rand(y.shape[0], device=y.device) < p_uncond
        return torch.where(mask, torch.full_like(y, self.cfg.null_class), y)

    # -- forward ---------------------------------------------------------------
    def forward(self, x: torch.Tensor, t: torch.Tensor,
                y: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B, 1, 32, 32), t: (B,) long, y: (B,) long atau None (= unconditional)."""
        if y is None:
            y = self.null_labels(x.shape[0], x.device)
        emb = self.time_emb(t) + self.class_emb(y)

        h = self.conv_in(x)
        skips = []
        for level in self.down:
            for block in level["res"]:
                h = block(h, emb)
            if "attn" in level:
                h = level["attn"](h)
            skips.append(h)
            if "down" in level:
                h = level["down"](h)

        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)

        for level in self.up:
            if "up" in level:
                h = level["up"](h)
            h = torch.cat([h, skips.pop()], dim=1)
            for block in level["res"]:
                h = block(h, emb)
            if "attn" in level:
                h = level["attn"](h)

        return self.conv_out(F.silu(self.norm_out(h)))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Sanity check & uji cepat
# ---------------------------------------------------------------------------
EXPECTED_PARAMS_DEFAULT = 6_585_281  # dihitung terpisah dari rumus jumlah parameter


@torch.no_grad()
def check_model(model: UNet, diff, x0: torch.Tensor, y: torch.Tensor) -> Dict:
    """Uji kontrak model sebelum training.

    diff: GaussianDiffusion dari Tahap 2. x0, y: satu batch dari DataLoader Tahap 1.
    """
    model.eval()
    device = x0.device
    b = x0.shape[0]
    t = diff.sample_timesteps(b, device)
    xt = diff.q_sample(x0, t)

    out = model(xt, t, y)
    assert out.shape == x0.shape, f"shape output {tuple(out.shape)} != input {tuple(x0.shape)}"
    assert torch.isfinite(out).all(), "output mengandung NaN/inf"
    # conv_out diinisialisasi nol -> output awal harus tepat nol
    assert out.abs().max() == 0, "output awal seharusnya nol (conv_out zero-init)"

    # Supaya bisa menguji pengaruh t dan y, beri conv_out bobot acak sementara
    saved_w = model.conv_out.weight.detach().clone()
    nn.init.normal_(model.conv_out.weight, std=0.02)
    out_a = model(xt, t, y)
    out_t = model(xt, (t + 500) % diff.timesteps, y)
    out_y = model(xt, t, (y + 1) % model.cfg.num_classes)
    out_null = model(xt, t, None)
    model.conv_out.weight.copy_(saved_w)

    diff_t = (out_a - out_t).abs().mean().item()
    diff_y = (out_a - out_y).abs().mean().item()
    diff_null = (out_a - out_null).abs().mean().item()
    assert diff_t > 1e-6, "output tidak berubah saat t diganti: time embedding tidak terpakai"
    assert diff_y > 1e-6, "output tidak berubah saat y diganti: class embedding tidak terpakai"
    assert diff_null > 1e-6, "output kondisional sama dengan unconditional"

    n_params = count_parameters(model)
    stats = {
        "input_shape": tuple(xt.shape),
        "output_shape": tuple(out.shape),
        "jumlah_parameter": f"{n_params:,}",
        "ukuran_fp32_MB": round(n_params * 4 / 1e6, 1),
        "beda_output_saat_t_diganti": round(diff_t, 6),
        "beda_output_saat_y_diganti": round(diff_y, 6),
        "beda_kondisional_vs_null": round(diff_null, 6),
    }
    if model.cfg == UNetConfig():
        assert n_params == EXPECTED_PARAMS_DEFAULT, \
            f"jumlah parameter {n_params:,} != perkiraan {EXPECTED_PARAMS_DEFAULT:,}"
    print("=== Sanity check model: LULUS ===")
    for k, v in stats.items():
        print(f"{k:>28}: {v}")
    return stats


def overfit_one_batch(model: UNet, diff, x0: torch.Tensor, y: torch.Tensor,
                      steps: int = 300, lr: float = 1e-3) -> Dict:
    """Uji klasik debugging: model harus bisa 'menghafal' satu batch kecil.

    Kalau loss tidak turun di sini, ada bug di model atau di cara loss dihitung,
    dan training penuh di Tahap 4 pasti gagal juga.
    Catatan: model diubah oleh fungsi ini, jadi buat model BARU untuk Tahap 4.
    """
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    start = time.perf_counter()
    for _ in range(steps):
        t = diff.sample_timesteps(x0.shape[0], x0.device)
        noise = torch.randn_like(x0)
        pred = model(diff.q_sample(x0, t, noise), t, y)
        loss = F.mse_loss(pred, noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    elapsed = time.perf_counter() - start

    awal = sum(losses[:20]) / 20
    akhir = sum(losses[-20:]) / 20
    lulus = akhir < 0.5 * awal
    print(f"=== Overfit satu batch: {'LULUS' if lulus else 'PERIKSA'} ===")
    print(f"  loss rata-rata 20 langkah pertama : {awal:.4f}")
    print(f"  loss rata-rata 20 langkah terakhir: {akhir:.4f}")
    print(f"  waktu {steps} langkah             : {elapsed:.1f} detik")
    return {"losses": losses, "loss_awal": awal, "loss_akhir": akhir,
            "detik_per_langkah": elapsed / steps, "lulus": lulus}


if __name__ == "__main__":
    m = UNet()
    print(f"Jumlah parameter: {count_parameters(m):,}")
    x = torch.randn(2, 1, 32, 32)
    print(m(x, torch.tensor([0, 999]), torch.tensor([3, 10])).shape)
