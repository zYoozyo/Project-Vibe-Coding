"""
diffusion.py — Tahap 2: Noise schedule & forward process DDPM
=============================================================
PIC   : Anggota 1 (Prompt Engineer & LLM Navigator)
Tugas : menyiapkan konstanta noise schedule dan fungsi q_sample, yaitu
        proses menambahkan noise ke gambar bersih x_0 sampai menjadi noise murni.

Konsep inti (Ho dkk., 2020):
    Forward process menambahkan noise Gaussian sedikit demi sedikit:
        q(x_t | x_{t-1}) = N( sqrt(1 - beta_t) * x_{t-1},  beta_t * I )
    Karena semua langkahnya Gaussian, x_t bisa dihitung langsung dari x_0
    dalam satu langkah (tidak perlu loop t kali):
        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps,   eps ~ N(0, I)
    dengan alpha_t = 1 - beta_t dan alpha_bar_t = alpha_1 * alpha_2 * ... * alpha_t.

Konvensi indeks:
    Di kode, t berjalan dari 0 sampai T-1. Indeks t=0 di kode sama dengan t=1
    di paper (noise paling sedikit), dan t=T-1 sama dengan t=T (hampir noise murni).

Dua pilihan schedule (dibandingkan di Tahap 6):
    - "linear": beta naik linear dari 1e-4 ke 0.02 (paper DDPM asli).
    - "cosine": alpha_bar mengikuti kurva cosinus (Nichol & Dhariwal, 2021).
      Noise ditambahkan lebih pelan di awal, sehingga untuk gambar kecil
      seperti 32x32 lebih sedikit timestep yang terbuang menjadi noise murni.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Noise schedule
# ---------------------------------------------------------------------------
def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4,
                         beta_end: float = 0.02) -> torch.Tensor:
    """Beta naik linear dari beta_start ke beta_end (DDPM asli, T=1000)."""
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Beta diturunkan dari alpha_bar berbentuk cosinus (Nichol & Dhariwal, 2021).

    s adalah offset kecil supaya beta di awal tidak terlalu kecil.
    Beta dibatasi maksimal 0.999 karena di ujung schedule beta mendekati 1
    dan bisa membuat perhitungan tidak stabil.
    """
    steps = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64) / timesteps
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = f / f[0]
    betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
    return betas.clamp(max=0.999)


SCHEDULES = {"linear": linear_beta_schedule, "cosine": cosine_beta_schedule}


# ---------------------------------------------------------------------------
# GaussianDiffusion: menyimpan konstanta + forward process
# ---------------------------------------------------------------------------
class GaussianDiffusion(nn.Module):
    """Wadah konstanta noise schedule dan fungsi forward process.

    Semua konstanta disimpan sebagai buffer (register_buffer) supaya:
      - ikut pindah ke GPU saat dipanggil .to(device),
      - ikut tersimpan di checkpoint (state_dict),
      - tetapi tidak dianggap parameter yang dilatih.
    Konstanta untuk reverse process (posterior) sudah disiapkan di sini
    agar Tahap 5 (sampling) tinggal memakainya.
    """

    def __init__(self, timesteps: int = 1000, schedule: str = "linear") -> None:
        super().__init__()
        if schedule not in SCHEDULES:
            raise ValueError(f"schedule harus salah satu dari {list(SCHEDULES)}, bukan {schedule!r}")
        self.timesteps = timesteps
        self.schedule = schedule

        # Hitung dalam float64 agar cumprod 1000 angka tidak kehilangan presisi,
        # lalu simpan sebagai float32 (tipe data yang dipakai model).
        betas = SCHEDULES[schedule](timesteps)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = F.pad(alpha_bar[:-1], (1, 0), value=1.0)

        def reg(name: str, value: torch.Tensor) -> None:
            self.register_buffer(name, value.to(torch.float32))

        reg("betas", betas)
        reg("alphas", alphas)
        reg("alpha_bar", alpha_bar)
        reg("alpha_bar_prev", alpha_bar_prev)
        # Dipakai q_sample (forward process)
        reg("sqrt_alpha_bar", torch.sqrt(alpha_bar))
        reg("sqrt_one_minus_alpha_bar", torch.sqrt(1.0 - alpha_bar))
        # Dipakai nanti di Tahap 5 (reverse process / sampling)
        reg("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        reg("posterior_variance", betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar))

    # -- utilitas ------------------------------------------------------------
    @staticmethod
    def extract(a: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
        """Ambil a[t] untuk setiap sampel, lalu bentuk ulang agar bisa di-broadcast.

        a: (T,), t: (B,) -> hasil (B, 1, 1, 1) untuk gambar (B, C, H, W).
        Tanpa reshape, perkalian (B,) * (B, C, H, W) akan eror atau salah broadcast.
        """
        out = a.gather(0, t)
        return out.reshape(t.shape[0], *([1] * (len(x_shape) - 1)))

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Timestep acak seragam di [0, T-1], satu untuk setiap gambar di batch."""
        return torch.randint(0, self.timesteps, (batch_size,), device=device, dtype=torch.long)

    # -- forward process -------------------------------------------------------
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps.

        Args:
            x0   : gambar bersih (B, C, H, W) dengan nilai di [-1, 1].
            t    : timestep (B,) bertipe long, nilai di [0, T-1].
            noise: eps ~ N(0, I) dengan shape sama dengan x0. Kalau None, dibuat acak.
                   Di training, noise ini juga menjadi target prediksi model.
        """
        if noise is None:
            noise = torch.randn_like(x0)
        if t.dtype != torch.long:
            raise TypeError(f"t harus bertipe torch.long, bukan {t.dtype}")
        if t.min() < 0 or t.max() >= self.timesteps:
            raise ValueError(f"t harus di [0, {self.timesteps - 1}]")
        return (self.extract(self.sqrt_alpha_bar, t, x0.shape) * x0
                + self.extract(self.sqrt_one_minus_alpha_bar, t, x0.shape) * noise)

    @torch.no_grad()
    def forward_trajectory(self, x0: torch.Tensor, ts: Sequence[int],
                           seed: int = 0) -> torch.Tensor:
        """x_t dari beberapa gambar di beberapa timestep, memakai noise yang SAMA.

        Hasil (len(x0) * len(ts), C, H, W) berurutan per gambar (baris)
        lalu per timestep (kolom), siap untuk save_image(..., nrow=len(ts)).
        """
        g = torch.Generator(device=x0.device).manual_seed(seed)
        noise = torch.randn(x0.shape, generator=g, device=x0.device)
        rows = []
        for i in range(x0.shape[0]):
            xi = x0[i:i + 1].expand(len(ts), *x0.shape[1:])
            ni = noise[i:i + 1].expand_as(xi)
            t = torch.tensor(list(ts), device=x0.device, dtype=torch.long)
            rows.append(self.q_sample(xi, t, ni))
        return torch.cat(rows, dim=0)


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------
@torch.no_grad()
def check_diffusion(diff: GaussianDiffusion, x0: torch.Tensor) -> Dict:
    """Uji sifat-sifat yang WAJIB benar sebelum lanjut ke model dan training.

    x0: satu batch gambar asli [-1, 1] dari DataLoader Tahap 1.
    """
    T = diff.timesteps
    ab = diff.alpha_bar

    # 1. Schedule masuk akal
    assert torch.all((diff.betas > 0) & (diff.betas < 1)), "beta harus di (0, 1)"
    assert torch.all(ab[1:] < ab[:-1]), "alpha_bar harus turun terus"
    assert ab[0] > 0.999, f"alpha_bar awal terlalu kecil ({ab[0]:.5f})"
    assert ab[-1] < 1e-3, f"alpha_bar akhir belum mendekati 0 ({ab[-1]:.2e})"
    assert torch.allclose(diff.sqrt_alpha_bar ** 2 + diff.sqrt_one_minus_alpha_bar ** 2,
                          torch.ones_like(ab), atol=1e-5), "koefisien x0 dan noise tidak seimbang"

    # 2. Shape dan device q_sample
    t = diff.sample_timesteps(x0.shape[0], x0.device)
    xt = diff.q_sample(x0, t)
    assert xt.shape == x0.shape, f"shape x_t {tuple(xt.shape)} != x0 {tuple(x0.shape)}"
    assert xt.device == x0.device and xt.dtype == x0.dtype

    # 3. Ujung-ujung forward process (secara empiris)
    t_first = torch.zeros(x0.shape[0], dtype=torch.long, device=x0.device)
    t_last = torch.full_like(t_first, T - 1)
    x_first = diff.q_sample(x0, t_first)
    x_last = diff.q_sample(x0, t_last)
    err_first = (x_first - x0).abs().mean().item()
    mean_last, std_last = x_last.mean().item(), x_last.std().item()
    corr_last = torch.corrcoef(torch.stack([x_last.flatten(), x0.flatten()]))[0, 1].item()
    assert err_first < 0.02, f"x_0 di t=0 seharusnya hampir sama dengan x0 (selisih {err_first:.4f})"
    assert abs(mean_last) < 0.05 and abs(std_last - 1) < 0.05, \
        f"x_T seharusnya ~N(0,1), didapat mean={mean_last:.3f}, std={std_last:.3f}"
    assert abs(corr_last) < 0.05, f"x_T masih berkorelasi dengan x0 ({corr_last:.3f})"

    first_pure_noise = int(torch.nonzero(ab < 0.01)[0].item())
    stats = {
        "schedule": diff.schedule,
        "T": T,
        "beta_min": float(diff.betas.min()),
        "beta_max": float(diff.betas.max()),
        "alpha_bar_akhir": float(ab[-1]),
        "t_pertama_alpha_bar<0.01": first_pure_noise,
        "persen_timestep_hampir_noise_murni": round(100 * (T - first_pure_noise) / T, 1),
        "selisih_rata2_x0_di_t0": round(err_first, 5),
        "mean_xT": round(mean_last, 4),
        "std_xT": round(std_last, 4),
        "korelasi_xT_x0": round(corr_last, 4),
    }
    print(f"=== Sanity check diffusion ({diff.schedule}): LULUS ===")
    for k, v in stats.items():
        print(f"{k:>36}: {v}")
    return stats


if __name__ == "__main__":
    torch.manual_seed(0)
    x0 = torch.rand(64, 1, 32, 32) * 2 - 1  # data palsu [-1, 1] untuk uji cepat
    for name in SCHEDULES:
        check_diffusion(GaussianDiffusion(1000, name), x0)
