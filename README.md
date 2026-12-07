# Mini DDPM Kondisional dari Nol — Proyek Vibe Coding

Implementasi **Denoising Diffusion Probabilistic Model (DDPM)** kondisional dari nol dengan PyTorch untuk membangkitkan citra **Fashion-MNIST 32×32**. Model dapat diminta menggambar kelas tertentu (misalnya "sepatu" atau "tas") melalui **classifier-free guidance**.

Seluruh kode dikembangkan dengan metode **vibe coding**: kolaborasi bertahap dengan Large Language Model, dengan setiap interaksi dicatat di Log Interaksi LLM.

**Kelompok:** [nama kelompok] · Program Studi Sarjana Teknik Informatika, Universitas Telkom · 2026

## Anggota dan peran

| Anggota | Peran | Modul |
| --- | --- | --- |
| [nama] (Ketua) | Prompt Engineer & LLM Navigator | `diffusion.py`, `model.py`, `sample.py` |
| Gabriel Putra Pesran Tarigan | Data Pipeline & Preprocessing Engineer | `data.py` |
| [nama] | Training Loop & Hyperparameter Tuning Engineer | `train.py`, `evaluate.py` |
| [nama] | Lead Documentarian & Error Handler | Log interaksi, laporan |

## Struktur repositori

```
ddpm-vibe-coding/
├── src/
│   ├── data.py        # Tahap 1 — Fashion-MNIST, padding 32x32, normalisasi [-1, 1], DataLoader
│   ├── diffusion.py   # Tahap 2 — noise schedule linear & cosine, forward process q_sample
│   ├── model.py       # Tahap 3 — U-Net kondisional, timestep embedding, self-attention
│   ├── train.py       # Tahap 4 — training loop: AMP, EMA, checkpoint, kurva loss
│   ├── sample.py      # Tahap 5 — reverse process + classifier-free guidance
│   └── evaluate.py    # Tahap 6 — classifier pembanding, akurasi kelas, keragaman, jarak Fréchet
├── notebooks/
│   └── ddpm_kaggle.ipynb   # notebook gabungan Tahap 1–6 (dijalankan di Kaggle)
├── logs/              # Log Interaksi LLM (ekspor)
├── results/           # gambar & tabel hasil (diunduh dari output Kaggle)
├── requirements.txt
└── README.md
```

## Ringkasan model

| Komponen | Spesifikasi |
| --- | --- |
| Data | Fashion-MNIST, 54.000 latih / 6.000 validasi / 10.000 uji, di-pad ke 32×32, nilai [-1, 1] |
| Difusi | T = 1.000 langkah; schedule linear (β 1e-4 → 0,02) dan cosine |
| U-Net | 4 level (32→16→8→4), kanal 64-128-128-128, self-attention di 8×8 dan 4×4, 6.585.281 parameter |
| Kondisi | 10 kelas + label NULL untuk classifier-free guidance (10% label di-drop saat training) |
| Training | AdamW lr 2e-4, warmup 500 langkah, batch 128, 30 epoch, AMP fp16, EMA 0,999 |
| Hardware | Kaggle Notebook, GPU Tesla T4 |

## Cara menjalankan

### Di Kaggle (disarankan)

1. Buat notebook baru, lalu **File → Import Notebook** → `notebooks/ddpm_kaggle.ipynb`.
2. **Settings → Accelerator → GPU T4 x2** dan **Internet → On**.
3. Uji cepat dulu: di sel pertama isi `UJI_CEPAT = True`, lalu **Run All** (sekitar 10 menit).
4. Hasil sebenarnya: isi `UJI_CEPAT = False`, lalu **Save Version → Save & Run All (Commit)** (sekitar 1 jam 40 menit).

### Di komputer sendiri

```bash
pip install -r requirements.txt
python -m src.data        # sanity check data pipeline
python -m src.diffusion   # sanity check noise schedule (data palsu)
python -m src.model       # cek jumlah parameter dan bentuk output
```

Training dan sampling dijalankan dari notebook karena membutuhkan GPU.

## Saklar di notebook

| Saklar | Fungsi |
| --- | --- |
| `JALANKAN_UJI` | `True` = jalankan uji overfit (Tahap 3) dan uji kecepatan fp32 vs AMP (Tahap 4) |
| `UJI_CEPAT` | `True` = semua tahap dengan 1 epoch dan sedikit sampel, untuk mencari eror sebelum commit panjang |
| `RUN_TRAINING` | `True` = latih model linear; `False` = muat `checkpoints/best.pt` dari input |
| `LATIH_COSINE` | `True` = latih model cosine untuk eksperimen Tahap 6 |

## Hasil utama

| Ukuran | Nilai |
| --- | --- |
| Percepatan AMP vs fp32 | 2,00–2,07× (0,162 vs 0,325–0,335 detik/langkah) |
| Training 30 epoch (linear) | 38,1 menit; val loss EMA terbaik 0,02537 (epoch 30) |
| Training 30 epoch (cosine) | 37,2 menit |
| Sampling 80 gambar, 1.000 langkah | 66,3 detik |
| Training 30 epoch (cosine) val loss EMA | 0,04714 (tidak dapat dibandingkan langsung dengan linear) |
| Akurasi classifier pembanding (data uji asli) | 92,89% |

### Eksperimen Tahap 6 (200 citra per konfigurasi)

| Model | w | Akurasi kelas | Keragaman | Jarak Fréchet |
| --- | --- | --- | --- | --- |
| Data asli (acuan) | — | 0,925 | 17,84 | 7,02 |
| Linear | 0 | 0,890 | 17,53 | 11,69 |
| Linear | 1 | 1,000 | 14,04 | 36,07 |
| Linear | 3 | 1,000 | 12,56 | 82,32 |
| Linear | 5 | 1,000 | 12,01 | 110,62 |
| Cosine | 0 | 0,935 | 16,27 | 17,59 |
| Cosine | 1 | 0,995 | 13,49 | 46,05 |
| Cosine | 3 | 1,000 | 11,52 | 86,02 |
| Cosine | 5 | 1,000 | 11,02 | 103,38 |

Kenaikan guidance scale w meningkatkan kepatuhan kelas tetapi menurunkan keragaman dan menjauhkan distribusi dari data asli. Jarak Fréchet terbaik ada di w = 0. Schedule linear dan cosine memberi kualitas setara.

Gambar hasil ada di folder `results/`: grid per kelas, pengaruh guidance, proses denoising, perbandingan linear vs cosine, dan kurva loss.

## Referensi utama

- Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models.* NeurIPS.
- Nichol, A. Q., & Dhariwal, P. (2021). *Improved Denoising Diffusion Probabilistic Models.* ICML.
- Ho, J., & Salimans, T. (2022). *Classifier-Free Diffusion Guidance.* arXiv:2207.12598.
- Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST.* arXiv:1708.07747.

## Tautan

- Notebook Kaggle: [link]
- Log Interaksi LLM: [link]
- Laporan akhir: [link]
