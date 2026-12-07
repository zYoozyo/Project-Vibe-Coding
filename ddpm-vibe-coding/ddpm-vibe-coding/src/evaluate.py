"""
evaluate.py — Tahap 6: Evaluasi kuantitatif model generatif
===========================================================
PIC   : Anggota 3 (Training Loop & Hyperparameter Tuning Engineer)
Tugas : mengukur kualitas gambar hasil DDPM dengan angka, bukan hanya dilihat mata.

Tiga metrik, semuanya memakai classifier CNN kecil yang dilatih terpisah pada
Fashion-MNIST asli (classifier ini TIDAK pernah melihat gambar hasil DDPM):

1. Akurasi kelas   : persentase gambar hasil yang ditebak classifier sebagai kelas
                     yang diminta. Mengukur apakah kondisi kelas dipatuhi.
2. Keragaman       : rata-rata jarak antar gambar dalam kelas yang sama di ruang
                     fitur classifier (64 dimensi). Kecil = gambar mirip-mirip
                     (kurang beragam), besar = bervariasi.
3. Jarak Frechet   : jarak antara distribusi fitur gambar hasil dan gambar asli
                     (rumus yang sama dengan FID, tetapi memakai fitur classifier
                     kecil ini, bukan Inception). Makin kecil = makin mirip data asli.
                     Angkanya hanya bermakna untuk PERBANDINGAN antar konfigurasi
                     di proyek ini, tidak bisa dibandingkan dengan nilai FID di paper.
                     Nilainya tidak nol walaupun distribusinya sama, karena jumlah
                     sampel terbatas; karena itu selalu dibandingkan dengan baris
                     acuan "data asli".
"""
from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Classifier pembanding
# ---------------------------------------------------------------------------
class SmallCNN(nn.Module):
    """CNN 3 blok untuk gambar (1, 32, 32). Lapisan fitur 64 dimensi dipakai untuk metrik."""

    def __init__(self, num_classes: int = 10, feat_dim: int = 64) -> None:
        super().__init__()

        def block(ci: int, co: int, n_conv: int) -> nn.Sequential:
            layers = []
            for i in range(n_conv):
                layers += [nn.Conv2d(ci if i == 0 else co, co, 3, padding=1),
                           nn.BatchNorm2d(co), nn.ReLU(inplace=True)]
            layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)

        self.body = nn.Sequential(block(1, 32, 2), block(32, 64, 2), block(64, 128, 1))  # 32->16->8->4
        self.feat = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, feat_dim), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(feat_dim, num_classes))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.feat(self.body(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


@torch.no_grad()
def _accuracy(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    benar, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        benar += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return benar / total


def train_classifier(loaders, device: torch.device, epochs: int = 6,
                     lr: float = 1e-3, seed: int = 0) -> Tuple[SmallCNN, Dict]:
    """Latih classifier pada data latih asli; laporkan akurasi val dan uji."""
    torch.manual_seed(seed)
    model = SmallCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loaders.train))
    history = {"val_acc": []}
    for ep in range(epochs):
        model.train()
        for x, y in loaders.train:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        history["val_acc"].append(_accuracy(model, loaders.val, device))
        print(f"  classifier epoch {ep + 1}/{epochs}: akurasi val {history['val_acc'][-1]:.4f}",
              flush=True)
    history["test_acc"] = _accuracy(model, loaders.test, device)
    model.eval()
    return model, history


# ---------------------------------------------------------------------------
# Metrik
# ---------------------------------------------------------------------------
@torch.no_grad()
def classify(clf: SmallCNN, images: torch.Tensor, device: torch.device,
             batch_size: int = 500) -> Dict[str, torch.Tensor]:
    """Prediksi kelas, keyakinan (probabilitas maksimum), dan fitur 64 dimensi."""
    clf.eval()
    preds, confs, feats = [], [], []
    for i in range(0, images.shape[0], batch_size):
        x = images[i:i + batch_size].to(device)
        f = clf.features(x)
        prob = clf.head(f).softmax(1)
        conf, pred = prob.max(1)
        preds.append(pred.cpu())
        confs.append(conf.cpu())
        feats.append(f.cpu())
    return {"pred": torch.cat(preds), "conf": torch.cat(confs), "feat": torch.cat(feats)}


def diversity(feats: torch.Tensor, labels: torch.Tensor) -> float:
    """Rata-rata jarak Euclid antar pasangan gambar dalam kelas yang sama (dirata-rata per kelas)."""
    nilai = []
    for c in labels.unique():
        f = feats[labels == c].double()
        if f.shape[0] < 2:
            continue
        d = torch.cdist(f, f)
        n = f.shape[0]
        nilai.append((d.sum() / (n * (n - 1))).item())
    return float(np.mean(nilai))


def frechet_distance(f1: torch.Tensor, f2: torch.Tensor) -> float:
    """||mu1 - mu2||^2 + Tr(C1 + C2 - 2 (C1 C2)^(1/2)), seperti rumus FID."""
    from scipy import linalg

    a, b = f1.double().numpy(), f2.double().numpy()
    mu1, mu2 = a.mean(0), b.mean(0)
    c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)

    def akar(m):
        r = linalg.sqrtm(m)
        return r[0] if isinstance(r, tuple) else r   # beda versi SciPy, beda bentuk keluaran

    covmean = akar(c1 @ c2)
    if not np.isfinite(covmean).all():          # stabilkan kalau matriks hampir singular
        eps = np.eye(c1.shape[0]) * 1e-6
        covmean = akar((c1 + eps) @ (c2 + eps))
    covmean = np.real(covmean)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(c1 + c2 - 2 * covmean))


# ---------------------------------------------------------------------------
# Evaluasi generator
# ---------------------------------------------------------------------------
def generate_eval_set(model, diff, per_class: int, guidance_scale: float,
                      seed: int = 123, chunk: int = 100) -> Tuple[torch.Tensor, torch.Tensor]:
    """per_class gambar untuk setiap kelas, dibuat bertahap per chunk agar memori aman."""
    from src.sample import sample, class_grid_labels

    device = next(model.parameters()).device
    labels = class_grid_labels(model.cfg.num_classes, per_class)
    images = []
    for k, i in enumerate(range(0, labels.shape[0], chunk)):
        y = labels[i:i + chunk].to(device)
        out = sample(model, diff, n=y.shape[0], y=y, guidance_scale=guidance_scale,
                     seed=seed + k)
        images.append(out["images"])
    return torch.cat(images), labels


def evaluate_generator(model, diff, clf: SmallCNN, real: Dict[str, torch.Tensor],
                       w_list: Sequence[float], per_class: int, device: torch.device,
                       nama: str = "") -> List[Dict]:
    """Hitung akurasi kelas, keyakinan, keragaman, dan jarak Frechet untuk setiap w."""
    rows = []
    for w in w_list:
        t0 = time.perf_counter()
        imgs, labels = generate_eval_set(model, diff, per_class, w)
        hasil = classify(clf, imgs, device)
        row = {
            "model": nama,
            "w": w,
            "akurasi_kelas": round((hasil["pred"] == labels).float().mean().item(), 4),
            "keyakinan": round(hasil["conf"].mean().item(), 4),
            "keragaman": round(diversity(hasil["feat"], labels), 3),
            "jarak_frechet": round(frechet_distance(hasil["feat"], real["feat"]), 3),
            "detik": round(time.perf_counter() - t0, 1),
        }
        rows.append(row)
        print(f"  {nama} w={w:g}: akurasi {row['akurasi_kelas']:.3f} | keyakinan "
              f"{row['keyakinan']:.3f} | keragaman {row['keragaman']:.3f} | "
              f"jarak Frechet {row['jarak_frechet']:.3f} | {row['detik']} detik", flush=True)
    return rows


@torch.no_grad()
def real_reference(clf: SmallCNN, loader, device: torch.device, n_ref: int = 2000,
                   per_class: int = 20, seed: int = 0) -> Tuple[Dict, Dict]:
    """Fitur data uji asli sebagai acuan, plus baris pembanding 'data asli'.

    Baris pembanding memakai per_class gambar asli per kelas (jumlah sama dengan
    gambar hasil), sehingga angkanya menunjukkan nilai 'ideal' yang realistis.
    """
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    x_all, y_all = torch.cat(xs), torch.cat(ys)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(x_all.shape[0], generator=g)
    ref = classify(clf, x_all[perm[:n_ref]], device)

    # subset terpisah, per_class per kelas, untuk baris pembanding
    sisa = perm[n_ref:]
    pilih = torch.cat([sisa[y_all[sisa] == c][:per_class] for c in range(10)])
    sub = classify(clf, x_all[pilih], device)
    y_sub = y_all[pilih]
    baris = {
        "model": "data asli (uji)",
        "w": float("nan"),
        "akurasi_kelas": round((sub["pred"] == y_sub).float().mean().item(), 4),
        "keyakinan": round(sub["conf"].mean().item(), 4),
        "keragaman": round(diversity(sub["feat"], y_sub), 3),
        "jarak_frechet": round(frechet_distance(sub["feat"], ref["feat"]), 3),
        "detik": 0.0,
    }
    return ref, baris
