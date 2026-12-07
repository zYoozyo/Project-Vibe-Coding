"""
data.py — Tahap 1: Data Pipeline untuk Mini DDPM
================================================
PIC   : Anggota 2 (Data Pipeline & Preprocessing Engineer)
Tugas : menyiapkan Fashion-MNIST (atau MNIST) supaya siap dipakai DDPM.

Keputusan desain (jelaskan ini saat presentasi):
1. Pad 28x28 -> 32x32 (2 piksel di setiap sisi, diisi 0 = hitam).
   U-Net nanti men-downsample 3 kali: 32 -> 16 -> 8 -> 4.
   Ukuran 28 tidak cocok: 28 -> 14 -> 7 -> 3 (ganjil, skip connection tidak pas).
2. Normalisasi ke [-1, 1]: ToTensor() menghasilkan [0, 1], lalu (x - 0.5) / 0.5.
   DDPM menambahkan noise N(0, 1), jadi data harus berpusat di 0 dengan skala
   sebanding agar x_T di akhir forward process benar-benar mendekati N(0, I).
3. Augmentasi hanya RandomHorizontalFlip, dan hanya untuk Fashion-MNIST.
   Baju atau sepatu yang dicerminkan tetap baju atau sepatu, sedangkan angka
   MNIST yang dicerminkan bukan angka lagi. Augmentasi berat (rotasi, crop)
   dihindari karena model generatif ikut mempelajari dan menghasilkan distorsi itu.
4. 10% data latih dipisah sebagai validasi (tanpa augmentasi) untuk memantau
   val loss. Data uji resmi dipakai hanya di akhir.
5. Dua sumber data: torchvision (butuh Internet ON di Kaggle) atau CSV dari
   Kaggle Datasets (kalau Internet tidak bisa dinyalakan).
"""
from __future__ import annotations

import glob
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.utils import save_image

FASHION_CLASSES = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)
MNIST_CLASSES = tuple(str(i) for i in range(10))
RAW_SIZE = 28  # ukuran asli gambar (Fashion-)MNIST


# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
@dataclass
class DataConfig:
    dataset: str = "fashion_mnist"   # "fashion_mnist" | "mnist"
    source: str = "torchvision"      # "torchvision" (butuh internet) | "csv"
    root: str = "./data"             # folder unduhan torchvision
    csv_dir: str = "/kaggle/input"   # dicari rekursif kalau source="csv"
    image_size: int = 32
    batch_size: int = 128
    val_fraction: float = 0.1
    num_workers: int = 4             # hasil benchmark Tahap 1: 4 paling cepat
    hflip: Optional[bool] = None     # None = otomatis (Fashion: ya, MNIST: tidak)
    seed: int = 42

    def __post_init__(self) -> None:
        if self.dataset not in ("fashion_mnist", "mnist"):
            raise ValueError(f"dataset harus 'fashion_mnist' atau 'mnist', bukan {self.dataset!r}")
        if self.source not in ("torchvision", "csv"):
            raise ValueError(f"source harus 'torchvision' atau 'csv', bukan {self.source!r}")
        diff = self.image_size - RAW_SIZE
        if diff < 0 or diff % 2 != 0:
            raise ValueError(
                f"image_size={self.image_size} tidak valid: harus >= {RAW_SIZE} "
                f"dan selisihnya dengan {RAW_SIZE} genap (contoh: 28, 32)."
            )
        if not 0.0 <= self.val_fraction < 1.0:
            raise ValueError("val_fraction harus di rentang [0, 1).")

    @property
    def pad(self) -> int:
        """Jumlah piksel padding di setiap sisi."""
        return (self.image_size - RAW_SIZE) // 2

    @property
    def use_hflip(self) -> bool:
        if self.hflip is None:
            return self.dataset == "fashion_mnist"
        return self.hflip

    @property
    def class_names(self) -> Sequence[str]:
        return FASHION_CLASSES if self.dataset == "fashion_mnist" else MNIST_CLASSES


# ---------------------------------------------------------------------------
# Transformasi
# ---------------------------------------------------------------------------
def build_transform(cfg: DataConfig, train: bool) -> transforms.Compose:
    """PIL (28x28, uint8) -> tensor float32 (1, S, S) dengan nilai di [-1, 1]."""
    steps: List = []
    if cfg.pad > 0:
        steps.append(transforms.Pad(cfg.pad, fill=0))
    if train and cfg.use_hflip:
        steps.append(transforms.RandomHorizontalFlip(p=0.5))
    steps += [
        transforms.ToTensor(),                    # [0, 255] -> [0, 1]
        transforms.Normalize(mean=(0.5,), std=(0.5,)),  # [0, 1] -> [-1, 1]
    ]
    return transforms.Compose(steps)


def to_image_range(x: torch.Tensor) -> torch.Tensor:
    """Kebalikan normalisasi: [-1, 1] -> [0, 1]. Dipakai juga saat sampling nanti."""
    return (x.clamp(-1.0, 1.0) + 1.0) / 2.0


# ---------------------------------------------------------------------------
# Dataset mentah (tanpa transform) dari dua sumber
# ---------------------------------------------------------------------------
class CsvImageDataset(Dataset):
    """Dataset dari CSV Kaggle: kolom pertama label, 784 kolom berikutnya piksel."""

    def __init__(self, csv_path: str) -> None:
        import pandas as pd  # tersedia di Kaggle; diimpor di sini agar opsional

        df = pd.read_csv(csv_path)
        if df.shape[1] != 1 + RAW_SIZE * RAW_SIZE:
            raise ValueError(f"{csv_path}: diharapkan 785 kolom, didapat {df.shape[1]}")
        self.images = df.iloc[:, 1:].to_numpy(dtype=np.uint8).reshape(-1, RAW_SIZE, RAW_SIZE)
        self.targets = torch.from_numpy(df.iloc[:, 0].to_numpy(dtype=np.int64))

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        return Image.fromarray(self.images[idx]), int(self.targets[idx])


def _find_csv(cfg: DataConfig, split: str) -> str:
    """Cari file CSV train/test di bawah cfg.csv_dir (rekursif)."""
    pattern = os.path.join(cfg.csv_dir, "**", f"*{split}*.csv")
    files = sorted(glob.glob(pattern, recursive=True))
    if cfg.dataset == "fashion_mnist":
        files = [f for f in files if "fashion" in os.path.basename(f).lower()]
    else:  # "fashion-mnist_train.csv" juga mengandung "mnist", jadi buang yang fashion
        files = [f for f in files
                 if "mnist" in os.path.basename(f).lower()
                 and "fashion" not in os.path.basename(f).lower()]
    if not files:
        raise FileNotFoundError(
            f"CSV '{split}' untuk {cfg.dataset} tidak ditemukan di {cfg.csv_dir}. "
            "Tambahkan dataset lewat 'Add Data' di Kaggle atau pakai source='torchvision'."
        )
    return files[0]


def load_raw_dataset(cfg: DataConfig, train: bool) -> Dataset:
    """Dataset yang mengembalikan (PIL.Image 28x28, label int), belum ditransform."""
    if cfg.source == "torchvision":
        cls = datasets.FashionMNIST if cfg.dataset == "fashion_mnist" else datasets.MNIST
        return cls(root=cfg.root, train=train, download=True, transform=None)
    return CsvImageDataset(_find_csv(cfg, "train" if train else "test"))


class TransformedSubset(Dataset):
    """Bagian dari dataset mentah dengan transform sendiri.

    Train dan val berasal dari file yang sama, tetapi transform-nya berbeda
    (val tanpa augmentasi). random_split biasa tidak bisa melakukan ini karena
    kedua bagiannya berbagi satu transform.
    """

    def __init__(self, base: Dataset, indices: Sequence[int], transform) -> None:
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img, label = self.base[self.indices[i]]
        return self.transform(img), label

    def label_counts(self, num_classes: int = 10) -> torch.Tensor:
        targets = torch.as_tensor(self.base.targets)[self.indices]
        return torch.bincount(targets, minlength=num_classes)


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------
@dataclass
class Loaders:
    train: DataLoader
    val: Optional[DataLoader]
    test: DataLoader
    class_names: Sequence[str]


def _make_loader(ds: Dataset, cfg: DataConfig, shuffle: bool, drop_last: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(cfg.seed) if shuffle else None
    return DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.num_workers > 0,
        generator=generator,
    )


def get_dataloaders(cfg: DataConfig) -> Loaders:
    """Bangun loader train / val / test sesuai konfigurasi."""
    base_train = load_raw_dataset(cfg, train=True)
    base_test = load_raw_dataset(cfg, train=False)

    # Split train/val yang bisa direproduksi (seed tetap)
    g = torch.Generator().manual_seed(cfg.seed)
    perm = torch.randperm(len(base_train), generator=g).tolist()
    n_val = int(len(base_train) * cfg.val_fraction)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_tf = build_transform(cfg, train=True)
    eval_tf = build_transform(cfg, train=False)

    train_ds = TransformedSubset(base_train, train_idx, train_tf)
    val_ds = TransformedSubset(base_train, val_idx, eval_tf) if n_val > 0 else None
    test_ds = TransformedSubset(base_test, range(len(base_test)), eval_tf)

    return Loaders(
        # drop_last=True: setiap batch latih ukurannya sama -> shape selalu konsisten
        train=_make_loader(train_ds, cfg, shuffle=True, drop_last=True),
        val=_make_loader(val_ds, cfg, shuffle=False, drop_last=False) if val_ds else None,
        test=_make_loader(test_ds, cfg, shuffle=False, drop_last=False),
        class_names=cfg.class_names,
    )


# ---------------------------------------------------------------------------
# Sanity check & utilitas
# ---------------------------------------------------------------------------
def save_batch_grid(x: torch.Tensor, path: str, nrow: int = 8) -> str:
    """Simpan batch gambar [-1, 1] sebagai grid PNG."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_image(to_image_range(x.detach().cpu()), path, nrow=nrow, padding=2)
    return path


@torch.no_grad()
def sanity_check(loaders: Loaders, cfg: DataConfig, out_dir: str = "results") -> Dict:
    """Pastikan output data pipeline sesuai kontrak dengan model.

    Kontrak: x berbentuk (B, 1, S, S), float32, nilai di [-1, 1], padding hitam (-1).
    """
    x, y = next(iter(loaders.train))
    expected = (cfg.batch_size, 1, cfg.image_size, cfg.image_size)

    assert tuple(x.shape) == expected, f"Shape {tuple(x.shape)} != {expected}"
    assert x.dtype == torch.float32, f"dtype {x.dtype} != float32"
    assert x.min() >= -1.0 - 1e-6 and x.max() <= 1.0 + 1e-6, "Nilai keluar dari [-1, 1]"
    assert y.dtype == torch.int64 and y.shape == (cfg.batch_size,), "Label tidak sesuai"
    if cfg.pad > 0:
        p = cfg.pad
        border = torch.cat([
            x[..., :p, :].flatten(), x[..., -p:, :].flatten(),
            x[..., :, :p].flatten(), x[..., :, -p:].flatten(),
        ])
        assert torch.allclose(border, torch.full_like(border, -1.0)), "Padding bukan hitam (-1)"

    train_counts = loaders.train.dataset.label_counts(len(cfg.class_names))
    stats = {
        "batch_shape": tuple(x.shape),
        "dtype": str(x.dtype),
        "min": round(x.min().item(), 4),
        "max": round(x.max().item(), 4),
        "mean": round(x.mean().item(), 4),
        "std": round(x.std().item(), 4),
        "n_train": len(loaders.train.dataset),
        "n_val": len(loaders.val.dataset) if loaders.val else 0,
        "n_test": len(loaders.test.dataset),
        "train_batches_per_epoch": len(loaders.train),
        "train_label_counts": dict(zip(cfg.class_names, train_counts.tolist())),
        "grid_path": save_batch_grid(x[:64], os.path.join(out_dir, "tahap1_batch.png")),
    }

    print("=== Sanity check data pipeline: LULUS ===")
    for k, v in stats.items():
        if k != "train_label_counts":
            print(f"{k:>24}: {v}")
    print(f"{'train_label_counts':>24}:")
    for name, n in stats["train_label_counts"].items():
        print(f"{'':>26}{name:<12} {n}")
    return stats


def benchmark_loader(loader: DataLoader, n_batches: int = 50) -> float:
    """Ukur kecepatan loader (batch/detik). Bandingkan num_workers = 0, 2, 4."""
    it = iter(loader)
    next(it)  # batch pertama tidak dihitung (worker baru menyala)
    start = time.perf_counter()
    n = 0
    for _ in range(n_batches):
        try:
            next(it)
        except StopIteration:
            break
        n += 1
    elapsed = time.perf_counter() - start
    return n / elapsed if elapsed > 0 else float("inf")


if __name__ == "__main__":
    cfg = DataConfig()
    loaders = get_dataloaders(cfg)
    sanity_check(loaders, cfg)
    print(f"Kecepatan loader: {benchmark_loader(loaders.train):.1f} batch/detik")
