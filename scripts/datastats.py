"""Dataset au format IDX (comme MNIST) + statistiques (class weights, distribution des pixels).

Fichiers attendus dans un dossier, préfixés par le split :
    <split>-images-idx3-ubyte   (N, H, W)      uint8   [ou idx4 : (N, H, W, C)]
    <split>-labels-idx1-ubyte   (N,)           uint8
(.gz accepté ; le nom exact peut varier tant qu'il contient le split, "images" et "labels")

Stats :
    uv run scripts/idx_dataset.py --dir RaspAi/dataset/MNIST/raw              # split train
    uv run scripts/idx_dataset.py --dir ~/datasets/perso --split t10k
    uv run scripts/idx_dataset.py --dir ~/datasets/perso --classes ok,defaut,vide

Entraînement :
    from idx_dataset import IdxDataset
    ds = IdxDataset("~/datasets/perso", split="train",
                    transform=transforms.Compose([transforms.ToTensor(),
                                                  transforms.Normalize((m,), (s,))]))
"""
from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- lecture IDX
def load_idx(path: str | Path) -> np.ndarray:
    path = Path(path).expanduser()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        raw = f.read()
    magic = int.from_bytes(raw[:4], "big")
    if magic >> 8 != 0x08:
        raise ValueError(f"{path.name}: seul le type uint8 est géré (magic={magic:#x})")
    ndim = magic & 0xFF
    shape = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    data = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    if data.size != np.prod(shape):
        raise ValueError(f"{path.name}: taille {data.size} != header {shape}")
    return data.reshape(shape)


def find_pair(directory: str | Path, split: str) -> tuple[Path, Path]:
    d = Path(directory).expanduser()
    def pick(kind):
        hits = sorted(p for p in d.iterdir()
                      if p.name.startswith(split) and kind in p.name and "ubyte" in p.name)
        hits.sort(key=lambda p: p.suffix == ".gz")  # préfère la version décompressée
        if not hits:
            raise FileNotFoundError(f"aucun fichier '{split}*{kind}*ubyte' dans {d}")
        return hits[0]
    return pick("images"), pick("labels")


def load_split(directory, split="train") -> tuple[np.ndarray, np.ndarray]:
    img_p, lbl_p = find_pair(directory, split)
    x, y = load_idx(img_p), load_idx(lbl_p)
    if len(x) != len(y):
        raise ValueError(f"{img_p.name}: {len(x)} images mais {len(y)} labels")
    return x, y


# --------------------------------------------------------------------------- Dataset PyTorch
try:
    import torch
    from torch.utils.data import Dataset

    class IdxDataset(Dataset):
        """Comme torchvision.datasets.MNIST, mais pour n'importe quels fichiers IDX."""

        def __init__(self, directory, split="train", transform=None, target_transform=None,
                     classes: list[str] | None = None):
            x, y = load_split(directory, split)
            self.data = torch.from_numpy(x.copy())          # (N,H,W) ou (N,H,W,C) uint8
            self.targets = torch.from_numpy(y.astype(np.int64))
            n = int(self.targets.max()) + 1
            self.classes = classes or [str(i) for i in range(n)]
            self.transform, self.target_transform = transform, target_transform

        def __len__(self):
            return len(self.targets)

        def __getitem__(self, i):
            from PIL import Image
            img = Image.fromarray(self.data[i].numpy())    # PIL -> compatible avec toutes les transforms
            target = int(self.targets[i])
            if self.transform:
                img = self.transform(img)
            if self.target_transform:
                target = self.target_transform(target)
            return img, target
except ImportError:  # stats utilisables sans torch (ex. sur le Raspberry)
    pass


# --------------------------------------------------------------------------- statistiques
def compute_stats(x: np.ndarray, y: np.ndarray, num_classes: int | None = None) -> dict:
    if x.ndim == 3:
        x = x[..., None]                                    # (N,H,W,1)
    N, H, W, C = x.shape
    k = num_classes or int(y.max()) + 1

    counts = np.bincount(y, minlength=k)
    present = counts > 0
    balanced = np.where(present, N / (k * np.maximum(counts, 1)), 0.0)

    flat = x.reshape(N, -1, C)
    hist = np.stack([np.bincount(flat[..., c].ravel(), minlength=256) for c in range(C)])
    levels = np.arange(256) / 255.0
    total = hist.sum(axis=1)
    mean = (hist * levels).sum(axis=1) / total             # exact, via l'histogramme
    std = np.sqrt((hist * (levels - mean[:, None]) ** 2).sum(axis=1) / total)

    per_class_mean = np.array([flat[y == c].mean() / 255 if present[c] else np.nan for c in range(k)])
    nonzero = (flat.max(axis=2) > 0).mean(axis=1)

    return dict(N=N, H=H, W=W, C=C, k=k, counts=counts, balanced=balanced,
                ratio=counts.max() / counts[present].min(), empty=np.where(~present)[0].tolist(),
                mean=mean, std=std, hist=hist,
                zero=hist[:, 0] / total, full=hist[:, 255] / total,
                per_class_mean=per_class_mean, nonzero=nonzero)


def main():
    ap = argparse.ArgumentParser(description="Stats d'un dataset IDX (format MNIST)")
    ap.add_argument("--dir", required=True, help="dossier contenant les *-ubyte")
    ap.add_argument("--split", default="train", help="préfixe des fichiers : train, t10k, test, val...")
    ap.add_argument("--classes", help="noms des classes séparés par des virgules (dans l'ordre des labels)")
    ap.add_argument("--num-classes", type=int, help="si certaines classes peuvent être absentes du split")
    args = ap.parse_args()

    x, y = load_split(args.dir, args.split)
    names = args.classes.split(",") if args.classes else None
    k = args.num_classes or (len(names) if names else None)
    s = compute_stats(x, y, k)
    names = names or [str(i) for i in range(s["k"])]
    if len(names) != s["k"]:
        raise SystemExit(f"[err] {len(names)} noms pour {s['k']} classes")

    print(f"\n=== {args.dir} [{args.split}] — {s['N']} images {s['H']}x{s['W']}, "
          f"{s['C']} canal(aux), {s['k']} classes ===\n")
    w = max(6, max(map(len, names)))
    print(f"{'classe':>{w}} {'n':>7} {'%':>7} {'weight':>8} {'moy px':>7}")
    for i, name in enumerate(names):
        n = s["counts"][i]
        print(f"{name:>{w}} {n:>7} {n / s['N']:>7.2%} {s['balanced'][i]:>8.4f} {s['per_class_mean'][i]:>7.4f}")
    print(f"\nRatio de déséquilibre (max/min) : {s['ratio']:.3f}")
    if s["empty"]:
        print(f"[warn] classes absentes de ce split : {[names[i] for i in s['empty']]}")

    r = lambda a: [round(float(v), 4) for v in a]
    print(f"\nPixels [0,1] : moyenne={r(s['mean'])}  écart-type={r(s['std'])}")
    print(f"  à 0 : {r(s['zero'] * 100)} %   à 255 : {r(s['full'] * 100)} %")
    print(f"  pixels allumés / image : {s['nonzero'].mean():.1%} (min {s['nonzero'].min():.1%}, "
          f"max {s['nonzero'].max():.1%})")

    fmt = lambda v: ", ".join(f"{a:.4f}" for a in v) + ("," if len(v) == 1 else "")
    print("\nÀ copier dans l'entraînement :")
    print(f"  transforms.Normalize(({fmt(s['mean'])}), ({fmt(s['std'])}))")
    print(f"  weights = torch.tensor({[round(float(v), 5) for v in s['balanced']]})")
    print("  criterion = nn.CrossEntropyLoss(weight=weights.to(device))\n")


if __name__ == "__main__":
    main()
