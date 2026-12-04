"""Benchmark PyTorch sur le test MNIST et comparaison avec l'inférence C++.

Charge un modèle exporté en .txt (le même fichier que lit inference_c/), mesure le
temps d'une inférence en PyTorch (batch de 1) et, si on lui donne le CSV produit par
inference_c/benchmark, vérifie que PyTorch et C++ donnent les mêmes prédictions.

    uv run utils/benchmark.py models/<run>/best_epoch.txt --c-preds inference_c/mlp.csv
"""

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.CNN import CNN  # noqa: E402
from utils.MLP import MLP  # noqa: E402


def load_txt_model(path: Path):
    """Reconstruit le modèle PyTorch à partir du fichier .txt exporté."""
    state, mean, std = {}, 0.0, 1.0
    with open(path) as f:
        lines = iter(f)
        for header in lines:
            parts = header.split()
            if not parts:
                continue
            if parts[0] == "norm":
                c = int(parts[1])
                mean, std = float(parts[2]), float(parts[2 + c])
                continue
            name, ndim = parts[0], int(parts[1])
            shape = [int(d) for d in parts[2:2 + ndim]]
            values = np.array(next(lines).split(), dtype=np.float32)
            state[name] = torch.from_numpy(values.reshape(shape))
    model = CNN() if any(k.startswith("features.") for k in state) else MLP()
    model.load_state_dict(state)
    return model.eval(), mean, std


def time_batch1(model, x, repeat: int) -> list[float]:
    """Temps (µs) de chaque inférence sur une image, comme dans l'application."""
    times = []
    with torch.inference_mode():
        for i in range(min(200, len(x))):  # échauffement
            model(x[i:i + 1])
        for i in range(min(repeat, len(x))):
            t0 = time.perf_counter()
            model(x[i:i + 1])
            times.append((time.perf_counter() - t0) * 1e6)
    return times


def summary(times: list[float]) -> str:
    s = sorted(times)
    return (f"mean {statistics.fmean(s):.2f} | median {s[len(s) // 2]:.2f} | "
            f"p95 {s[len(s) * 95 // 100]:.2f} | min {s[0]:.2f}")


def compare_with_c(csv_path: Path, preds: np.ndarray, logits: np.ndarray) -> None:
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    c_preds = np.array([int(r["pred"]) for r in rows])
    c_logits = np.array([[float(r[f"logit{k}"]) for k in range(10)] for r in rows], dtype=np.float32)
    if len(c_preds) != len(preds):
        sys.exit(f"Le CSV contient {len(c_preds)} images, PyTorch en a {len(preds)}")
    diff = np.abs(c_logits - logits)
    mismatch = np.flatnonzero(c_preds != preds)
    print(f"C++ vs PyTorch : {len(mismatch)} prédiction(s) différente(s) sur {len(preds)}")
    print(f"écart sur les logits : max {diff.max():.3g} | moyen {diff.mean():.3g}")
    for i in mismatch[:10]:
        print(f"  image {i} : C++ {c_preds[i]} / PyTorch {preds[i]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="fichier .txt exporté")
    parser.add_argument("--c-preds", type=Path, help="CSV écrit par inference_c/benchmark")
    parser.add_argument("--repeat", type=int, default=10000, help="nombre d'images chronométrées")
    parser.add_argument("--threads", type=int, default=1, help="threads PyTorch (1 = comme le C++)")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    model, mean, std = load_txt_model(args.model)

    test = datasets.MNIST(root=ROOT / "datasets", train=False, download=True)
    # Même calcul que forwardPropagation en C++ : (pixel / 255 - moyenne) / écart-type
    x = ((test.data.float() / 255.0 - mean) / std).unsqueeze(1)
    y = test.targets.numpy()

    with torch.inference_mode():
        logits = model(x).numpy()
    preds = logits.argmax(1)

    print(f"modèle     : {args.model} ({type(model).__name__}, "
          f"{sum(p.numel() for p in model.parameters())} paramètres)")
    print(f"précision  : {100 * (preds == y).mean():.2f} % ({(preds == y).sum()}/{len(y)})")
    print(f"PyTorch {torch.__version__}, {args.threads} thread(s), batch de 1")
    print(f"temps (µs) : {summary(time_batch1(model, x, args.repeat))}")

    if args.c_preds:
        compare_with_c(args.c_preds, preds, logits)


if __name__ == "__main__":
    main()
