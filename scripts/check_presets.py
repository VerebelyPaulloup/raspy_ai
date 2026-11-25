import argparse
import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision import datasets
from torchvision.transforms import v2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.CNN import CNN
from utils.DataLoader import (AUGMENTATION, AUGMENTED_DIR, DATASET_DIR, ROOT, TRANSFORM, _is_original,
                              compute_mean_std)

OUT_DIR = ROOT / "documentations" / "augmentation"


def pipeline(*ops):
    return v2.Compose([v2.Grayscale(num_output_channels=1), v2.ToImage(), *ops, v2.ToDtype(torch.float32, scale=True)])


PRESETS = {
    "aucune": TRANSFORM,
    "base": AUGMENTATION,
    "geom_douce": pipeline(v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1), shear=5)),
    "geom_douce_photo": pipeline(
        v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1), shear=5),
        v2.ColorJitter(brightness=0.15, contrast=0.15)),
    "geom_douce_flou": pipeline(
        v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1), shear=5),
        v2.RandomApply([v2.GaussianBlur(3, sigma=(0.1, 0.8))], p=0.2)),
    "camera": pipeline(
        v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        v2.RandomPerspective(distortion_scale=0.15, p=0.5)),
    "geom_forte": pipeline(v2.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.85, 1.15), shear=8)),
}


def latest_run(pattern):
    runs = sorted(glob.glob(str(ROOT / "models" / pattern)))
    return Path(runs[-1]) if runs else None


def load_model(run_dir):
    model = CNN()
    model.load_state_dict(torch.load(run_dir / "best_epoch.pt", map_location="cpu"))
    return model.eval()


def border_ink(x, width=2):
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[..., width:-width, width:-width] = False
    return ((x * mask).sum() / x.sum().clamp(min=1e-6)).item()


@torch.no_grad()
def evaluate(ds, model, mean, std, transform, n, draws, seed):
    torch.manual_seed(seed)
    norm = v2.Normalize(mean, std)
    n = min(n, len(ds))
    ink, peak, bg, border, batch, labels = [], [], [], [], [], []
    for _ in range(draws):
        for i in range(n):
            img, label = ds[i]
            ref = TRANSFORM(img)
            x = transform(img)
            ink.append((x.sum() / ref.sum().clamp(min=1e-6)).item())
            peak.append(x.max().item())
            bg.append(x.median().item())
            border.append(border_ink(x))
            batch.append(norm(x))
            labels.append(label)
    labels = torch.tensor(labels)
    preds = torch.cat([model(torch.stack(batch[k:k + 512])).argmax(1) for k in range(0, len(batch), 512)])
    mean_of = lambda v: sum(v) / len(v)
    return {
        "oracle_acc": (preds == labels).float().mean().item(),
        "ink_ratio": mean_of(ink),
        "peak": mean_of(peak),
        "background": mean_of(bg),
        "border_ink": mean_of(border),
    }


def plot_presets(ds, name, n, seed, save_path, show):
    torch.manual_seed(seed)
    fig, axes = plt.subplots(len(PRESETS), n, figsize=(n * 1.2, len(PRESETS) * 1.4), squeeze=False)
    for r, (preset, tf) in enumerate(PRESETS.items()):
        for c in range(n):
            axes[r, c].imshow(tf(ds[c][0])[0], cmap="gray", vmin=0, vmax=1)
            axes[r, c].axis("off")
        axes[r, 0].set_title(preset, fontsize=8, loc="left")
    fig.suptitle(f"{name} - une ligne par variante, mêmes images")
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    print(f"Figure sauvegardée : {save_path}", flush=True)
    if show:
        plt.show()
    else:
        plt.close(fig)


def table(results):
    header = ["variante", "étiquette conservée", "encre conservée", "pic", "fond", "encre sur les bords"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for preset, m in results.items():
        lines.append(f"| {preset} | {m['oracle_acc']:.2%} | {m['ink_ratio']:.2f} | {m['peak']:.2f} | "
                     f"{m['background']:.3f} | {m['border_ink']:.3f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--n-samples", type=int, default=10**9)
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", choices=["yes", "no"], default="no")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sources = {}
    mnist_run = latest_run("CNN_mnist_[0-9]*")
    perso_run = latest_run("CNN_augmented_[0-9]*")
    print("Calcul des moyennes et écarts-types...", flush=True)
    if mnist_run:
        train = datasets.MNIST(str(DATASET_DIR), train=True, download=True, transform=TRANSFORM)
        mean, std = compute_mean_std(train)
        sources["mnist"] = (datasets.MNIST(str(DATASET_DIR), train=False, download=True),
                            load_model(mnist_run), mean, std, mnist_run.name)
    if perso_run:
        train = datasets.ImageFolder(str(AUGMENTED_DIR / "train"), transform=TRANSFORM)
        mean, std = compute_mean_std(train)
        test = datasets.ImageFolder(str(AUGMENTED_DIR / "test"), is_valid_file=_is_original)
        sources["perso"] = (test, load_model(perso_run), mean, std, perso_run.name)

    report = ["# Contrôle des variantes d'augmentation (sans entraînement)", "",
              "Chaque image de test est transformée, puis classée par un CNN déjà entraîné (sur images non augmentées). "
              "« Étiquette conservée » = part des images augmentées encore bien classées par ce CNN : "
              "plus elle est haute, moins l'augmentation abîme la classe.",
              "« Encre conservée » = somme des pixels après / avant ; « pic » = pixel max moyen ; "
              "« fond » = pixel médian moyen ; « encre sur les bords » = part de l'encre dans les 2 pixels du bord.", ""]
    for name, (ds, model, mean, std, run_name) in sources.items():
        print(f"Évaluation : {name} ({run_name}) - {min(args.n_samples, len(ds))} images x {args.draws} tirages", flush=True)
        results = {p: evaluate(ds, model, mean, std, tf, args.n_samples, args.draws, args.seed)
                   for p, tf in PRESETS.items()}
        text = table(results)
        print(text, flush=True)
        report += [f"## {name} (modèle : {run_name})", "", text, ""]
        plot_presets(ds, name, 12, args.seed, str(OUT_DIR / f"presets_{name}.png"), args.show == "yes")

    (OUT_DIR / "controle_variantes.md").write_text("\n".join(report) + "\n")
    print(f"Rapport sauvegardé : {OUT_DIR / 'controle_variantes.md'}")


if __name__ == "__main__":
    main()
