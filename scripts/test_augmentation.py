import argparse
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from torchvision import datasets

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.DataLoader import AUGMENTATION, AUGMENTED_DIR, DATASET_DIR, ROOT, TRANSFORM

DEFAULT_SAVE_DIR = ROOT / "documentations" / "augmentation"


def plot_samples(ds, title, n, cols, seed, save_path=None, show=True):
    rng = random.Random(seed)
    indices = rng.sample(range(len(ds)), n)
    pairs = (n + cols - 1) // cols
    fig, axes = plt.subplots(2 * pairs, cols, figsize=(cols * 1.4, 2 * pairs * 1.5), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, i in enumerate(indices):
        img, label = ds[i]
        row, col = divmod(k, cols)
        axes[2 * row, col].imshow(TRANSFORM(img)[0], cmap="gray", vmin=0, vmax=1)
        axes[2 * row, col].set_title(str(label), fontsize=8)
        axes[2 * row + 1, col].imshow(AUGMENTATION(img)[0], cmap="gray", vmin=0, vmax=1)
    fig.suptitle(title)
    fig.tight_layout()
    finish(fig, save_path, show)


def plot_variations(ds, index, title, n=10, save_path=None, show=True):
    img, label = ds[index]
    fig, axes = plt.subplots(1, n, figsize=(n * 1.4, 1.8))
    axes[0].imshow(TRANSFORM(img)[0], cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("origine", fontsize=8)
    for ax in axes[1:]:
        ax.imshow(AUGMENTATION(img)[0], cmap="gray", vmin=0, vmax=1)
        ax.set_title("aug", fontsize=8)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{title} - classe {label}")
    fig.tight_layout()
    finish(fig, save_path, show)


def finish(fig, save_path, show):
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Figure sauvegardée : {save_path}")
    if not show:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--n-samples", type=int, default=20)
    parser.add_argument("--cols", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", choices=["yes", "no"], default="yes")
    parser.add_argument("--show", choices=["yes", "no"], default="no")
    parser.add_argument("--save-dir", default=str(DEFAULT_SAVE_DIR))
    args = parser.parse_args()

    show = args.show == "yes"
    save_dir = Path(args.save_dir) if args.save == "yes" else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    print("Chargement des datasets...", flush=True)
    sources = {
        "mnist": datasets.MNIST(str(DATASET_DIR), train=True, download=True),
        "augmented": datasets.ImageFolder(str(AUGMENTED_DIR / "train")),
    }
    for name, ds in sources.items():
        print(f"Génération des figures : {name} ({len(ds)} images)", flush=True)
        path = lambda suffix: str(save_dir / f"{name}_{suffix}.png") if save_dir else None
        plot_samples(ds, f"{name} - {args.n_samples} exemples", args.n_samples, args.cols, args.seed,
                     save_path=path("samples"), show=show)
        plot_variations(ds, 0, f"{name} - augmentations d'une même image",
                        save_path=path("variations"), show=show)

    if show:
        print("Figures prêtes : ferme les fenêtres pour quitter.", flush=True)
        plt.show()


if __name__ == "__main__":
    main()
