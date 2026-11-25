import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from matplotlib.ticker import MaxNLocator

def plot_loss(train_losses, val_losses=None, title="Courbe de loss",
              save_path=None, show=True):
    epochs = range(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, marker="o", label="train")
    if val_losses:
        ax.plot(epochs, val_losses, marker="o", label="val")
        best = min(range(len(val_losses)), key=val_losses.__getitem__)
        ax.scatter(best + 1, val_losses[best], s=120, facecolors="none",
                   edgecolors="red", zorder=3,
                   label=f"meilleure val (epoch {best + 1})")

    ax.set(xlabel="Epoch", ylabel="Loss", title=title)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Graphe de loss sauvegardé : {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_accuracy(train_accs, val_accs=None, title="Courbe d'accuracy",
                  save_path=None, show=True):
    epochs = range(1, len(train_accs) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_accs, marker="o", label="train")
    if val_accs:
        ax.plot(epochs, val_accs, marker="o", label="val")

    ax.set(xlabel="Epoch", ylabel="Accuracy", title=title)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Graphe d'accuracy sauvegardé : {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


@torch.no_grad()
def compute_confusion_matrix(model, loader, num_classes, device="cpu"):
    model.eval()
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    for x, y in tqdm(loader, desc="test", leave=False):
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(dim=1)
        idx = y.view(-1) * num_classes + preds.view(-1)
        cm += torch.bincount(idx, minlength=num_classes ** 2) \
                   .reshape(num_classes, num_classes).cpu()
    return cm


def metrics_from_cm(cm):
    cm = cm.float()
    tp = cm.diag()
    precision = tp / cm.sum(0).clamp(min=1)
    recall = tp / cm.sum(1).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    accuracy = tp.sum() / cm.sum()
    return accuracy.item(), precision, recall, f1


def dice_from_cm(cm):
    cm = cm.float()
    tp = cm.diag()
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    return 2 * tp / (2 * tp + fp + fn).clamp(min=1)


def metrics_report(cm, class_names=None):
    accuracy, precision, recall, f1 = metrics_from_cm(cm)
    dice = dice_from_cm(cm)
    n = cm.shape[0]
    names = class_names or [str(i) for i in range(n)]
    per_class = {
        name: {
            "precision": precision[i].item(),
            "recall": recall[i].item(),
            "f1": f1[i].item(),
            "dice": dice[i].item(),
            "support": int(cm[i].sum().item()),
        }
        for i, name in enumerate(names)
    }
    macro = {
        "precision": precision.mean().item(),
        "recall": recall.mean().item(),
        "f1": f1.mean().item(),
        "dice": dice.mean().item(),
    }
    return {"accuracy": accuracy, "macro": macro, "per_class": per_class}


def print_report(report):
    header = f"{'classe':>10} {'precision':>10} {'recall':>10} {'f1':>10} {'dice':>10} {'support':>8}"
    print(header)
    for name, m in report["per_class"].items():
        print(f"{name:>10} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1']:>10.4f} "
              f"{m['dice']:>10.4f} {m['support']:>8d}")
    macro = report["macro"]
    print(f"{'macro':>10} {macro['precision']:>10.4f} {macro['recall']:>10.4f} {macro['f1']:>10.4f} "
          f"{macro['dice']:>10.4f}")
    print(f"accuracy: {report['accuracy']:.2%}")


def report_to_markdown(report, cm, class_names=None, info=None):
    n = cm.shape[0]
    names = class_names or [str(i) for i in range(n)]
    lines = []
    if info:
        lines += ["## Résumé", "", "| champ | valeur |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in info.items()]
        lines.append("")
    lines += ["## Métriques par classe", "",
              "| classe | precision | recall | f1 | dice | support |", "|---|---|---|---|---|---|"]
    for name, m in report["per_class"].items():
        lines.append(f"| {name} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | "
                     f"{m['dice']:.4f} | {m['support']} |")
    macro = report["macro"]
    lines.append(f"| **macro** | {macro['precision']:.4f} | {macro['recall']:.4f} | {macro['f1']:.4f} | "
                 f"{macro['dice']:.4f} | |")
    lines += ["", f"Accuracy : {report['accuracy']:.2%}", "",
              "## Matrice de confusion (lignes = vrai, colonnes = prédit)", "",
              "| | " + " | ".join(names) + " |", "|---|" + "---|" * n]
    for i, name in enumerate(names):
        lines.append(f"| {name} | " + " | ".join(str(int(v)) for v in cm[i].tolist()) + " |")
    return "\n".join(lines) + "\n"


def plot_confusion_matrix(cm, class_names=None, normalize=False,
                          title="Matrice de confusion", save_path=None, show=True):
    cm = cm.float()
    if normalize:
        cm = cm / cm.sum(1, keepdim=True).clamp(min=1)
    n = cm.shape[0]
    class_names = class_names or [str(i) for i in range(n)]

    fig, ax = plt.subplots(figsize=(max(6, n * 0.7), max(5, n * 0.6)))
    im = ax.imshow(cm.numpy(), cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(xticks=range(n), yticks=range(n),
           xticklabels=class_names, yticklabels=class_names,
           xlabel="Prédit", ylabel="Vrai", title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    thresh = cm.max() / 2
    for i in range(n):
        for j in range(n):
            v = cm[i, j].item()
            txt = f"{v:.2f}" if normalize else f"{int(v)}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if v > thresh else "black")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Matrice de confusion sauvegardée : {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
