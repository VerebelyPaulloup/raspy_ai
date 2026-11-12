import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

def plot_loss(train_losses, val_losses=None, title="Courbe de loss",
              save_path=None, show=True):
    epochs = range(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, marker="o", label="train")
    if val_losses:
        ax.plot(epochs, val_losses, marker="o", label="val")
        # Marque l'époque avec la meilleure loss de validation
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


@torch.no_grad()
def compute_confusion_matrix(model, loader, num_classes, device="cpu"):
    model.eval()
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    for x, y in loader:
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


def plot_confusion_matrix(cm, class_names=None, normalize=False,
                          title="Matrice de confusion", save_path=None):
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
    plt.show()
