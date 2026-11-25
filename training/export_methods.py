from collections.abc import Iterable
from pathlib import Path
from typing import Optional

import torch

Norm = Optional[tuple[list[float], list[float]]]

EXPORT_TYPES = ("default", "txt", "full")
EXTENSIONS = {"default": ".pt", "txt": ".txt"}


def resolve_formats(export: str | Iterable[str] | None) -> set[str]:
    """Transforme la valeur EXPORT de la config en ensemble de formats concrets.

    Accepte "default", "txt", "full" ou une liste (ex. ["default", "txt"]).
    None / "" / [] -> "default".
    """
    if not export:
        return {"default"}
    items = [export] if isinstance(export, str) else list(export)
    formats: set[str] = set()
    for item in items:
        if item not in EXPORT_TYPES:
            raise ValueError(f"Type d'export inconnu : {item!r} (attendu : {EXPORT_TYPES})")
        formats |= {"default", "txt"} if item == "full" else {item}
    return formats


def _export_pt(state_dict, path: Path):
    torch.save(state_dict, path)


def _export_txt(state_dict, path: Path, norm: Norm = None):
    with open(path, "w") as f:
        if norm is not None:
            mean, std = norm
            f.write(f"norm {len(mean)} {' '.join(f'{v:.9g}' for v in [*mean, *std])}\n")
        for name, t in state_dict.items():
            if not t.is_floating_point():
                continue
            t = t.detach().cpu().contiguous().float()
            f.write(f"{name} {t.dim()} {' '.join(map(str, t.shape))}\n")
            f.write(" ".join(f"{v:.9g}" for v in t.flatten().tolist()) + "\n")


def export_state_dict(state_dict, base_path: Path, formats: set[str], norm: Norm = None) -> list[Path]:
    """Écrit `state_dict` dans chaque format demandé.

    `base_path` est sans extension (ex. run_dir / "best_epoch").
    """
    base_path = Path(base_path)
    written = []
    if "default" in formats:
        p = base_path.with_suffix(EXTENSIONS["default"])
        _export_pt(state_dict, p)
        written.append(p)
    if "txt" in formats:
        p = base_path.with_suffix(EXTENSIONS["txt"])
        _export_txt(state_dict, p, norm)
        written.append(p)
    return written


def export_run(run_dir: Path, formats: set[str], norm: Norm = None) -> list[Path]:
    """Exporte best_epoch et last_epoch d'un run à partir des checkpoints .pt.

    Les .pt sont toujours écrits pendant l'entraînement (reprise / rechargement) ;
    s'ils ne sont pas demandés (export "txt" seul), ils sont supprimés à la fin.
    """
    run_dir = Path(run_dir)
    written = []
    for name in ("best_epoch", "last_epoch"):
        ckpt = run_dir / f"{name}.pt"
        if not ckpt.exists():
            continue
        state_dict = torch.load(ckpt, map_location="cpu")
        if "txt" in formats:
            written += export_state_dict(state_dict, run_dir / name, {"txt"}, norm)
        if "default" in formats:
            written.append(ckpt)
        else:
            ckpt.unlink()
    return written
