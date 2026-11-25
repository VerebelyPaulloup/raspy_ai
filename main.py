import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

from training.export_methods import export_run, resolve_formats
from training.train_test import training_loop
from utils.CNN import CNN
from utils.DataLoader import get_dataloaders
from utils.MLP import MLP
from utils.metric_and_matrix import (compute_confusion_matrix, metrics_report, plot_confusion_matrix,
                                     print_report, report_to_markdown)

def model_choice(choice: str = "MLP"):
    if choice == "MLP":
        return MLP()
    elif choice == "CNN":
        return CNN()
    raise ValueError(f"Modèle inconnu : {choice}")

def load_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        return json.load(f), args.config


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg, config_path = load_config()

    model = model_choice(cfg["MODEL_TYPE"])
    dataset_name = cfg.get("DATASET") or "mnist"
    augment = bool(cfg.get("AUGMENT", False))
    run_name = (f"{cfg['MODEL_TYPE']}_{Path(dataset_name).name}{'_aug' if augment else ''}_"
                f"{datetime.now():%Y%m%d_%H%M%S}")
    run_dir = Path(cfg.get("PATH") or "models") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, run_dir / "config.json")
    print(f"Dossier du run : {run_dir}")

    train_loader, test_loader, class_weights, norm, classes = get_dataloaders(
        cfg.get("DATASET") or "mnist", batch_size=cfg["BATCH"], num_workers=cfg.get("NUM_WORKERS", 0),
        augment=augment)
    print(f"mean={norm[0]} std={norm[1]} classes={classes}")

    weights = class_weights.to(device) if cfg.get("CLASS_WEIGHTS", False) else None
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["LR"])
    n_params = sum(p.numel() for p in model.parameters())
    start = time.perf_counter()
    history = training_loop(model, loss_fn, optimizer, cfg["N_EPOCH"], train_loader, test_loader, device=device,
                  plot_path=str(run_dir / "loss.png"), save_path=str(run_dir))
    train_time = time.perf_counter() - start

    best = run_dir / "best_epoch.pt"
    if best.exists():
        model.load_state_dict(torch.load(best, map_location=device))

    confusion_matrix = compute_confusion_matrix(model, test_loader, num_classes=len(classes), device=device)
    report = metrics_report(confusion_matrix, classes)
    print_report(report)

    plot_confusion_matrix(confusion_matrix, classes, save_path=str(run_dir / "confusion_matrix.png"), show=False)
    plot_confusion_matrix(confusion_matrix, classes, normalize=True, title="Matrice de confusion normalisée",
                          save_path=str(run_dir / "confusion_matrix_normalized.png"), show=False)
    model_size = best.stat().st_size if best.exists() else None
    info = {
        "modèle": cfg["MODEL_TYPE"],
        "dataset": dataset_name,
        "augmentation": augment,
        "paramètres": n_params,
        "époques effectuées": len(history["train_loss"]),
        "temps d'entraînement (s)": f"{train_time:.1f}",
        "taille du modèle (Ko)": f"{model_size / 1024:.1f}" if model_size else "-",
    }
    (run_dir / "report.md").write_text(report_to_markdown(report, confusion_matrix, classes, info))
    with open(run_dir / "metrics.json", "w") as f:
        json.dump({
            "model": cfg["MODEL_TYPE"],
            "dataset": dataset_name,
            "augment": augment,
            "n_params": n_params,
            "train_time_s": train_time,
            "model_size_bytes": model_size,
            "n_epochs_done": len(history["train_loss"]),
            "history": history,
            "confusion_matrix": confusion_matrix.tolist(),
            **report,
        }, f, indent=2)

    export_run(run_dir, resolve_formats(cfg.get("EXPORT")), norm)


if __name__ == "__main__":
    main()
