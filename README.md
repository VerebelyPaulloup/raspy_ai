# RaspAi

Pipeline d'entraînement d'un modèle de vision (PyTorch) destiné à tourner sur Raspberry Pi, avec export ONNX.
Le jeu de données de départ est **MNIST**.

## Prérequis

- Python ≥ 3.13
- [uv](https://docs.astral.sh/uv/)

## Installation

```bash
uv sync
./setup_project.sh # pour installer le dataset
```

Le script `setup_project.sh` (curl et gunzip):

1. crée les dossiers ignorés par git (`dataset/`, `output_model/`) ;
2. télécharge MNIST (train + test) dans `dataset/MNIST/raw/` — le format attendu par `torchvision.datasets.MNIST(root="dataset")`, donc pas de re-téléchargement côté Python.

Option `--no-download` pour ne créer que les dossiers.

## Arborescence

```
RaspAi/
├── src/
│   ├── train_test.py            # boucle d'entraînement / test
│   └── raspai_model/
│       ├── model.py             # architecture du réseau
│       ├── loss.py              # fonction de perte
│       ├── optimizer.py         # optimiseur / scheduler
│       ├── eval.py              # évaluation
│       └── confusion_matrix.py  # matrice de confusion
├── scripts/
│   └── setup_project.sh         # création des dossiers + téléchargement MNIST
├── dataset/                     # (gitignore) données MNIST
└── output_model/                # (gitignore) sorties
    ├── checkpoints/             # poids .pt
    ├── onnx/                    # modèles exportés pour le Raspberry
    └── logs/                    # métriques, matrices de confusion
```

## Dépendances principales

`torch`, `torchvision`, `onnx`, `numpy`, `opencv-python`, `albumentations`.
