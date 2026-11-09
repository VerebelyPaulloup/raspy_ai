# RaspAi

Pipeline d'entraînement d'un modèle de vision (PyTorch) destiné à tourner sur Raspberry Pi, avec export ONNX.
Le jeu de données de départ est **MNIST**.

## Prérequis

- Python ≥ 3.13
- [uv](https://docs.astral.sh/uv/)

## Installation

```bash
uv sync
./docker/setup_project.sh # dossiers + dataset MNIST
make                      # compile l'inférence C -> build/inference
```

Le script `docker/setup_project.sh` (curl et gunzip):

1. crée les dossiers ignorés par git (`dataset/`, `models/`) ;
2. télécharge MNIST (train + test) dans `dataset/MNIST/raw/` — le format attendu par `torchvision.datasets.MNIST(root="dataset")`, donc pas de re-téléchargement côté Python.

Option `--no-download` pour ne créer que les dossiers.

## Arborescence

```
RaspAi/
├── docker/
│   ├── Dockerfile               # image d'entraînement + build C
│   └── setup_project.sh         # création des dossiers + téléchargement MNIST
├── training/                    # entraînement PyTorch (MLP + CNN) et export des poids
│   ├── train_test.py            # boucle d'entraînement / test
│   └── raspai_model/
│       ├── Model.py             # architecture du réseau
│       ├── Loss.py              # fonction de perte
│       └── eval.py              # évaluation
├── models/                      # (gitignore) modèles entraînés et poids exportés
│   ├── checkpoints/             # poids .pt
│   ├── onnx/                    # modèles exportés pour le Raspberry
│   └── logs/                    # métriques, matrices de confusion
├── inference_c/                 # inférence en C
│   ├── neural_network.c/.h
│   └── main.c
├── utils/                       # fonctions utilitaires
│   ├── DataLoader.py            # chargement / prétraitement
│   └── confusion_matrix.py      # matrice de confusion
├── dataset/                     # (gitignore) données MNIST
├── Makefile                     # compilation du code C
└── README.md
```

## Dépendances principales

`torch`, `torchvision`, `onnx`, `numpy`, `opencv-python`, `albumentations`.

## Docker

```bash
docker build -f docker/Dockerfile -t raspai .
docker run -it raspai
```
