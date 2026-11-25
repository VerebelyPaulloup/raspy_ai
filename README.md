# RaspAi

Pipeline d'entraînement d'un modèle de vision (PyTorch) destiné à tourner sur Raspberry Pi, avec export des poids (`.pt` / `.txt`) pour l'inférence en C.
Le jeu de données de départ est **MNIST**.

## Prérequis

- Python ≥ 3.13
- [uv](https://docs.astral.sh/uv/)

## Installation

```bash
uv sync
./scripts/setup_project.sh # dossiers + MNIST + dataset augmenté
```

Le script `scripts/setup_project.sh` (curl, gunzip et unzip) :

1. crée les dossiers ignorés par git (`datasets/MNIST/`, `models/checkpoints|export|logs/`) ;
2. télécharge MNIST (train + test) dans `datasets/MNIST/raw/` — le format attendu par `torchvision.datasets.MNIST(root="datasets")`, donc pas de re-téléchargement côté Python ;
3. décompresse `datasets/dataset_augmented.zip` dans `datasets/dataset_augmented/`.

Option `--no-download` pour ne créer que les dossiers.

## Entraînement

```bash
uv run main.py -c config/config_mlp.json   # MLP sur MNIST
uv run main.py -c config/config_cnn.json   # CNN sur le dataset augmenté
```

Clés de config :

| Clé | Valeurs |
|---|---|
| `MODEL_TYPE` | `MLP` \| `CNN` |
| `DATASET` | `mnist` \| `augmented` \| dossier contenant `train/` et `test/` (ImageFolder) |
| `N_EPOCH`, `BATCH`, `LR`, `NUM_WORKERS` | hyperparamètres |
| `CLASS_WEIGHTS` | `true` pour pondérer la loss par les poids de classes |
| `PATH` | dossier de sortie (défaut `models`) |
| `EXPORT` | `default` (.pt), `txt`, ou une liste de ces formats |

Sorties (`<modele>` = `mlp` ou `cnn`) : `PATH/checkpoints/<modele>/{best,last}_epoch.pt`, `PATH/logs/<modele>_loss.png`, `PATH/export/<modele>.{pt,txt}`.
Le `.txt` (pour `inference_c/`) commence par `norm <C> <mean...> <std...>`, puis pour chaque tenseur une ligne
`<nom> <ndim> <dims...>` suivie des valeurs aplaties (row-major).

## Arborescence

```
RaspAi/
├── main.py                      # point d'entrée : uv run main.py -c config/<cfg>.json
├── config/
│   ├── config_mlp.json          # MLP sur MNIST
│   └── config_cnn.json          # CNN sur le dataset augmenté
├── scripts/
│   ├── setup_project.sh         # dossiers + MNIST + extraction du dataset augmenté
│   └── datastats.py             # statistiques sur le dataset
├── training/
│   ├── train_test.py            # boucle d'entraînement / test
│   └── export_methods.py        # export des poids (.pt / .txt)
├── utils/
│   ├── MLP.py                   # architecture MLP
│   ├── CNN.py                   # architecture CNN
│   ├── DataLoader.py            # chargement du dataset augmenté (ImageFolder)
│   └── metric_and_matrix.py     # matrice de confusion + métriques
├── datasets/
│   ├── dataset_augmented.zip    # dataset augmenté (versionné)
│   ├── dataset_augmented/       # (gitignore) extrait par setup_project.sh
│   └── MNIST/                   # (gitignore) téléchargé par setup_project.sh
├── models/                      # (gitignore) modèles entraînés
│   ├── checkpoints/<modele>/    # poids .pt (best / last)
│   ├── export/                  # modèles exportés pour le Raspberry
│   └── logs/                    # courbes de loss
├── inference_c/                 # inférence en C (à venir)
├── Makefile                     # compilation du code C (à venir)
├── pyproject.toml / uv.lock
└── README.md
```

## Dépendances principales

`torch`, `torchvision`, `onnx`, `numpy`, `opencv-python`, `albumentations`.
