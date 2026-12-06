# RaspAi

Reconnaissance de chiffres manuscrits sur Raspberry Pi : entraînement de modèles MLP et CNN avec PyTorch, export des poids, puis inférence en C++.

## Fonctionnalités

- Entraînement d'un MLP ou d'un CNN sur MNIST, un dataset augmenté ou un dataset personnel
- Augmentation de données à la volée
- Courbes d'apprentissage, matrices de confusion et rapport de métriques pour chaque run
- Export des poids en `.pt` ou `.txt`
- Inférence en C++ sur un flux vidéo, et test à la webcam sur PC

## Prérequis

- Python ≥ 3.13 et [uv](https://docs.astral.sh/uv/)
- `curl`, `gunzip` et `unzip` pour le script d'installation
- Pour l'inférence C++ : `g++`, `gcc`, `make`, `pkg-config`, OpenCV et GStreamer

## Installation

```bash
git clone git@github.com:VerebelyPaulloup/raspy_ai.git
cd raspy_ai
uv sync
./scripts/setup_project.sh   # dossiers, MNIST et dataset augmenté
```

L'option `--no-download` crée uniquement les dossiers.

Sans uv, `pip install -r requirements.txt` installe les mêmes versions (fichier généré depuis `uv.lock` avec `uv export --format requirements-txt --no-hashes --no-emit-project -o requirements.txt`).

## Utilisation

### Entraînement

```bash
uv run main.py -c config/cnn_mnist_aug.json
```

Pour lancer toutes les configs de `config/` à la suite :

```bash
for c in config/*.json; do uv run main.py -c "$c" || echo "ÉCHEC: $c"; done
```

Chaque run enregistre ses poids, courbes et métriques dans `models/<run>/`. Voir le [guide de lancement](documentations/LANCER_UN_RUN.md).

### Configuration

Les fichiers sont nommés `config/<modele>_<dataset>_<aug|noaug>.json`.

| Clé | Valeurs |
|---|---|
| `MODEL_TYPE` | `MLP` \| `CNN` |
| `DATASET` | `mnist` \| `augmented` \| dossier contenant `train/` et `test/` |
| `N_EPOCH`, `BATCH`, `LR`, `NUM_WORKERS` | hyperparamètres |
| `AUGMENT` | `true` pour augmenter le jeu d'entraînement |
| `CLASS_WEIGHTS` | `true` pour pondérer la loss par classe |
| `PATH` | dossier des runs (défaut : `models`) |
| `EXPORT` | `default` (`.pt`), `txt`, `full` (les deux) ou une liste |

### Outils

```bash
uv run scripts/datastats.py --dir datasets/MNIST/raw   # statistiques du dataset
uv run scripts/test_augmentation.py                    # aperçu de l'augmentation
uv run scripts/compare.py models/*/                    # comparaison des runs
uv run scripts/inference_cam.py                        # test à la webcam
```

### Inférence C++

```bash
cd inference_c
make
./inference ../models/<run>/best_epoch.txt
```

Le modèle doit avoir été exporté au format `.txt`. Le programme lit un flux H.264 sur `127.0.0.1:5000` et diffuse la vidéo annotée sur le port `8554`.

## Résultats

Précision sur le jeu de test (5 époques, batch 16, learning rate 0,0003) :

| Modèle | Paramètres | MNIST | Dataset augmenté |
|---|---|---|---|
| MLP | 109 386 | 97,68 % | 91,00 % |
| CNN | 61 706 | 98,96 % | 95,50 % |

Détails dans la [comparaison des runs](documentations/comparaison.md).

## Structure du projet

```
.
├── main.py           # point d'entrée de l'entraînement
├── config/           # configurations des runs
├── training/         # entraînement et export
├── utils/            # modèles, données et métriques
├── scripts/          # installation et outils
├── inference_c/      # inférence C++
├── datasets/         # données
├── documentations/   # guides et comparaisons
└── models/           # sorties des runs (ignoré par git)
```
