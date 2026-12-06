# Configurer et lancer un run

## Lancer

```
uv run main.py -c config/mlp_mnist_noaug.json
uv run main.py -c config/cnn_mnist_aug.json
```

Pour lancer tous les entraînements à la suite (une config après l'autre) :

```bash
for c in config/*.json; do uv run main.py -c "$c" || echo "ÉCHEC: $c"; done
```

Un run qui échoue est signalé et la boucle passe au suivant.

Chaque run crée `models/<MODELE>_<dataset>_<date_heure>/` avec les poids, les matrices de confusion, `report.md`, `metrics.json`, les courbes et une copie de la config.

## Champs de la config (JSON)

| champ | valeurs | rôle |
|---|---|---|
| `MODEL_TYPE` | `"MLP"` ou `"CNN"` | architecture |
| `DATASET` | `"mnist"`, `"augmented"` ou un chemin | données (un chemin doit contenir `train/` et `test/`) |
| `N_EPOCH` | entier | nombre d'époques |
| `BATCH` | entier | taille de batch |
| `LR` | réel | learning rate d'Adam |
| `PATH` | dossier | dossier parent des runs (`models` par défaut) |
| `EXPORT` | `"default"`, `"txt"`, `"full"` ou une liste | format des poids : `.pt`, `.txt`, ou les deux |
| `AUGMENT` | `true` / `false` | augmentation à la volée sur le train uniquement (le test garde la transform d'évaluation) ; `false` par défaut |
| `CLASS_WEIGHTS` | `true` / `false` | pondère la loss selon la fréquence des classes |
| `NUM_WORKERS` | entier | processus de chargement des données |
| `WARMUP_EPOCH` | | pas encore utilisé |

Exemple :

```json
{
  "MODEL_TYPE": "CNN",
  "DATASET": "augmented",
  "N_EPOCH": 20,
  "BATCH": 64,
  "LR": 0.0003,
  "PATH": "models",
  "EXPORT": ["default", "txt"],
  "AUGMENT": true,
  "CLASS_WEIGHTS": true,
  "NUM_WORKERS": 0
}
```

## Comparer plusieurs runs

```
uv run scripts/compare.py models/*/
```

Le tableau est écrit dans `documentations/comparaison.md` (autre chemin avec `-o`).

## Notes

- `Ctrl+C` pendant l'entraînement arrête l'entraînement proprement : les courbes sont sauvegardées, puis le rapport est généré avec le meilleur checkpoint déjà enregistré.
- `mnist` est téléchargé automatiquement dans `datasets/`.
- `augmented` demande `datasets/dataset_augmented/bmp/{train,test}` (voir `scripts/setup_project.sh`).
- Avec `"DATASET": "augmented"`, `AUGMENT: true` s'ajoute aux images déjà augmentées sur disque.
- Le dossier d'un run avec augmentation porte le suffixe `_aug`.
- Le meilleur checkpoint est choisi sur la loss du jeu de test.
