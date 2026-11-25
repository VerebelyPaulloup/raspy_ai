# Contrôle des variantes d'augmentation (sans entraînement)

Chaque image de test est transformée, puis classée par un CNN déjà entraîné (sur images non augmentées). « Étiquette conservée » = part des images augmentées encore bien classées par ce CNN : plus elle est haute, moins l'augmentation abîme la classe.
« Encre conservée » = somme des pixels après / avant ; « pic » = pixel max moyen ; « fond » = pixel médian moyen ; « encre sur les bords » = part de l'encre dans les 2 pixels du bord.

## mnist (modèle : CNN_mnist_20261123_112414)

| variante | étiquette conservée | encre conservée | pic | fond | encre sur les bords |
|---|---|---|---|---|---|
| aucune | 98.94% | 1.00 | 1.00 | 0.000 | 0.003 |
| base | 85.64% | 0.95 | 0.88 | 0.008 | 0.030 |
| geom_douce | 97.20% | 1.00 | 1.00 | 0.000 | 0.006 |
| geom_douce_photo | 96.72% | 0.99 | 0.94 | 0.004 | 0.013 |
| geom_douce_flou | 96.69% | 1.00 | 1.00 | 0.000 | 0.006 |
| camera | 95.90% | 0.93 | 1.00 | 0.000 | 0.004 |
| geom_forte | 86.52% | 1.00 | 1.00 | 0.000 | 0.016 |

## perso (modèle : CNN_augmented_20261123_110212)

| variante | étiquette conservée | encre conservée | pic | fond | encre sur les bords |
|---|---|---|---|---|---|
| aucune | 95.50% | 1.00 | 1.00 | 0.000 | 0.001 |
| base | 82.25% | 0.93 | 0.87 | 0.008 | 0.029 |
| geom_douce | 91.50% | 1.00 | 1.00 | 0.000 | 0.005 |
| geom_douce_photo | 89.00% | 0.98 | 0.94 | 0.004 | 0.010 |
| geom_douce_flou | 90.75% | 1.01 | 1.00 | 0.000 | 0.005 |
| camera | 90.25% | 0.92 | 1.00 | 0.000 | 0.003 |
| geom_forte | 81.25% | 1.00 | 1.00 | 0.000 | 0.016 |

