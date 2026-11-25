#!/usr/bin/env bash
# Crée l'arborescence ignorée par git (datasets/MNIST, datasets/dataset_augmented, models/*),
# télécharge MNIST et décompresse le dataset augmenté.
#
# Usage :
#   ./scripts/setup_project.sh                # dossiers + MNIST + dataset augmenté
#   ./scripts/setup_project.sh --no-download  # crée seulement les dossiers
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET_DIR="$ROOT/datasets"
OUTPUT_DIR="$ROOT/models"
# Même layout que torchvision.datasets.MNIST(root="datasets") -> pas de re-téléchargement
MNIST_RAW="$DATASET_DIR/MNIST/raw"
MNIST_URL="https://ossci-datasets.s3.amazonaws.com/mnist"
MNIST_FILES=(
  train-images-idx3-ubyte
  train-labels-idx1-ubyte
  t10k-images-idx3-ubyte
  t10k-labels-idx1-ubyte
)
AUG_ZIP="$DATASET_DIR/dataset_augmented.zip"
AUG_DIR="$DATASET_DIR/dataset_augmented"

DOWNLOAD=1
[[ "${1:-}" == "--no-download" ]] && DOWNLOAD=0

for d in \
  "$MNIST_RAW" \
  "$OUTPUT_DIR/checkpoints" \
  "$OUTPUT_DIR/export" \
  "$OUTPUT_DIR/logs"; do
  mkdir -p "$d"
  echo "[ok] ${d#"$ROOT"/}/"
done
touch "$OUTPUT_DIR/.gitkeep"

(( DOWNLOAD )) || exit 0

# --- MNIST ---
for f in "${MNIST_FILES[@]}"; do
  if [[ -f "$MNIST_RAW/$f" ]]; then
    echo "[skip] $f (déjà présent)"
    continue
  fi
  echo "[dl] $f"
  curl -fL# --retry 3 -o "$MNIST_RAW/$f.gz" "$MNIST_URL/$f.gz"
  gunzip -kf "$MNIST_RAW/$f.gz"
done
echo "[ok] MNIST -> ${MNIST_RAW#"$ROOT"/}/"

# --- Dataset augmenté (versionné en zip) ---
if [[ -d "$AUG_DIR/bmp" ]]; then
  echo "[skip] dataset_augmented (déjà extrait)"
elif [[ -f "$AUG_ZIP" ]]; then
  echo "[unzip] ${AUG_ZIP#"$ROOT"/}"
  unzip -q -o "$AUG_ZIP" -d "$DATASET_DIR"
  echo "[ok] dataset augmenté -> ${AUG_DIR#"$ROOT"/}/"
else
  echo "[warn] ${AUG_ZIP#"$ROOT"/} introuvable, extraction ignorée" >&2
fi
