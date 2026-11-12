#!/usr/bin/env bash
# Crée l'arborescence ignorée par git (dataset/, models/) et télécharge MNIST.
#
# Usage :
#   ./docker/setup_project.sh                # crée les dossiers + télécharge MNIST
#   ./docker/setup_project.sh --no-download  # crée seulement les dossiers
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET_DIR="$ROOT/RaspAi/dataset"
OUTPUT_DIR="$ROOT/RaspAi/models"
# Même layout que torchvision.datasets.MNIST(root="dataset") -> pas de re-téléchargement
MNIST_RAW="$DATASET_DIR/MNIST/raw"
MNIST_URL="https://ossci-datasets.s3.amazonaws.com/mnist"
MNIST_FILES=(
  train-images-idx3-ubyte
  train-labels-idx1-ubyte
  t10k-images-idx3-ubyte
  t10k-labels-idx1-ubyte
)

DOWNLOAD=1
[[ "${1:-}" == "--no-download" ]] && DOWNLOAD=0

for d in \
  "$MNIST_RAW" \
  "$OUTPUT_DIR/checkpoints" \
  "$OUTPUT_DIR/onnx" \
  "$OUTPUT_DIR/logs"; do
  mkdir -p "$d"
  echo "[ok] ${d#"$ROOT"/}/"
done

if (( DOWNLOAD )); then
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
fi
