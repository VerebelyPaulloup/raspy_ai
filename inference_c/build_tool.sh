#!/usr/bin/env bash
# Build ./inference
#
# Usage: ./build_tool.sh [-c] [-o system|local] [-m model] [-j N]
#   -c   rebuild from scratch (make clean)
#   -o   OpenCV: "system" or "local" (default: system if opencv4 is installed)
#   -m   default compiled model (MODEL_PATH)
#   -j   number of parallel jobs (default: based on cores and free RAM)
set -euo pipefail
cd "$(dirname "$0")"

usage() { echo "Usage: $0 [-c] [-o system|local] [-m model] [-j N]"; }

# Default values
CLEAN=0
OPENCV=""
MODEL=""
JOBS=""

# Parse options
while getopts "co:m:j:h" opt; do
    case $opt in
        c) CLEAN=1 ;;
        o) OPENCV=$OPTARG ;;
        m) MODEL=$OPTARG ;;
        j) JOBS=$OPTARG ;;
        h) usage; exit 0 ;;
        *) usage; exit 1 ;;
    esac
done

# Without pkg-config, system OpenCV cannot be detected
command -v pkg-config >/dev/null || { echo "pkg-config missing (sudo apt install pkg-config)" >&2; exit 1; }

# Jobs: one per core, but at most one per 1.5 GB of free RAM
# (compiling OpenCV with too many jobs crashes a low-RAM Pi)
if [[ -z $JOBS ]]; then
    CORES=$(nproc)
    BY_RAM=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1572864 ))
    JOBS=$(( BY_RAM < CORES ? BY_RAM : CORES ))
    JOBS=$(( JOBS < 1 ? 1 : JOBS ))
fi

# OpenCV: use system version if installed, otherwise the local copy
if [[ -z $OPENCV ]]; then
    if pkg-config --exists opencv4; then OPENCV=system; else OPENCV=local; fi
fi

# Make arguments
ARGS=(JOBS="$JOBS" OPENCV="$OPENCV")
if [[ -n $MODEL ]]; then
    ARGS+=(MODEL_PATH="$MODEL")
fi

echo "OpenCV: $OPENCV | jobs: $JOBS"

if (( CLEAN )); then
    make clean
fi

# Local OpenCV is built separately: the Makefile reads opencv4.pc on startup
if [[ $OPENCV == local ]]; then
    make "${ARGS[@]}" opencv
fi

make -j"$JOBS" "${ARGS[@]}"
echo "OK: ./inference is ready"