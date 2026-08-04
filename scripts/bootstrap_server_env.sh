#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-pigmot}"
SOURCE_ENV="${SOURCE_ENV:-pig}"
CONDA_ROOT="${CONDA_ROOT:-/home/pig/miniconda3}"

source "$CONDA_ROOT/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Creating dedicated Conda environment '$ENV_NAME' by cloning '$SOURCE_ENV'."
  conda create --name "$ENV_NAME" --clone "$SOURCE_ENV" --yes
fi

conda run --no-capture-output --name "$ENV_NAME" bash scripts/setup_server.sh
