#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  exit 2
fi

"$PYTHON_BIN" - <<'PY'
import torch
print(f"torch={torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA PyTorch is required on pig-gpu; activate the pig environment first.")
PY

"$PYTHON_BIN" -m pip install --upgrade pip
"$PYTHON_BIN" -m pip install --editable ".[trackers,evaluation,dev]"
"$PYTHON_BIN" -m pip check
"$PYTHON_BIN" -m pigmot doctor

echo "Server environment is ready. Run 'pigmot smoke-test --device 0' to download public test weights and verify inference."
