#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="neuro"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"


if ! command -v conda >/dev/null 2>&1; then
    echo "Error: conda not found. After installing Miniconda, restart your shell." >&2
    exit 127
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
    conda env update --name "${ENV_NAME}" --file "${SCRIPT_DIR}/environment.yaml" --prune
else
    conda env create --name "${ENV_NAME}" --file "${SCRIPT_DIR}/environment.yaml"
fi
conda activate "${ENV_NAME}"

python -m pip install --upgrade pip setuptools wheel
python -m pip install \
    torch==2.11.0 \
    torchvision==0.26.0 \
    torchaudio==2.11.0 \
    --index-url https://download.pytorch.org/whl/cu130

python -m pip install --requirement "${SCRIPT_DIR}/requirements.txt"
python -m pip check

echo ""
echo "Install Completed. Activation: conda activate ${ENV_NAME}"
python - <<'PY'
import torch

print("torch:", torch.__version__)
print("PyTorch CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    x = torch.ones(1, device="cuda")
    print("GPU smoke test:", x.item())
else:
    x = torch.ones(1)
    print("CPU smoke test:", x.item())
PY

