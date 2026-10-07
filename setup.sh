#!/usr/bin/env bash
# conda 환경(xie2020)을 만들거나 갱신하고, Jupyter 커널로 등록한다.
# 사용법: bash setup.sh
set -euo pipefail

ENV_NAME="xie2020"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v conda >/dev/null 2>&1; then
    echo "Error: conda not found. Install Miniconda and restart your shell." >&2
    exit 127
fi
# 스크립트 안에서 conda activate를 쓸 수 있게 한다
source "$(conda info --base)/etc/profile.d/conda.sh"

cd "${ROOT}"  # environment.yaml이 이 폴더의 requirements.txt를 상대 경로로 참조한다
# 환경이 이미 있으면 갱신(--prune: 목록에 없는 패키지 제거), 없으면 새로 만든다
if conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
    conda env update --name "${ENV_NAME}" --file environment.yaml --prune
else
    conda env create --name "${ENV_NAME}" --file environment.yaml
fi
conda activate "${ENV_NAME}"
python -m pip check  # 설치된 패키지끼리 버전 충돌이 없는지 확인
# 노트북에서 이 환경을 고를 수 있게 커널로 등록한다
python -m ipykernel install --user --name "${ENV_NAME}" --display-name "${ENV_NAME}"

echo "Done. Activate with: conda activate ${ENV_NAME}"
