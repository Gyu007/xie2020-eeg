#!/usr/bin/env bash
# Xie et al. (2020) 데이터셋을 OSF(https://osf.io/ykp9w/)에서 ./data로 내려받고,
# 참가자별 .tar 압축을 푼다.
# 사용법: bash data_download.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${ROOT}/data"
TEMP_DIR="${ROOT}/osf_temp_download"

echo "[1/3] Checking osfclient..."
if ! command -v osf >/dev/null 2>&1; then
    python -m pip install osfclient
fi

echo "[2/3] Downloading from OSF (project ykp9w)..."
# 전체를 한 압축 파일로 받으면 500 오류가 나므로, 파일 단위로 내려받는다(clone).
osf -p ykp9w clone "${TEMP_DIR}"
mkdir -p "${DATA_DIR}"
# osfclient는 모든 파일을 'osfstorage' 폴더 아래에 둔다.
mv "${TEMP_DIR}"/osfstorage/* "${DATA_DIR}/"
rm -rf "${TEMP_DIR}"

echo "[3/3] Extracting participant archives..."
for SUB_DIR in PreprocData RawData; do
    DIR="${DATA_DIR}/${SUB_DIR}"
    if [ ! -d "${DIR}" ]; then
        echo "  [Warning] ${DIR} not found, skipping."
        continue
    fi
    for tar_file in "${DIR}"/*.tar; do
        [ -e "${tar_file}" ] || continue
        # 각 압축 파일 안에 subjXX/ 폴더가 이미 들어 있다. 풀고 나면 압축 파일은 지운다.
        tar -xf "${tar_file}" -C "${DIR}"
        rm "${tar_file}"
        echo "  Extracted $(basename "${tar_file}")"
    done
done
echo "Data ready in ${DATA_DIR}"
