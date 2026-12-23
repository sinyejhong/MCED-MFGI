#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 /absolute/path/to/assets" >&2
    exit 2
fi

source_root=$(realpath "$1")
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
container_name=${MCED_MFGI_CONTAINER_NAME:-mced-mfgi}
image_name=${MCED_MFGI_IMAGE_NAME:-mced-mfgi:latest}
host_port=${MCED_MFGI_HOST_PORT:-8770}
# Mount mode of data/: "ro" (default) or "rw" (needed to write the info files).
data_mode=${MCED_MFGI_DATA_MODE:-ro}

if [[ "${data_mode}" != "ro" && "${data_mode}" != "rw" ]]; then
    echo "MCED_MFGI_DATA_MODE must be ro or rw, got: ${data_mode}" >&2
    exit 2
fi

for required_path in \
    "${source_root}/data" \
    "${source_root}/Mask2Former/mced_points_vod" \
    "${source_root}/Mask2Former/mced_points_tj4d"; do
    if [[ ! -e "${required_path}" ]]; then
        echo "Missing source: ${required_path}" >&2
        exit 1
    fi
done

# The detector checkpoints are needed only by tools/reproduce.py.
# Preprocessing and training run without them.
for model_weight in \
    "${repo_root}/weights/mced_mfgi_vod.pth" \
    "${repo_root}/weights/mced_mfgi_tj4d.pth"; do
    if [[ ! -f "${model_weight}" ]]; then
        echo "Note: detector checkpoint not found: ${model_weight}" >&2
        echo "      It is needed only for evaluation; see Checkpoints in README.md." >&2
    fi
done

exec docker run --name "${container_name}" \
    --gpus all \
    -dit \
    --shm-size=32g \
    -p "${host_port}:8766" \
    -e MCED_VOD_POINTS=/external_data/vod_virtual_points \
    -e MCED_TJ4D_POINTS=/external_data/tj4d_virtual_points \
    -v "${repo_root}:/workspace/mced-mfgi" \
    -v "${source_root}/data:/workspace/mced-mfgi/data:${data_mode}" \
    -v "${source_root}/Mask2Former/mced_points_vod:/external_data/vod_virtual_points:ro" \
    -v "${source_root}/Mask2Former/mced_points_tj4d:/external_data/tj4d_virtual_points:ro" \
    "${image_name}"
