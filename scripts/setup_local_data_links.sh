#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 /absolute/path/to/assets" >&2
    exit 2
fi

source_root=$(realpath "$1")
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

link_path() {
    local source_path=$1
    local target_path=$2

    if [[ ! -e "${source_path}" ]]; then
        echo "Missing source: ${source_path}" >&2
        exit 1
    fi
    if [[ -L "${target_path}" ]]; then
        if [[ "$(realpath "${target_path}")" == "$(realpath "${source_path}")" ]]; then
            return
        fi
        echo "Existing symlink points elsewhere: ${target_path}" >&2
        exit 1
    fi
    if [[ -e "${target_path}" ]]; then
        echo "Target already exists; refusing to overwrite: ${target_path}" >&2
        exit 1
    fi
    ln -s "${source_path}" "${target_path}"
}

mkdir -p "${repo_root}/data" "${repo_root}/external_data"
link_path "${source_root}/data/VoD" "${repo_root}/data/VoD"
link_path "${source_root}/data/tj4d" "${repo_root}/data/tj4d"
link_path "${source_root}/Mask2Former/mced_points_vod" \
    "${repo_root}/external_data/vod_virtual_points"
link_path "${source_root}/Mask2Former/mced_points_tj4d" \
    "${repo_root}/external_data/tj4d_virtual_points"

echo "Links created. Run: source scripts/use_local_data.sh"
