#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${repo_root}"

required_files=(
    experiments/reproduction_manifest.yaml
    experiments/reproduction_checksums.sha256
    tools/cfgs/model_configs/mced_mfgi_vod.yaml
    tools/cfgs/model_configs/mced_mfgi_tj4d.yaml
)

for required_file in "${required_files[@]}"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "Missing required file: ${required_file}" >&2
        echo "See the checkpoint and data layout in README.md." >&2
        exit 1
    fi
done

required_directories=(
    data/VoD
    data/tj4d
    "${MCED_VOD_POINTS:-external_data/vod_virtual_points}"
    "${MCED_TJ4D_POINTS:-external_data/tj4d_virtual_points}"
)

for required_directory in "${required_directories[@]}"; do
    if [[ ! -d "${required_directory}" ]]; then
        echo "Missing dataset input: ${required_directory}" >&2
        echo "See the data layout and setup commands in README.md." >&2
        exit 1
    fi
done

# The detector checkpoints are checked when they are present. They are needed
# only by tools/reproduce.py; preprocessing and training run without them.
present_checksums=()
missing_weights=0
while IFS= read -r checksum_line || [[ -n "${checksum_line}" ]]; do
    if [[ -z "${checksum_line}" ]]; then
        continue
    fi
    weight_path=${checksum_line#*  }
    if [[ -f "${weight_path}" ]]; then
        present_checksums+=("${checksum_line}")
    else
        echo "Note: detector checkpoint not found: ${weight_path}" >&2
        missing_weights=$((missing_weights + 1))
    fi
done < experiments/reproduction_checksums.sha256

if [[ ${#present_checksums[@]} -gt 0 ]]; then
    printf '%s\n' "${present_checksums[@]}" | sha256sum --check -
fi

if [[ ${missing_weights} -eq 0 ]]; then
    echo "All dataset inputs and checksummed model weights are present."
else
    echo "All dataset inputs are present. ${missing_weights} detector checkpoint(s) not found (needed only for evaluation; see Checkpoints in README.md)."
fi
