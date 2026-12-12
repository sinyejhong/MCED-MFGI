#!/usr/bin/env bash

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "Source this file instead: source scripts/use_local_data.sh" >&2
    exit 2
fi

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export MCED_VOD_POINTS="${repo_root}/external_data/vod_virtual_points"
export MCED_TJ4D_POINTS="${repo_root}/external_data/tj4d_virtual_points"
