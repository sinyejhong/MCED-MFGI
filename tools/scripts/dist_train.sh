#!/usr/bin/env bash
# Modified from HGSFusion (https://github.com/garfield-cpp/HGSFusion) for MCED-MFGI.

set -euo pipefail
set -x

ngpus=${1:?"Usage: $0 NGPUS [train.py arguments...]"}
shift
master_port=$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')

exec python -m torch.distributed.launch \
    --nproc_per_node="${ngpus}" \
    --master_port="${master_port}" \
    ./tools/train.py \
    --launcher pytorch \
    "$@"
