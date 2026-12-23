#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${repo_root}"

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
export MAX_JOBS="${MAX_JOBS:-8}"

if ! python -c 'import mmcv; from mmcv.ops import MultiScaleDeformableAttention; assert mmcv.__version__ == "2.1.0"' >/dev/null 2>&1; then
    python -m pip uninstall mmcv mmcv-lite -y || true
    MIM_INSTALL_IN_SOURCE=1 MMCV_WITH_OPS=1 python -m pip install mmcv==2.1.0 --no-binary mmcv
fi

python setup.py develop

pushd pcdet/ops/pillar_ops >/dev/null
python setup.py develop
popd >/dev/null

# Pin the Detectron2 dependencies to the versions installed by the Dockerfile.
# Without this, setup.py/easy_install may select an incompatible Hydra
# development release.
python -m pip install \
    fvcore==0.1.5.post20221221 \
    iopath==0.1.9 \
    omegaconf==2.3.0 \
    hydra-core==1.3.2 \
    black==25.11.0

pushd detectron2 >/dev/null
python setup.py develop
popd >/dev/null

pushd Mask2Former/mask2former/modeling/pixel_decoder/ops >/dev/null
sh make.sh
popd >/dev/null

python - <<'PY'
import mmcv
import pcdet
from detectron2 import _C  # noqa: F401
from mmcv.ops import MultiScaleDeformableAttention  # noqa: F401

print(f"mmcv={mmcv.__version__}")
print(f"pcdet={pcdet.__version__}")
print("CUDA extensions import successfully")
PY
