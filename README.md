# Preserving Radar Measurements in Camera and 4D mmWave Radar Fusion for 3D Object Detection

This repository contains the implementation of the paper *Preserving Radar Measurements in Camera and 4D mmWave Radar Fusion for 3D Object Detection*. The paper proposes a processing method for 4D radar measurement data that filters radar-to-instance associations rather than measured points, constrains 3D virtual points with measurements, and makes radar-derived statistics explicit. Before fusion, measurement-constrained ellipsoidal densification (MCED) screens associations by height, depth, and radial velocity and derives virtual points from camera rays intersecting a per-instance ellipsoid anchored by retained returns and, where reliable, oriented by radial-velocity regression. The only learned component of MCED is a pretrained segmentation model. During fusion, multi-scale fusion with gated measurement injection (MFGI) combines both modalities across three bird's-eye-view (BEV) scales and adds an embedding of per-cell radar statistics to the fused feature through a foreground-aware gate. The method is evaluated on the View-of-Delft (VoD) and TJ4DRadSet datasets.

Datasets, generated point clouds, checkpoints, and outputs are not stored in Git.

## Results

| Dataset | Evaluation split | Metric | mAP (%) |
| --- | --- | --- | ---: |
| VoD | validation (1,296 frames) | 3D mAP, EAA | 62.16 |
| VoD | validation (1,296 frames) | 3D mAP, DC | 81.70 |
| VoD | validation (1,296 frames) | 3D mAP, EAA, at 0–20 / 20–40 / 40–50 m | 70.24 / 59.79 / 40.52 |
| TJ4DRadSet | test (2,040 frames) | 3D mAP | 42.73 |
| TJ4DRadSet | test (2,040 frames) | BEV mAP | 47.49 |

- EAA (entire annotated area) covers the camera field of view up to 50 m. DC (driving corridor) is the region with -4 m ≤ x ≤ 4 m and z ≤ 25 m in camera coordinates. The distance intervals are taken along the forward axis (camera z).
- VoD metrics follow the official VoD evaluation (`pcdet/utils/vod_utils.py`) over Car, Pedestrian, and Cyclist.
- TJ4DRadSet metrics are AP40 for Car, Pedestrian, Cyclist, and Truck at the moderate difficulty setting over all evaluated lighting conditions, computed with the evaluation code released with HGSFusion (`pcdet/datasets/kitti/tj4d_utils.py`).
- The TJ4DRadSet split called the test set in the paper is the `val` split of the configuration (`ImageSets/val.txt`, info file `kitti_infos_val.pkl`).
- The IoU thresholds are 0.5 for Car and Truck and 0.25 for Pedestrian and Cyclist.

## Requirements

- Linux with an NVIDIA GPU and a driver that supports CUDA 11.3
- Docker and the NVIDIA Container Toolkit
- The VoD and TJ4DRadSet datasets, obtained under their respective terms of use

The Docker image is based on `nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04` and creates a Conda environment `mced_mfgi` with Python 3.9.18. The `Dockerfile` pins PyTorch 1.11.0+cu113, torchvision 0.12.0+cu113, torchaudio 0.11.0, NumPy 1.23.0, SciPy 1.13.1, scikit-image 0.24.0, scikit-learn 1.6.1, Numba 0.59.0, openmim 0.3.9, Kornia 0.6.8, OpenCV (headless) 4.11.0.86, MMCV 2.1.0, MMDetection 3.3.0, and the Detectron2 dependencies fvcore 0.1.5.post20221221, iopath 0.1.9, omegaconf 2.3.0, hydra-core 1.3.2, and black 25.11.0; `scripts/install_in_container.sh` installs the same versions of the Detectron2 dependencies and, when the installed MMCV lacks `MultiScaleDeformableAttention` or is not 2.1.0, builds MMCV 2.1.0 from source. Miniconda, the base `conda`, and the remaining Python packages (`spconv-cu113`, tensorboardX, Cython, Shapely, timm, h5py, submitit, Matplotlib, pypng, PyYAML, EasyDict, SharedArray, and TensorBoard) and the dependencies pulled in by the pinned packages, such as MMEngine, are installed without a fixed version, as are the Ubuntu system packages. Building the image runs `conda tos accept` and therefore accepts the Anaconda terms of service for the `pkgs/main` and `pkgs/r` channels.

`scripts/install_in_container.sh` compiles the CUDA extensions for compute capability 8.6 (`TORCH_CUDA_ARCH_LIST=8.6`) by default. For another GPU, set the variable before running the script, for example:

```bash
TORCH_CUDA_ARCH_LIST=8.0 bash scripts/install_in_container.sh
```

## Checkpoints

The two detector checkpoints will be released after the paper is formally published. Once they are available, place them at:

| File | SHA-256 |
| --- | --- |
| `weights/mced_mfgi_vod.pth` | `b4d19d00dd4ab2267308649fb0bf9324f11fa2c49527ec93f0954b04dd42a52a` |
| `weights/mced_mfgi_tj4d.pth` | `4e456d59b173cf74c83e772c3d893fe60b9e6364c04a870b1eab53ccdaa47b5d` |

The checksums are also stored in `experiments/reproduction_checksums.sha256`. `scripts/verify_files.sh` checks the checkpoints that are present.

The camera branch loads the torchvision DeepLabV3-ResNet101 COCO weights from `checkpoints/deeplabv3_resnet101_coco-586e9e4e.pth`. If the file is missing, it is downloaded from `download.pytorch.org` on first use.

MCED uses the Mask2Former Cityscapes instance-segmentation weights (Swin-L) at `Mask2Former/ckpts/model_final_dfa862.pkl`. See `Mask2Former/ckpts/README.md`.

## Data layout

The scripts expect one asset directory outside the repository:

```text
assets/
├── data/
│   ├── VoD/
│   │   ├── radar_5frames/        # DATA_PATH of the VoD configuration
│   │   │   ├── ImageSets/        # train.txt, val.txt (test.txt optional)
│   │   │   └── training/         # velodyne/ (radar), image_2/, calib/, label_2/, depth_2/
│   │   └── lidar/
│   │       └── training/         # velodyne/, calib/, image_2/ (input of the VoD depth maps)
│   └── tj4d/                     # DATA_PATH of the TJ4DRadSet configuration
│       ├── ImageSets/            # train.txt, val.txt
│       └── training/             # velodyne/ (radar), image_2/, calib/, label_2/, depth_2/
└── Mask2Former/
    ├── mced_points_vod/          # MCED output for VoD
    └── mced_points_tj4d/         # MCED output for TJ4DRadSet
```

VoD images are read as `.jpg` and TJ4DRadSet images as `.png`. The `train` and `val` splits are required; a test split (`ImageSets/test.txt` with a `testing/` directory) is optional. The info files (`kitti_infos_*.pkl`) and `depth_2/` are created by the preprocessing steps below.

The detector configurations read the virtual points from the directories given by the environment variables `MCED_VOD_POINTS` and `MCED_TJ4D_POINTS` (`VIRTUAL_POINT_PREFIX` in `tools/cfgs/model_configs/mced_mfgi_vod.yaml` and `mced_mfgi_tj4d.yaml`). `scripts/run_docker.sh` mounts `assets/Mask2Former/mced_points_vod` and `assets/Mask2Former/mced_points_tj4d` read-only at `/external_data/vod_virtual_points` and `/external_data/tj4d_virtual_points` and sets the two variables to these paths. It mounts `assets/data` at `data/` in the repository, read-only by default.

Without Docker, link the asset directory into the repository and set the two variables with:

```bash
bash scripts/setup_local_data_links.sh /absolute/path/to/assets
source scripts/use_local_data.sh
```

## Installation

Run the host commands in this section from the repository root; commands marked `# inside the container` run inside the container.

1. Build the image:

   ```bash
   docker build -t mced-mfgi:latest .
   ```

2. If the two detector checkpoints are available, place them in `weights/` as described in [Checkpoints](#checkpoints). Create the two virtual-point directories in the asset directory. They may stay empty until MCED has been run:

   ```bash
   mkdir -p /absolute/path/to/assets/Mask2Former/mced_points_vod /absolute/path/to/assets/Mask2Former/mced_points_tj4d
   ```

3. Start the container. If you will run the [Preprocessing](#preprocessing) steps, start it with a writable data mount, because those steps write into `data/`:

   ```bash
   # with preprocessing
   MCED_MFGI_DATA_MODE=rw bash scripts/run_docker.sh /absolute/path/to/assets
   # evaluation or training with prepared data
   bash scripts/run_docker.sh /absolute/path/to/assets
   ```

4. Enter the container, compile the extensions, and check the files:

   ```bash
   docker exec -it mced-mfgi bash

   # inside the container
   cd /workspace/mced-mfgi
   bash scripts/install_in_container.sh
   bash scripts/verify_files.sh
   ```

`run_docker.sh` requires that `assets/data` and both virtual-point directories exist, and prints a note for each detector checkpoint that is missing. It mounts the repository at `/workspace/mced-mfgi`, `assets/data` at `/workspace/mced-mfgi/data` (read-only unless `MCED_MFGI_DATA_MODE=rw`), and the two virtual-point directories read-only at `/external_data/vod_virtual_points` and `/external_data/tj4d_virtual_points`. The image name, container name, and host port can be changed with `MCED_MFGI_IMAGE_NAME`, `MCED_MFGI_CONTAINER_NAME`, and `MCED_MFGI_HOST_PORT` (defaults `mced-mfgi:latest`, `mced-mfgi`, and `8770`).

`install_in_container.sh` builds `pcdet`, the pillar operators, Detectron2, and the Mask2Former deformable-attention operator, and ends with `CUDA extensions import successfully`. It registers the packages in the Conda environment of the container, which is lost when the container is removed. Run `install_in_container.sh` again whenever the container is recreated with `run_docker.sh`. `verify_files.sh` checks the configurations, the dataset and virtual-point directories, and the checksums of the detector checkpoints that are present.

To recreate the container, for example to switch the data mount back to read-only after preprocessing, remove it first:

```bash
docker rm -f mced-mfgi
bash scripts/run_docker.sh /absolute/path/to/assets
docker exec -it mced-mfgi bash

# inside the container
cd /workspace/mced-mfgi
bash scripts/install_in_container.sh
```

## Preprocessing

Steps 1 to 3 run inside the container started with `MCED_MFGI_DATA_MODE=rw`, from `/workspace/mced-mfgi`, after `install_in_container.sh`. Step 4 copies the files on the host and then re-enters the container (commands marked `# inside the container` run inside the container).

### 1. Info files

```bash
python -m pcdet.datasets.kitti.vod_dataset create_kitti_infos tools/cfgs/dataset_configs/vod_fusion.yaml
python -m pcdet.datasets.kitti.tj4d_dataset create_kitti_infos tools/cfgs/dataset_configs/tj4d_fusion.yaml
```

The two commands read and write `data/VoD/radar_5frames` and `data/tj4d`. The `train` and `val` splits (`ImageSets/train.txt`, `ImageSets/val.txt`, and `training/`) are required. Each command writes `kitti_infos_train.pkl`, `kitti_infos_val.pkl`, `kitti_infos_trainval.pkl`, and a ground-truth database to the dataset directory. `kitti_infos_test.pkl` is written only when the dataset also has a test split (`ImageSets/test.txt` and `testing/`).

### 2. Depth maps

The configurations load dense depth maps for the depth supervision of the camera branch. They are completed with [IP-Basic](https://github.com/kujason/ip_basic):

```bash
python DenseMap/ip_basic/demos/depth_completion_vod.py
python DenseMap/ip_basic/demos/depth_completion_tj4d.py --data_root /path/to/tj4d_lidar/training
```

Both scripts read a KITTI-style directory given by `--data_root` that contains LiDAR scans in `velodyne/` (`.bin` files with N×4 float32 values), `calib/`, and `image_2/`. For VoD, the default `data/VoD/lidar/training` is used. For TJ4DRadSet, `--data_root` is required and must point to the directory with the LiDAR scans, because `data/tj4d/training/velodyne/` holds the 4D radar point clouds in the detector's data layout. The directory must be reachable inside the container (for example below `data/`), and its frame names, `calib/`, and `image_2/` must match the radar frames so that each depth map corresponds to the frame read by the detector. The depth maps are written as 16-bit PNG files (depth in meters × 256) to `DenseMap/ip_basic/demos/outputs/depth_training_NNN/` (VoD) and `DenseMap/ip_basic/demos/outputs/depth_trainval_NNN/` (TJ4DRadSet), where `NNN` starts at `000` and increases with each run. After the first run, copy them to the folders read by the detector:

```bash
mkdir -p data/VoD/radar_5frames/training/depth_2 data/tj4d/training/depth_2
cp DenseMap/ip_basic/demos/outputs/depth_training_000/*.png data/VoD/radar_5frames/training/depth_2/
cp DenseMap/ip_basic/demos/outputs/depth_trainval_000/*.png data/tj4d/training/depth_2/
```

The depth maps are also loaded during evaluation because the configurations list `depth_maps` in `GET_ITEM_LIST`, but the detector does not use them at inference.

### 3. MCED virtual points

MCED runs Mask2Former instance segmentation on the images and generates virtual points for all frames in `kitti_infos_trainval.pkl`. It requires the Mask2Former weights at `Mask2Former/ckpts/model_final_dfa862.pkl`. The scripts must be run from `Mask2Former/`, because the paths in their configurations are relative to it; `Mask2Former/data` links to the repository `data/` directory.

```bash
cd Mask2Former
python demo/mced_vod.py --mced_config demo/configs/mced_vod.yaml
python demo/mced_tj4d.py --mced_config demo/configs/mced_tj4d.yaml
cd ..
```

The outputs are written to `Mask2Former/mced_points_vod/` and `Mask2Former/mced_points_tj4d/` in the repository, one `<frame>.pkl.npy` file per frame. The detector reads the arrays `real_points` (radar points retained by an instance) and `virtual_points` (generated points followed by the radar points not retained by any instance). Add `--max_frames N` to process only the first `N` frames.

### 4. Copy the virtual points to the asset directory

The detector reads the virtual points from the asset directories mounted at `/external_data/`, which are read-only inside the container. Leave the container and copy the files on the host, from the repository root:

```bash
cp Mask2Former/mced_points_vod/*.pkl.npy /absolute/path/to/assets/Mask2Former/mced_points_vod/
cp Mask2Former/mced_points_tj4d/*.pkl.npy /absolute/path/to/assets/Mask2Former/mced_points_tj4d/
```

The files are copied into the existing directories, so no nested directory is created. They appear in the running container through the existing mounts. The container runs as root, so the files left in `Mask2Former/mced_points_*` in the repository may be owned by root on the host.

Then re-enter the container (or recreate it with a read-only data mount as shown in [Installation](#installation)):

```bash
docker exec -it mced-mfgi bash

# inside the container
cd /workspace/mced-mfgi
```

## Evaluation

Run the commands below inside the container from `/workspace/mced-mfgi` (or from the repository root without Docker). `tools/reproduce.py` evaluates the checkpoints listed in `experiments/reproduction_manifest.yaml` and requires the two detector checkpoints (see [Checkpoints](#checkpoints)):

```bash
python tools/reproduce.py --list
python tools/reproduce.py vod --gpu 0
python tools/reproduce.py tj4d --gpu 0
```

Add `--dry-run` to check the paths and print the `tools/test.py` command without running it. The script passes the configuration and checkpoint listed in the manifest to `tools/test.py`, and for VoD also `--distance_test`, which adds the three distance intervals. Logs and results are written below `output/`. Run one evaluation at a time when both use the same GPU.

## Training

Run the training and TensorBoard commands inside the container from `/workspace/mced-mfgi` (or from the repository root without Docker).

The paper trains each model for 40 epochs on two GPUs with a batch size of 2 per GPU:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash tools/scripts/dist_train.sh 2 \
  --cfg_file ./tools/cfgs/model_configs/mced_mfgi_vod.yaml \
  --workers 4 --fix_random_seed --extra_tag vod

CUDA_VISIBLE_DEVICES=0,1 bash tools/scripts/dist_train.sh 2 \
  --cfg_file ./tools/cfgs/model_configs/mced_mfgi_tj4d.yaml \
  --workers 4 --fix_random_seed --extra_tag tj4d
```

Training on one GPU is optional. It uses a total batch size of 2 instead of 4:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py \
  --cfg_file ./tools/cfgs/model_configs/mced_mfgi_vod.yaml \
  --workers 4 --fix_random_seed --extra_tag vod
```

The output directory is built from the `--cfg_file` path without its first component, so with the paths above checkpoints, logs, and TensorBoard events are written to `output/tools/cfgs/model_configs/<config-name>/<extra-tag>/` (`ckpt/`, `train_*.log`, `tensorboard/`). To view the training curves, run:

```bash
tensorboard --logdir ./output/tools/cfgs/model_configs --host 0.0.0.0 --port 8766
```

and open <http://localhost:8770> on the host.

## Repository structure

```text
pcdet/          detector, datasets, MFGI, and CUDA operators
tools/          training and evaluation scripts and the two configurations
Mask2Former/    instance segmentation and MCED virtual-point generation
DenseMap/       depth-map completion (IP-Basic)
detectron2/     Detectron2, used by Mask2Former
scripts/        Docker, data-link, and verification scripts
experiments/    evaluation manifest and checkpoint checksums
```

## Acknowledgements

This code builds on the following open-source projects. Files derived from them have been modified for this work; see `NOTICE`. The original copyright and license notices in the files are kept.

| Project | Used in | License |
| --- | --- | --- |
| [HGSFusion](https://github.com/garfield-cpp/HGSFusion) | `pcdet/`, `tools/`, `setup.py`, `Mask2Former/demo/nusc_image_projection.py`; TJ4DRadSet evaluation | Apache-2.0 |
| [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) | `pcdet/`, `tools/`, `setup.py` (through HGSFusion) | Apache-2.0 |
| [CaDDN](https://github.com/TRAILab/CaDDN) | camera branch in `pcdet/models/backbones_3d/vfe/image_vfe_modules/` | see the upstream project |
| [BEVDet](https://github.com/HuangJunJie2017/BEVDet) (Phigent Robotics) | `FPN_LSS` in `pcdet/models/backbones_3d/vfe/pillarnet_modules/lss_fpn_multi_scale.py`; `pcdet/models/backbones_2d/resnet_modules/custom_resnet.py`, `lss_fpn.py` | Apache-2.0 (stated in `lss_fpn_multi_scale.py`); see the upstream project for the other two files |
| [MMCV](https://github.com/open-mmlab/mmcv) | `LearnedPositionalEncoding` in `pcdet/models/fusion/modules/learned_pos_encoding.py` | Apache-2.0 |
| [MMDetection](https://github.com/open-mmlab/mmdetection) and other OpenMMLab code | `pcdet/models/backbones_image/swin.py`, `pcdet/models/backbones_image/img_neck/generalized_lss.py`, `pcdet/models/model_utils/swin_utils.py`, `pcdet/models/backbones_3d/vfe/image_vfe_modules/ffn/ddn/yoloxpafpn.py`, part of `pcdet/datasets/kitti/tj4d_utils.py`, `init_dist_slurm` in `pcdet/utils/common_utils.py` | see the upstream project |
| [BEVFormer](https://github.com/fundamentalvision/BEVFormer) | `pcdet/models/fusion/modules/multi_scale_deformable_attn_function.py` | see the upstream project |
| [kitti-object-eval-python](https://github.com/traveller59/kitti-object-eval-python) | `pcdet/datasets/kitti/kitti_object_eval_python/` | MIT |
| [RRPN-revise](https://github.com/hongzhenwang/RRPN-revise) | `pcdet/utils/rotate_iou_cpu.py`, `pcdet/datasets/kitti/kitti_object_eval_python/rotate_iou.py` | MIT |
| [Mask2Former](https://github.com/facebookresearch/Mask2Former) | `Mask2Former/` | MIT |
| [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR) (SenseTime) | `Mask2Former/mask2former/modeling/pixel_decoder/ops/` | Apache-2.0 |
| [Deformable-Convolution-V2-PyTorch](https://github.com/chengdazhi/Deformable-Convolution-V2-PyTorch) | `Mask2Former/mask2former/modeling/pixel_decoder/ops/` (through Deformable DETR) | see the upstream project |
| [DETR](https://github.com/facebookresearch/detr) | `Mask2Former/mask2former/modeling/criterion.py`, `matcher.py`, four files in `transformer_decoder/`, `mask2former/utils/misc.py`, two dataset mappers in `mask2former/data/dataset_mappers/` | see the upstream project |
| [Swin Transformer](https://github.com/SwinTransformer/Swin-Transformer-Semantic-Segmentation) (Microsoft) | `Mask2Former/mask2former/modeling/backbone/swin.py` | MIT |
| [Detectron2](https://github.com/facebookresearch/detectron2) | `detectron2/`, `Mask2Former/demo/predictor.py` | Apache-2.0 |
| [IP-Basic](https://github.com/kujason/ip_basic) | `DenseMap/ip_basic/` | MIT |

Other files in `pcdet/` and `tools/` that name their origin in a header or docstring (CenterPoint, second.pytorch, BEVFusion, CornerNet, PyTorch, and the PointNet++ operators in `pcdet/ops/pointnet2/`) are inherited from HGSFusion and OpenPCDet with those notes. The Deformable DETR operator headers refer to a LICENSE file; the full text of the Apache License 2.0 is in the root `LICENSE`.

MFGI applies the multi-modal deformable cross-attention of CRN (https://github.com/youngskkim/CRN) at three BEV scales.

The license files of the vendored components are kept in `Mask2Former/LICENSE`, `detectron2/LICENSE`, `DenseMap/ip_basic/LICENSE`, and `pcdet/datasets/kitti/kitti_object_eval_python/LICENSE`.

## License

This project is released under the Apache License 2.0 (see `LICENSE` and `NOTICE`). Use of the VoD and TJ4DRadSet datasets is subject to their own terms.
