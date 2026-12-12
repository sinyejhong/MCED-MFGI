"""
MCED (measurement-constrained ellipsoidal densification) for View-of-Delft.

Per frame: Mask2Former instance masks, radar-to-instance association and
filtering, Doppler-based yaw estimation, instance ellipsoid construction,
ellipsoid-constrained ray casting, and the augmented point output (.pkl.npy).
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(1, os.path.join(sys.path[0], ".."))

from nusc_image_projection import get_obj, projectionV2, to_batch_tensor, to_tensor
from mced.yaw_estimator import DopplerYawEstimator
from mced.instance_ellipsoid import InstanceEllipsoidBuilder
from mced.ray_casting import EllipsoidRayCaster
from mced.association_filter import AssociationFilter
from mced.visualizer import MCEDVisualizer


H = 1216
W = 1936

LABEL_TO_CLASS = {
    0: "person",
    1: "rider",
    2: "car",
    3: "truck",
    4: "bus",
    5: "train",
    6: "motorcycle",
    7: "bicycle",
}

CLASS_PRIORS = {
    "car": {"L": 3.9, "W": 1.6, "H": 1.56, "depth_std": 0.35},
    "truck": {"L": 4.8, "W": 2.0, "H": 2.0, "depth_std": 0.45},
    "bus": {"L": 8.0, "W": 2.4, "H": 2.8, "depth_std": 0.55},
    "train": {"L": 8.0, "W": 2.6, "H": 3.0, "depth_std": 0.60},
    "person": {"L": 0.8, "W": 0.6, "H": 1.73, "depth_std": 0.18},
    "rider": {"L": 1.76, "W": 0.6, "H": 1.73, "depth_std": 0.22},
    "bicycle": {"L": 1.76, "W": 0.6, "H": 1.73, "depth_std": 0.22},
    "motorcycle": {"L": 1.76, "W": 0.6, "H": 1.73, "depth_std": 0.24},
}


def setup_cfg(args):
    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import add_deeplab_config
    from mask2former import add_maskformer2_config

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    return cfg


def read_file(path, num_features=7):
    return np.fromfile(path, dtype=np.float32).reshape(-1, num_features)


def postprocess(res, top_k=100):
    result = res["instances"]
    labels = result.pred_classes
    scores = result.scores
    masks = result.pred_masks.reshape(scores.shape[0], W * H)
    boxes = result.pred_boxes.tensor.to(masks.device)

    empty_mask = masks.sum(dim=1) == 0
    labels = labels[~empty_mask]
    scores = scores[~empty_mask]
    masks = masks[~empty_mask]
    boxes = boxes[~empty_mask]

    if top_k > 0 and len(scores) > top_k:
        _, topk_indices = torch.topk(scores, k=top_k)
        labels = labels[topk_indices]
        scores = scores[topk_indices]
        masks = masks[topk_indices]
        boxes = boxes[topk_indices]

    masks = masks.reshape(-1, H, W).permute(0, 2, 1).reshape(-1, W * H)
    return labels, scores, masks, boxes


def test_valid(labels, scores, conf):
    class2index = {
        "person": 0, "rider": 1, "car": 2, "truck": 3,
        "bus": 4, "train": 5, "motorcycle": 6, "bicycle": 7,
    }
    selected_class = ["car", "person", "truck", "rider", "bicycle", "motorcycle"]
    index = [class2index[name] for name in selected_class]
    class_valid = torch.zeros_like(labels, dtype=torch.bool)
    for idx, label in enumerate(labels):
        if label in index:
            class_valid[idx] = True
    return class_valid & (scores >= conf)


def _deep_merge_config(base, override):
    merged = dict(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path):
    with open(config_path, "r") as handle:
        config = yaml.safe_load(handle) or {}
    base_path = config.pop("BASE_CONFIG", None)
    if base_path is None:
        return config
    if not os.path.isabs(base_path):
        base_path = os.path.join(os.path.dirname(config_path), base_path)
    return _deep_merge_config(load_config(os.path.normpath(base_path)), config)


def apply_config(args, config):
    if config is None:
        return args

    mced_cfg = config.get("MCED", {})
    filter_cfg = mced_cfg.get("ASSOCIATION_FILTER", {})
    yaw_cfg = mced_cfg.get("YAW", {})
    ellipsoid_cfg = mced_cfg.get("ELLIPSOID", {})
    depth_correction_cfg = mced_cfg.get("DEPTH_CORRECTION", {})
    densify_cfg = mced_cfg.get("DENSIFY", {})
    vp_cfg = mced_cfg.get("VIRTUAL_POINTS", {})
    adv_vp_cfg = mced_cfg.get("ADAPTIVE_VIRTUAL", {})
    run_cfg = mced_cfg.get("RUNTIME", {})
    vis_cfg = mced_cfg.get("VISUALIZATION", {})

    for key, attr in [
        ("USE_VR_COMP", "use_v_r_comp"),
    ]:
        if key in filter_cfg:
            setattr(args, attr, filter_cfg[key])
    if "DISABLE_VELOCITY_FILTER" in filter_cfg:
        args.disable_velocity_filter = filter_cfg["DISABLE_VELOCITY_FILTER"]
    if "DISABLE_CROSS_INSTANCE" in filter_cfg:
        args.disable_cross_instance = filter_cfg["DISABLE_CROSS_INSTANCE"]

    for key, attr in [
        ("K_MAD", "k_mad"),
        ("TAU_MIN", "tau_min"),
        ("DEPTH_CLUSTER_EPS", "depth_cluster_eps"),
        ("DEPTH_CLUSTER_MIN_PTS", "depth_cluster_min_pts"),
        ("D_NEIGHBOR", "d_neighbor"),
        ("COHERENCE_THRESH", "coherence_thresh"),
    ]:
        if key in filter_cfg:
            setattr(args, attr, filter_cfg[key])

    for key, attr in [
        ("MODE", "yaw_mode"),
        ("MIN_POINTS", "yaw_min_points"),
        ("GRAD_EPS", "yaw_grad_eps"),
        ("COND_MAX", "yaw_cond_max"),
        ("SPEED_EPS", "yaw_speed_eps"),
    ]:
        if key in yaw_cfg:
            setattr(args, attr, yaw_cfg[key])

    for key, attr in [
        ("LOS_OFFSET_RATIO", "los_offset_ratio"),
        ("MIN_OFFSET", "min_offset"),
        ("MAX_OFFSET", "max_offset"),
        ("AREA_REF", "area_ref"),
        ("FLATTEN_REF_RCS", "flatten_ref_rcs"),
        ("SHAPE", "ellipsoid_shape"),
    ]:
        if key in ellipsoid_cfg:
            setattr(args, attr, ellipsoid_cfg[key])
    for key, attr in [
        ("ENABLED", "depth_correction_enabled"),
        ("CORRECT_CENTER", "depth_correction_correct_center"),
        ("ALPHA", "depth_correction_alpha"),
        ("DELTA_CLIP", "depth_correction_delta_clip"),
        ("DEPTH_GAIN", "depth_correction_depth_gain"),
        ("SIZE_STD_RATIO", "depth_correction_size_std_ratio"),
        ("DEPTH_SCALE_MIN", "depth_correction_depth_scale_min"),
        ("DEPTH_SCALE_MAX", "depth_correction_depth_scale_max"),
    ]:
        if key in depth_correction_cfg:
            setattr(args, attr, depth_correction_cfg[key])

    for key, attr in [
        ("EDGE_RATIO", "edge_ratio"),
        ("MIN_HITS", "min_hits"),
    ]:
        if key in densify_cfg:
            setattr(args, attr, densify_cfg[key])
    if "ENABLED" in densify_cfg:
        args.densify_enabled = densify_cfg["ENABLED"]

    for key, attr in [
        ("NUM_PER_INSTANCE", "num_virtual"),
    ]:
        if key in vp_cfg:
            setattr(args, attr, vp_cfg[key])
    for key, attr in [
        ("ENABLED", "adaptive_virtual_enabled"),
        ("PER_REAL_RATIO", "virtual_per_real_ratio"),
        ("MIN_PER_INSTANCE", "min_virtual_per_instance"),
        ("MAX_PER_INSTANCE", "max_virtual_per_instance"),
        ("SUPPORT_REF_POINTS", "support_ref_points"),
        ("SINGULAR_TARGET_SCALE", "singular_target_scale"),
        ("LOW_SUPPORT_RADIUS_SHRINK", "low_support_radius_shrink"),
        ("SINGULAR_RADIUS_SHRINK", "singular_radius_shrink"),
    ]:
        if key in adv_vp_cfg:
            setattr(args, attr, adv_vp_cfg[key])

    for key, attr in [
        ("CONFIDENCE_THRESHOLD", "confidence_threshold"),
        ("TOPK", "top_k"),
        ("MODEL_BATCH_SIZE", "model_batch_size"),
        ("NUM_WORKERS", "num_workers"),
    ]:
        if key in run_cfg:
            setattr(args, attr, run_cfg[key])

    if "ENABLED" in vis_cfg:
        args.visualize = vis_cfg["ENABLED"]
    if "SAVE_DIR" in vis_cfg:
        args.vis_dir = vis_cfg["SAVE_DIR"]
    if "NUM_FRAMES" in vis_cfg:
        args.vis_num = vis_cfg["NUM_FRAMES"]

    m2f = config.get("MASK2FORMER", {})
    if "CONFIG_FILE" in m2f:
        args.config_file = m2f["CONFIG_FILE"]
    if "WEIGHTS" in m2f:
        args.opts = ["MODEL.WEIGHTS", m2f["WEIGHTS"]]
    if "CONFIDENCE_THRESHOLD" in m2f:
        args.confidence_threshold = m2f["CONFIDENCE_THRESHOLD"]
    if "TOPK" in m2f:
        args.top_k = m2f["TOPK"]

    data = config.get("DATA", {})
    if "INFO_PATH" in data:
        args.info_path = data["INFO_PATH"]
    if "DATA_ROOT" in data:
        args.data_root = data["DATA_ROOT"]
    if "OUTPUT_PATH" in data:
        args.pts_save_path = data["OUTPUT_PATH"]

    return args


def get_parser():
    parser = argparse.ArgumentParser(
        description="MCED: measurement-constrained ellipsoidal densification (View-of-Delft)"
    )
    parser.add_argument("--mced_config", default=None)
    parser.add_argument("--pts_save_path", default="mced_points_vod")
    parser.add_argument(
        "--config-file",
        default="configs/cityscapes/instance-segmentation/swin/maskformer2_swin_large_IN21k_384_bs16_90k.yaml",
    )
    parser.add_argument(
        "--opts",
        default=["MODEL.WEIGHTS", "./ckpts/model_final_dfa862.pkl"],
        nargs=argparse.REMAINDER,
    )
    parser.add_argument("--info_path", default="./data/VoD/radar_5frames/kitti_infos_trainval.pkl")
    parser.add_argument("--data_root", default="./data/VoD/radar_5frames/training/")

    parser.add_argument("--disable_velocity_filter", action="store_true", default=False)
    parser.add_argument("--use_v_r_comp", action="store_true", default=False)
    parser.add_argument("--disable_cross_instance", action="store_true", default=False)
    parser.add_argument("--k_mad", type=float, default=3.0)
    parser.add_argument("--tau_min", type=float, default=0.15)
    parser.add_argument("--depth_cluster_eps", type=float, default=1.5)
    parser.add_argument("--depth_cluster_min_pts", type=int, default=2)
    parser.add_argument("--d_neighbor", type=float, default=8.0)
    parser.add_argument("--coherence_thresh", type=float, default=3.0)

    parser.add_argument("--yaw_mode", choices=("doppler_pca", "pca_only"), default="doppler_pca")
    parser.add_argument("--yaw_min_points", type=int, default=5)
    parser.add_argument("--yaw_grad_eps", type=float, default=0.02)
    parser.add_argument("--yaw_cond_max", type=float, default=1e4)
    parser.add_argument("--yaw_speed_eps", type=float, default=0.15)

    parser.add_argument("--los_offset_ratio", type=float, default=0.18)
    parser.add_argument("--min_offset", type=float, default=0.2)
    parser.add_argument("--max_offset", type=float, default=1.8)
    parser.add_argument("--area_ref", type=float, default=5000.0)
    parser.add_argument("--flatten_ref_rcs", type=float, default=8.0)
    parser.add_argument("--ellipsoid_shape", choices=("ellipsoid", "circle"), default="ellipsoid")
    parser.add_argument("--depth_correction_enabled", action="store_true", default=True)
    parser.add_argument("--depth_correction_correct_center", action="store_true", default=True)
    parser.add_argument("--depth_correction_alpha", type=float, default=0.35)
    parser.add_argument("--depth_correction_delta_clip", type=float, default=1.8)
    parser.add_argument("--depth_correction_depth_gain", type=float, default=0.22)
    parser.add_argument("--depth_correction_size_std_ratio", type=float, default=0.10)
    parser.add_argument("--depth_correction_depth_scale_min", type=float, default=0.85)
    parser.add_argument("--depth_correction_depth_scale_max", type=float, default=1.35)

    parser.add_argument("--edge_ratio", type=float, default=0.35)
    parser.add_argument("--min_hits", type=int, default=8)
    parser.add_argument("--densify_enabled", action="store_true", default=True)
    parser.add_argument("--num_virtual", type=int, default=250)
    parser.add_argument("--adaptive_virtual_enabled", action="store_true", default=True)
    parser.add_argument("--virtual_per_real_ratio", type=float, default=12.0)
    parser.add_argument("--min_virtual_per_instance", type=int, default=24)
    parser.add_argument("--max_virtual_per_instance", type=int, default=250)
    parser.add_argument("--support_ref_points", type=int, default=8)
    parser.add_argument("--singular_target_scale", type=float, default=0.65)
    parser.add_argument("--low_support_radius_shrink", type=float, default=0.70)
    parser.add_argument("--singular_radius_shrink", type=float, default=0.82)

    parser.add_argument("--confidence_threshold", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=15)
    parser.add_argument(
        "--model_batch_size",
        type=int,
        default=1,
        help="Batch Mask2Former image inference to use more GPU memory; radar densification still runs per frame.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of DataLoader workers for image loading and augmentation.",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=0,
        help="Process only the first N frames for a smoke test; 0 processes the full info file.",
    )
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--vis_dir", default="vis_mced_vod")
    parser.add_argument("--vis_num", type=int, default=10)
    return parser


class DatasetVOD(torch.utils.data.Dataset):
    def __init__(self, info_path, predictor, data_root):
        self.sweeps = get_obj(info_path)
        self.input_format = predictor.input_format
        self.aug = predictor.aug
        self.data_root = data_root

    @torch.no_grad()
    def __getitem__(self, index):
        info = self.sweeps[index]
        img_name = info["image"]["image_idx"] + ".jpg"
        img_path = os.path.join(self.data_root, "image_2", img_name)
        original_image = cv2.imread(img_path)
        if self.input_format == "RGB":
            original_image = original_image[:, :, ::-1]
        height, width = original_image.shape[:2]
        image = self.aug.get_transform(original_image).apply_image(original_image)
        image = torch.as_tensor(image.astype("float32").transpose(2, 0, 1))
        inputs = {"image": image, "height": height, "width": width}
        return [info, inputs, original_image]

    def __len__(self):
        return len(self.sweeps)


def _compute_feature_anchors(inst_raw_points, Tr_velo_to_cam):
    """Return the nearest, median and farthest retained points of an instance,
    ordered by camera depth. Their radar fields are copied to the virtual points."""
    if len(inst_raw_points) == 0:
        return torch.zeros((0, inst_raw_points.shape[1]), device=inst_raw_points.device, dtype=inst_raw_points.dtype)
    if isinstance(Tr_velo_to_cam, np.ndarray):
        Tr = torch.from_numpy(Tr_velo_to_cam).to(inst_raw_points.device, dtype=inst_raw_points.dtype)
    else:
        Tr = Tr_velo_to_cam.to(inst_raw_points.device, dtype=inst_raw_points.dtype)
    xyz_h = torch.cat([
        inst_raw_points[:, :3],
        torch.ones((len(inst_raw_points), 1), device=inst_raw_points.device, dtype=inst_raw_points.dtype),
    ], dim=1)
    cam_depth = (xyz_h @ Tr.T)[:, 2]
    order = torch.argsort(cam_depth)
    sorted_points = inst_raw_points[order]
    if len(sorted_points) == 1:
        anchor_indices = [0, 0, 0]
    else:
        anchor_indices = [0, len(sorted_points) // 2, len(sorted_points) - 1]
    return sorted_points[anchor_indices]


def _inherit_anchor_features(virtual_xyz, anchor_points, depth_bucket_ids):
    """Copy (rcs, v_r, v_r_compensated, time) from one anchor to each virtual point.

    The bucket ids come from EllipsoidRayCaster._assign_depth_buckets, which splits
    the virtual points into terciles along the ellipsoid's longitudinal axis (not
    camera depth); bucket k takes the k-th anchor of _compute_feature_anchors.
    """
    if len(virtual_xyz) == 0:
        return torch.zeros((0, 4), device=anchor_points.device, dtype=anchor_points.dtype)
    if anchor_points is None or len(anchor_points) == 0:
        return torch.zeros((len(virtual_xyz), 4), device=virtual_xyz.device, dtype=virtual_xyz.dtype)
    if depth_bucket_ids is None or len(depth_bucket_ids) != len(virtual_xyz):
        depth_bucket_ids = torch.zeros((len(virtual_xyz),), device=virtual_xyz.device, dtype=torch.long)
    depth_bucket_ids = torch.clamp(depth_bucket_ids.long(), min=0, max=max(len(anchor_points) - 1, 0))
    selected = anchor_points[depth_bucket_ids]
    return torch.stack([selected[:, 3], selected[:, 4], selected[:, 5], selected[:, 6]], dim=1)


def _build_empty_instance_output_vod(raw_points):
    zero_labels = torch.zeros(
        (len(raw_points), 11),
        device=raw_points.device,
        dtype=raw_points.dtype,
    )
    virtual_points_output = torch.cat([raw_points, zero_labels], dim=1)
    real_points_output = torch.zeros((0, 18), device=raw_points.device, dtype=raw_points.dtype)
    clean_mask = torch.zeros(len(raw_points), dtype=torch.bool, device=raw_points.device)
    return {
        "virtual_points": virtual_points_output.cpu().numpy(),
        "real_points": real_points_output.cpu().numpy(),
        "clean_mask": clean_mask.cpu().numpy(),
        "foreground_indices": np.zeros((0,), dtype=np.int64),
        "filter_stats": {
            "total_points": int(raw_points.shape[0]),
            "spatial_filtered": 0,
            "frustum_filtered": 0,
            "depth_cluster_filtered": 0,
            "velocity_filtered": 0,
            "coherence_filtered": 0,
            "final_valid": 0,
            "skip_reason": "no_valid_instance_after_segmentation",
        },
        "instance_stats": [],
    }


def _build_filter_only_output_vod(raw_points, valid, labels, clean_mask, filter_stats):
    """Return only original radar points after filtering, without generated points."""
    foreground_mask = valid.sum(dim=1) > 0
    real_fg_points = raw_points[foreground_mask]
    rejected_raw_points = raw_points[~foreground_mask]

    if foreground_mask.any():
        real_fg_labels = labels.gather(
            0,
            torch.argmax(valid[foreground_mask].float(), dim=1)
            .reshape(-1, 1)
            .repeat(1, 11),
        )
        real_points_output = torch.cat([real_fg_points, real_fg_labels], dim=1)
    else:
        real_points_output = torch.zeros(
            (0, 18), device=raw_points.device, dtype=raw_points.dtype
        )

    if len(rejected_raw_points) > 0:
        rejected_labels = torch.zeros(
            (len(rejected_raw_points), 11),
            device=raw_points.device,
            dtype=raw_points.dtype,
        )
        virtual_points_output = torch.cat([rejected_raw_points, rejected_labels], dim=1)
    else:
        virtual_points_output = torch.zeros(
            (0, 18), device=raw_points.device, dtype=raw_points.dtype
        )

    filter_only_stats = dict(filter_stats)
    filter_only_stats["densification_enabled"] = False
    instance_stats = [{
        "method": "radar_filter_only",
        "n_input": int(len(raw_points)),
        "n_filtered_foreground": int(foreground_mask.sum().item()),
        "n_original_virtual": int((~foreground_mask).sum().item()),
        "n_generated": 0,
        "n_final": 0,
    }]
    return {
        "virtual_points": virtual_points_output.cpu().numpy(),
        "real_points": real_points_output.cpu().numpy(),
        "clean_mask": clean_mask.cpu().numpy(),
        "foreground_indices": torch.where(foreground_mask)[0].cpu().numpy(),
        "filter_stats": filter_only_stats,
        "instance_stats": instance_stats,
    }


def _target_virtual_count(n_real, base_num_virtual, adaptive_enabled,
                          ratio, min_per_inst, max_per_inst,
                          singular=False, singular_scale=0.65):
    if not adaptive_enabled:
        target = int(base_num_virtual)
    else:
        target = int(round(float(ratio) * int(n_real)))
    target = int(np.clip(target, int(min_per_inst), int(max_per_inst)))
    if singular:
        target = int(max(min_per_inst, round(target * float(singular_scale))))
    return max(1, target)


def _class_prior_from_label(class_label):
    if isinstance(class_label, torch.Tensor):
        class_label = int(class_label.item())
    cls = LABEL_TO_CLASS.get(int(class_label), "car")
    return cls, CLASS_PRIORS.get(cls, CLASS_PRIORS["car"])


def _prior_depth_from_box(box_2d, intrinsic, class_label):
    # Mask2Former instance inference returns all-zero boxes, so bw and bh clamp to
    # 1 px and this box-based prior is not informative in practice; the resulting
    # center shift in _apply_depth_correction is bounded by DEPTH_CORRECTION.DELTA_CLIP.
    _, prior = _class_prior_from_label(class_label)
    fx = max(float(intrinsic[0, 0]), 1.0)
    fy = max(float(intrinsic[1, 1]), 1.0)
    if isinstance(box_2d, torch.Tensor):
        x1, y1, x2, y2 = box_2d.detach().cpu().tolist()
    else:
        x1, y1, x2, y2 = [float(v) for v in box_2d]
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    d_h = fy * prior["H"] / bh
    d_w = fx * max(prior["W"], 0.5) / bw
    return float(0.6 * d_h + 0.4 * d_w)


def _inst_depth_mode(inst_raw, Tr_velo_to_cam):
    if isinstance(Tr_velo_to_cam, np.ndarray):
        Tr = torch.from_numpy(Tr_velo_to_cam).to(inst_raw.device, dtype=inst_raw.dtype)
    else:
        Tr = Tr_velo_to_cam.to(inst_raw.device, dtype=inst_raw.dtype)
    xyz_h = torch.cat([
        inst_raw[:, :3],
        torch.ones((len(inst_raw), 1), device=inst_raw.device, dtype=inst_raw.dtype),
    ], dim=1)
    pts_cam = xyz_h @ Tr.T
    depths = pts_cam[:, 2]
    depths = depths[depths > 0.1]
    if len(depths) == 0:
        return float(torch.linalg.norm(inst_raw[:, :2].mean(dim=0)).item()), 0.3
    med = float(torch.median(depths).item())
    mad = float(torch.median(torch.abs(depths - torch.median(depths))).item())
    sigma = max(1.4826 * mad, 0.12)
    return med, sigma


def _apply_depth_correction(ellipsoid, inst_raw, class_label, box_2d, intrinsic, Tr_velo_to_cam,
                            yaw_info, depth_correction_enabled, depth_correction_correct_center,
                            depth_correction_alpha, depth_correction_delta_clip,
                            depth_correction_depth_gain, depth_correction_size_std_ratio,
                            depth_correction_depth_scale_min, depth_correction_depth_scale_max):
    if not depth_correction_enabled:
        return ellipsoid, {"depth_correction_delta": 0.0, "depth_correction_scale": 1.0, "d_mode": None, "d_prior": None}

    _, prior = _class_prior_from_label(class_label)
    d_mode, depth_sigma = _inst_depth_mode(inst_raw, Tr_velo_to_cam)
    d_prior = _prior_depth_from_box(box_2d, intrinsic, class_label)
    delta_raw = float(depth_correction_alpha) * (d_prior - d_mode)
    delta = float(np.clip(delta_raw, -float(depth_correction_delta_clip), float(depth_correction_delta_clip)))

    support_scale = min(1.0, len(inst_raw) / 10.0)
    singular_scale = 0.75 if bool(yaw_info.get("singular", False)) else 1.0
    delta *= (0.35 + 0.65 * support_scale) * singular_scale

    applied_delta = delta if depth_correction_correct_center else 0.0
    if depth_correction_correct_center:
        los = ellipsoid["raw_center"] / torch.clamp(torch.linalg.norm(ellipsoid["raw_center"]), min=1e-4)
        ellipsoid["center"] = ellipsoid["center"] + los * applied_delta

    base_l = max(prior["L"], 0.6)
    depth_scale = 1.0 + float(depth_correction_depth_gain) * abs(delta) / base_l + float(depth_correction_size_std_ratio) * (prior["depth_std"] / base_l)
    depth_scale = float(np.clip(depth_scale, float(depth_correction_depth_scale_min), float(depth_correction_depth_scale_max)))
    ellipsoid["radii"] = ellipsoid["radii"].clone()
    ellipsoid["radii"][0] = ellipsoid["radii"][0] * depth_scale

    return ellipsoid, {
        "depth_correction_delta": float(applied_delta),
        "depth_correction_proposed_delta": float(delta),
        "depth_correction_scale": float(depth_scale),
        "d_mode": float(d_mode),
        "d_prior": float(d_prior),
        "depth_sigma": float(depth_sigma),
    }


@torch.no_grad()
def process_one_frame(info, predictor, data, filter_module, yaw_estimator, ellipsoid_builder,
                      densifier, conf, top_k, data_root=".", num_virtual=250,
                      visualizer=None, do_visualize=False,
                      densify_enabled=True,
                      adaptive_virtual_enabled=True,
                      virtual_per_real_ratio=12.0,
                      min_virtual_per_instance=24,
                      max_virtual_per_instance=250,
                      support_ref_points=8,
                      singular_target_scale=0.65,
                      low_support_radius_shrink=0.70,
                      singular_radius_shrink=0.82,
                      depth_correction_enabled=True,
                      depth_correction_correct_center=True,
                      depth_correction_alpha=0.35,
                      depth_correction_delta_clip=1.8,
                      depth_correction_depth_gain=0.22,
                      depth_correction_size_std_ratio=0.10,
                      depth_correction_depth_scale_min=0.85,
                      depth_correction_depth_scale_max=1.35,
                      seg_result=None):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    pts_name = info["point_cloud"]["lidar_idx"] + ".bin"
    pts_path = os.path.join(data_root, "velodyne", pts_name)
    lidar_points = read_file(pts_path)
    raw_points = to_tensor(lidar_points, device=device)

    Tr_velo_to_cam = info["calib"]["Tr_velo_to_cam"]
    P2 = info["calib"]["P2"]
    intrinsic = P2[:3, :3]

    result = [seg_result] if seg_result is not None else predictor.model(data[1:2])
    pred_label, score, pred_mask, pred_boxes = postprocess(result[0], top_k=top_k)
    valid_class = test_valid(pred_label, score, conf)
    if valid_class.sum() == 0:
        return _build_empty_instance_output_vod(raw_points)

    pred_label = pred_label[valid_class]
    score = score[valid_class]
    pred_mask = pred_mask[valid_class]
    pred_boxes = pred_boxes[valid_class]

    camera_id = torch.zeros(pred_mask.shape[0], 1, device=pred_mask.device)
    masks = torch.cat([pred_mask, camera_id], dim=1)

    one_hot_labels = torch.eye(10, device=pred_mask.device, dtype=torch.float32)
    transformed_labels = one_hot_labels[pred_label]
    labels = torch.cat([transformed_labels, score.unsqueeze(-1)], dim=1)

    projected = projectionV2(
        raw_points,
        to_batch_tensor([Tr_velo_to_cam], device=device),
        to_batch_tensor([intrinsic], device=device),
        H=H,
        W=W,
        device=device,
    )
    camera_ids = torch.zeros(1, projected.shape[1], 1, device=raw_points.device)
    projected = torch.cat([projected, camera_ids], dim=-1)
    points_xyc = projected.reshape(-1, 5)[:, [0, 1, 4]]

    valid, clean_mask, filter_stats = filter_module.filter(
        points_xyc, masks, raw_points, pred_boxes, pred_label,
        Tr_velo_to_cam, intrinsic, H, W
    )
    valid = valid * projected.reshape(-1, 5)[:, 3:4]
    masks_only = masks[:, :-1]
    foreground_mask = valid.sum(dim=1) > 0

    if not densify_enabled:
        return _build_filter_only_output_vod(
            raw_points, valid, labels, clean_mask, filter_stats
        )

    calib = {"Tr_velo_to_cam": Tr_velo_to_cam, "intrinsic": intrinsic}
    virtual_blocks = []
    instance_stats = []

    for inst_idx in range(masks_only.shape[0]):
        inst_mask = valid[:, inst_idx].bool()
        class_label = pred_label[inst_idx]
        inst_score = float(score[inst_idx].item())
        if not inst_mask.any():
            skipped_stats = {
                "method": "skipped",
                "yaw_mode": "view_invariant",
                "yaw_conf": 0.0,
                "singular_flag": True,
                "shape_type": "none",
                "flatten_coeff": 0.0,
                "ray_hit_rate": 0.0,
                "n_final": 0,
                "instance_score": inst_score,
            }
            instance_stats.append(skipped_stats)
            continue

        inst_raw = raw_points[inst_mask]
        vr_idx = 5 if filter_module.use_v_r_comp else 4
        yaw_info = yaw_estimator.estimate(
            inst_raw[:, :3],
            inst_raw[:, vr_idx],
            inst_raw[:, 3],
            class_label=class_label,
        )
        mask_2d = masks_only[inst_idx].reshape(W, H)
        target_virtual = _target_virtual_count(
            n_real=len(inst_raw),
            base_num_virtual=num_virtual,
            adaptive_enabled=adaptive_virtual_enabled,
            ratio=virtual_per_real_ratio,
            min_per_inst=min_virtual_per_instance,
            max_per_inst=max_virtual_per_instance,
            singular=bool(yaw_info.get("singular", False)),
            singular_scale=singular_target_scale,
        )
        ellipsoid = ellipsoid_builder.build(
            inst_raw[:, :3],
            yaw_info,
            mask_2d,
            class_label=class_label,
            rcs_values=inst_raw[:, 3],
        )
        ellipsoid, depth_correction_stats = _apply_depth_correction(
            ellipsoid=ellipsoid,
            inst_raw=inst_raw,
            class_label=class_label,
            box_2d=pred_boxes[inst_idx],
            intrinsic=intrinsic,
            Tr_velo_to_cam=Tr_velo_to_cam,
            yaw_info=yaw_info,
            depth_correction_enabled=depth_correction_enabled,
            depth_correction_correct_center=depth_correction_correct_center,
            depth_correction_alpha=depth_correction_alpha,
            depth_correction_delta_clip=depth_correction_delta_clip,
            depth_correction_depth_gain=depth_correction_depth_gain,
            depth_correction_size_std_ratio=depth_correction_size_std_ratio,
            depth_correction_depth_scale_min=depth_correction_depth_scale_min,
            depth_correction_depth_scale_max=depth_correction_depth_scale_max,
        )
        support_scale = min(1.0, len(inst_raw) / max(int(support_ref_points), 1))
        support_shrink = float(low_support_radius_shrink) + (1.0 - float(low_support_radius_shrink)) * support_scale
        singular_shrink = float(singular_radius_shrink) if yaw_info.get("singular", False) else 1.0
        ellipsoid_shrink = max(0.35, min(1.0, support_shrink * singular_shrink))
        ellipsoid["radii"] = ellipsoid["radii"].clone()
        ellipsoid["radii"][:2] = ellipsoid["radii"][:2] * ellipsoid_shrink

        anchors = _compute_feature_anchors(inst_raw, Tr_velo_to_cam)
        virtual_xyz, d_stats = densifier.densify(
            mask_2d,
            ellipsoid,
            calib,
            num_points=target_virtual,
            zbuffer=True,
        )
        virtual_feat = _inherit_anchor_features(
            virtual_xyz,
            anchors,
            d_stats.get("depth_bucket_ids"),
        )
        virtual_label = labels[inst_idx:inst_idx + 1].repeat(len(virtual_xyz), 1)
        if len(virtual_xyz) > 0:
            virtual_blocks.append(torch.cat([virtual_xyz, virtual_feat, virtual_label], dim=1))

        instance_stats.append({
            "method": "ellipsoid_ray_casting",
            "yaw_mode": yaw_info["mode"],
            "yaw_conf": float(yaw_info["confidence"]),
            "singular_flag": bool(yaw_info["singular"]),
            "shape_type": ellipsoid["shape_type"],
            "flatten_coeff": float(ellipsoid["flatten_front_coeff"]),
            "ray_hit_rate": float(d_stats["ray_hit_rate"]),
            "n_rays": int(d_stats.get("n_rays", 0)),
            "n_hits": int(d_stats.get("n_hits", 0)),
            "n_final": int(len(virtual_xyz)),
            "target_virtual": int(target_virtual),
            "virtual_per_real_ratio": float(virtual_per_real_ratio),
            "max_virtual_per_instance": int(max_virtual_per_instance),
            "depth_correction_depth_scale_max": float(depth_correction_depth_scale_max),
            "ellipsoid_shrink": float(ellipsoid_shrink),
            "depth_correction_delta": float(depth_correction_stats["depth_correction_delta"]),
            "depth_correction_scale": float(depth_correction_stats["depth_correction_scale"]),
            "d_mode": depth_correction_stats["d_mode"],
            "d_prior": depth_correction_stats["d_prior"],
            "instance_score": inst_score,
            "depth_bucket_counts": d_stats.get("depth_bucket_counts", {"near": 0, "mid": 0, "far": 0}),
        })

    if len(virtual_blocks) > 0:
        virtual_points_output = torch.cat(virtual_blocks, dim=0)
    else:
        virtual_points_output = torch.zeros((0, 18), device=raw_points.device, dtype=raw_points.dtype)

    # Output layout (18 columns: 7 radar fields + 10-d one-hot class + score):
    #   real_points:    measured points kept by an instance (retained points);
    #   virtual_points: generated virtual points, followed by the measured points
    #                   not kept by any instance (class columns set to zero).
    real_fg_points = raw_points[foreground_mask]
    rejected_raw_points = raw_points[~foreground_mask]
    if len(rejected_raw_points) > 0:
        rejected_labels = torch.zeros(
            (len(rejected_raw_points), 11),
            device=raw_points.device,
            dtype=raw_points.dtype,
        )
        rejected_as_virtual = torch.cat([rejected_raw_points, rejected_labels], dim=1)
        virtual_points_output = torch.cat([virtual_points_output, rejected_as_virtual], dim=0)

    if foreground_mask.any():
        real_fg_labels = labels.gather(
            0, torch.argmax(valid[foreground_mask].float(), dim=1).reshape(-1, 1).repeat(1, 11)
        )
        real_points_output = torch.cat([real_fg_points, real_fg_labels], dim=1)
    else:
        real_points_output = torch.zeros((0, 18), device=raw_points.device, dtype=raw_points.dtype)

    if do_visualize and visualizer is not None:
        frame_id = info["image"]["image_idx"]
        original_image = data[2]
        gt_boxes = None
        gt_names = None
        if "annos" in info:
            annos = info["annos"]
            if "gt_boxes_lidar" in annos:
                gt_boxes = annos["gt_boxes_lidar"]
                gt_names = annos["name"]
            elif "box3d_lidar" in annos:
                gt_boxes = annos["box3d_lidar"]
                gt_names = annos["name"]
        visualizer.plot_all(
            frame_id=frame_id,
            image=original_image,
            raw_points=raw_points,
            clean_mask=clean_mask,
            filter_stats=filter_stats,
            valid=valid,
            virtual_points=virtual_points_output,
            real_points=real_points_output,
            instance_stats=instance_stats,
            Tr_velo_to_cam=Tr_velo_to_cam,
            P2=P2,
            gt_boxes=gt_boxes,
            gt_names=gt_names,
            pred_masks=masks_only,
            image_color_space="rgb" if predictor.input_format == "RGB" else "bgr",
        )

    return {
        "virtual_points": virtual_points_output.cpu().numpy(),
        "real_points": real_points_output.cpu().numpy(),
        "clean_mask": clean_mask.cpu().numpy(),
        "foreground_indices": torch.where(foreground_mask)[0].cpu().numpy(),
        "filter_stats": filter_stats,
        "instance_stats": instance_stats,
    }


def simple_collate(batch_list):
    assert len(batch_list) == 1
    return batch_list[0]


def iter_model_batches(data_loader, predictor, model_batch_size):
    model_batch_size = max(1, int(model_batch_size))
    pending = []
    for data in data_loader:
        if len(data) == 0:
            continue
        pending.append(data)
        if len(pending) >= model_batch_size:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            results = predictor.model([item[1] for item in pending])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            model_elapsed = (time.perf_counter() - t0) / len(pending)
            for item, result in zip(pending, results):
                yield item, result, model_elapsed
            pending = []

    if pending:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = predictor.model([item[1] for item in pending])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        model_elapsed = (time.perf_counter() - t0) / len(pending)
        for item, result in zip(pending, results):
            yield item, result, model_elapsed


def main():
    args = get_parser().parse_args()
    if args.mced_config is not None:
        print(f"Loading config from: {args.mced_config}")
        args = apply_config(args, load_config(args.mced_config))
    args.model_batch_size = max(1, int(args.model_batch_size))
    args.num_workers = max(0, int(args.num_workers))

    print("=" * 60)
    print("MCED: measurement-constrained ellipsoidal densification (View-of-Delft)")
    print("=" * 60)
    print(f"  Filter: velocity_filter={not args.disable_velocity_filter}, cross_instance={not args.disable_cross_instance}")
    print(f"  Yaw: mode={args.yaw_mode}, min_pts={args.yaw_min_points}, grad_eps={args.yaw_grad_eps}, cond_max={args.yaw_cond_max}")
    print(f"  Ellipsoid: shape={args.ellipsoid_shape}, los_ratio={args.los_offset_ratio}, flatten_ref_rcs={args.flatten_ref_rcs}")
    print(f"  Depth correction: enabled={args.depth_correction_enabled}, correct_center={args.depth_correction_correct_center}, alpha={args.depth_correction_alpha}, clip={args.depth_correction_delta_clip}")
    print(f"  Densify: enabled={args.densify_enabled}, num_virtual={args.num_virtual}, edge_ratio={args.edge_ratio}, adaptive_virtual={args.adaptive_virtual_enabled}")
    print(f"  Runtime: model_batch_size={args.model_batch_size}, num_workers={args.num_workers}")
    print(f"  Output: {args.pts_save_path}")
    if args.visualize:
        print(f"  Vis: dir={args.vis_dir}, num={args.vis_num}")
    print("=" * 60)

    assoc_filter = AssociationFilter(
        k_mad=args.k_mad,
        tau_min=args.tau_min,
        use_velocity_filter=not args.disable_velocity_filter,
        use_v_r_comp=args.use_v_r_comp,
        use_cross_instance=not args.disable_cross_instance,
        d_neighbor=args.d_neighbor,
        coherence_thresh=args.coherence_thresh,
        use_frustum_filter=True,
        depth_cluster_eps=args.depth_cluster_eps,
        depth_cluster_min_pts=args.depth_cluster_min_pts,
    )
    yaw_estimator = DopplerYawEstimator(
        min_points=args.yaw_min_points,
        grad_eps=args.yaw_grad_eps,
        cond_max=args.yaw_cond_max,
        speed_eps=args.yaw_speed_eps,
        mode=args.yaw_mode,
    )
    ellipsoid_builder = InstanceEllipsoidBuilder(
        los_offset_ratio=args.los_offset_ratio,
        min_offset=args.min_offset,
        max_offset=args.max_offset,
        area_ref=args.area_ref,
        flatten_ref_rcs=args.flatten_ref_rcs,
        shape_mode=args.ellipsoid_shape,
    )
    densifier = EllipsoidRayCaster(
        edge_ratio=args.edge_ratio,
        min_hits=args.min_hits,
    )
    visualizer = MCEDVisualizer(save_dir=args.vis_dir) if args.visualize else None

    cfg = setup_cfg(args)
    from predictor import VisualizationDemo
    demo = VisualizationDemo(cfg)
    predictor = demo.predictor

    dataset = DatasetVOD(args.info_path, predictor, args.data_root)
    if args.max_frames > 0:
        dataset.sweeps = dataset.sweeps[:args.max_frames]

    data_loader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
        collate_fn=simple_collate,
        shuffle=False,
    )

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    os.makedirs(args.pts_save_path, exist_ok=True)
    total_frames = 0
    total_time = 0.0
    total_virtual = 0
    total_real = 0

    with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
        with torch.inference_mode():
            batched_iter = iter_model_batches(data_loader, predictor, args.model_batch_size)
            for idx, (data, seg_result, model_elapsed) in enumerate(tqdm(batched_iter, total=len(data_loader.dataset))):
                info = data[0]
                output_name = info["image"]["image_idx"] + ".pkl.npy"
                output_path = os.path.join(args.pts_save_path, output_name)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                result = process_one_frame(
                    info, predictor, data, assoc_filter, yaw_estimator, ellipsoid_builder, densifier,
                    args.confidence_threshold, args.top_k,
                    data_root=args.data_root, num_virtual=args.num_virtual,
                    visualizer=visualizer,
                    do_visualize=args.visualize and idx < args.vis_num,
                    densify_enabled=args.densify_enabled,
                    adaptive_virtual_enabled=args.adaptive_virtual_enabled,
                    virtual_per_real_ratio=args.virtual_per_real_ratio,
                    min_virtual_per_instance=args.min_virtual_per_instance,
                    max_virtual_per_instance=args.max_virtual_per_instance,
                    support_ref_points=args.support_ref_points,
                    singular_target_scale=args.singular_target_scale,
                    low_support_radius_shrink=args.low_support_radius_shrink,
                    singular_radius_shrink=args.singular_radius_shrink,
                    depth_correction_enabled=args.depth_correction_enabled,
                    depth_correction_correct_center=args.depth_correction_correct_center,
                    depth_correction_alpha=args.depth_correction_alpha,
                    depth_correction_delta_clip=args.depth_correction_delta_clip,
                    depth_correction_depth_gain=args.depth_correction_depth_gain,
                    depth_correction_size_std_ratio=args.depth_correction_size_std_ratio,
                    depth_correction_depth_scale_min=args.depth_correction_depth_scale_min,
                    depth_correction_depth_scale_max=args.depth_correction_depth_scale_max,
                    seg_result=seg_result,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = model_elapsed + (time.perf_counter() - t0)

                if result is not None:
                    np.save(output_path, {
                        "virtual_points": result["virtual_points"],
                        "real_points": result["real_points"],
                        "clean_mask": result["clean_mask"],
                    })
                    total_virtual += len(result["virtual_points"])
                    total_real += len(result["real_points"])
                else:
                    np.save(output_path, {
                        "virtual_points": np.zeros([0, 18]),
                        "real_points": np.zeros([0, 18]),
                        "clean_mask": np.zeros(0),
                    })

                total_frames += 1
                total_time += elapsed

    print("\n" + "=" * 60)
    print("Processing Complete!")
    print("=" * 60)
    print(f"Total frames: {total_frames}")
    if total_frames > 0:
        print(f"Average time: {total_time / total_frames * 1000:.2f} ms/frame")
        # virtual_points also holds the measured points not kept by any instance.
        print(f"Average virtual points: {total_virtual / total_frames:.0f}/frame")
        print(f"Average real foreground: {total_real / total_frames:.0f}/frame")
    print(f"Output saved to: {args.pts_save_path}")


if __name__ == "__main__":
    main()
