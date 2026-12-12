"""
MCED instance ellipsoid construction.

The ellipsoid center starts at the mean of the retained points and is shifted
along the line of sight; the semi-axes start from the class size prior (L, W, H)
and are rescaled by the mask area; the orientation comes from the yaw estimate.
"""

import math
from typing import Dict

import torch


class InstanceEllipsoidBuilder:
    CLASS_PRIORS = {
        "car": (3.9, 1.6, 1.56),
        "truck": (4.8, 2.0, 2.0),
        "bus": (8.0, 2.4, 2.8),
        "train": (8.0, 2.6, 3.0),
        "person": (0.8, 0.6, 1.73),
        "rider": (1.76, 0.6, 1.73),
        "bicycle": (1.76, 0.6, 1.73),
        "motorcycle": (1.76, 0.6, 1.73),
    }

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

    def __init__(self, los_offset_ratio=0.18, min_offset=0.2, max_offset=1.8,
                 area_ref=5000.0, flatten_ref_rcs=8.0, flatten_gain=0.12,
                 flatten_mode="rcs", shape_mode="ellipsoid"):
        self.los_offset_ratio = float(los_offset_ratio)
        self.min_offset = float(min_offset)
        self.max_offset = float(max_offset)
        self.area_ref = float(area_ref)
        self.flatten_ref_rcs = float(flatten_ref_rcs)
        self.flatten_gain = float(flatten_gain)
        self.flatten_mode = str(flatten_mode).lower()
        self.shape_mode = str(shape_mode).lower()
        if self.shape_mode not in {"ellipsoid", "circle"}:
            raise ValueError(
                f"Unknown ellipsoid shape mode: {shape_mode}. Expected 'ellipsoid' or 'circle'."
            )

    def _class_prior(self, class_label):
        if isinstance(class_label, torch.Tensor):
            class_label = int(class_label.item())
        cls_name = self.LABEL_TO_CLASS.get(int(class_label), "car")
        return cls_name, self.CLASS_PRIORS.get(cls_name, self.CLASS_PRIORS["car"])

    def build(self, cluster_points: torch.Tensor, yaw_info: Dict[str, object],
              mask_2d: torch.Tensor, class_label, rcs_values: torch.Tensor = None,
              feature_values: torch.Tensor = None) -> Dict[str, object]:
        device = cluster_points.device
        dtype = cluster_points.dtype
        cls_name, (l0, w0, h0) = self._class_prior(class_label)

        p_raw = cluster_points.mean(dim=0)
        los = p_raw / torch.clamp(torch.linalg.norm(p_raw), min=1e-4)

        mask_area = float(mask_2d.sum().item())
        area_scale = max(0.7, min(math.sqrt(max(mask_area, 1.0) / self.area_ref), 1.8))
        yaw_conf = float(yaw_info.get("confidence", 0.0))
        offset = self.los_offset_ratio * max(l0, w0) * (0.8 + 0.4 * area_scale) * (0.8 + 0.4 * yaw_conf)
        offset = float(max(self.min_offset, min(offset, self.max_offset)))
        p_center = p_raw - los * offset

        yaw = float(yaw_info.get("yaw", 0.0))
        c = math.cos(yaw)
        s = math.sin(yaw)
        rot = torch.tensor(
            [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
            device=device,
            dtype=dtype,
        )

        radii = torch.tensor(
            [0.5 * l0 * area_scale, 0.5 * w0 * area_scale, 0.5 * h0],
            device=device,
            dtype=dtype,
        )
        if self.shape_mode == "circle":
            # Keep the BEV footprint area comparable to the ellipsoid while
            # removing its directional length/width prior.  Height remains
            # unchanged so the downstream 3D point layout stays compatible.
            bev_radius = torch.sqrt(radii[0] * radii[1])
            radii[0] = bev_radius
            radii[1] = bev_radius
        if feature_values is None:
            feature_values = rcs_values
        if self.flatten_mode == "none" or feature_values is None or len(feature_values) == 0:
            flatten = 0.0
        else:
            feature_mean = float(feature_values.mean().item())
            flatten = 1.0 / (1.0 + math.exp(-(feature_mean - self.flatten_ref_rcs) * self.flatten_gain))
            flatten = max(0.0, min(0.75, flatten * 0.75))

        return {
            "shape_type": "circle" if self.shape_mode == "circle" else "ellipsoid",
            "center": p_center,
            "raw_center": p_raw,
            "axes": rot,
            "radii": radii,
            "flatten_front_coeff": float(flatten),
            "orientation_mode": yaw_info.get("mode", "view_invariant"),
            "yaw": yaw,
            "class_name": cls_name,
        }
