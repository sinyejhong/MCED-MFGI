"""
MCED radar-to-instance association and filtering.

Pipeline:
  1. Association: a radar point is associated with an instance when its image
     projection falls inside the instance mask.
  2. Geometric gate: class-specific height range in the radar frame, plus a
     camera-depth range derived from the 2D box. Mask2Former instance inference
     returns all-zero boxes, so the box-based depth range is very wide and, in
     practice, only the height range rejects points.
  3. Depth clustering: points are split at camera-depth gaps; the nearest
     cluster with enough points is kept.
  4. Velocity consistency: median/MAD test on the radial velocity per instance.
  5. Cross-instance check: small instances whose median velocity disagrees with
     all nearby instances lose their associations.
Rejected associations are removed; the points themselves stay in the output.
"""

import numpy as np
import torch

from .radar_feature_schema import get_feature_schema


class AssociationFilter:
    """Radar-to-instance association and filtering for MCED."""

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
        "car": {"L": 3.9, "W": 1.6, "H": 1.56},
        "truck": {"L": 3.9, "W": 1.6, "H": 1.56},
        "bus": {"L": 3.9, "W": 1.6, "H": 1.56},
        "train": {"L": 3.9, "W": 1.6, "H": 1.56},
        "person": {"L": 0.8, "W": 0.6, "H": 1.73},
        "rider": {"L": 1.76, "W": 0.6, "H": 1.73},
        "bicycle": {"L": 1.76, "W": 0.6, "H": 1.73},
        "motorcycle": {"L": 1.76, "W": 0.6, "H": 1.73},
    }

    # Conservative z ranges in lidar frame to reject obvious ghosts.
    CLASS_Z_RANGES = {
        "car": (-2.5, 1.8),
        "truck": (-2.8, 2.5),
        "bus": (-2.8, 2.8),
        "train": (-3.0, 3.0),
        "person": (-1.5, 2.8),
        "rider": (-1.5, 2.8),
        "bicycle": (-1.8, 2.2),
        "motorcycle": (-1.8, 2.4),
    }

    def __init__(self, k_mad=3.0, tau_min=0.15,
                 use_velocity_filter=True, use_v_r_comp=False,
                 use_cross_instance=True,
                 d_neighbor=8.0, coherence_thresh=3.0,
                 min_reliable_pts=3, velocity_mode="mad",
                 velocity_threshold=0.15,
                 use_frustum_filter=True,
                 depth_cluster_eps=1.5,
                 depth_cluster_min_pts=2,
                 feature_schema="vod"):
        self.k_mad = k_mad
        self.tau_min = tau_min
        self.use_velocity_filter = use_velocity_filter
        self.use_v_r_comp = use_v_r_comp
        self.use_cross_instance = use_cross_instance
        self.d_neighbor = d_neighbor
        self.coherence_thresh = coherence_thresh
        self.min_reliable_pts = min_reliable_pts
        self.velocity_mode = velocity_mode
        self.velocity_threshold = velocity_threshold
        self.use_frustum_filter = use_frustum_filter
        self.depth_cluster_eps = depth_cluster_eps
        self.depth_cluster_min_pts = depth_cluster_min_pts
        self.feature_schema = get_feature_schema(feature_schema)

    def get_velocity_idx(self):
        return self.feature_schema.get_velocity_idx(use_v_r_comp=self.use_v_r_comp)

    def _class_name(self, class_label):
        if isinstance(class_label, torch.Tensor):
            class_label = class_label.item()
        return self.LABEL_TO_CLASS.get(int(class_label), "car")

    def _class_prior(self, class_label):
        return self.CLASS_PRIORS.get(self._class_name(class_label), self.CLASS_PRIORS["car"])

    def _class_z_range(self, class_label):
        return self.CLASS_Z_RANGES.get(self._class_name(class_label), self.CLASS_Z_RANGES["car"])

    def _to_tensor(self, value, device):
        if isinstance(value, np.ndarray):
            return torch.from_numpy(value).float().to(device)
        return value.to(device=device, dtype=torch.float32)

    def _project_to_camera(self, raw_points, Tr_velo_to_cam):
        device = raw_points.device
        extrinsic = self._to_tensor(Tr_velo_to_cam, device)
        xyz_h = torch.cat([
            raw_points[:, :3],
            torch.ones((len(raw_points), 1), device=device, dtype=raw_points.dtype),
        ], dim=1)
        return xyz_h @ extrinsic.T

    def fixed_velocity_filter(self, raw_points, valid):
        v_r_idx = self.get_velocity_idx()
        v_r = raw_points[:, v_r_idx]

        point_instance_ids = torch.argmax(valid.float(), dim=1)
        point_instance_ids[valid.sum(dim=1) == 0] = -1

        clean_mask = torch.ones(raw_points.shape[0], dtype=torch.bool,
                                device=raw_points.device)
        velocity_stats = {
            "instance_medians": {},
            "instance_mads": {},
            "instance_thresholds": {},
            "filtered_counts": {},
            "instance_centroids": {},
            "instance_point_counts": {},
            "mode": "fixed",
        }

        for inst_id in torch.unique(point_instance_ids):
            if inst_id == -1:
                continue

            inst_id_val = inst_id.item()
            inst_mask = point_instance_ids == inst_id
            inst_vr = v_r[inst_mask]
            inst_pts = raw_points[inst_mask]

            velocity_stats["instance_point_counts"][inst_id_val] = len(inst_vr)
            velocity_stats["instance_centroids"][inst_id_val] = (
                inst_pts[:, :3].mean(dim=0).cpu().numpy()
            )

            if len(inst_vr) == 0:
                continue

            median_vr = torch.median(inst_vr)
            deviations = torch.abs(inst_vr - median_vr)
            velocity_ok = deviations < self.velocity_threshold

            velocity_stats["instance_medians"][inst_id_val] = median_vr.item()
            velocity_stats["instance_mads"][inst_id_val] = 0.0
            velocity_stats["instance_thresholds"][inst_id_val] = self.velocity_threshold
            velocity_stats["filtered_counts"][inst_id_val] = (~velocity_ok).sum().item()

            inst_indices = torch.where(inst_mask)[0]
            clean_mask[inst_indices] = velocity_ok

        return clean_mask, velocity_stats

    def spatial_constraint_filter(self, points_xyc, masks, H, W):
        seg_mask = masks[:, :-1].reshape(-1, W, H)
        camera_id = masks[:, -1]
        points_xyc = points_xyc.long()

        valid_bounds = ((points_xyc[:, 0] >= 0) & (points_xyc[:, 0] < W) &
                        (points_xyc[:, 1] >= 0) & (points_xyc[:, 1] < H))

        valid = torch.zeros(points_xyc.shape[0], masks.shape[0],
                            dtype=torch.bool, device=masks.device)

        if valid_bounds.any():
            valid_pts = points_xyc[valid_bounds]
            mask_check = seg_mask[:, valid_pts[:, 0], valid_pts[:, 1]]
            camera_check = (camera_id[:, None] == valid_pts[:, -1][None])
            valid[valid_bounds] = (mask_check * camera_check).bool().transpose(1, 0)

        return valid

    def _depth_bounds_from_box(self, box, class_label, intrinsic):
        prior = self._class_prior(class_label)
        fx = max(float(intrinsic[0, 0].item()), 1.0)
        fy = max(float(intrinsic[1, 1].item()), 1.0)

        if isinstance(box, torch.Tensor):
            x1, y1, x2, y2 = box.detach().cpu().tolist()
        else:
            x1, y1, x2, y2 = [float(v) for v in box]
        bbox_w = max(x2 - x1, 1.0)
        bbox_h = max(y2 - y1, 1.0)

        depth_estimates = [
            fy * prior["H"] / bbox_h,
            fx * max(prior["W"], 0.5) / bbox_w,
        ]
        depth_min = max(0.5, min(depth_estimates) * 0.35)
        depth_max = max(depth_estimates) * 3.0 + 2.0
        return depth_min, depth_max

    def frustum_filter(self, valid, raw_points, boxes, class_labels,
                       Tr_velo_to_cam, intrinsic):
        device = raw_points.device
        if boxes is None or len(class_labels) == 0:
            empty = {"per_instance": {}, "camera_in_front": 0}
            return valid, empty

        boxes_t = self._to_tensor(boxes, device)
        intrinsic_t = self._to_tensor(intrinsic, device)
        pts_cam = self._project_to_camera(raw_points, Tr_velo_to_cam)
        cam_depth = pts_cam[:, 2]
        filtered = valid.clone()
        per_instance = {}

        for inst_id in range(valid.shape[1]):
            point_mask = filtered[:, inst_id]
            if not point_mask.any():
                continue

            class_label = class_labels[inst_id]
            z_min, z_max = self._class_z_range(class_label)
            depth_min, depth_max = self._depth_bounds_from_box(
                boxes_t[inst_id], class_label, intrinsic_t
            )

            z_ok = ((raw_points[:, 2] >= z_min) & (raw_points[:, 2] <= z_max))
            depth_ok = ((cam_depth > 0.1) &
                        (cam_depth >= depth_min) &
                        (cam_depth <= depth_max))

            # Apply frustum constraints conservatively.
            z_keep = point_mask & z_ok
            depth_keep = point_mask & depth_ok

            if z_keep.any() and depth_keep.any():
                inst_keep = point_mask & z_ok & depth_ok
                if not inst_keep.any():
                    # If intersection is too strict, prefer the depth gate because
                    # background leakage is usually more harmful than z variance.
                    inst_keep = depth_keep
            elif depth_keep.any():
                inst_keep = depth_keep
            elif z_keep.any():
                inst_keep = z_keep
            else:
                # Never let frustum gating erase an instance completely.
                inst_keep = point_mask
            filtered[:, inst_id] = inst_keep

            kept_depths = cam_depth[inst_keep]
            per_instance[inst_id] = {
                "class_name": self._class_name(class_label),
                "z_range": (z_min, z_max),
                "depth_range": (depth_min, depth_max),
                "n_before": int(point_mask.sum().item()),
                "n_after": int(inst_keep.sum().item()),
                "kept_depth_min": float(kept_depths.min().item()) if len(kept_depths) > 0 else None,
                "kept_depth_max": float(kept_depths.max().item()) if len(kept_depths) > 0 else None,
            }

        return filtered, {
            "per_instance": per_instance,
            "camera_in_front": int((cam_depth > 0.1).sum().item()),
        }

    def depth_cluster_filter(self, valid, raw_points, Tr_velo_to_cam):
        cam_depth = self._project_to_camera(raw_points, Tr_velo_to_cam)[:, 2]
        filtered = valid.clone()
        cluster_stats = {}
        cluster_memberships = {}

        for inst_id in range(valid.shape[1]):
            point_indices = torch.where(filtered[:, inst_id])[0]
            if len(point_indices) <= 1:
                if len(point_indices) == 1:
                    single_mask = torch.zeros_like(filtered[:, inst_id])
                    single_mask[point_indices[0]] = True
                    cluster_stats[inst_id] = {
                        "n_clusters": 1,
                        "cluster_sizes": [1],
                        "selected_cluster_size": 1,
                        "selected_cluster_index": 0,
                        "selected_depth_range": (
                            float(cam_depth[point_indices[0]].item()),
                            float(cam_depth[point_indices[0]].item()),
                        ),
                    }
                    cluster_memberships[inst_id] = [single_mask]
                else:
                    cluster_memberships[inst_id] = []
                continue

            inst_depths = cam_depth[point_indices]
            sort_order = torch.argsort(inst_depths)
            sorted_indices = point_indices[sort_order]
            sorted_depths = inst_depths[sort_order]

            gaps = sorted_depths[1:] - sorted_depths[:-1]
            if not (gaps > self.depth_cluster_eps).any():
                keep_mask = torch.zeros_like(filtered[:, inst_id])
                keep_mask[point_indices] = True
                cluster_stats[inst_id] = {
                    "n_clusters": 1,
                    "cluster_sizes": [len(point_indices)],
                    "selected_cluster_size": len(point_indices),
                    "selected_cluster_index": 0,
                    "selected_depth_range": (
                        float(inst_depths.min().item()),
                        float(inst_depths.max().item()),
                    ),
                }
                cluster_memberships[inst_id] = [keep_mask]
                continue
            split_points = torch.where(gaps > self.depth_cluster_eps)[0] + 1
            clusters = torch.tensor_split(sorted_indices, split_points.cpu().tolist())
            clusters = [cluster for cluster in clusters if len(cluster) > 0]
            cluster_masks = []
            cluster_depth_ranges = []
            for cluster in clusters:
                cluster_mask = torch.zeros_like(filtered[:, inst_id])
                cluster_mask[cluster] = True
                cluster_masks.append(cluster_mask)
                cluster_depths = cam_depth[cluster]
                cluster_depth_ranges.append((
                    float(cluster_depths.min().item()),
                    float(cluster_depths.max().item()),
                ))

            eligible = [cluster for cluster in clusters if len(cluster) >= self.depth_cluster_min_pts]
            if eligible:
                selected = eligible[0]
                selected_cluster_index = next(
                    idx for idx, cluster in enumerate(clusters)
                    if torch.equal(cluster, selected)
                )
            else:
                selected = clusters[0]
                selected_cluster_index = 0

            keep_mask = torch.zeros_like(filtered[:, inst_id])
            keep_mask[selected] = True
            filtered[:, inst_id] = keep_mask

            selected_depths = cam_depth[selected]
            cluster_stats[inst_id] = {
                "n_clusters": len(clusters),
                "cluster_sizes": [len(cluster) for cluster in clusters],
                "cluster_depth_ranges": cluster_depth_ranges,
                "selected_cluster_size": len(selected),
                "selected_cluster_index": int(selected_cluster_index),
                "selected_depth_range": (
                    float(selected_depths.min().item()),
                    float(selected_depths.max().item()),
                ),
            }
            cluster_memberships[inst_id] = cluster_masks

        return filtered, cluster_stats, cluster_memberships

    def mad_velocity_filter(self, raw_points, valid):
        v_r_idx = self.get_velocity_idx()
        v_r = raw_points[:, v_r_idx]

        point_instance_ids = torch.argmax(valid.float(), dim=1)
        point_instance_ids[valid.sum(dim=1) == 0] = -1

        clean_mask = torch.ones(raw_points.shape[0], dtype=torch.bool,
                                device=raw_points.device)

        velocity_stats = {
            "instance_medians": {},
            "instance_mads": {},
            "instance_thresholds": {},
            "filtered_counts": {},
            "instance_centroids": {},
            "instance_point_counts": {},
            "mode": "mad",
        }

        for inst_id in torch.unique(point_instance_ids):
            if inst_id == -1:
                continue

            inst_id_val = inst_id.item()
            inst_mask = point_instance_ids == inst_id
            inst_vr = v_r[inst_mask]
            inst_pts = raw_points[inst_mask]

            velocity_stats["instance_point_counts"][inst_id_val] = len(inst_vr)
            velocity_stats["instance_centroids"][inst_id_val] = (
                inst_pts[:, :3].mean(dim=0).cpu().numpy()
            )

            if len(inst_vr) < 2:
                median_vr = inst_vr[0] if len(inst_vr) == 1 else torch.tensor(0.0, device=raw_points.device)
                velocity_stats["instance_medians"][inst_id_val] = median_vr.item()
                velocity_stats["instance_mads"][inst_id_val] = 0.0
                velocity_stats["instance_thresholds"][inst_id_val] = self.tau_min
                velocity_stats["filtered_counts"][inst_id_val] = 0
                continue

            median_vr = torch.median(inst_vr)
            deviations = torch.abs(inst_vr - median_vr)
            mad = torch.median(deviations)
            sigma_mad = 1.4826 * mad

            threshold = self.k_mad * sigma_mad
            threshold = torch.clamp(threshold, min=self.tau_min)

            velocity_ok = deviations < threshold

            velocity_stats["instance_medians"][inst_id_val] = median_vr.item()
            velocity_stats["instance_mads"][inst_id_val] = mad.item()
            velocity_stats["instance_thresholds"][inst_id_val] = threshold.item()
            velocity_stats["filtered_counts"][inst_id_val] = (~velocity_ok).sum().item()

            inst_indices = torch.where(inst_mask)[0]
            clean_mask[inst_indices] = velocity_ok

        return clean_mask, velocity_stats

    def cross_instance_coherence(self, raw_points, valid, clean_mask, velocity_stats):
        centroids = velocity_stats["instance_centroids"]
        medians = velocity_stats["instance_medians"]
        pt_counts = velocity_stats["instance_point_counts"]

        inst_ids = list(centroids.keys())
        coherence_info = {
            "suspicious_instances": [],
            "coherence_checks": {},
        }

        if len(inst_ids) < 2:
            return clean_mask, coherence_info

        all_medians = torch.tensor([medians[i] for i in inst_ids],
                                   device=raw_points.device)
        global_median_vr = torch.median(all_medians)
        global_mad = torch.median(torch.abs(all_medians - global_median_vr))
        global_sigma = max(1.4826 * global_mad.item(), self.tau_min)

        updated_mask = clean_mask.clone()
        point_instance_ids = torch.argmax(valid.float(), dim=1)
        point_instance_ids[valid.sum(dim=1) == 0] = -1

        for inst_id in inst_ids:
            if pt_counts[inst_id] >= self.min_reliable_pts:
                coherence_info["coherence_checks"][inst_id] = "reliable"
                continue

            centroid_i = np.array(centroids[inst_id])
            median_i = medians[inst_id]

            neighbors = []
            for other_id in inst_ids:
                if other_id == inst_id:
                    continue
                centroid_j = np.array(centroids[other_id])
                dist = np.linalg.norm(centroid_i - centroid_j)
                if dist < self.d_neighbor:
                    neighbors.append({
                        "id": other_id,
                        "dist": dist,
                        "median_vr": medians[other_id],
                    })

            if len(neighbors) == 0:
                coherence_info["coherence_checks"][inst_id] = "isolated"
                continue

            neighbor_medians = [n["median_vr"] for n in neighbors]
            vr_diffs = [abs(median_i - nm) for nm in neighbor_medians]
            min_diff = min(vr_diffs)

            coherence_info["coherence_checks"][inst_id] = {
                "neighbors": len(neighbors),
                "min_vr_diff": min_diff,
                "threshold": self.coherence_thresh * global_sigma,
            }

            if min_diff > self.coherence_thresh * global_sigma:
                coherence_info["suspicious_instances"].append(inst_id)
                inst_mask = point_instance_ids == inst_id
                updated_mask[inst_mask] = False

        return updated_mask, coherence_info

    def filter(self, points_xyc, masks, raw_points, boxes, class_labels,
               Tr_velo_to_cam, intrinsic, H, W):
        stats = {
            "total_points": raw_points.shape[0],
            "spatial_filtered": 0,
            "frustum_filtered": 0,
            "depth_cluster_filtered": 0,
            "velocity_filtered": 0,
            "coherence_filtered": 0,
        }

        valid = self.spatial_constraint_filter(points_xyc, masks, H, W)
        spatial_valid_count = (valid.sum(dim=1) > 0).sum().item()
        stats["spatial_filtered"] = stats["total_points"] - spatial_valid_count

        if self.use_frustum_filter:
            before_count = (valid.sum(dim=1) > 0).sum().item()
            valid, frustum_info = self.frustum_filter(
                valid, raw_points, boxes, class_labels, Tr_velo_to_cam, intrinsic
            )
            after_count = (valid.sum(dim=1) > 0).sum().item()
            stats["frustum_filtered"] = before_count - after_count
            stats["frustum_info"] = frustum_info

            before_count = after_count
            valid, depth_cluster_stats, depth_cluster_memberships = self.depth_cluster_filter(
                valid, raw_points, Tr_velo_to_cam
            )
            after_count = (valid.sum(dim=1) > 0).sum().item()
            stats["depth_cluster_filtered"] = before_count - after_count
            stats["depth_cluster_stats"] = depth_cluster_stats
            stats["depth_cluster_memberships"] = depth_cluster_memberships

        if self.use_velocity_filter:
            if self.velocity_mode == "fixed":
                clean_mask, velocity_stats = self.fixed_velocity_filter(
                    raw_points, valid
                )
            else:
                clean_mask, velocity_stats = self.mad_velocity_filter(raw_points, valid)
            stats["velocity_filtered"] = (~clean_mask).sum().item()
            stats["velocity_stats"] = velocity_stats

            if self.use_cross_instance and self.velocity_mode == "mad":
                pre_coherence_count = clean_mask.sum().item()
                clean_mask, coherence_info = self.cross_instance_coherence(
                    raw_points, valid, clean_mask, velocity_stats
                )
                stats["coherence_filtered"] = pre_coherence_count - clean_mask.sum().item()
                stats["coherence_info"] = coherence_info

            valid = valid * clean_mask.unsqueeze(1)
        else:
            clean_mask = torch.ones(raw_points.shape[0], dtype=torch.bool,
                                    device=raw_points.device)

        stats["final_valid"] = (valid.sum(dim=1) > 0).sum().item()
        return valid, clean_mask, stats
