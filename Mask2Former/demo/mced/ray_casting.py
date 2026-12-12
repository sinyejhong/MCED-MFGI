"""
MCED ellipsoid-constrained ray casting: camera rays through sampled mask pixels
are intersected with the instance ellipsoid to place the virtual points.
"""

from typing import Dict, Tuple

import numpy as np
import torch


class EllipsoidRayCaster:
    def __init__(self, edge_ratio=0.35, min_hits=8):
        self.edge_ratio = float(edge_ratio)
        self.min_hits = int(min_hits)

    def _to_tensor(self, value, device, dtype=torch.float32):
        if isinstance(value, np.ndarray):
            return torch.from_numpy(value).to(device=device, dtype=dtype)
        return value.to(device=device, dtype=dtype)

    def _split_mask(self, mask_2d: torch.Tensor):
        if mask_2d.dim() == 1:
            raise ValueError("mask_2d must be [W, H].")
        m = mask_2d > 0
        if not m.any():
            return m, m
        left = torch.roll(m, shifts=1, dims=0)
        right = torch.roll(m, shifts=-1, dims=0)
        up = torch.roll(m, shifts=1, dims=1)
        down = torch.roll(m, shifts=-1, dims=1)
        interior = m & left & right & up & down
        edge = m & (~interior)
        center = interior if interior.any() else m
        return center, edge

    def _sample_pixels(self, mask_2d: torch.Tensor, num_points: int) -> torch.Tensor:
        center, edge = self._split_mask(mask_2d)
        center_idx = center.nonzero()
        edge_idx = edge.nonzero()
        full_idx = (mask_2d > 0).nonzero()
        if len(full_idx) == 0:
            return torch.zeros(0, 2, device=mask_2d.device, dtype=torch.long)

        n_edge = min(int(round(num_points * self.edge_ratio)), num_points)
        n_center = num_points - n_edge

        def choose(idx, n):
            if n <= 0 or len(idx) == 0:
                return torch.zeros(0, 2, device=mask_2d.device, dtype=torch.long)
            if len(idx) >= n:
                sel = torch.randperm(len(idx), device=mask_2d.device)[:n]
            else:
                sel = torch.randint(0, len(idx), (n,), device=mask_2d.device)
            return idx[sel]

        pix_center = choose(center_idx, n_center)
        pix_edge = choose(edge_idx, n_edge)
        pixels = torch.cat([pix_center, pix_edge], dim=0)
        if len(pixels) < num_points:
            extra = choose(full_idx, num_points - len(pixels))
            pixels = torch.cat([pixels, extra], dim=0)
        return pixels

    def _intersect_ellipsoid(self, origins_local: torch.Tensor, dirs_local: torch.Tensor,
                             radii: torch.Tensor):
        inv_r2 = 1.0 / torch.clamp(radii, min=1e-4).pow(2)
        a = (dirs_local.pow(2) * inv_r2.unsqueeze(0)).sum(dim=1)
        b = 2.0 * (origins_local * dirs_local * inv_r2.unsqueeze(0)).sum(dim=1)
        c = (origins_local.pow(2) * inv_r2.unsqueeze(0)).sum(dim=1) - 1.0
        disc = b.pow(2) - 4.0 * a * c
        valid = disc > 0
        t = torch.full_like(a, float("inf"))
        if valid.any():
            sqrt_disc = torch.sqrt(torch.clamp(disc[valid], min=0.0))
            a_v = a[valid]
            t1 = (-b[valid] - sqrt_disc) / (2.0 * a_v + 1e-8)
            t2 = (-b[valid] + sqrt_disc) / (2.0 * a_v + 1e-8)
            t_candidate = torch.where(t1 > 1e-4, t1, t2)
            t[valid] = t_candidate
        hit = torch.isfinite(t) & (t > 1e-4)
        return t, hit

    def _dedupe_zbuffer(self, pixels: torch.Tensor, t: torch.Tensor, points: torch.Tensor):
        if len(pixels) == 0:
            return points
        H = int(pixels[:, 1].max().item()) + 1
        linear = pixels[:, 0] * H + pixels[:, 1]
        keep = {}
        for idx in range(len(linear)):
            key = int(linear[idx].item())
            t_val = float(t[idx].item())
            if (key not in keep) or (t_val < keep[key][0]):
                keep[key] = (t_val, idx)
        keep_idx = torch.tensor(
            [v[1] for v in keep.values()],
            device=points.device,
            dtype=torch.long,
        )
        return points[keep_idx]

    def _local_resample(self, hit_points: torch.Tensor, ellipsoid: Dict[str, object],
                        n_extra: int) -> torch.Tensor:
        if n_extra <= 0 or len(hit_points) == 0:
            return torch.zeros(0, 3, device=hit_points.device, dtype=hit_points.dtype)
        device = hit_points.device
        dtype = hit_points.dtype
        center = ellipsoid["center"].to(device=device, dtype=dtype)
        axes = ellipsoid["axes"].to(device=device, dtype=dtype)
        radii = ellipsoid["radii"].to(device=device, dtype=dtype)

        idx = torch.randint(0, len(hit_points), (n_extra,), device=device)
        base = hit_points[idx]
        local = (base - center) @ axes
        noise = torch.randn_like(local) * (0.04 * radii.unsqueeze(0))
        local = local + noise
        norm = torch.sqrt(torch.clamp((local / (radii.unsqueeze(0) + 1e-4)).pow(2).sum(dim=1), min=1e-6))
        local = local / norm.unsqueeze(1)
        return center + (local * radii.unsqueeze(0)) @ axes.transpose(0, 1)

    def _assign_depth_buckets(self, points: torch.Tensor, ellipsoid: Dict[str, object]):
        # Despite the name, the buckets are terciles of the coordinate along the
        # ellipsoid's longitudinal axis (axes[:, 0]), not of camera depth.
        if len(points) == 0:
            empty_ids = torch.zeros((0,), device=points.device, dtype=torch.long)
            empty_bounds = torch.zeros((0,), device=points.device, dtype=points.dtype)
            return empty_ids, empty_bounds
        center = ellipsoid["center"].to(device=points.device, dtype=points.dtype)
        axes = ellipsoid["axes"].to(device=points.device, dtype=points.dtype)
        local_depth = ((points - center.unsqueeze(0)) @ axes)[:, 0]
        order = torch.argsort(local_depth)
        bucket_ids = torch.zeros(len(points), device=points.device, dtype=torch.long)
        if len(points) >= 3:
            splits = np.array_split(np.arange(len(points)), 3)
        else:
            splits = [np.array([idx], dtype=np.int64) for idx in range(len(points))]
        bounds = []
        for bucket_id, split in enumerate(splits):
            if len(split) == 0:
                continue
            split_idx = order[torch.as_tensor(split, device=points.device, dtype=torch.long)]
            bucket_ids[split_idx] = bucket_id
            bounds.append(float(local_depth[split_idx[-1]].item()))
        while len(bounds) < 3:
            bounds.append(bounds[-1] if bounds else 0.0)
        return bucket_ids, torch.tensor(bounds[:3], device=points.device, dtype=points.dtype)

    def densify(self, mask_2d: torch.Tensor, ellipsoid: Dict[str, object], calib: Dict[str, object],
               num_points=250, zbuffer=True) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = mask_2d.device
        dtype = torch.float32
        pixels = self._sample_pixels(mask_2d, num_points)
        if len(pixels) == 0:
            stats = {"ray_hit_rate": 0.0, "n_rays": 0, "n_hits": 0}
            stats["depth_bucket_ids"] = torch.zeros((0,), device=device, dtype=torch.long)
            return (torch.zeros(0, 3, device=device, dtype=torch.float32), stats)

        intrinsic = self._to_tensor(calib["intrinsic"], device, torch.float32)
        Tr = self._to_tensor(calib["Tr_velo_to_cam"], device, torch.float32)
        R = Tr[:3, :3]
        t = Tr[:3, 3]
        inv_intrinsic = torch.inverse(intrinsic)

        uv1 = torch.cat(
            [pixels.float(), torch.ones(len(pixels), 1, device=device)],
            dim=1,
        )
        dirs_cam = uv1 @ inv_intrinsic.transpose(0, 1)
        dirs_cam = dirs_cam / torch.clamp(torch.linalg.norm(dirs_cam, dim=1, keepdim=True), min=1e-6)

        center_lidar = ellipsoid["center"].to(device=device, dtype=torch.float32)
        axes_lidar = ellipsoid["axes"].to(device=device, dtype=torch.float32)
        radii = ellipsoid["radii"].to(device=device, dtype=torch.float32)
        center_cam = R @ center_lidar + t
        axes_cam = R @ axes_lidar
        flatten = float(ellipsoid.get("flatten_front_coeff", 0.0))

        origins_cam = torch.zeros(len(dirs_cam), 3, device=device, dtype=torch.float32)
        origins_local = (origins_cam - center_cam.unsqueeze(0)) @ axes_cam
        dirs_local = dirs_cam @ axes_cam

        t_hit, hit_mask = self._intersect_ellipsoid(origins_local, dirs_local, radii)
        if not hit_mask.any():
            stats = {"ray_hit_rate": 0.0, "n_rays": int(len(pixels)), "n_hits": 0}
            stats["depth_bucket_ids"] = torch.zeros((0,), device=device, dtype=torch.long)
            return (torch.zeros(0, 3, device=device, dtype=torch.float32), stats)

        hit_pixels = pixels[hit_mask]
        hit_t = t_hit[hit_mask]
        hit_cam = dirs_cam[hit_mask] * hit_t.unsqueeze(1)
        hit_local = origins_local[hit_mask] + dirs_local[hit_mask] * hit_t.unsqueeze(1)

        if flatten > 0.0:
            front_mask = hit_local[:, 0] < 0
            hit_local[front_mask, 0] = hit_local[front_mask, 0] * (1.0 - flatten)
            hit_cam = center_cam.unsqueeze(0) + hit_local @ axes_cam.transpose(0, 1)

        inv_R = torch.inverse(R)
        hit_lidar = (hit_cam - t.unsqueeze(0)) @ inv_R.transpose(0, 1)
        if zbuffer:
            hit_lidar = self._dedupe_zbuffer(hit_pixels, hit_t, hit_lidar)

        hit_count = int(len(hit_lidar))
        if hit_count < max(self.min_hits, num_points):
            extra = self._local_resample(hit_lidar, ellipsoid, num_points - hit_count)
            hit_lidar = torch.cat([hit_lidar, extra], dim=0)

        if len(hit_lidar) > num_points:
            keep = torch.randperm(len(hit_lidar), device=device)[:num_points]
            hit_lidar = hit_lidar[keep]

        depth_bucket_ids, _ = self._assign_depth_buckets(hit_lidar, ellipsoid)
        stats = {
            "ray_hit_rate": float(hit_count / max(len(pixels), 1)),
            "n_rays": int(len(pixels)),
            "n_hits": int(hit_count),
            "depth_bucket_ids": depth_bucket_ids,
            "depth_bucket_counts": {
                "near": int((depth_bucket_ids == 0).sum().item()),
                "mid": int((depth_bucket_ids == 1).sum().item()),
                "far": int((depth_bucket_ids == 2).sum().item()),
            },
        }
        return hit_lidar.to(dtype=dtype), stats
