"""
MCED yaw estimation from radar measurements: weighted ridge regression of the
radial velocity on the lateral coordinate, with a PCA fallback.
"""

import math
from typing import Dict

import torch
from torch.cuda.amp import autocast


class DopplerYawEstimator:
    """Single-frame yaw solver with Doppler-first and PCA fallback."""

    def __init__(self, min_points=5, grad_eps=0.02,
                 cond_max=1e4, speed_eps=0.15, ridge=1e-4,
                 weight_mode="rcs", mode="doppler_pca"):
        self.min_points = int(min_points)
        self.grad_eps = float(grad_eps)
        self.cond_max = float(cond_max)
        self.speed_eps = float(speed_eps)
        self.ridge = float(ridge)
        self.weight_mode = str(weight_mode).lower()
        self.mode = str(mode).lower()
        if self.mode not in {"doppler_pca", "pca_only"}:
            raise ValueError(
                f"Unknown yaw mode: {mode}. Expected 'doppler_pca' or 'pca_only'."
            )

    def _pca_yaw(self, points_xyz: torch.Tensor) -> float:
        with autocast(enabled=False):
            xy = points_xyz[:, :2].to(dtype=torch.float32)
            finite_mask = torch.isfinite(xy).all(dim=1)
            xy = xy[finite_mask]
            if len(xy) < 2:
                return 0.0
            center = xy.mean(dim=0, keepdim=True)
            centered = xy - center
            cov = (centered.transpose(0, 1) @ centered).to(dtype=torch.float32) / max(len(xy) - 1, 1)
            eigvals, eigvecs = torch.linalg.eigh(cov)
            main = eigvecs[:, torch.argmax(eigvals)]
            return float(torch.atan2(main[1], main[0]).item())

    def _weighted_grad(self, points_xyz: torch.Tensor, vr: torch.Tensor,
                       feature_weights: torch.Tensor):
        # Keep solve path in float32 and disable autocast locally to avoid
        # fp16/fp32 mismatch in linalg ops.
        with autocast(enabled=False):
            points_xyz = points_xyz.to(dtype=torch.float32)
            vr = vr.to(dtype=torch.float32)
            feature_weights = feature_weights.to(dtype=torch.float32)

            # Use lateral y-axis as gradient axis in lidar frame.
            x = points_xyz[:, 1]
            if self.weight_mode == "uniform":
                w = torch.ones_like(x)
            else:
                r = torch.linalg.norm(points_xyz[:, :2], dim=1)
                w = torch.pow(10.0, feature_weights / 20.0) / (r + 1.0)
                w = torch.clamp(w, min=1e-3)

            finite_mask = torch.isfinite(x) & torch.isfinite(vr) & torch.isfinite(w)
            x = x[finite_mask]
            vr = vr[finite_mask]
            w = w[finite_mask]
            if len(x) < 2 or torch.var(x, unbiased=False) < 1e-8:
                return 0.0, float("inf")

            X = torch.stack([x, torch.ones_like(x)], dim=1).to(dtype=torch.float32)  # [N, 2]
            WX = X * w.unsqueeze(1)
            eye = torch.eye(2, device=X.device, dtype=torch.float32)
            XtWy = (X.transpose(0, 1) @ (w * vr)).to(dtype=torch.float32)
            base_XtWX = (X.transpose(0, 1) @ WX).to(dtype=torch.float32)

            beta = None
            cond = torch.tensor(float("inf"), device=X.device, dtype=torch.float32)
            for ridge in (self.ridge, 1e-3, 1e-2, 1e-1):
                XtWX = base_XtWX + torch.tensor(ridge, device=X.device, dtype=torch.float32) * eye
                if not torch.isfinite(XtWX).all() or not torch.isfinite(XtWy).all():
                    continue
                try:
                    cur_beta = torch.linalg.solve(XtWX, XtWy)
                    cur_cond = torch.linalg.cond(XtWX)
                except RuntimeError:
                    continue
                if torch.isfinite(cur_beta).all() and torch.isfinite(cur_cond):
                    beta = cur_beta
                    cond = cur_cond
                    break

            if beta is None:
                return 0.0, float("inf")

            grad = beta[0]
        return float(grad.item()), float(cond.item())

    def _doppler_to_yaw(self, centroid_xy: torch.Tensor, grad: float, vr_med: float):
        r = max(float(torch.linalg.norm(centroid_xy).item()), 1e-3)
        phi = math.atan2(float(centroid_xy[1].item()), float(centroid_xy[0].item()))
        # vr ~= v cos(alpha), grad ~= -(v/r) sin(alpha), alpha = phi - yaw
        alpha = math.atan2(-(grad * r), vr_med)
        yaw = phi - alpha
        return float(math.atan2(math.sin(yaw), math.cos(yaw)))

    def estimate(self, points_xyz: torch.Tensor, vr: torch.Tensor,
                 feature_weights: torch.Tensor, class_label=None) -> Dict[str, object]:
        points_xyz = points_xyz.to(dtype=torch.float32)
        vr = vr.to(dtype=torch.float32)
        feature_weights = feature_weights.to(dtype=torch.float32)

        if len(points_xyz) == 0:
            return {
                "yaw": 0.0,
                "confidence": 0.0,
                "mode": "view_invariant",
                "grad": 0.0,
                "singular": True,
                "condition": float("inf"),
            }

        # Optional mode (not used by the released configs): estimate the ellipsoid
        # direction exclusively from the spatial principal component.  In particular, do not mark a valid
        # PCA estimate as Doppler-singular, because downstream code uses that
        # flag to shrink the ellipsoid and virtual-point count.
        if self.mode == "pca_only":
            has_direction = len(points_xyz) >= 2
            return {
                "yaw": self._pca_yaw(points_xyz) if has_direction else 0.0,
                "confidence": 0.3 if has_direction else 0.05,
                "mode": "pca_only" if has_direction else "view_invariant",
                "grad": 0.0,
                "singular": not has_direction,
                "condition": float("inf"),
            }

        if len(points_xyz) < self.min_points:
            yaw = self._pca_yaw(points_xyz) if len(points_xyz) >= 2 else 0.0
            mode = "fallback_pca" if len(points_xyz) >= 2 else "view_invariant"
            return {
                "yaw": yaw,
                "confidence": 0.25 if mode == "fallback_pca" else 0.05,
                "mode": mode,
                "grad": 0.0,
                "singular": True,
                "condition": float("inf"),
            }

        finite_vr = vr[torch.isfinite(vr)]
        vr_med = float(torch.median(finite_vr).item()) if len(finite_vr) > 0 else 0.0
        grad, cond = self._weighted_grad(points_xyz, vr, feature_weights)
        singular = (
            abs(grad) < self.grad_eps or
            abs(vr_med) < self.speed_eps or
            not math.isfinite(cond) or
            cond > self.cond_max
        )

        if singular:
            yaw = self._pca_yaw(points_xyz)
            conf = 0.3 if len(points_xyz) >= 2 else 0.05
            mode = "fallback_pca" if len(points_xyz) >= 2 else "view_invariant"
            return {
                "yaw": yaw,
                "confidence": conf,
                "mode": mode,
                "grad": grad,
                "singular": True,
                "condition": cond,
            }

        yaw = self._doppler_to_yaw(points_xyz[:, :2].mean(dim=0), grad, vr_med)
        n_conf = min(float(len(points_xyz)) / 20.0, 1.0)
        g_conf = min(abs(grad) / max(self.grad_eps * 2.0, 1e-6), 1.0)
        c_conf = max(0.0, min((self.cond_max - cond) / self.cond_max, 1.0))
        confidence = 0.2 + 0.8 * (0.45 * n_conf + 0.35 * g_conf + 0.20 * c_conf)

        return {
            "yaw": yaw,
            "confidence": float(confidence),
            "mode": "doppler_gradient",
            "grad": grad,
            "singular": False,
            "condition": cond,
        }
