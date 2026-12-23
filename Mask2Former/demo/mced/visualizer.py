"""
Diagnostic figures for MCED (enabled by --visualize or VISUALIZATION.ENABLED; not used by the detector).
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from .radar_feature_schema import get_feature_schema


class MCEDVisualizer:
    """Writes diagnostic figures for the first frames of an MCED run."""

    def __init__(self, save_dir="vis_mced_vod",
                 pc_range=(0, -25.6, -3, 51.2, 25.6, 2),
                 figsize=(16, 12), dpi=150,
                 feature_schema="vod"):
        self.save_dir = save_dir
        self.pc_range = pc_range
        self.figsize = figsize
        self.dpi = dpi
        self.feature_schema = get_feature_schema(feature_schema)
        os.makedirs(save_dir, exist_ok=True)
        self.gt_class_colors = {
            "Car": "#00FF00",
            "Pedestrian": "#FF00FF",
            "Cyclist": "#00FFFF",
        }
        self.valid_gt_classes = ["Car", "Pedestrian", "Cyclist"]

    def _savefig_jpg(self, path, **kwargs):
        plt.savefig(
            path,
            format="jpg",
            pil_kwargs={"quality": 100, "subsampling": 0},
            **kwargs,
        )

    def _to_numpy(self, value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return value

    def _extract_xyz(self, points):
        points = self._to_numpy(points)
        if points is None:
            return np.zeros((0, 3), dtype=np.float32)
        if len(points) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError(f"Expected point array with shape [N, >=3], got {points.shape}")
        return points[:, :3]

    def _split_virtual_points_for_vis(self, virtual_points):
        virtual_points = self._to_numpy(virtual_points)
        if virtual_points is None or len(virtual_points) == 0:
            empty = np.zeros((0, 3), dtype=np.float32)
            return empty, empty, empty
        if virtual_points.ndim != 2 or virtual_points.shape[1] < 3:
            raise ValueError(
                f"Expected virtual point array with shape [N, >=3], got {virtual_points.shape}"
            )

        all_virtual_xyz = virtual_points[:, :3]
        semantic_start = self.feature_schema.semantic_start_idx
        semantic_end = semantic_start + self.feature_schema.semantic_dim
        if virtual_points.shape[1] < semantic_end:
            empty = np.zeros((0, 3), dtype=all_virtual_xyz.dtype)
            return all_virtual_xyz, empty, all_virtual_xyz

        semantic_block = virtual_points[:, semantic_start:semantic_end]
        rejected_mask = np.all(np.isclose(semantic_block, 0.0), axis=1)
        generated_virtual_xyz = all_virtual_xyz[~rejected_mask]
        rejected_raw_xyz = all_virtual_xyz[rejected_mask]
        return generated_virtual_xyz, rejected_raw_xyz, all_virtual_xyz

    def _prepare_image_for_display(self, image, color_space="rgb"):
        image = self._to_numpy(image)
        if image.ndim == 3 and image.shape[0] in (1, 3) and image.shape[-1] not in (1, 3):
            image = image.transpose(1, 2, 0)
        if image.ndim == 3 and image.shape[2] == 1:
            image = np.repeat(image, 3, axis=2)
        if image.ndim == 3 and image.shape[2] >= 3 and str(color_space).lower() == "bgr":
            image = image[:, :, :3][:, :, ::-1]
        elif image.ndim == 3 and image.shape[2] >= 3:
            image = image[:, :, :3]

        if image.dtype != np.uint8:
            image = image.astype(np.float32)
            if image.size > 0 and image.max() <= 1.0:
                image = image * 255.0
            image = np.clip(image, 0, 255).astype(np.uint8)
        return image

    def _prepare_bev(self, ax, title="BEV"):
        ax.set_xlim(self.pc_range[4], self.pc_range[1])
        ax.set_ylim(self.pc_range[0], self.pc_range[3])
        ax.set_xlabel("Y (m)")
        ax.set_ylabel("X (m)")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)

    def _draw_gt_boxes(self, ax, gt_boxes, gt_names):
        if gt_boxes is None or gt_names is None:
            return
        for box, name in zip(gt_boxes, gt_names):
            if name not in self.valid_gt_classes:
                continue
            x, y, _, l, w, _, yaw = box
            color = self.gt_class_colors.get(name, "#FFFFFF")
            cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
            half_l, half_w = l / 2, w / 2
            corners = np.array([
                [-half_l, -half_w], [half_l, -half_w],
                [half_l, half_w], [-half_l, half_w],
            ])
            rot = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]])
            corners = corners @ rot.T
            corners[:, 0] += x
            corners[:, 1] += y
            corners_closed = np.vstack([corners, corners[0]])
            ax.plot(corners_closed[:, 1], corners_closed[:, 0], color=color, linewidth=2)

    def _project_to_image(self, points_3d, Tr_velo_to_cam, P2, img_h, img_w):
        if isinstance(points_3d, torch.Tensor):
            points_3d = points_3d.detach().cpu().numpy()
        if len(points_3d) == 0:
            return np.zeros((0, 2))
        xyz = points_3d[:, :3]
        pts_h = np.hstack((xyz, np.ones((xyz.shape[0], 1))))
        pts_cam_h = pts_h @ Tr_velo_to_cam.T
        pts_cam = pts_cam_h[:, :3]
        mask_front = pts_cam[:, 2] > 0.1
        if mask_front.sum() == 0:
            return np.zeros((0, 2))
        intrinsic = P2[:3, :3] if P2.shape[1] == 4 else P2
        pts_2d_h = pts_cam[mask_front] @ intrinsic.T
        pts_2d = pts_2d_h[:, :2] / pts_2d_h[:, 2:3]
        mask_in = ((pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < img_w) &
                   (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < img_h))
        return pts_2d[mask_in]

    def _mode_counts(self, instance_stats):
        mode_counts = {}
        for row in instance_stats:
            mode = row.get("yaw_mode", "unknown")
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
        return mode_counts

    def _overlay_instance_masks(self, image, pred_masks, alpha=0.30):
        if pred_masks is None:
            return image
        masks = self._to_numpy(pred_masks)
        if masks is None or len(masks) == 0:
            return image

        img = image.astype(np.float32).copy()
        img_h, img_w = img.shape[:2]
        color_map = plt.get_cmap("tab20")

        for idx in range(len(masks)):
            m = masks[idx]
            if m.ndim == 1:
                if m.size != img_w * img_h:
                    continue
                # Stored as [W, H] in pipeline; transpose back to [H, W] for image overlay.
                m = m.reshape(img_w, img_h).T
            elif m.ndim == 2 and m.shape == (img_w, img_h):
                m = m.T
            elif m.ndim == 2 and m.shape != (img_h, img_w):
                continue

            mask = m > 0.5
            if not np.any(mask):
                continue
            color = np.array(color_map(idx % 20)[:3], dtype=np.float32) * 255.0
            img[mask] = img[mask] * (1.0 - alpha) + color * alpha

        return np.clip(img, 0, 255).astype(np.uint8)

    def plot_0_original_bev(self, raw_points, frame_id, gt_boxes=None, gt_names=None, save=True):
        fig, ax = plt.subplots(1, 1, figsize=(10, 8), dpi=self.dpi)
        raw_points = self._to_numpy(raw_points)
        x = raw_points[:, 0]
        y = raw_points[:, 1]
        color_feature = raw_points[:, self.feature_schema.power_or_confidence_idx]
        scatter = ax.scatter(y, x, c=color_feature, cmap="viridis", s=20, alpha=0.8)
        plt.colorbar(scatter, ax=ax, label=self.feature_schema.display_feature_name)
        self._draw_gt_boxes(ax, gt_boxes, gt_names)
        self._prepare_bev(ax, f"0. Original Radar (N={len(x)})")
        if save:
            self._savefig_jpg(f"{self.save_dir}/{frame_id}_0_original_bev.jpg",
                              bbox_inches="tight", dpi=self.dpi)
        plt.close()

    def plot_1_filter_bev(self, raw_points, valid, clean_mask, filter_stats, frame_id,
                       gt_boxes=None, gt_names=None, save=True):
        fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=self.dpi)
        raw_points = self._to_numpy(raw_points)
        valid = self._to_numpy(valid)
        clean_mask = self._to_numpy(clean_mask)
        x = raw_points[:, 0]
        y = raw_points[:, 1]
        v_r = raw_points[:, self.feature_schema.velocity_idx]
        final_valid = valid.sum(axis=1) > 0
        spatial_only = clean_mask & (~final_valid)

        sc = axes[0].scatter(y, x, c=v_r, cmap="coolwarm", s=20, alpha=0.8)
        plt.colorbar(sc, ax=axes[0], label="v_r (m/s)")
        self._draw_gt_boxes(axes[0], gt_boxes, gt_names)
        self._prepare_bev(axes[0], f"1. Before association filtering (N={len(x)})")

        axes[1].scatter(y[~clean_mask], x[~clean_mask], c="red", s=22, alpha=0.6,
                        label=f"Velocity filtered ({(~clean_mask).sum()})")
        axes[1].scatter(y[spatial_only], x[spatial_only], c="lightgray", s=10, alpha=0.4,
                        label=f"Spatial rejected ({spatial_only.sum()})")
        axes[1].scatter(y[final_valid], x[final_valid], c="green", s=16, alpha=0.8,
                        label=f"Final kept ({final_valid.sum()})")
        axes[1].legend(loc="upper right")
        self._draw_gt_boxes(axes[1], gt_boxes, gt_names)
        self._prepare_bev(axes[1], f"1. After association filtering (Final kept={final_valid.sum()})")
        text = (
            f"Total: {filter_stats.get('total_points', 0)}\n"
            f"Spatial filtered: {filter_stats.get('spatial_filtered', 0)}\n"
            f"Velocity filtered: {filter_stats.get('velocity_filtered', 0)}\n"
            f"Final valid: {filter_stats.get('final_valid', 0)}"
        )
        axes[1].text(
            0.02, 0.98, text, transform=axes[1].transAxes, fontsize=8,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

        plt.tight_layout()
        if save:
            self._savefig_jpg(f"{self.save_dir}/{frame_id}_1_filter_bev.jpg",
                              bbox_inches="tight", dpi=self.dpi)
        plt.close()

    def plot_2_ray_casting_bev(self, raw_points, virtual_points, real_points,
                                 instance_stats, frame_id,
                                 gt_boxes=None, gt_names=None, save=True):
        fig, ax = plt.subplots(1, 1, figsize=(12, 10), dpi=self.dpi)
        raw_points = self._to_numpy(raw_points)
        generated_virtual_xyz, rejected_raw_xyz, _ = self._split_virtual_points_for_vis(
            virtual_points
        )
        real_points = self._extract_xyz(real_points)

        ax.scatter(raw_points[:, 1], raw_points[:, 0], c="gray", s=4, alpha=0.25,
                   label=f"All ({len(raw_points)})")
        if len(real_points) > 0:
            ax.scatter(real_points[:, 1], real_points[:, 0], c="deepskyblue", s=16,
                       alpha=0.7, label=f"Real FG ({len(real_points)})")
        if len(generated_virtual_xyz) > 0:
            ax.scatter(generated_virtual_xyz[:, 1], generated_virtual_xyz[:, 0], c="#ef4444", s=8,
                       alpha=0.45, label=f"Generated virtual ({len(generated_virtual_xyz)})")
        if len(rejected_raw_xyz) > 0:
            ax.scatter(rejected_raw_xyz[:, 1], rejected_raw_xyz[:, 0], c="#f59e0b", s=8,
                       alpha=0.35, label=f"Rejected raw in virtual ({len(rejected_raw_xyz)})")

        self._draw_gt_boxes(ax, gt_boxes, gt_names)
        self._prepare_bev(ax, f"2. Ellipsoid Ray Casting (Frame: {frame_id})")
        ax.legend(loc="upper right")
        plt.tight_layout()
        if save:
            self._savefig_jpg(f"{self.save_dir}/{frame_id}_2_ray_casting_bev.jpg",
                              bbox_inches="tight", dpi=self.dpi)
        plt.close()

        fig, ax = plt.subplots(1, 1, figsize=(12, 10), dpi=self.dpi)
        ax.scatter(raw_points[:, 1], raw_points[:, 0], c="gray", s=4, alpha=0.25,
                   label=f"All ({len(raw_points)})")
        if len(real_points) > 0:
            ax.scatter(real_points[:, 1], real_points[:, 0], c="deepskyblue", s=16,
                       alpha=0.7, label=f"Real FG ({len(real_points)})")
        if len(generated_virtual_xyz) > 0:
            ax.scatter(generated_virtual_xyz[:, 1], generated_virtual_xyz[:, 0], c="#ef4444", s=8,
                       alpha=0.45, label=f"Generated virtual ({len(generated_virtual_xyz)})")

        self._draw_gt_boxes(ax, gt_boxes, gt_names)
        self._prepare_bev(ax, f"2b. Generated Virtual Only (Frame: {frame_id})")
        ax.legend(loc="upper right")
        plt.tight_layout()
        if save:
            self._savefig_jpg(
                f"{self.save_dir}/{frame_id}_2b_ray_casting_bev_generated_only.jpg",
                bbox_inches="tight",
                dpi=self.dpi,
            )
        plt.close()

    def plot_3_image_projection(self, image, virtual_points, real_points,
                                Tr_velo_to_cam, P2, frame_id, pred_masks=None,
                                image_color_space="rgb",
                                save=True):
        fig, ax = plt.subplots(1, 1, figsize=(16, 10), dpi=self.dpi)
        image = self._prepare_image_for_display(image, color_space=image_color_space)
        image = self._overlay_instance_masks(image, pred_masks, alpha=0.28)
        generated_virtual_xyz, rejected_raw_xyz, _ = self._split_virtual_points_for_vis(virtual_points)
        real_points = self._extract_xyz(real_points)
        img_h, img_w = image.shape[:2]
        ax.imshow(image)

        if len(generated_virtual_xyz) > 0:
            vp_gen_2d = self._project_to_image(generated_virtual_xyz, Tr_velo_to_cam, P2, img_h, img_w)
            if len(vp_gen_2d) > 0:
                ax.scatter(vp_gen_2d[:, 0], vp_gen_2d[:, 1], c="#ef4444", s=8, alpha=0.50,
                           edgecolors="none", label=f"Generated virtual ({len(vp_gen_2d)})")

        if len(rejected_raw_xyz) > 0:
            vp_rej_2d = self._project_to_image(rejected_raw_xyz, Tr_velo_to_cam, P2, img_h, img_w)
            if len(vp_rej_2d) > 0:
                ax.scatter(vp_rej_2d[:, 0], vp_rej_2d[:, 1], c="#f59e0b", s=10, alpha=0.42,
                           edgecolors="none", label=f"Rejected raw in virtual ({len(vp_rej_2d)})")

        if len(real_points) > 0:
            rp_2d = self._project_to_image(real_points, Tr_velo_to_cam, P2, img_h, img_w)
            if len(rp_2d) > 0:
                ax.scatter(rp_2d[:, 0], rp_2d[:, 1], c="deepskyblue", s=35, alpha=0.8,
                           edgecolors="blue", linewidths=0.5,
                           label=f"Real FG ({len(rp_2d)})")
        ax.legend(loc="upper right", fontsize=11, framealpha=0.8)
        ax.set_title(f"3. Point Cloud -> Image Projection (Frame: {frame_id})")
        ax.axis("off")
        plt.tight_layout()
        if save:
            self._savefig_jpg(f"{self.save_dir}/{frame_id}_3_image_projection.jpg",
                              bbox_inches="tight", dpi=self.dpi)
        plt.close()

    def plot_4_instance_diagnostics(self, instance_stats, frame_id, save=True):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=self.dpi)
        rows = [row for row in instance_stats if row.get("method") != "skipped"]
        if len(rows) == 0:
            for ax in axes.flatten():
                ax.text(0.5, 0.5, "No instance stats", ha="center", va="center")
                ax.axis("off")
            plt.tight_layout()
            if save:
                self._savefig_jpg(f"{self.save_dir}/{frame_id}_4_instance_diagnostics.jpg",
                                  bbox_inches="tight", dpi=self.dpi)
            plt.close()
            return

        mode_counts = self._mode_counts(rows)
        mode_names = list(mode_counts.keys())
        mode_vals = [mode_counts[k] for k in mode_names]
        axes[0, 0].bar(mode_names, mode_vals, color="#64748b")
        axes[0, 0].set_title("Yaw Mode Count")
        axes[0, 0].tick_params(axis="x", labelrotation=20)

        ray = np.array([row.get("ray_hit_rate", 0.0) for row in rows], dtype=np.float32)
        conf = np.array([row.get("yaw_conf", 0.0) for row in rows], dtype=np.float32)
        x = np.arange(len(rows))
        axes[0, 1].bar(x, ray, color="#ef4444", alpha=0.8, label="ray_hit_rate")
        axes[0, 1].plot(x, conf, color="#2563eb", marker="o", linewidth=1.2, label="yaw_conf")
        axes[0, 1].set_ylim(0.0, 1.05)
        axes[0, 1].set_title("Ray Hit / Yaw Confidence")
        axes[0, 1].set_xlabel("Instance idx")
        axes[0, 1].legend(loc="lower right")

        target = np.array([row.get("target_virtual", row.get("n_final", 0)) for row in rows], dtype=np.float32)
        final = np.array([row.get("n_final", 0) for row in rows], dtype=np.float32)
        axes[1, 0].scatter(target, final, c="#0ea5e9", alpha=0.9)
        lim = max(float(target.max()) if len(target) else 1.0, float(final.max()) if len(final) else 1.0, 1.0)
        axes[1, 0].plot([0, lim], [0, lim], "--", color="gray", linewidth=1)
        axes[1, 0].set_title("Target vs Final Virtual Count")
        axes[1, 0].set_xlabel("target_virtual")
        axes[1, 0].set_ylabel("n_final")
        axes[1, 0].grid(True, alpha=0.3)

        depth_correction_delta = np.array([row.get("depth_correction_delta", 0.0) for row in rows], dtype=np.float32)
        ellipsoid_shrink = np.array([row.get("ellipsoid_shrink", 1.0) for row in rows], dtype=np.float32)
        axes[1, 1].bar(x, depth_correction_delta, color="#22c55e", alpha=0.8, label="depth_correction_delta")
        axes[1, 1].plot(x, ellipsoid_shrink, color="#f59e0b", marker="x", linewidth=1.2, label="ellipsoid_shrink")
        axes[1, 1].axhline(0.0, color="gray", linewidth=1)
        axes[1, 1].set_title("Depth Correction Shift / Ellipsoid Shrink")
        axes[1, 1].set_xlabel("Instance idx")
        axes[1, 1].legend(loc="lower right")

        plt.tight_layout()
        if save:
            self._savefig_jpg(f"{self.save_dir}/{frame_id}_4_instance_diagnostics.jpg",
                              bbox_inches="tight", dpi=self.dpi)
        plt.close()

    def plot_all(self, frame_id, image, raw_points, clean_mask, filter_stats,
                 valid, virtual_points, real_points, instance_stats,
                 Tr_velo_to_cam=None, P2=None,
                 gt_boxes=None, gt_names=None, pred_masks=None,
                 image_color_space="rgb"):
        print(f"[MCED] Generating visualizations for frame {frame_id}...")
        self.plot_0_original_bev(raw_points, frame_id, gt_boxes, gt_names)
        self.plot_1_filter_bev(raw_points, valid, clean_mask, filter_stats, frame_id,
                            gt_boxes, gt_names)
        self.plot_2_ray_casting_bev(raw_points, virtual_points, real_points,
                                      instance_stats, frame_id, gt_boxes, gt_names)
        if Tr_velo_to_cam is not None and P2 is not None:
            self.plot_3_image_projection(
                image, virtual_points, real_points, Tr_velo_to_cam, P2, frame_id,
                pred_masks=pred_masks, image_color_space=image_color_space
            )
            self.plot_4_instance_diagnostics(instance_stats, frame_id)
            print(f"  Saved 6 plots to {self.save_dir}/")
        else:
            self.plot_4_instance_diagnostics(instance_stats, frame_id)
            print(f"  Saved 5 plots to {self.save_dir}/")
