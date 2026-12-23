import math

import numpy as np
import torch
import torch.nn.functional as F


class BEVPriorGenerator:
    DESCRIPTOR_CHANNEL_ALIASES = {
        'range': 'range',
        'density': 'density',
        'rcs': 'mean_rcs',
        'mean_rcs': 'mean_rcs',
        'velocity': 'mean_velocity',
        'mean_velocity': 'mean_velocity',
        'v_r': 'mean_velocity',
        'vr': 'mean_velocity',
        'velocity_std': 'velocity_std',
        'mean_confidence': 'mean_confidence',
        'confidence': 'mean_confidence',
        'occupancy': 'occupancy',
    }

    def __init__(self, prior_cfg, point_cloud_range):
        self.prior_cfg = prior_cfg
        self.point_cloud_range = np.asarray(point_cloud_range, dtype=np.float32)

        self.foreground_cfg = prior_cfg.get('FOREGROUND_MAP', None)
        self.descriptor_cfg = prior_cfg.get('RADAR_DESCRIPTOR', None)

        self.enable_foreground = self.foreground_cfg is not None and self.foreground_cfg.get('ENABLED', True)
        self.enable_descriptor = self.descriptor_cfg is not None and self.descriptor_cfg.get('ENABLED', True)
        self.foreground_training_only = (
            self.foreground_cfg.get('TRAINING_ONLY', True) if self.foreground_cfg is not None else True
        )

        self._grid_cache = {}
        self._kernel_cache = {}

    def generate(self, data_dict, training=False):
        prior_dict = {}

        if self.enable_descriptor and data_dict.get('points', None) is not None:
            map_key = self.descriptor_cfg.get('MAP_KEY', 'radar_descriptor_bev_map')
            prior_dict[map_key] = self.build_radar_descriptor_map(data_dict['points'])

        if (
            (training or not self.foreground_training_only)
            and self.enable_foreground
            and data_dict.get('gt_boxes', None) is not None
        ):
            map_key = self.foreground_cfg.get('MAP_KEY', 'gt_foreground_bev_map')
            prior_dict[map_key] = self.build_foreground_map(data_dict['gt_boxes'])

        return prior_dict

    def build_foreground_map(self, gt_boxes):
        bev_h, bev_w = self._get_bev_size(self.foreground_cfg)
        out = np.zeros((1, bev_h, bev_w), dtype=np.float32)

        gt_boxes = np.asarray(gt_boxes, dtype=np.float32)
        if gt_boxes.size == 0:
            return out
        if gt_boxes.ndim == 1:
            gt_boxes = gt_boxes[None, :]

        valid = np.isfinite(gt_boxes[:, :7]).all(axis=1)
        valid &= gt_boxes[:, 3] > 1e-3
        valid &= gt_boxes[:, 4] > 1e-3
        gt_boxes = gt_boxes[valid]
        if gt_boxes.shape[0] == 0:
            return out

        grid_x, grid_y = self._get_metric_grid(bev_h, bev_w)
        sigma = float(self.foreground_cfg.get('SIGMA', 2.5))
        kernel_size = int(self.foreground_cfg.get('KERNEL_SIZE', 17))
        aggregate = str(self.foreground_cfg.get('AGGREGATE', 'max')).lower()

        instance_maps = []
        for box in gt_boxes[:, :7]:
            cx, cy, _, dx, dy, _, yaw = box.tolist()
            cos_yaw = math.cos(yaw)
            sin_yaw = math.sin(yaw)

            rel_x = grid_x - cx
            rel_y = grid_y - cy
            local_x = rel_x * cos_yaw + rel_y * sin_yaw
            local_y = -rel_x * sin_yaw + rel_y * cos_yaw

            mask = (np.abs(local_x) <= dx * 0.5) & (np.abs(local_y) <= dy * 0.5)
            if not mask.any():
                continue

            instance_map = self._smooth_mask(mask.astype(np.float32), sigma=sigma, kernel_size=kernel_size)
            instance_maps.append(instance_map)

        if not instance_maps:
            return out

        stacked = np.stack(instance_maps, axis=0)
        if aggregate == 'max':
            merged = stacked.max(axis=0)
        elif aggregate == 'sum':
            merged = stacked.sum(axis=0)
            peak = float(merged.max())
            if peak > 0:
                merged = merged / peak
        else:
            raise ValueError(f'Unsupported FOREGROUND_MAP.AGGREGATE: {aggregate}')

        out[0] = merged.astype(np.float32)
        return out

    def build_radar_descriptor_map(self, points):
        bev_h, bev_w = self._get_bev_size(self.descriptor_cfg)
        channel_names = self._get_descriptor_channel_names()
        constant_channels = self._get_constant_descriptor_channels(channel_names)
        out = np.zeros((len(channel_names), bev_h, bev_w), dtype=np.float32)
        for channel_idx, name in enumerate(channel_names):
            if name in constant_channels:
                out[channel_idx].fill(constant_channels[name])

        points = np.asarray(points, dtype=np.float32)
        if points.size == 0 or points.ndim != 2 or points.shape[1] < 6:
            return out

        # Point-source selection is local to the handcrafted descriptor.  The
        # detector continues to receive the complete (possibly virtual-point
        # augmented) point cloud through data_dict['points'].
        points = self._select_descriptor_points(points)
        if points.shape[0] == 0:
            return out

        x_min, y_min, _, x_max, y_max, _ = self.point_cloud_range.tolist()

        valid = np.isfinite(points[:, :6]).all(axis=1)
        valid &= points[:, 0] >= x_min
        valid &= points[:, 0] < x_max
        valid &= points[:, 1] >= y_min
        valid &= points[:, 1] < y_max
        points = points[valid]
        if points.shape[0] == 0:
            return out

        rows, cols = self._metric_to_grid(points[:, 0], points[:, 1], bev_h, bev_w)
        valid = (rows >= 0) & (rows < bev_h) & (cols >= 0) & (cols < bev_w)
        rows = rows[valid]
        cols = cols[valid]
        points = points[valid]
        if points.shape[0] == 0:
            return out

        linear_idx = rows * bev_w + cols
        flat_size = bev_h * bev_w

        count = np.bincount(linear_idx, minlength=flat_size).astype(np.float32)
        point_range = np.sqrt(points[:, 0] ** 2 + points[:, 1] ** 2)
        sum_range = np.bincount(linear_idx, weights=point_range, minlength=flat_size).astype(np.float32)

        rcs_idx = int(self.descriptor_cfg.get('RCS_INDEX', 3))
        velocity_idx = self._resolve_velocity_index(points.shape[1])
        rcs = points[:, rcs_idx] if points.shape[1] > rcs_idx else np.zeros(points.shape[0], dtype=np.float32)
        velocity = points[:, velocity_idx] if velocity_idx is not None else np.zeros(points.shape[0], dtype=np.float32)

        sum_rcs = np.bincount(linear_idx, weights=rcs, minlength=flat_size).astype(np.float32)
        sum_velocity = np.bincount(linear_idx, weights=velocity, minlength=flat_size).astype(np.float32)
        sum_velocity_sq = np.bincount(linear_idx, weights=velocity * velocity, minlength=flat_size).astype(np.float32)

        mean_range = self._safe_divide(sum_range, count)
        mean_rcs = self._safe_divide(sum_rcs, count)
        mean_velocity = self._safe_divide(sum_velocity, count)
        mean_velocity_sq = self._safe_divide(sum_velocity_sq, count)
        velocity_std = np.sqrt(np.clip(mean_velocity_sq - mean_velocity * mean_velocity, a_min=0.0, a_max=None))

        descriptor_channels = {
            'range': self._normalize_range(mean_range),
            'density': self._normalize_density(count),
            'mean_rcs': self._normalize_linear(
                mean_rcs, self.descriptor_cfg.get('RCS_CLIP', [-10.0, 30.0])
            ),
            'mean_velocity': self._normalize_linear(
                mean_velocity, self.descriptor_cfg.get('VELOCITY_CLIP', [-20.0, 20.0])
            ),
            'velocity_std': self._normalize_positive(
                velocity_std, float(self.descriptor_cfg.get('VELOCITY_STD_MAX', 10.0))
            ),
            'occupancy': (count > 0).astype(np.float32),
        }

        if self.descriptor_cfg.get('USE_CONFIDENCE', False):
            confidence_idx = int(self.descriptor_cfg.get('CONFIDENCE_INDEX', 17))
            confidence = (
                np.clip(points[:, confidence_idx], 0.0, 1.0)
                if points.shape[1] > confidence_idx
                else np.zeros(points.shape[0], dtype=np.float32)
            )
            sum_confidence = np.bincount(linear_idx, weights=confidence, minlength=flat_size).astype(np.float32)
            descriptor_channels['mean_confidence'] = self._safe_divide(sum_confidence, count)

        # Keep the descriptor tensor shape unchanged for controlled channel
        # ablations.  This preserves the full refinement head while replacing
        # disabled inputs with the requested constant value (zero by default).
        for name, value in constant_channels.items():
            descriptor_channels[name] = np.full_like(descriptor_channels[name], value, dtype=np.float32)

        stacked = np.stack([descriptor_channels[name] for name in channel_names], axis=0)
        return stacked.reshape(len(channel_names), bev_h, bev_w).astype(np.float32)

    def _select_descriptor_points(self, points):
        """Select the point population used by the BEV descriptor statistics.

        The dataset loader appends two source flags to every detector point:
          (1, 1): original measured radar point
          (0, 0): MCED retained point (``real_points``)
          (0, 1): MCED virtual point

        ``all_points`` remains the default so existing configs retain their
        exact behavior.  Source selection never mutates the detector input.
        """
        point_source = str(self.descriptor_cfg.get('POINT_SOURCE', 'all_points')).strip().lower()
        point_source_aliases = {
            'all': 'all_points',
            'augmented_points': 'all_points',
            'non_virtual': 'non_virtual_points',
            'raw': 'raw_points',
        }
        point_source = point_source_aliases.get(point_source, point_source)

        if point_source == 'all_points':
            return points

        supported_sources = {'real_points', 'non_virtual_points', 'raw_points'}
        if point_source not in supported_sources:
            raise ValueError(
                f'Unsupported RADAR_DESCRIPTOR.POINT_SOURCE: {point_source}. '
                f'Available sources: all_points, {sorted(supported_sources)}'
            )

        flag_indices = self.descriptor_cfg.get('POINT_SOURCE_FLAG_INDICES', [-2, -1])
        if not isinstance(flag_indices, (list, tuple)) or len(flag_indices) != 2:
            raise ValueError(
                'RADAR_DESCRIPTOR.POINT_SOURCE_FLAG_INDICES must contain exactly two feature indices'
            )

        resolved_indices = []
        for index in flag_indices:
            index = int(index)
            resolved_index = index if index >= 0 else points.shape[1] + index
            if resolved_index < 0 or resolved_index >= points.shape[1]:
                raise ValueError(
                    f'RADAR_DESCRIPTOR.POINT_SOURCE_FLAG_INDICES contains out-of-range index {index} '
                    f'for points with {points.shape[1]} features'
                )
            resolved_indices.append(resolved_index)

        first_flag = points[:, resolved_indices[0]]
        second_flag = points[:, resolved_indices[1]]
        tolerance = float(self.descriptor_cfg.get('POINT_SOURCE_FLAG_TOLERANCE', 1e-4))
        if tolerance < 0:
            raise ValueError('RADAR_DESCRIPTOR.POINT_SOURCE_FLAG_TOLERANCE must be non-negative')

        first_is_zero = np.isclose(first_flag, 0.0, atol=tolerance, rtol=0.0)
        first_is_one = np.isclose(first_flag, 1.0, atol=tolerance, rtol=0.0)
        second_is_zero = np.isclose(second_flag, 0.0, atol=tolerance, rtol=0.0)
        second_is_one = np.isclose(second_flag, 1.0, atol=tolerance, rtol=0.0)

        if point_source == 'real_points':
            keep = first_is_zero & second_is_zero
        elif point_source == 'raw_points':
            keep = first_is_one & second_is_one
        else:
            virtual = first_is_zero & second_is_one
            keep = ~virtual

        return points[keep]

    def _get_bev_size(self, cfg):
        bev_size = cfg.get('BEV_SIZE', [200, 200])
        if len(bev_size) != 2:
            raise ValueError(f'BEV_SIZE must have 2 elements, got {bev_size}')
        return int(bev_size[0]), int(bev_size[1])

    def _get_metric_grid(self, bev_h, bev_w):
        cache_key = (bev_h, bev_w)
        if cache_key not in self._grid_cache:
            x_min, y_min, _, x_max, y_max, _ = self.point_cloud_range.tolist()
            x_step = (x_max - x_min) / max(bev_w, 1)
            y_step = (y_max - y_min) / max(bev_h, 1)
            x_centers = x_min + (np.arange(bev_w, dtype=np.float32) + 0.5) * x_step
            y_centers = y_min + (np.arange(bev_h, dtype=np.float32) + 0.5) * y_step
            grid_y, grid_x = np.meshgrid(y_centers, x_centers, indexing='ij')
            self._grid_cache[cache_key] = (grid_x.astype(np.float32), grid_y.astype(np.float32))
        return self._grid_cache[cache_key]

    def _metric_to_grid(self, x, y, bev_h, bev_w):
        x_min, y_min, _, x_max, y_max, _ = self.point_cloud_range.tolist()
        rows = np.floor((y - y_min) / max(y_max - y_min, 1e-6) * bev_h).astype(np.int64)
        cols = np.floor((x - x_min) / max(x_max - x_min, 1e-6) * bev_w).astype(np.int64)
        return rows, cols

    def _smooth_mask(self, mask, sigma, kernel_size):
        kernel = self._get_gaussian_kernel(kernel_size=kernel_size, sigma=sigma)
        mask_tensor = torch.from_numpy(mask).float().view(1, 1, mask.shape[0], mask.shape[1])
        with torch.no_grad():
            smooth = F.conv2d(mask_tensor, kernel, padding=kernel_size // 2)[0, 0].cpu().numpy()
        peak = float(smooth.max())
        if peak > 0:
            smooth = smooth / peak
        return smooth.astype(np.float32)

    def _get_gaussian_kernel(self, kernel_size, sigma):
        cache_key = (kernel_size, float(sigma))
        if cache_key not in self._kernel_cache:
            if kernel_size % 2 == 0:
                raise ValueError(f'kernel_size must be odd, got {kernel_size}')
            coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
            yy, xx = torch.meshgrid(coords, coords, indexing='ij')
            kernel = torch.exp(-(xx.pow(2) + yy.pow(2)) / (2.0 * sigma * sigma))
            kernel = kernel / kernel.sum().clamp_min(1e-12)
            self._kernel_cache[cache_key] = kernel.view(1, 1, kernel_size, kernel_size)
        return self._kernel_cache[cache_key]

    def _get_descriptor_channel_names(self):
        default_names = ['range', 'density', 'mean_rcs', 'mean_velocity', 'velocity_std']
        if self.descriptor_cfg.get('USE_CONFIDENCE', False):
            default_names.append('mean_confidence')
        if self.descriptor_cfg.get('ADD_OCCUPANCY', False):
            default_names.append('occupancy')

        requested = self.descriptor_cfg.get('CHANNELS', None)
        if requested is None:
            return default_names

        if isinstance(requested, str):
            requested = [requested]

        resolved_names = []
        seen = set()
        for name in requested:
            canonical_name = self.DESCRIPTOR_CHANNEL_ALIASES.get(str(name).lower(), str(name))
            if canonical_name not in default_names:
                raise ValueError(
                    f'Unsupported RADAR_DESCRIPTOR.CHANNELS entry: {name}. '
                    f'Available channels: {default_names}'
                )
            if canonical_name in seen:
                continue
            resolved_names.append(canonical_name)
            seen.add(canonical_name)

        if not resolved_names:
            raise ValueError('RADAR_DESCRIPTOR.CHANNELS must contain at least one valid descriptor channel')

        return resolved_names

    def _get_constant_descriptor_channels(self, channel_names):
        requested = self.descriptor_cfg.get('CONSTANT_CHANNELS', None)
        if requested is None:
            return {}

        if isinstance(requested, str):
            requested = [requested]

        if isinstance(requested, (list, tuple)):
            requested = {name: 0.0 for name in requested}
        elif not isinstance(requested, dict):
            raise ValueError(
                'RADAR_DESCRIPTOR.CONSTANT_CHANNELS must be a channel list or a channel-to-value mapping'
            )

        constant_channels = {}
        for name, value in requested.items():
            canonical_name = self.DESCRIPTOR_CHANNEL_ALIASES.get(str(name).lower(), str(name))
            if canonical_name not in channel_names:
                raise ValueError(
                    f'RADAR_DESCRIPTOR.CONSTANT_CHANNELS entry {name} is not present in CHANNELS: '
                    f'{channel_names}'
                )
            value = float(value)
            if not np.isfinite(value):
                raise ValueError(
                    f'RADAR_DESCRIPTOR.CONSTANT_CHANNELS value for {name} must be finite, got {value}'
                )
            constant_channels[canonical_name] = value

        return constant_channels

    def _resolve_velocity_index(self, num_features):
        use_compensated = self.descriptor_cfg.get('USE_COMPENSATED_VELOCITY', True)
        comp_idx = int(self.descriptor_cfg.get('VELOCITY_COMP_INDEX', 5))
        base_idx = int(self.descriptor_cfg.get('VELOCITY_INDEX', 4))
        if use_compensated and num_features > comp_idx:
            return comp_idx
        if num_features > base_idx:
            return base_idx
        return None

    @staticmethod
    def _safe_divide(numerator, denominator):
        return np.divide(
            numerator,
            np.maximum(denominator, 1e-6),
            out=np.zeros_like(numerator, dtype=np.float32),
            where=denominator > 0,
        ).astype(np.float32)

    def _normalize_range(self, mean_range):
        x_min, y_min, _, x_max, y_max, _ = self.point_cloud_range.tolist()
        max_range = math.sqrt(max(abs(x_min), abs(x_max)) ** 2 + max(abs(y_min), abs(y_max)) ** 2)
        return np.clip(mean_range / max(max_range, 1e-6), 0.0, 1.0).astype(np.float32)

    def _normalize_density(self, count):
        density_cap = float(self.descriptor_cfg.get('DENSITY_MAX_POINTS', 8.0))
        density_cap = max(density_cap, 1.0)
        return np.clip(np.log1p(count) / math.log1p(density_cap), 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _normalize_linear(value, clip_range):
        v_min, v_max = [float(x) for x in clip_range]
        if v_max <= v_min:
            raise ValueError(f'Invalid clip range: {clip_range}')
        value = np.clip(value, v_min, v_max)
        return ((value - v_min) / (v_max - v_min)).astype(np.float32)

    @staticmethod
    def _normalize_positive(value, max_value):
        max_value = max(float(max_value), 1e-6)
        return np.clip(value / max_value, 0.0, 1.0).astype(np.float32)
