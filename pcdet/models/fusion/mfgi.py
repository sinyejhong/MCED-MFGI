import torch
import torch.nn.functional as F

from .mfgi_base import MFGIBase


class MFGI(MFGIBase):
    """Multi-scale fusion with gated measurement injection (MFGI).

    ``MFGIBase`` applies the camera FOV masks (``multi_scale_fov_masks``) to the
    image, radar, fused, and output features. This class applies them to the
    image BEV features only. Radar BEV, fused, and output features are masked
    only by radar FOV masks read from ``RADAR_FOV_MASK_KEY`` when such masks are
    present in the batch; the released data pipeline does not produce them.
    Radar points outside the camera FOV are already removed by the dataset
    loader when ``FOV_POINTS_ONLY`` is True, as in the released configs.
    """

    def __init__(self, model_cfg, **kwargs):
        super().__init__(model_cfg, **kwargs)
        self.radar_fov_mask_key = model_cfg.get('RADAR_FOV_MASK_KEY', 'multi_scale_radar_fov_masks')
        self.mask_image_with_camera_fov = model_cfg.get('MASK_IMAGE_WITH_CAMERA_FOV', True)
        self.use_radar_fov_mask_if_available = model_cfg.get('USE_RADAR_FOV_MASK_IF_AVAILABLE', True)
        self.angle_fov_degrees = model_cfg.get('ANGLE_FOV_DEGREES', None)
        self.angle_fov_pc_range = model_cfg.get(
            'ANGLE_FOV_POINT_CLOUD_RANGE',
            model_cfg.get('POINT_CLOUD_RANGE', model_cfg.get('PC_RANGE', None)),
        )
        self.angle_fov_lidar_to_radar = model_cfg.get(
            'ANGLE_FOV_LIDAR_TO_RADAR',
            model_cfg.get('LIDAR_TO_RADAR', None),
        )
        self.angle_fov_origin_in_bev = model_cfg.get(
            'ANGLE_FOV_ORIGIN_IN_BEV',
            model_cfg.get('ANGLE_FOV_ORIGIN', None),
        )
        self.radar_origin_in_lidar = model_cfg.get('RADAR_ORIGIN_IN_LIDAR', None)
        self.angle_fov_use_bev_aug = model_cfg.get('ANGLE_FOV_USE_BEV_AUG', True)
        self.mask_image_with_angle_fov = model_cfg.get(
            'MASK_IMAGE_WITH_ANGLE_FOV',
            self.angle_fov_degrees is not None,
        )
        self.mask_radar_with_angle_fov = model_cfg.get(
            'MASK_RADAR_WITH_ANGLE_FOV',
            self.angle_fov_degrees is not None,
        )
        self.angle_fov_replace_camera_mask = model_cfg.get('ANGLE_FOV_REPLACE_CAMERA_MASK', False)
        self.angle_fov_replace_radar_mask = model_cfg.get('ANGLE_FOV_REPLACE_RADAR_MASK', False)

    def _normalize_multiscale_inputs(self, imgs, rads, fov_masks):
        if len(imgs) != len(rads):
            raise ValueError(f'Mismatched multi-scale feature counts: {len(imgs)} image vs {len(rads)} radar')

        imgs, rads = self._align_modalities_by_scale(imgs, rads)
        camera_masks = self._align_multiscale_masks(fov_masks, imgs, 'camera FOV')
        angle_masks = self._build_multiscale_angle_fov_masks(imgs)

        if angle_masks is not None and self.mask_image_with_angle_fov:
            if camera_masks is None or self.angle_fov_replace_camera_mask:
                camera_masks = angle_masks
            else:
                camera_masks = [
                    camera_mask * angle_mask
                    for camera_mask, angle_mask in zip(camera_masks, angle_masks)
                ]

        if (self.mask_image_with_camera_fov or self.mask_image_with_angle_fov) and camera_masks is not None:
            imgs = [img * mask for img, mask in zip(imgs, camera_masks)]

        radar_masks = None
        if self.use_radar_fov_mask_if_available:
            radar_masks = self._align_multiscale_masks(
                self._pending_batch_dict.get(self.radar_fov_mask_key, None),
                imgs,
                self.radar_fov_mask_key,
            )
        if angle_masks is not None and self.mask_radar_with_angle_fov:
            if radar_masks is None or self.angle_fov_replace_radar_mask:
                radar_masks = angle_masks
            else:
                radar_masks = [
                    radar_mask * angle_mask
                    for radar_mask, angle_mask in zip(radar_masks, angle_masks)
                ]

        if radar_masks is not None:
            rads = [rad * mask for rad, mask in zip(rads, radar_masks)]

        return imgs, rads, radar_masks

    def forward(self, batch_dict):
        self._pending_batch_dict = batch_dict
        try:
            return super().forward(batch_dict)
        finally:
            self._pending_batch_dict = {}

    def _align_multiscale_masks(self, masks, features, mask_name):
        if masks is None:
            return None

        if len(masks) != len(features):
            raise ValueError(
                f'Mismatched multi-scale {mask_name} mask count: '
                f'{len(masks)} masks vs {len(features)} features'
            )

        aligned_masks = []
        for mask, feat in zip(masks, features):
            if mask.shape[-2:] != feat.shape[-2:]:
                mask = F.interpolate(mask, size=feat.shape[-2:], mode='nearest')
            aligned_masks.append(mask.to(device=feat.device, dtype=feat.dtype))

        return aligned_masks

    def _build_multiscale_angle_fov_masks(self, features):
        if self.angle_fov_degrees is None:
            return None
        if self.angle_fov_pc_range is None:
            raise ValueError(
                'ANGLE_FOV_DEGREES requires ANGLE_FOV_POINT_CLOUD_RANGE, '
                'POINT_CLOUD_RANGE, or PC_RANGE in FUSION_AFTER_BEV config'
            )

        return [self._build_angle_fov_mask(feat) for feat in features]

    def _build_angle_fov_mask(self, feature):
        batch_size, _, height, width = feature.shape
        device = feature.device
        dtype = feature.dtype
        coord_dtype = torch.float32
        pc_range = [float(v) for v in self.angle_fov_pc_range]
        if len(pc_range) != 6:
            raise ValueError(f'Expected 6 values in angle FOV point cloud range, got {pc_range}')

        x_min, y_min, _, x_max, y_max, _ = pc_range
        x_centers = (
            torch.arange(width, device=device, dtype=coord_dtype) + 0.5
        ) * ((x_max - x_min) / width) + x_min
        y_centers = (
            torch.arange(height, device=device, dtype=coord_dtype) + 0.5
        ) * ((y_max - y_min) / height) + y_min
        yy, xx = torch.meshgrid(y_centers, x_centers, indexing='ij')

        if self.angle_fov_use_bev_aug:
            bda = self._pending_batch_dict.get('lidar_aug_matrix', None)
        else:
            bda = None

        if bda is not None:
            bda = bda.to(device=device, dtype=coord_dtype)
            if bda.dim() == 2:
                bda = bda.unsqueeze(0)
            if bda.shape[0] == 1 and batch_size > 1:
                bda = bda.repeat(batch_size, 1, 1)
            elif bda.shape[0] != batch_size:
                raise ValueError(
                    f'lidar_aug_matrix batch size {bda.shape[0]} does not match feature batch size {batch_size}'
                )

            zeros = torch.zeros_like(xx)
            ones = torch.ones_like(xx)
            points = torch.stack([xx, yy, zeros, ones], dim=-1).reshape(1, -1, 4)
            points = points.repeat(batch_size, 1, 1)
            inv_bda = torch.linalg.inv(bda)
            points = torch.matmul(points, inv_bda.transpose(1, 2))
            xx = points[..., 0].reshape(batch_size, height, width)
            yy = points[..., 1].reshape(batch_size, height, width)
        else:
            xx = xx.unsqueeze(0).expand(batch_size, -1, -1)
            yy = yy.unsqueeze(0).expand(batch_size, -1, -1)

        xx, yy = self._transform_lidar_xy_to_angle_frame(xx, yy)

        azimuth = torch.atan2(yy, xx).abs()
        max_azimuth = torch.deg2rad(
            torch.tensor(float(self.angle_fov_degrees), device=device, dtype=coord_dtype)
        )
        mask = (azimuth <= max_azimuth).to(dtype=dtype).unsqueeze(1)
        return mask

    def _transform_lidar_xy_to_angle_frame(self, xx, yy):
        if self.angle_fov_origin_in_bev is not None:
            origin = torch.as_tensor(self.angle_fov_origin_in_bev, device=xx.device, dtype=xx.dtype)
            if origin.numel() < 2:
                raise ValueError(
                    f'ANGLE_FOV_ORIGIN_IN_BEV must contain at least x/y values, '
                    f'got {self.angle_fov_origin_in_bev}'
                )
            return xx - origin[0], yy - origin[1]

        if self.angle_fov_lidar_to_radar is not None:
            return self._apply_lidar_to_radar_transform(xx, yy)

        if self.radar_origin_in_lidar is None:
            return xx, yy

        origin = torch.as_tensor(self.radar_origin_in_lidar, device=xx.device, dtype=xx.dtype)
        if origin.numel() < 2:
            raise ValueError(
                f'RADAR_ORIGIN_IN_LIDAR must contain at least x/y values, got {self.radar_origin_in_lidar}'
            )
        return xx - origin[0], yy - origin[1]

    def _apply_lidar_to_radar_transform(self, xx, yy):
        transform = torch.as_tensor(self.angle_fov_lidar_to_radar, device=xx.device, dtype=xx.dtype)
        if transform.numel() != 16:
            raise ValueError(
                f'LIDAR_TO_RADAR/ANGLE_FOV_LIDAR_TO_RADAR must be a 4x4 transform, '
                f'got shape {tuple(transform.shape)}'
            )
        transform = transform.reshape(4, 4)

        batch_size, height, width = xx.shape
        zeros = torch.zeros_like(xx)
        ones = torch.ones_like(xx)
        points = torch.stack([xx, yy, zeros, ones], dim=-1).reshape(batch_size, -1, 4)
        points = torch.matmul(points, transform.transpose(0, 1))
        points = points.reshape(batch_size, height, width, 4)
        return points[..., 0], points[..., 1]
