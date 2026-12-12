import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.cnn.bricks.transformer import build_positional_encoding

# Imported for its side effect: registers LearnedPositionalEncoding with the
# MMEngine MODELS registry used by build_positional_encoding below.
from .modules.learned_pos_encoding import LearnedPositionalEncoding  # noqa: F401
from .mfgi_blocks import (
    CrossScaleAttentionMerge,
    CrossModalFusionBlock,
)


class MFGIBase(nn.Module):
    """
    Multi-scale fusion with gated measurement injection (MFGI), base class.

    Multi-scale cross-modal fusion of image and radar BEV features, a BEV
    foreground prediction head, and gated injection of the radar measurement
    descriptor into the fused scale-0 feature. Applies the camera FOV masks to
    image, radar, fused, and output features; ``MFGI`` restricts them to the
    image stream.
    """

    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg

        self.embed_dims = model_cfg.get('EMBED_DIM', 128)
        self.num_heads = model_cfg.get('NUM_HEADS', 8)
        self.num_points = model_cfg.get('NUM_POINTS', 4)
        self.dropout = model_cfg.get('DROPOUT', 0.1)
        self.ffn_ratio = model_cfg.get('FFN_RATIO', 4.0)
        self.num_bev_features = model_cfg.get('NUM_BEV_FEATURES', 256)
        self.feature_name = model_cfg.get('OUTPUT_FEATURE', 'spatial_features_2d')
        self.im2col_step = model_cfg.get('IM2COL_STEP', 64)
        self.bev_sizes = model_cfg.get('BEV_SIZES', [200, 100, 50])

        self.descriptor_map_key = model_cfg.get('DESCRIPTOR_MAP_KEY', 'radar_descriptor_bev_map')
        self.gt_foreground_map_key = model_cfg.get('GT_FOREGROUND_MAP_KEY', 'gt_foreground_bev_map')
        self.pred_foreground_map_key = model_cfg.get('PRED_FOREGROUND_MAP_KEY', 'pred_foreground_bev_map')

        self.enable_foreground_head = model_cfg.get('ENABLE_FOREGROUND_HEAD', True)
        self.foreground_loss_weight = float(model_cfg.get('FOREGROUND_LOSS_WEIGHT', 0.2))
        self.foreground_pos_weight = float(model_cfg.get('FOREGROUND_POS_WEIGHT', 4.0))
        self.foreground_head_hidden_dim = int(model_cfg.get('FOREGROUND_HEAD_HIDDEN_DIM', self.embed_dims))

        self.enable_descriptor_refinement = model_cfg.get('ENABLE_DESCRIPTOR_REFINEMENT', True)
        self.descriptor_in_channels = int(model_cfg.get('RADAR_DESCRIPTOR_CHANNELS', 5))
        self.descriptor_refinement_weight = float(model_cfg.get('DESCRIPTOR_REFINEMENT_WEIGHT', 1.0))
        self.use_pred_foreground_for_refinement = model_cfg.get('USE_PRED_FOREGROUND_FOR_REFINEMENT', True)
        self.allow_missing_prior = model_cfg.get('ALLOW_MISSING_PRIOR', True)

        self.num_scales = len(self.bev_sizes)
        self.active_scales = self._resolve_active_scales(
            model_cfg.get('ACTIVE_SCALES', list(range(self.num_scales)))
        )
        self.num_active_scales = len(self.active_scales)
        if self.num_active_scales > 3:
            raise ValueError(
                f'MFGIBase currently supports up to 3 active scales, got {self.active_scales}'
            )
        self.forward_ret_dict = {}

        self.positional_encodings = nn.ModuleList([
            build_positional_encoding(
                dict(
                    type='LearnedPositionalEncoding',
                    num_feats=self.embed_dims // 2,
                    row_num_embed=bev_size,
                    col_num_embed=bev_size,
                ),
            )
            for bev_size in self.bev_sizes
        ])

        self.img_input_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.embed_dims, self.embed_dims, kernel_size=1, bias=False),
                nn.BatchNorm2d(self.embed_dims),
                nn.ReLU(inplace=True),
            )
            for _ in range(self.num_scales)
        ])
        self.rad_input_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.embed_dims, self.embed_dims, kernel_size=1, bias=False),
                nn.BatchNorm2d(self.embed_dims),
                nn.ReLU(inplace=True),
            )
            for _ in range(self.num_scales)
        ])

        self.fusion_blocks = nn.ModuleList([
            CrossModalFusionBlock(
                embed_dims=self.embed_dims,
                num_heads=self.num_heads,
                num_points=self.num_points,
                num_levels=self.num_active_scales * 2,
                dropout=self.dropout,
                ffn_ratio=self.ffn_ratio,
                im2col_step=self.im2col_step,
            )
            for _ in range(self.num_scales)
        ])

        self.upsample_2to1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(self.embed_dims, self.embed_dims, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(self.embed_dims),
            nn.ReLU(inplace=True),
        )
        self.smooth_1 = nn.Sequential(
            nn.Conv2d(self.embed_dims, self.embed_dims, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(self.embed_dims),
            nn.ReLU(inplace=True),
        )

        self.upsample_1to0 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(self.embed_dims, self.embed_dims, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(self.embed_dims),
            nn.ReLU(inplace=True),
        )
        self.smooth_0 = nn.Sequential(
            nn.Conv2d(self.embed_dims, self.embed_dims, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(self.embed_dims),
            nn.ReLU(inplace=True),
        )
        self.merge_21 = CrossScaleAttentionMerge(
            embed_dims=self.embed_dims,
            num_heads=self.num_heads,
            dropout=self.dropout,
        )
        self.merge_10 = CrossScaleAttentionMerge(
            embed_dims=self.embed_dims,
            num_heads=self.num_heads,
            dropout=self.dropout,
        )

        if self.enable_foreground_head:
            self.foreground_head = nn.Sequential(
                nn.Conv2d(self.embed_dims, self.foreground_head_hidden_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(self.foreground_head_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.foreground_head_hidden_dim, 1, kernel_size=1),
            )
        else:
            self.foreground_head = None

        if self.enable_descriptor_refinement:
            self.descriptor_proj = nn.Sequential(
                nn.Conv2d(self.descriptor_in_channels, self.embed_dims, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(self.embed_dims),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.embed_dims, self.embed_dims, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(self.embed_dims),
                nn.ReLU(inplace=True),
            )
            gate_in_channels = self.embed_dims * 2 + (1 if self.use_pred_foreground_for_refinement else 0)
            self.descriptor_gate = nn.Sequential(
                nn.Conv2d(gate_in_channels, self.embed_dims, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(self.embed_dims),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.embed_dims, 1, kernel_size=1),
            )
        else:
            self.descriptor_proj = None
            self.descriptor_gate = None

        if self.num_bev_features != self.embed_dims:
            self.output_conv = nn.Sequential(
                nn.Conv2d(self.embed_dims, self.num_bev_features, kernel_size=1, bias=False),
                nn.BatchNorm2d(self.num_bev_features),
                nn.ReLU(inplace=True),
            )
        else:
            self.output_conv = None

    def forward(self, batch_dict):
        self.forward_ret_dict = {}

        imgs = [torch.nan_to_num(feat) for feat in batch_dict['multi_scale_img_bev']]
        rads = [torch.nan_to_num(feat) for feat in batch_dict['multi_scale_radar_bev']]
        fov_masks = batch_dict.get('multi_scale_fov_masks', None)
        imgs, rads, fov_masks = self._normalize_multiscale_inputs(imgs, rads, fov_masks)

        imgs = [proj(img) for proj, img in zip(self.img_input_proj, imgs)]
        rads = [proj(rad) for proj, rad in zip(self.rad_input_proj, rads)]

        active_imgs = [imgs[idx] for idx in self.active_scales]
        active_rads = [rads[idx] for idx in self.active_scales]
        spatial_shapes = torch.tensor(
            [[feat.shape[-2], feat.shape[-1]] for feat in active_imgs + active_rads],
            device=imgs[0].device,
            dtype=torch.long,
        )
        level_start_index = torch.cat((
            spatial_shapes.new_zeros((1,)),
            spatial_shapes.prod(1).cumsum(0)[:-1]
        ))

        fused_feats = [None] * self.num_scales
        for scale_idx in self.active_scales:
            img = imgs[scale_idx]
            rad = rads[scale_idx]
            block = self.fusion_blocks[scale_idx]
            batch_size, _, height, width = img.shape
            device = img.device
            dtype = img.dtype

            reference_points = block.get_reference_points(height, width, device, dtype)
            reference_points = reference_points.expand(batch_size, -1, spatial_shapes.shape[0], -1)
            bev_mask = torch.zeros((batch_size, height, width), device=device, dtype=dtype)
            bev_pos = self.positional_encodings[scale_idx](bev_mask)
            bev_pos_flat = bev_pos.flatten(2).permute(0, 2, 1)

            fused = block(
                torch.nan_to_num(img),
                torch.nan_to_num(rad),
                active_imgs,
                active_rads,
                reference_points=reference_points,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                bev_pos_flat=bev_pos_flat,
            )
            fused = torch.nan_to_num(fused)

            if fov_masks is not None:
                fused = fused * fov_masks[scale_idx]

            fused_feats[scale_idx] = fused

        fused_scale0 = self._merge_active_scales(fused_feats)

        pred_foreground_logits = None
        pred_foreground_map = None
        gt_foreground_map = None
        if self.foreground_head is not None:
            pred_foreground_logits = self.foreground_head(fused_scale0)
            pred_foreground_map = torch.sigmoid(pred_foreground_logits)
            batch_dict[self.pred_foreground_map_key] = pred_foreground_map

            gt_foreground_map = self._prepare_map_tensor(
                batch_dict.get(self.gt_foreground_map_key, None),
                reference_tensor=pred_foreground_logits,
                expected_channels=1,
            )
            if self.training and gt_foreground_map is not None:
                raw_fg_loss = self._compute_foreground_loss(pred_foreground_logits, gt_foreground_map)
                self.forward_ret_dict['loss_foreground'] = raw_fg_loss * self.foreground_loss_weight
                self.forward_ret_dict['tb_dict'] = {
                    'loss_foreground_bev': raw_fg_loss.item(),
                    'loss_foreground_bev_weighted': (raw_fg_loss * self.foreground_loss_weight).item(),
                }

        descriptor_map = None
        descriptor_gate = None
        if self.enable_descriptor_refinement:
            descriptor_map = self._prepare_map_tensor(
                batch_dict.get(self.descriptor_map_key, None),
                reference_tensor=fused_scale0,
                expected_channels=self.descriptor_in_channels,
            )
            if descriptor_map is None:
                if not self.allow_missing_prior:
                    raise KeyError(f'Missing required descriptor map: {self.descriptor_map_key}')
            else:
                descriptor_embed = self.descriptor_proj(descriptor_map)
                gate_inputs = [fused_scale0, descriptor_embed]
                if self.use_pred_foreground_for_refinement:
                    if pred_foreground_map is None:
                        pred_foreground_map = fused_scale0.new_zeros(
                            (fused_scale0.shape[0], 1, fused_scale0.shape[2], fused_scale0.shape[3])
                        )
                    elif pred_foreground_map.shape[-2:] != fused_scale0.shape[-2:]:
                        pred_foreground_map = F.interpolate(
                            pred_foreground_map,
                            size=fused_scale0.shape[-2:],
                            mode='bilinear',
                            align_corners=False,
                        )
                    gate_inputs.append(pred_foreground_map)

                descriptor_gate = torch.sigmoid(self.descriptor_gate(torch.cat(gate_inputs, dim=1)))
                fused_scale0 = fused_scale0 + self.descriptor_refinement_weight * descriptor_gate * descriptor_embed

        out_feature = fused_scale0
        if self.output_conv is not None:
            out_feature = self.output_conv(out_feature)

        if fov_masks is not None:
            out_feature = out_feature * fov_masks[0]

        batch_dict[self.feature_name] = out_feature
        return batch_dict

    def get_loss(self):
        loss_foreground = self.forward_ret_dict.get('loss_foreground', None)
        if loss_foreground is None:
            return self._new_zero(), {}
        return loss_foreground, self.forward_ret_dict.get('tb_dict', {})

    def _new_zero(self):
        return next(self.parameters()).new_tensor(0.0)

    def _resolve_active_scales(self, active_scales):
        if active_scales is None:
            active_scales = list(range(self.num_scales))
        if isinstance(active_scales, int):
            active_scales = list(range(int(active_scales) + 1))

        resolved = sorted({int(idx) for idx in active_scales})
        if not resolved:
            raise ValueError('ACTIVE_SCALES must contain at least one scale index')
        if resolved[0] != 0:
            raise ValueError(f'ACTIVE_SCALES must start from scale 0, got {resolved}')
        if resolved[-1] >= self.num_scales:
            raise ValueError(
                f'ACTIVE_SCALES contains invalid scale {resolved[-1]} for num_scales={self.num_scales}'
            )
        expected = list(range(resolved[-1] + 1))
        if resolved != expected:
            raise ValueError(
                f'ACTIVE_SCALES must form a contiguous prefix from 0, got {resolved}'
            )
        return resolved

    def _merge_active_scales(self, fused_feats):
        fused_scale0 = fused_feats[0]
        if fused_scale0 is None:
            raise ValueError('Scale-0 fused feature is required but missing')

        if self.num_active_scales == 1:
            return torch.nan_to_num(self.smooth_0(fused_scale0))

        fused_scale1 = fused_feats[1]
        if fused_scale1 is None:
            raise ValueError('Scale-1 fused feature is required but missing')

        if self.num_active_scales == 2:
            scale1_to_0 = self.upsample_1to0(fused_scale1)
            if scale1_to_0.shape[-2:] != fused_scale0.shape[-2:]:
                scale1_to_0 = F.interpolate(
                    scale1_to_0,
                    size=fused_scale0.shape[-2:],
                    mode='bilinear',
                    align_corners=False,
                )
            merged_scale0 = self.merge_10(fused_scale0, [fused_scale0, scale1_to_0])
            return torch.nan_to_num(self.smooth_0(merged_scale0))

        fused_scale2 = fused_feats[2]
        if fused_scale2 is None:
            raise ValueError('Scale-2 fused feature is required but missing')

        scale2_to_1 = self.upsample_2to1(fused_scale2)
        if scale2_to_1.shape[-2:] != fused_scale1.shape[-2:]:
            scale2_to_1 = F.interpolate(
                scale2_to_1,
                size=fused_scale1.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )

        merged_scale1 = self.merge_21(fused_scale1, [fused_scale1, scale2_to_1])
        merged_scale1 = self.smooth_1(merged_scale1)

        merged_scale1_to_0 = self.upsample_1to0(merged_scale1)
        if merged_scale1_to_0.shape[-2:] != fused_scale0.shape[-2:]:
            merged_scale1_to_0 = F.interpolate(
                merged_scale1_to_0,
                size=fused_scale0.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )

        scale2_to_0 = F.interpolate(
            fused_scale2,
            size=fused_scale0.shape[-2:],
            mode='bilinear',
            align_corners=False,
        )
        merged_scale0 = self.merge_10(fused_scale0, [fused_scale0, merged_scale1_to_0, scale2_to_0])
        return torch.nan_to_num(self.smooth_0(merged_scale0))

    def _prepare_map_tensor(self, value, reference_tensor, expected_channels):
        if value is None:
            return None

        if not torch.is_tensor(value):
            value = torch.as_tensor(value)
        value = value.to(device=reference_tensor.device, dtype=reference_tensor.dtype)

        if value.dim() == 2:
            value = value.unsqueeze(0).unsqueeze(0)
        elif value.dim() == 3:
            if value.shape[0] == reference_tensor.shape[0]:
                value = value.unsqueeze(1)
            else:
                value = value.unsqueeze(0)

        if value.dim() != 4:
            raise ValueError(f'Expected map tensor with 4 dims, got shape {tuple(value.shape)}')

        if value.shape[-2:] != reference_tensor.shape[-2:]:
            value = F.interpolate(value, size=reference_tensor.shape[-2:], mode='bilinear', align_corners=False)

        if value.shape[1] < expected_channels:
            pad = value.new_zeros(
                (value.shape[0], expected_channels - value.shape[1], value.shape[2], value.shape[3])
            )
            value = torch.cat([value, pad], dim=1)
        elif value.shape[1] > expected_channels:
            value = value[:, :expected_channels]

        return value

    def _align_mask_to_feature(self, mask, feature):
        if mask.shape[-2:] == feature.shape[-2:]:
            return mask
        return F.interpolate(mask, size=feature.shape[-2:], mode='nearest')

    def _align_modalities_by_scale(self, imgs, rads):
        aligned_rads = []
        for img, rad in zip(imgs, rads):
            if rad.shape[-2:] != img.shape[-2:]:
                rad = F.interpolate(rad, size=img.shape[-2:], mode='bilinear', align_corners=False)
            aligned_rads.append(rad)
        return imgs, aligned_rads

    def _normalize_multiscale_inputs(self, imgs, rads, fov_masks):
        if len(imgs) != len(rads):
            raise ValueError(f'Mismatched multi-scale feature counts: {len(imgs)} image vs {len(rads)} radar')

        imgs, rads = self._align_modalities_by_scale(imgs, rads)

        if fov_masks is None:
            return imgs, rads, None

        if len(fov_masks) != len(imgs):
            raise ValueError(f'Mismatched multi-scale mask count: {len(fov_masks)} masks vs {len(imgs)} features')

        aligned_masks = []
        aligned_imgs = []
        aligned_rads = []
        for img, rad, mask in zip(imgs, rads, fov_masks):
            mask = self._align_mask_to_feature(mask, img)
            aligned_masks.append(mask)
            aligned_imgs.append(img * mask)
            aligned_rads.append(rad * mask)

        return aligned_imgs, aligned_rads, aligned_masks

    def _compute_foreground_loss(self, pred_logits, target):
        target = target.clamp(0.0, 1.0)
        weight = 1.0 + target * max(self.foreground_pos_weight - 1.0, 0.0)
        return F.binary_cross_entropy_with_logits(pred_logits, target, weight=weight, reduction='mean')
