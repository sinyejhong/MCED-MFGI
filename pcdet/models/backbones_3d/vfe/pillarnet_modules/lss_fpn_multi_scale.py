# Copyright (c) Phigent Robotics. All rights reserved.
#
# Multi-scale radar BEV neck adapted from FPN_LSS in BEVDet
# (https://github.com/HuangJunJie2017/BEVDet, Apache License 2.0).
# Modified to output three BEV scales.

import torch
import torch.nn as nn
from mmcv.cnn import build_norm_layer

from torch.utils.checkpoint import checkpoint


class FPN_LSS_MULTI_SCALE(nn.Module):
    """
    Multi-scale radar BEV FPN.

    Input: multi-scale sparse backbone features [x2, x3, x4].
    Output: BEV features at three scales [out0, out1, out2].
    """

    def __init__(self,
                 in_channels,          # list, e.g. [32, 64, 128]: input channels per level
                 out_channels,         # int, e.g. 128: shared output channels
                 scale_factor=2,
                 input_feature_index=(0, 2),
                 norm_cfg=dict(type='BN'),
                 double_size=False,
                 extra_upsample=None,  # unused in multi-scale output
                 lateral=None,
                 use_input_conv=False,
                 use_dilated_conv=True):  # dilated conv on the finest scale
        super().__init__()

        # =========================================================
        # Input channels
        # =========================================================
        if isinstance(in_channels, int):
            in_channels = [in_channels // 4, in_channels // 2, in_channels]

        if not isinstance(in_channels, (list, tuple)):
            in_channels = list(in_channels)
        
        while len(in_channels) < 3:
            in_channels.append(in_channels[-1] * 2 if in_channels else 64)
            
        # =========================================================
        # Output channels: a single integer shared by all scales
        # =========================================================
        if isinstance(out_channels, (list, tuple)):
            # For a list, the last value is used for all scales
            out_channels = out_channels[-1] if len(out_channels) > 0 else 128

        self.in_channels = in_channels if isinstance(in_channels, list) else [in_channels]
        self.out_channels = out_channels
        self.input_feature_index = input_feature_index
        self.double_size = double_size
        self.use_dilated_conv = use_dilated_conv
        self.norm_cfg = norm_cfg
        
        # =========================================================
        # 1. Lateral layers: channel projection
        # =========================================================

        # Level 2 (coarsest, x4), e.g. 50x50
        self.lateral_conv2 = nn.Sequential(
            nn.Conv2d(in_channels[2], out_channels, kernel_size=1, bias=False),
            build_norm_layer(norm_cfg, out_channels)[1],
            nn.ReLU(inplace=True)
        )
        
        # Level 1 (medium, x3), e.g. 100x100
        self.lateral_conv1 = nn.Sequential(
            nn.Conv2d(in_channels[1], out_channels, kernel_size=1, bias=False),
            build_norm_layer(norm_cfg, out_channels)[1],
            nn.ReLU(inplace=True)
        )
        
        # Level 0 (finest, x2), e.g. 200x200
        if use_dilated_conv:
            # Dilated conv enlarges the receptive field on the sparse finest scale
            self.lateral_conv0 = nn.Sequential(
                nn.Conv2d(in_channels[0], out_channels, kernel_size=1, bias=False),
                build_norm_layer(norm_cfg, out_channels)[1],
                nn.ReLU(inplace=True),
                # Dilated Conv (Dilation=2)
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=2, dilation=2, bias=False),
                build_norm_layer(norm_cfg, out_channels)[1],
                nn.ReLU(inplace=True)
            )
        else:
            self.lateral_conv0 = nn.Sequential(
                nn.Conv2d(in_channels[0], out_channels, kernel_size=1, bias=False),
                build_norm_layer(norm_cfg, out_channels)[1],
                nn.ReLU(inplace=True)
            )

        # =========================================================
        # 2. FPN output layers: smoothing after upsampling
        # =========================================================
        self.fpn_conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            build_norm_layer(norm_cfg, out_channels)[1],
            nn.ReLU(inplace=True)
        )
        self.fpn_conv1 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            build_norm_layer(norm_cfg, out_channels)[1],
            nn.ReLU(inplace=True)
        )
        self.fpn_conv0 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            build_norm_layer(norm_cfg, out_channels)[1],
            nn.ReLU(inplace=True)
        )

        # Upsampling
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=True)
        
        # =========================================================
        # 3. Optional single-scale output
        # =========================================================
        self.final_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            build_norm_layer(norm_cfg, out_channels)[1],
            nn.ReLU(inplace=True)
        )

    def forward(self, feats, return_multi_scale=True):
        """
        Args:
            feats: List of SparseConvTensor or Tensor [x2, x3, x4]
                   x2: [B, C0, H0, W0] - finest scale (e.g. 200x200)
                   x3: [B, C1, H1, W1] - medium scale (e.g. 100x100)
                   x4: [B, C2, H2, W2] - coarsest scale (e.g. 50x50)
            return_multi_scale: whether to return all three scales

        Returns:
            If return_multi_scale is True:
                List of Tensor [out0, out1, out2]
                  out0: [B, out_channels, H0, W0] - finest scale
                  out1: [B, out_channels, H1, W1] - medium scale
                  out2: [B, out_channels, H2, W2] - coarsest scale
            Otherwise:
                Tensor [B, out_channels, H, W] - single-scale output
        """
        x2, x3, x4 = feats
        
        # 1. Convert sparse inputs to dense tensors
        if not isinstance(x2, torch.Tensor):
            x2 = x2.dense()
        if not isinstance(x3, torch.Tensor):
            x3 = x3.dense()
        if not isinstance(x4, torch.Tensor):
            x4 = x4.dense()
        
        # Squeeze a singleton Z dimension if present
        if x2.dim() == 5:
            x2 = x2.squeeze(2)
        if x3.dim() == 5:
            x3 = x3.squeeze(2)
        if x4.dim() == 5:
            x4 = x4.squeeze(2)
            
        c0, c1, c2 = x2, x3, x4  # c0: finest, c2: coarsest

        # 2. Lateral features
        p2 = self.lateral_conv2(c2)  # coarsest (e.g. 50x50)
        p1 = self.lateral_conv1(c1)  # medium (e.g. 100x100)
        p0 = self.lateral_conv0(c0)  # finest (e.g. 200x200)

        # 3. Top-down pathway
        # P2 -> P1: upsample p2 and add to p1
        p2_up = self.upsample(p2)
        if p2_up.shape[-2:] != p1.shape[-2:]:
            p2_up = nn.functional.interpolate(p2_up, size=p1.shape[-2:], mode='bilinear', align_corners=True)
        p1 = p1 + p2_up
        
        # P1 -> P0: upsample p1 and add to p0
        p1_up = self.upsample(p1)
        if p1_up.shape[-2:] != p0.shape[-2:]:
            p1_up = nn.functional.interpolate(p1_up, size=p0.shape[-2:], mode='bilinear', align_corners=True)
        p0 = p0 + p1_up

        # 4. Output features at three scales
        out2 = self.fpn_conv2(p2)  # scale 2 (coarsest)
        out1 = self.fpn_conv1(p1)  # scale 1 (medium)
        out0 = self.fpn_conv0(p0)  # scale 0 (finest)

        if return_multi_scale:
            # [finest, medium, coarsest]
            return [out0, out1, out2]
        else:
            # Single-scale output as in FPN_LSS: downsample out0
            if not self.double_size:
                out_single = nn.functional.interpolate(
                    out0, scale_factor=0.5, mode='bilinear', align_corners=True
                )
            else:
                out_single = out0
            out_single = self.final_conv(out_single)
            return out_single