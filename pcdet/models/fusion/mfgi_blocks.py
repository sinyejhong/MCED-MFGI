"""
Building blocks of multi-scale fusion with gated measurement injection (MFGI).

Each BEV scale issues one multi-level deformable cross-attention whose query is
built from the image and radar BEV features of that scale, and whose values
are the image and radar BEV features of all scales. Fused scales are merged
coarse-to-fine (2 -> 1 -> 0) with a cross-scale attention merge.
"""

import math
import warnings
import torch
import torch.nn as nn
from torch.cuda.amp import autocast

from mmengine.model import xavier_init, constant_init
from mmengine.model import BaseModule

from .modules.multi_scale_deformable_attn_function import MultiScaleDeformableAttnFunction_fp32


class DeformableCrossAttention(BaseModule):
    """
    Multi-level deformable cross-attention.

    A single attention call samples the image and radar BEV memories of all
    scales. The sampling follows multi-scale deformable attention (Deformable
    DETR) and uses the MMCV CUDA kernel wrapped in
    ``modules/multi_scale_deformable_attn_function.py``.
    """

    def __init__(
        self,
        embed_dims: int = 128,
        num_heads: int = 8,
        num_points: int = 4,
        num_levels: int = 1,
        dropout: float = 0.1,
        im2col_step: int = 64,
        init_cfg=None,
    ):
        super().__init__(init_cfg)

        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_points = num_points
        self.num_levels = num_levels
        self.im2col_step = im2col_step

        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, '
                             f'but got {embed_dims} and {num_heads}')

        self.head_dim = embed_dims // num_heads

        if not self._is_power_of_2(self.head_dim):
            warnings.warn(
                "It's recommended to set embed_dims so that "
                "head_dim is a power of 2 for CUDA efficiency."
            )

        self.q_proj = nn.Linear(embed_dims, embed_dims)
        self.v_proj = nn.Linear(embed_dims, embed_dims)
        self.sampling_offsets = nn.Linear(
            embed_dims, num_heads * num_levels * num_points * 2
        )
        self.attention_weights = nn.Linear(
            embed_dims, num_heads * num_levels * num_points
        )
        self.out_proj = nn.Linear(embed_dims, embed_dims)
        self.dropout = nn.Dropout(dropout)
        self._log_dict = {}

        self.init_weights()

    @staticmethod
    def _is_power_of_2(n):
        if (not isinstance(n, int)) or (n < 0):
            raise ValueError(f'invalid input for _is_power_of_2: {n}')
        return (n & (n - 1) == 0) and n != 0

    def init_weights(self):
        """Initialize weights"""
        constant_init(self.sampling_offsets, 0.)

        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.num_heads, 1, 1, 2
        ).repeat(1, self.num_levels, self.num_points, 1)

        for level_idx in range(self.num_levels):
            for point_idx in range(self.num_points):
                grid_init[:, level_idx, point_idx, :] *= (point_idx + 1) * (1.0 + 0.25 * level_idx)

        self.sampling_offsets.bias.data = grid_init.reshape(-1)
        constant_init(self.attention_weights, val=0., bias=0.)
        xavier_init(self.q_proj, distribution='uniform', bias=0.)
        xavier_init(self.v_proj, distribution='uniform', bias=0.)
        xavier_init(self.out_proj, distribution='uniform', bias=0.)

        self._is_init = True

    def forward(
        self,
        query: torch.Tensor,
        value: torch.Tensor,
        query_pos: torch.Tensor = None,
        reference_points: torch.Tensor = None,
        spatial_shapes: torch.Tensor = None,
        level_start_index: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass"""
        output_dtype = query.dtype
        with autocast(enabled=False):
            query = query.float()
            value = value.float()
            reference_points = reference_points.float()
            if query_pos is not None:
                query = query + query_pos.float()

            bs, num_query, _ = query.shape
            bs, num_value, _ = value.shape
            num_levels = int(spatial_shapes.shape[0])
            if num_levels != self.num_levels:
                raise ValueError(f'Expected {self.num_levels} levels, got {num_levels}')

            Q = self.q_proj(query)
            V = self.v_proj(value)
            V = V.view(bs, num_value, self.num_heads, self.head_dim)

            sampling_offsets = self.sampling_offsets(Q)
            sampling_offsets = sampling_offsets.view(
                bs, num_query, self.num_heads, num_levels, self.num_points, 2
            )

            attn_weights = self.attention_weights(Q)
            attn_weights = attn_weights.view(
                bs, num_query, self.num_heads, num_levels * self.num_points
            )
            attn_weights = attn_weights.softmax(dim=-1)
            attn_weights = attn_weights.view(
                bs, num_query, self.num_heads, num_levels, self.num_points
            )

            offset_normalizer = torch.stack(
                [spatial_shapes[..., 1], spatial_shapes[..., 0]], dim=-1
            ).to(device=query.device, dtype=torch.float32)

            sampling_locations = reference_points[:, :, None, :, None, :] + sampling_offsets / (
                offset_normalizer[None, None, None, :, None, :]
            )
            sampling_locations = sampling_locations.clamp(1e-5, 1.0 - 1e-5)

            output = MultiScaleDeformableAttnFunction_fp32.apply(
                V,
                spatial_shapes,
                level_start_index,
                sampling_locations,
                attn_weights,
                self.im2col_step
            )

            output = self.out_proj(output)
            output = self.dropout(output)

        if self.training:
            with torch.no_grad():
                self._log_dict = {
                    'offset_mean_pixel': sampling_offsets.abs().mean().item(),
                    'offset_max_pixel': sampling_offsets.abs().max().item(),
                    'offset_std_pixel': sampling_offsets.std().item(),
                    'num_levels': num_levels,
                }

        return output.to(output_dtype)


class CrossModalFusionBlock(nn.Module):
    """Single-pass multi-level fusion block for one BEV scale."""

    def __init__(
        self,
        embed_dims: int = 128,
        num_heads: int = 8,
        num_points: int = 4,
        num_levels: int = 6,
        dropout: float = 0.1,
        ffn_ratio: float = 4.0,
        im2col_step: int = 64,
    ):
        super().__init__()

        self.embed_dims = embed_dims
        ffn_dim = int(embed_dims * ffn_ratio)

        self.query_proj = nn.Sequential(
            nn.Conv2d(embed_dims * 2, embed_dims, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(inplace=True),
        )
        self.attn = DeformableCrossAttention(
            embed_dims=embed_dims,
            num_heads=num_heads,
            num_points=num_points,
            num_levels=num_levels,
            dropout=dropout,
            im2col_step=im2col_step,
        )
        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dims),
            nn.Dropout(dropout),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(embed_dims, embed_dims, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(inplace=True),
        )

        self._log_dict = {}

    @staticmethod
    def get_reference_points(H, W, device, dtype):
        """Generate normalized reference points grid"""
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, H - 0.5, H, device=device, dtype=dtype) / H,
            torch.linspace(0.5, W - 0.5, W, device=device, dtype=dtype) / W,
            indexing='ij'
        )
        ref_2d = torch.stack([ref_x, ref_y], dim=-1)
        ref_2d = ref_2d.view(-1, 2)
        ref_2d = ref_2d.unsqueeze(0).unsqueeze(2)
        return ref_2d

    def forward(
        self,
        img_feat: torch.Tensor,
        radar_feat: torch.Tensor,
        all_img_feats,
        all_rad_feats,
        reference_points: torch.Tensor = None,
        spatial_shapes: torch.Tensor = None,
        level_start_index: torch.Tensor = None,
        bev_pos_flat: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass"""
        B, C, H, W = img_feat.shape

        query_feat = self.query_proj(torch.cat([img_feat, radar_feat], dim=1))
        query_flat = query_feat.flatten(2).permute(0, 2, 1)
        memory_feats = list(all_img_feats) + list(all_rad_feats)
        memory_flat = [
            feat.flatten(2).permute(0, 2, 1).contiguous() for feat in memory_feats
        ]
        memory_flat = torch.cat(memory_flat, dim=1)

        attn_out = self.attn(
            query=query_flat,
            value=memory_flat,
            query_pos=bev_pos_flat,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
        )

        fused = self.norm1(query_flat + attn_out)
        fused = self.norm2(fused + self.ffn(fused))
        fused_feat = fused.permute(0, 2, 1).reshape(B, C, H, W)
        fused_feat = fused_feat + img_feat + radar_feat
        fused_feat = self.out_proj(fused_feat)

        if self.training:
            with torch.no_grad():
                self._log_dict = {
                    'offset_mean_pixel': self.attn._log_dict.get('offset_mean_pixel', 0),
                    'offset_max_pixel': self.attn._log_dict.get('offset_max_pixel', 0),
                    'num_levels': self.attn._log_dict.get('num_levels', 0),
                }

        return fused_feat


class CrossScaleAttentionMerge(nn.Module):
    """Fuse aligned BEV maps by attending over scale tokens at each BEV cell."""

    def __init__(self, embed_dims: int = 128, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, got {embed_dims} and {num_heads}')

        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.head_dim = embed_dims // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(embed_dims, embed_dims)
        self.k_proj = nn.Linear(embed_dims, embed_dims)
        self.v_proj = nn.Linear(embed_dims, embed_dims)
        self.out_proj = nn.Linear(embed_dims, embed_dims)
        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, embed_dims * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dims * 4, embed_dims),
            nn.Dropout(dropout),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(embed_dims, embed_dims, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(inplace=True),
        )

    def forward(self, query_feat: torch.Tensor, context_feats) -> torch.Tensor:
        B, C, H, W = query_feat.shape
        num_scales = len(context_feats)

        query = query_feat.permute(0, 2, 3, 1).reshape(B * H * W, 1, C)
        context = torch.stack(context_feats, dim=1)
        context = context.permute(0, 3, 4, 1, 2).reshape(B * H * W, num_scales, C)

        q = self.q_proj(query).view(B * H * W, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(context).view(B * H * W, num_scales, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(context).view(B * H * W, num_scales, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        fused = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B * H * W, 1, C)
        fused = self.out_proj(fused)

        fused = self.norm1(query + fused)
        fused = self.norm2(fused + self.ffn(fused))
        fused = fused.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()

        return self.refine(fused + query_feat)
