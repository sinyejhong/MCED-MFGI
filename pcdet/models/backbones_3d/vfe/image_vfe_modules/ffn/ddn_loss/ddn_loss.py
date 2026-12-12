# Modified from HGSFusion (https://github.com/garfield-cpp/HGSFusion) for MCED-MFGI.
import torch
import torch.nn as nn
from .balancer import Balancer
from pcdet.utils import transform_utils

try:
    from kornia.losses.focal import FocalLoss
except:
    pass  # optional

class DDNLoss(nn.Module):
    def __init__(self,
             weight: float,
             alpha: float,
             gamma: float,
             fg_weight: float,
             bg_weight: float,
             downsample_factor: int = 1,
             disc_cfg: dict = None):
        super().__init__()
        self.device = torch.cuda.current_device()
        if disc_cfg is None:
            disc_cfg = {}
        self.mode = disc_cfg.get('mode', 'LID')
        self.num_bins = int(disc_cfg.get('num_bins', 80))
        self.min_depth = float(disc_cfg.get('depth_min', 1.0))
        self.max_depth = float(disc_cfg.get('depth_max', 51.2))

        self.balancer = Balancer(downsample_factor=downsample_factor,
                                 fg_weight=fg_weight,
                                 bg_weight=bg_weight)
        self.alpha = alpha
        self.gamma = gamma
        self.loss_func = FocalLoss(alpha=self.alpha, gamma=self.gamma, reduction="none")
        self.weight = weight

    def forward(self, depth_logits: torch.Tensor, depth_maps: torch.Tensor, gt_boxes2d: torch.Tensor):
        tb_dict = {}

        B, C, H, W = depth_logits.shape  # C = num_bins(+ignore)

        # depth_maps may be [B,H,W] or [B,1,H,W]
        if depth_maps.ndim == 4 and depth_maps.shape[1] == 1:
            depth_maps_in = depth_maps.squeeze(1)
        else:
            depth_maps_in = depth_maps  # [B,H0,W0]

        # If sizes differ, resize the continuous depth map bilinearly before binning
        if depth_maps_in.shape[-2:] != (H, W):
            import torch.nn.functional as F
            depth_maps_resized = F.interpolate(
                depth_maps_in.unsqueeze(1),  # [B,1,H0,W0]
                size=(H, W),
                mode='bilinear',
                align_corners=False
            ).squeeze(1)  # [B,H,W]
        else:
            depth_maps_resized = depth_maps_in  # [B,H,W]

        # Bin the depth map into class-index targets
        depth_target = transform_utils.bin_depths(
            depth_maps_resized,
            mode=self.mode,
            depth_min=self.min_depth,
            depth_max=self.max_depth,
            num_bins=self.num_bins,
            target=True
        )
        # kornia FocalLoss expects logits [B,C,H,W] and long targets [B,H,W]
        if depth_target.dtype not in (torch.long, torch.int64):
            depth_target = depth_target.long()

        # Focal loss
        loss = self.loss_func(depth_logits, depth_target)

        # Foreground/background re-weighting
        loss, tb_bal = self.balancer(loss=loss, gt_boxes2d=gt_boxes2d)
        tb_dict.update(tb_bal)

        loss = loss * self.weight
        tb_dict["ddn_loss"] = loss.item()

        return loss, tb_dict
