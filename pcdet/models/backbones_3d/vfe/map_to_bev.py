# Adapted from pcdet/models/backbones_2d/map_to_bev/conv2d_collapse.py in HGSFusion (https://github.com/garfield-cpp/HGSFusion) for MCED-MFGI.
import torch
import torch.nn as nn
import numpy as np
from pcdet.models.model_utils.basic_block_2d import BasicBlock2D


class Conv2DCollapse(nn.Module):
    """
    Collapse 3D voxel features into 2D BEV features.

    Input: voxel_features [B, C, Z, Y, X]
    Output: spatial_features [B, C, Y, X]
    """

    def __init__(self, num_bev_features, num_heights, **kwargs):
        """
        Args:
            num_bev_features: int, number of BEV feature channels
            num_heights: int, size of the Z dimension
            **kwargs: arguments of BasicBlock2D
        """
        super().__init__()
        self.num_heights = num_heights
        self.num_bev_features = num_bev_features
        
        # Reduce C*Z channels to C channels
        self.block = BasicBlock2D(
            in_channels=int(self.num_bev_features) * int(self.num_heights),
            out_channels=self.num_bev_features,
            **kwargs
        )

    def forward(self, voxel_features):
        """
        Args:
            voxel_features: (B, C, Z, Y, X), Voxel feature representation
        Returns:
            bev_features: (B, C, Y, X), BEV feature representation
        """
        # Flatten along Z: [B, C, Z, Y, X] -> [B, C*Z, Y, X]
        bev_features = voxel_features.flatten(start_dim=1, end_dim=2)
        
        # Channel reduction: [B, C*Z, Y, X] -> [B, C, Y, X]
        bev_features = self.block(bev_features)
        
        return bev_features


class MapToBEV(nn.Module):
    """
    Map-to-BEV module for single- or multi-scale image voxel features.
    """
    
    def __init__(self, model_cfg, point_cloud_range, voxel_size):
        """
        Args:
            model_cfg: EasyDict, the MAP_TO_BEV config
            point_cloud_range: [x_min, y_min, z_min, x_max, y_max, z_max]
            voxel_size: [vx, vy, vz]
        """
        super().__init__()
        self.model_cfg = model_cfg
        
        # Grid size
        pcr = point_cloud_range
        vs = voxel_size
        voxel_space_range = np.array([pcr[3] - pcr[0], pcr[4] - pcr[1], pcr[5] - pcr[2]])
        self.grid_size = np.round(voxel_space_range / np.array(vs)).astype(int)
        
        self.num_bev_features = self.model_cfg.NUM_BEV_FEATURES
        self.num_heights = self.grid_size[-1]  # Z dimension
        self.args = self.model_cfg.get('ARGS', {"kernel_size": 1, "stride": 1, "bias": False})
        
        # Multi-scale settings
        self.scale_factors = self.model_cfg.get('SCALE_FACTORS', [1, 2, 4])
        self.use_multi_scale = self.model_cfg.get('USE_MULTI_SCALE', True)
        self.mask_image_with_fov = self.model_cfg.get('MASK_IMAGE_WITH_FOV', True)
        
        if self.use_multi_scale:
            # One Conv2DCollapse per scale
            self.multi_scale_collapse = nn.ModuleList()
            for scale in self.scale_factors:
                self.multi_scale_collapse.append(
                    Conv2DCollapse(
                        num_bev_features=self.num_bev_features,
                        num_heights=self.num_heights,
                        **self.args
                    )
                )
        else:
            # Single scale
            self.collapse = Conv2DCollapse(
                num_bev_features=self.num_bev_features,
                num_heights=self.num_heights,
                **self.args
            )
        
    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                voxel_features: (B, C, Z, Y, X), voxel features at the finest scale
                multi_scale_voxel_features: List of (B, C, Z, Y_i, X_i), multi-scale voxel features (optional)
        Returns:
            batch_dict:
                spatial_features: (B, C, Y, X), single-scale BEV features
                multi_scale_img_bev: List of (B, C, Y_i, X_i), multi-scale image BEV features
        """
        if self.use_multi_scale and "multi_scale_voxel_features" in batch_dict:
            multi_scale_voxel_features = batch_dict["multi_scale_voxel_features"]
            multi_scale_spatial_features = []
            
            for i, (voxel_feat, collapse) in enumerate(zip(multi_scale_voxel_features, self.multi_scale_collapse)):
                bev_feat = collapse(voxel_feat)
                multi_scale_spatial_features.append(bev_feat)
            
            # Multi-scale output
            batch_dict["multi_scale_img_bev"] = multi_scale_spatial_features
            

            if self.mask_image_with_fov and "multi_scale_fov_masks" in batch_dict:
                fov_masks = batch_dict["multi_scale_fov_masks"]
                masked_features = []
                for feat, mask in zip(multi_scale_spatial_features, fov_masks):
                    # Match the mask size to the feature size
                    if mask.shape[-2:] != feat.shape[-2:]:
                        mask = torch.nn.functional.interpolate(
                            mask.float(), 
                            size=feat.shape[-2:], 
                            mode='nearest'
                        )
                    masked_features.append(feat * mask)
                batch_dict["multi_scale_img_bev"] = masked_features

                
        else:
            # Single-scale mode
            voxel_features = batch_dict["voxel_features"]
            batch_dict["spatial_features"] = self.collapse(voxel_features)
        
        return batch_dict
