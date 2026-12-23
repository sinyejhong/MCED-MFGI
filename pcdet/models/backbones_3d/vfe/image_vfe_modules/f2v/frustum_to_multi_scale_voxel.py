# Adapted from pcdet/models/backbones_3d/vfe/image_vfe_modules/f2v/frustum_to_voxel_multi_scale.py in HGSFusion (https://github.com/garfield-cpp/HGSFusion) for MCED-MFGI.
import torch
import torch.nn as nn

from .frustum_grid_generator import FrustumGridGenerator
from .sampler import Sampler


class FrustumToMultiScaleVoxel(nn.Module):

    def __init__(self, model_cfg, grid_size, pc_range, disc_cfg, 
                 use_depth=True, feature_num=None, fuse_mode=None,
                 in_channels=None, out_channels=None, **kwargs):
        """
        Initializes module to transform frustum features to multi-scale voxel features
        Args:
            model_cfg: EasyDict, Module configuration
            grid_size: [X, Y, Z], Voxel grid size
            pc_range: [x_min, y_min, z_min, x_max, y_max, z_max], Voxelization point cloud range (m)
            disc_cfg: EasyDict, Depth discretiziation configuration
        """
        assert feature_num is not None
        super().__init__()
        self.model_cfg = model_cfg
        self.grid_size = grid_size
        self.pc_range = pc_range
        self.disc_cfg = disc_cfg
        self.bev_augment = self.model_cfg.get('BEV_AUG', False)
        self.use_depth = use_depth
        self.feature_num = feature_num
        self.fuse_mode = fuse_mode
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # One grid generator per scale: 1x, 1/2x, 1/4x BEV resolution
        self.scale_factors = self.model_cfg.get('SCALE_FACTORS', [1, 2, 4])
        self.grid_generators = nn.ModuleList()
        self.samplers = nn.ModuleList()
        
        for scale in self.scale_factors:
            scaled_grid_size = [
                grid_size[0] // scale,  # X
                grid_size[1] // scale,  # Y
                grid_size[2]            # Z (not scaled)
            ]
            self.grid_generators.append(
                FrustumGridGenerator(
                    grid_size=scaled_grid_size,
                    pc_range=pc_range,
                    disc_cfg=disc_cfg,
                    bev_aug=self.bev_augment
                )
            )
            self.samplers.append(Sampler(**model_cfg.SAMPLER))
        
        # Fusion of multiple frustum feature levels
        if self.fuse_mode == 'CONCAT':
            assert self.in_channels is not None
            assert self.out_channels is not None
            self.channel_reduces = nn.ModuleList()
            for _ in self.scale_factors:
                self.channel_reduces.append(
                    nn.Sequential(
                        nn.Conv3d(self.in_channels * feature_num, self.out_channels, (1, 1, 1)),
                        nn.BatchNorm3d(num_features=self.out_channels),
                        nn.ReLU()
                    )
                )

    def forward(self, batch_dict):
        """
        Generates multi-scale voxel features via 3D transformation and sampling
        Args:
            batch_dict:
                frustum_features: List of (B, C, D, H_image, W_image), Multi-scale image frustum features
                lidar_to_cam: (B, 4, 4), LiDAR to camera frame transformation
                cam_to_img: (B, 3, 4), Camera projection matrix
                image_shape: (B, 2), Image shape [H, W]
        Returns:
            batch_dict:
                voxel_features: (B, C, Z, Y, X), Image voxel features (finest scale)
                multi_scale_voxel_features: List of (B, C, Z, Y_i, X_i), multi-scale voxel features
                multi_scale_fov_masks: List of (B, 1, Y_i, X_i), soft camera FOV masks
        """
        multi_scale_voxel_features = []
        multi_scale_fov_masks = []  # soft camera FOV mask per scale
        

        margin = float(getattr(self.model_cfg, "FOV_SOFT_MARGIN", 0.05))  # 0.02~0.08
        z_reduce = getattr(self.model_cfg, "FOV_Z_REDUCE", "amax")         # "amax" or "mean"
        gamma = float(getattr(self.model_cfg, "FOV_GAMMA", 1.0))           # >1 sharper, <1 softer

        for scale_idx, (grid_generator, sampler) in enumerate(zip(self.grid_generators, self.samplers)):
            grid = grid_generator(
                lidar_to_cam=batch_dict["trans_lidar_to_cam"],
                cam_to_img=batch_dict["trans_cam_to_img"],
                image_shape=batch_dict["image_shape"],
                bda=batch_dict["lidar_aug_matrix"]
            )
            # grid: (B, X, Y, Z, 3), normalized coords; x/y inside [-1,1] means visible on image plane

            # ===== Soft visibility (repo-style) =====
            gx = grid[..., 0]  # (B,X,Y,Z)
            gy = grid[..., 1]  # (B,X,Y,Z)
            gz = grid[..., 2]  # (B,X,Y,Z)
            # distance-to-boundary in normalized space:
            # d > 0 inside; d < 0 outside
            d = torch.minimum(torch.minimum(1.0 - gx.abs(), 1.0 - gy.abs()), 1.0 - gz.abs())  # (B,X,Y,Z)

            # linear ramp to [0,1] within margin
            vis = (d / max(margin, 1e-6)).clamp(0.0, 1.0)      # (B,X,Y,Z)

            # aggregate along Z to get 2D mask
            if z_reduce == "mean":
                fov_mask_2d = vis.mean(dim=-1)                 # (B,X,Y) smoother
            else:
                fov_mask_2d = vis.amax(dim=-1)                 # (B,X,Y) "if any height sees it" but still soft

            # optional gamma to adjust sharpness
            if gamma != 1.0:
                fov_mask_2d = fov_mask_2d.clamp(0.0, 1.0).pow(gamma)

            # (B,X,Y) -> (B,1,Y,X) align BEV convention
            fov_mask_2d = fov_mask_2d.permute(0, 2, 1).unsqueeze(1).contiguous()  # (B,1,Y,X)


            multi_scale_fov_masks.append(fov_mask_2d)

            if self.use_depth:
                voxel_features_list = []
                for i in range(self.feature_num):
                    voxel_feat = sampler(
                        input_features=batch_dict["frustum_features"][i], 
                        grid=grid
                    ).permute(0, 1, 4, 3, 2)  # [B, C, Z, Y, X]
                    voxel_features_list.append(voxel_feat)
            else:
                voxel_features_list = []
                for i in range(self.feature_num):
                    B, C, H, W = batch_dict["features"][i].shape
                    voxel_feat = sampler(
                        input_features=batch_dict["features"][i].reshape([B, C, 1, H, W]), 
                        grid=grid
                    ).permute(0, 1, 4, 3, 2)
                    voxel_features_list.append(voxel_feat)
            
            # Fuse the frustum feature levels
            if self.fuse_mode == 'ADD':
                voxel_features = torch.stack(voxel_features_list)
                voxel_features = torch.sum(voxel_features, dim=0)
            elif self.fuse_mode == 'CONCAT':
                voxel_features = torch.concat(voxel_features_list, dim=1)
                voxel_features = self.channel_reduces[scale_idx](voxel_features)
            elif self.fuse_mode is None and self.feature_num == 1:
                voxel_features = voxel_features_list[0]
            else:
                raise NotImplementedError(f"Unknown fuse_mode: {self.fuse_mode}")
            
            multi_scale_voxel_features.append(voxel_features)
        
        # Release frustum_features
        if 'frustum_features' in batch_dict:
            batch_dict.pop('frustum_features')
        
        # Finest-scale voxel features
        batch_dict["voxel_features"] = multi_scale_voxel_features[0]
        # Voxel features of all scales
        batch_dict["multi_scale_voxel_features"] = multi_scale_voxel_features
        batch_dict["multi_scale_fov_masks"] = multi_scale_fov_masks 
        return batch_dict