# Modified from HGSFusion (https://github.com/garfield-cpp/HGSFusion) for MCED-MFGI.
import torch
import torch.nn as nn

from .vfe_template import VFETemplate
from .image_vfe_modules import ffn, f2v
from .image_vfe import ImageVFE
from .pillar_vfe import Radar7PillarVFE
from .map_to_bev import MapToBEV


class FusionVFE(nn.Module):
    def __init__(self, 
                 model_cfg, 
                 RadarVFE:Radar7PillarVFE,
                 ImageVFE:ImageVFE, 
                 point_cloud_range=None,
                 voxel_size=None):
        
        super().__init__()
        self.model_cfg = model_cfg
        self.point_cloud_range = point_cloud_range
        self.voxel_size = voxel_size

        self.ImageVFE = ImageVFE
        self.RadarVFE = RadarVFE
        self.add_module('ImageVFE', self.ImageVFE)
        self.add_module('RadarVFE', self.RadarVFE)
        
        if self.model_cfg.get('MAP_TO_BEV', None) is not None:
            self.map_to_bev = MapToBEV(
                model_cfg=self.model_cfg.MAP_TO_BEV,
                point_cloud_range=point_cloud_range,
                voxel_size=voxel_size
            )
            self.use_map_to_bev = True
        else:
            self.use_map_to_bev = False

    def get_output_feature_dim(self):
        return self.ImageVFE.get_output_feature_dim()

    def forward(self, batch_dict):
        batch_dict = self.RadarVFE(batch_dict)
        batch_dict = self.ImageVFE(batch_dict)
        if self.use_map_to_bev and "multi_scale_img_bev" not in batch_dict:
            batch_dict = self.map_to_bev(batch_dict)
        return batch_dict

    def get_loss(self):
        return self.ImageVFE.get_loss()
