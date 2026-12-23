# Modified from HGSFusion (https://github.com/garfield-cpp/HGSFusion) for MCED-MFGI.
import torch
import torch.nn as nn
from torch.cuda.amp import autocast

try:
    from kornia.utils.grid import create_meshgrid3d
    # We will replace kornia's transform_points with our own implementation
    # from kornia.geometry.linalg import transform_points
except Exception as e:
    pass

from pcdet.utils import transform_utils

# --- ONNX-FRIENDLY REPLACEMENT FOR KORNIA'S TRANSFORM_POINTS ---
def _transform_points_onnx(trans_mat, points):
    """
    Transforms points from one coordinate system to another using a transformation matrix.
    This implementation is ONNX-export friendly.
    Args:
        trans_mat (torch.Tensor): The transformation matrix of shape (B, 4, 4).
        points (torch.Tensor): The points to be transformed of shape (B, ..., 3).
    Returns:
        torch.Tensor: The transformed points of shape (B, ..., 3).
    """
    # Get the original shape of points, excluding the last dimension
    orig_shape = points.shape[:-1]
    B = orig_shape[0]
    
    # Flatten points to (B, N, 3) where N is the product of other dimensions
    points_flat = points.reshape(B, -1, 3)
    num_points = points_flat.shape[1]

    # Convert points to homogeneous coordinates (B, N, 4)
    ones = torch.ones((B, num_points, 1), dtype=points.dtype, device=points.device)
    points_h = torch.cat([points_flat, ones], dim=-1)

    # Perform the transformation: (B, N, 4) @ (B, 4, 4).T -> (B, N, 4)
    # We need to unsqueeze for batch matrix multiplication
    points_h_transformed = torch.matmul(points_h.unsqueeze(2), trans_mat.unsqueeze(1).transpose(-1, -2)).squeeze(2)

    # Normalize by the 4th coordinate (w)
    # Add a small epsilon to avoid division by zero
    w = points_h_transformed[..., 3:4].clamp(min=1e-7)
    transformed_points = points_h_transformed[..., :3] / w

    # Reshape back to the original shape (B, ..., 3)
    return transformed_points.reshape(*orig_shape, 3)


class FrustumGridGenerator(nn.Module):
    def __init__(self, grid_size, pc_range, disc_cfg, bev_aug=False):
        """
        Initializes Grid Generator for frustum features
        Args:
            grid_size: [X, Y, Z], Voxel grid size
            pc_range: [x_min, y_min, z_min, x_max, y_max, z_max], Voxelization point cloud range (m)
            disc_cfg: EasyDict, Depth discretiziation configuration
        """
        super().__init__()
        self.dtype = torch.float32
        self.grid_size = torch.as_tensor(grid_size, dtype=self.dtype)
        self.pc_range = pc_range
        self.out_of_bounds_val = -2
        self.disc_cfg = disc_cfg
        self.bev_aug = bev_aug
        
        pc_range_tensor = torch.as_tensor(pc_range).reshape(2, 3)
        self.pc_min = pc_range_tensor[0]
        self.pc_max = pc_range_tensor[1]
        self.voxel_size = (self.pc_max - self.pc_min) / self.grid_size

        self.depth, self.width, self.height = self.grid_size.int()
        self.register_buffer('voxel_grid', create_meshgrid3d(
            depth=self.depth, height=self.height, width=self.width, normalized_coordinates=False
        ).permute(0, 1, 3, 2, 4) + 0.5, persistent=False)

        self.register_buffer('grid_to_lidar', self.grid_to_lidar_unproject(
            pc_min=self.pc_min, voxel_size=self.voxel_size
        ), persistent=False)

    def grid_to_lidar_unproject(self, pc_min, voxel_size):
        x_size, y_size, z_size = voxel_size
        x_min, y_min, z_min = pc_min
        unproject = torch.tensor([[x_size, 0, 0, x_min],
                                  [0, y_size, 0, y_min],
                                  [0,  0, z_size, z_min],
                                  [0,  0, 0, 1]],
                                 dtype=self.dtype)
        return unproject

    def transform_grid(self, voxel_grid, grid_to_lidar, lidar_to_cam, cam_to_img, bda=None):
        B = lidar_to_cam.shape[0]

        # Ensure voxel_grid is repeated for each item in the batch
        if B > 1 and voxel_grid.shape[0] == 1:
             voxel_grid = voxel_grid.repeat(B, 1, 1, 1, 1)
        
        # Ensure grid_to_lidar matrix is repeated for each item in the batch
        if B > 1 and grid_to_lidar.dim() == 2:
            V_G = grid_to_lidar.reshape(1, 4, 4).repeat(B, 1, 1)
        elif grid_to_lidar.dim() == 2:
            V_G = grid_to_lidar.reshape(1, 4, 4)
        else:
            V_G = grid_to_lidar

        # Transform to camera frame using our ONNX-friendly function
        lidar_grid = _transform_points_onnx(trans_mat=V_G, points=voxel_grid)
        if self.bev_aug and bda is not None:
            bda = torch.linalg.inv(bda)
            lidar_grid = _transform_points_onnx(trans_mat=bda, points=lidar_grid)
        
        camera_grid = _transform_points_onnx(trans_mat=lidar_to_cam, points=lidar_grid)

        # Project to image
        I_C = cam_to_img.view(B, 1, 1, 3, 4)
        image_grid, image_depths = transform_utils.project_to_image(project=I_C, points=camera_grid)

        # Convert depths to depth bins
        image_depths = transform_utils.bin_depths(depth_map=image_depths, **self.disc_cfg)

        # Stack to form frustum grid
        image_depths = image_depths.unsqueeze(-1)
        frustum_grid = torch.cat((image_grid, image_depths), dim=-1)
        return frustum_grid

    def forward(self, lidar_to_cam, cam_to_img, image_shape, bda=None):
        device = lidar_to_cam.device
        
        with autocast(enabled=False):
            # Use the buffers directly, they are already on the correct device
            frustum_grid = self.transform_grid(voxel_grid=self.voxel_grid.to(device),
                                               grid_to_lidar=self.grid_to_lidar.to(device),
                                               lidar_to_cam=lidar_to_cam,
                                               cam_to_img=cam_to_img,
                                               bda=bda)

            # Normalize grid
            image_shape_max, _ = torch.max(image_shape, dim=0)
            image_depth = torch.tensor([self.disc_cfg["num_bins"]],
                                       device=device,
                                       dtype=image_shape_max.dtype)
            
            frustum_shape = torch.cat((image_depth, image_shape_max))
            frustum_grid = transform_utils.normalize_coords(coords=frustum_grid, shape=frustum_shape)

            # Replace any NaNs or infinites with out of bounds
            mask = ~torch.isfinite(frustum_grid)
            frustum_grid[mask] = self.out_of_bounds_val

            return frustum_grid