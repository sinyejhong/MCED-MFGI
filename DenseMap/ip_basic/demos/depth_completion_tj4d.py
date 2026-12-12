# Adapted from demos/depth_completion.py of IP-Basic (https://github.com/kujason/ip_basic) for MCED-MFGI.
import argparse
import glob
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import png
IP_BASIC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(IP_BASIC_ROOT))
from ip_basic import depth_map_utils
from ip_basic import vis_utils


# ---------------------------
# Calibration class
# ---------------------------
class Calibration:
    def __init__(self, calib_filepath):
        calibs = self.read_calib_file(calib_filepath)
        self.P = np.reshape(calibs['P2'], [3, 4])
        self.L2C = np.reshape(calibs['Tr_velo_to_cam'], [3, 4])
        self.R0 = np.reshape(calibs['R0_rect'], [3, 3])

    @staticmethod
    def read_calib_file(filepath):
        data = {}
        with open(filepath, 'r') as f:
            for line in f.readlines():
                line = line.rstrip()
                if len(line) == 0:
                    continue
                key, value = line.split(':', 1)
                try:
                    data[key] = np.array([float(x) for x in value.split()])
                except:
                    pass
        return data

    def lidar2cam(self, pts_3d_lidar):
        """LiDAR -> Camera coordinate transformation"""
        n = pts_3d_lidar.shape[0]
        pts_3d_hom = np.hstack((pts_3d_lidar, np.ones((n, 1))))
        pts_3d_cam_ref = np.dot(pts_3d_hom, self.L2C.T)
        pts_3d_cam_rec = (self.R0 @ pts_3d_cam_ref.T).T
        return pts_3d_cam_rec

    def rect2Img(self, rect_pts, img_width, img_height):
        """Camera -> Image plane projection"""
        n = rect_pts.shape[0]
        points_hom = np.hstack((rect_pts, np.ones((n, 1))))
        points_2d = (points_hom @ self.P.T)
        points_2d[:, 0] /= points_2d[:, 2]
        points_2d[:, 1] /= points_2d[:, 2]
        
        # Filter points within image bounds and in front of camera
        mask = (points_2d[:, 0] >= 0) & (points_2d[:, 0] < img_width) & \
               (points_2d[:, 1] >= 0) & (points_2d[:, 1] < img_height) & \
               (rect_pts[:, 2] > 0)
        
        return points_2d[mask, 0:2], mask


def lidar_to_depth_map(lidar_path, calib_path, img_shape):
    """Convert LiDAR .bin to sparse depth map"""
    # Load LiDAR points
    lidar = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)
    
    # Load calibration
    calib = Calibration(calib_path)
    
    # Transform to camera coordinates
    lidar_rect = calib.lidar2cam(lidar[:, 0:3])
    
    # Project to image plane
    H, W = img_shape
    lidarOnImage, mask = calib.rect2Img(lidar_rect, W, H)
    lidarOnImage = np.concatenate(
        (lidarOnImage, lidar_rect[mask, 2].reshape(-1, 1)), axis=1
    )
    
    # Build sparse depth map
    depth_sparse = np.zeros((H, W), dtype=np.float32)
    u = np.clip(np.round(lidarOnImage[:, 0]).astype(np.int32), 0, W - 1)
    v = np.clip(np.round(lidarOnImage[:, 1]).astype(np.int32), 0, H - 1)
    depth_sparse[v, u] = lidarOnImage[:, 2]
    
    return depth_sparse


def parse_args():
    parser = argparse.ArgumentParser(description='Generate TJ4D dense depth maps from LiDAR.')
    parser.add_argument(
        '--max_frames', type=int, default=0,
        help='Process only the first N frames for a smoke test; 0 processes all frames.',
    )
    parser.add_argument(
        '--data_root', type=str, required=True,
        help='KITTI-format directory that holds the LiDAR point clouds (velodyne/, N x 4 float32 .bin) '
             'with calib/ and image_2/. Do not point it at the radar data: data/tj4d/training/velodyne '
             'holds 8-channel radar points in the detector data layout.',
    )
    return parser.parse_args()


def main():
    """Depth completion from KITTI LiDAR .bin files"""

    ##############################
    # Options
    ##############################
    # KITTI dataset paths
    kitti_root = args.data_root
    input_lidar_dir = os.path.join(kitti_root, 'velodyne')
    input_calib_dir = os.path.join(kitti_root, 'calib')
    input_image_dir = os.path.join(kitti_root, 'image_2')  # For getting image size
    
    data_split = 'trainval'

    # Fill options
    fill_type = 'fast'
    extrapolate = False
    blur_type = 'bilateral'

    # Save output to disk or show process
    save_output = True

    ##############################
    # Processing
    ##############################
    if save_output:
        show_process = False
        save_depth_maps = True
    else:
        if fill_type == 'fast':
            raise ValueError('"fast" fill does not support show_process')
        show_process = True
        save_depth_maps = False

    # Create output folder
    this_file_path = os.path.dirname(os.path.realpath(__file__))
    outputs_dir = os.path.join(this_file_path, 'outputs')
    os.makedirs(outputs_dir, exist_ok=True)

    output_folder_prefix = 'depth_' + data_split
    output_list = sorted(os.listdir(outputs_dir))
    if len(output_list) > 0:
        split_folders = [folder for folder in output_list
                         if folder.startswith(output_folder_prefix)]
        if len(split_folders) > 0:
            last_output_folder = split_folders[-1]
            last_output_index = int(last_output_folder.split('_')[-1])
        else:
            last_output_index = -1
    else:
        last_output_index = -1
    
    output_depth_dir = os.path.join(
        outputs_dir, '{}_{:03d}'.format(output_folder_prefix, last_output_index + 1)
    )

    if save_output:
        if not os.path.exists(output_depth_dir):
            os.makedirs(output_depth_dir)
        else:
            raise FileExistsError('Already exists!')
        print('Output dir:', output_depth_dir)

    # Get LiDAR files in sorted order
    lidar_files = sorted(glob.glob(os.path.join(input_lidar_dir, '*.bin')))
    if args.max_frames > 0:
        lidar_files = lidar_files[:args.max_frames]

    # Rolling average array of times for time estimation
    avg_time_arr_length = 10
    last_fill_times = np.repeat([1.0], avg_time_arr_length)
    last_total_times = np.repeat([1.0], avg_time_arr_length)

    num_files = len(lidar_files)
    for i in range(num_files):

        lidar_path = lidar_files[i]
        file_id = os.path.splitext(os.path.basename(lidar_path))[0]
        
        # Get corresponding calibration and image
        calib_path = os.path.join(input_calib_dir, f'{file_id}.txt')
        image_path = os.path.join(input_image_dir, f'{file_id}.png')
        
        # Check if files exist
        if not os.path.exists(calib_path):
            print(f'\nWarning: Calibration file not found for {file_id}, skipping...')
            continue
        if not os.path.exists(image_path):
            print(f'\nWarning: Image file not found for {file_id}, skipping...')
            continue

        # Calculate average time
        avg_fill_time = np.mean(last_fill_times)
        avg_total_time = np.mean(last_total_times)

        # Show progress
        sys.stdout.write('\rProcessing {} / {}, '
                         'Avg Fill Time: {:.5f}s, '
                         'Avg Total Time: {:.5f}s, '
                         'Est Time Remaining: {:.3f}s'.format(
                             i, num_files - 1, avg_fill_time, avg_total_time,
                             avg_total_time * (num_files - i)))
        sys.stdout.flush()

        # Start timing
        start_total_time = time.time()

        # Load image to get shape
        image = cv2.imread(image_path)
        img_shape = image.shape[:2]  # (H, W)

        # Convert LiDAR to sparse depth map
        projected_depths = lidar_to_depth_map(lidar_path, calib_path, img_shape)

        # Fill in
        start_fill_time = time.time()
        if fill_type == 'fast':
            final_depths = depth_map_utils.fill_in_fast(
                projected_depths, extrapolate=extrapolate, blur_type=blur_type)
        elif fill_type == 'multiscale':
            final_depths, process_dict = depth_map_utils.fill_in_multiscale(
                projected_depths, extrapolate=extrapolate, blur_type=blur_type,
                show_process=show_process)
        else:
            raise ValueError('Invalid fill_type {}'.format(fill_type))
        end_fill_time = time.time()

        # Display images from process_dict
        if fill_type == 'multiscale' and show_process:
            img_size = (570, 165)
            x_start = 80
            y_start = 50
            x_offset = img_size[0]
            y_offset = img_size[1]
            x_padding = 0
            y_padding = 28

            img_x = x_start
            img_y = y_start
            max_x = 1900

            row_idx = 0
            for key, value in process_dict.items():
                image_jet = cv2.applyColorMap(
                    np.uint8(value / np.amax(value) * 255),
                    cv2.COLORMAP_JET)
                vis_utils.cv2_show_image(
                    key, image_jet,
                    img_size, (img_x, img_y))

                img_x += x_offset + x_padding
                if (img_x + x_offset + x_padding) > max_x:
                    img_x = x_start
                    row_idx += 1
                img_y = y_start + row_idx * (y_offset + y_padding)

                # Save process images
                os.makedirs('process', exist_ok=True)
                cv2.imwrite('process/' + key + '.png', image_jet)

            cv2.waitKey()

        # Save depth images to disk
        if save_depth_maps:
            # Save depth map to a uint16 png (same format as KITTI depth)
            file_path = os.path.join(output_depth_dir, f'{file_id}.png')
            with open(file_path, 'wb') as f:
                depth_image = (final_depths * 256).astype(np.uint16)

                # pypng is used because cv2 cannot save uint16 format images
                writer = png.Writer(width=depth_image.shape[1],
                                    height=depth_image.shape[0],
                                    bitdepth=16,
                                    greyscale=True)
                writer.write(f, depth_image)

        end_total_time = time.time()

        # Update fill times
        last_fill_times = np.roll(last_fill_times, -1)
        last_fill_times[-1] = end_fill_time - start_fill_time

        # Update total times
        last_total_times = np.roll(last_total_times, -1)
        last_total_times[-1] = end_total_time - start_total_time

    print('\nDone!')


if __name__ == "__main__":
    args = parse_args()
    main()
