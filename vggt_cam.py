# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import os
import glob
import argparse
import copy
import numpy as np
import torch.nn.functional as F
from pathlib import Path
import trimesh
import pycolmap

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images_square
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.helper import create_pixel_coordinate_grid, randomly_limit_trues
from vggt.dependency.np_to_pycolmap import batch_np_matrix_to_pycolmap_wo_track

# Configure CUDA settings
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

def run_VGGT(model, images, dtype, resolution=518):
    """运行VGGT模型获取相机参数和深度图"""
    # images: [B, 3, H, W]
    assert len(images.shape) == 4
    assert images.shape[1] == 3

    # hard-coded to use 518 for VGGT
    images = F.interpolate(images, size=(resolution, resolution), mode="bilinear", align_corners=False)

    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=dtype):
            images = images[None]  # add batch dimension
            aggregated_tokens_list, ps_idx = model.aggregator(images)

        # Predict Cameras
        pose_enc = model.camera_head(aggregated_tokens_list)[-1]
        # Extrinsic and intrinsic matrices, following OpenCV convention (camera from world)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
        # Predict Depth Maps
        depth_map, depth_conf = model.depth_head(aggregated_tokens_list, images, ps_idx)

    extrinsic = extrinsic.squeeze(0).cpu().numpy()
    intrinsic = intrinsic.squeeze(0).cpu().numpy()
    depth_map = depth_map.squeeze(0).cpu().numpy()
    depth_conf = depth_conf.squeeze(0).cpu().numpy()
    return extrinsic, intrinsic, depth_map, depth_conf

def rename_colmap_recons_and_rescale_camera(
    reconstruction, image_paths, original_coords, img_size, shift_point2d_to_original_res=False, shared_camera=False
):
    """重命名COLMAP重建结果并重新缩放相机参数"""
    rescale_camera = True

    for pyimageid in reconstruction.images:
        # Reshaped the padded&resized image to the original size
        # Rename the images to the original names
        pyimage = reconstruction.images[pyimageid]
        pycamera = reconstruction.cameras[pyimage.camera_id]
        pyimage.name = image_paths[pyimageid - 1]

        if rescale_camera:
            # Rescale the camera parameters
            pred_params = copy.deepcopy(pycamera.params)

            real_image_size = original_coords[pyimageid - 1, -2:]
            resize_ratio = max(real_image_size) / img_size
            pred_params = pred_params * resize_ratio
            real_pp = real_image_size / 2
            pred_params[-2:] = real_pp  # center of the image

            pycamera.params = pred_params
            pycamera.width = real_image_size[0]
            pycamera.height = real_image_size[1]

        if shift_point2d_to_original_res:
            # Also shift the point2D to original resolution
            top_left = original_coords[pyimageid - 1, :2]

            for point2D in pyimage.points2D:
                point2D.xy = (point2D.xy - top_left) * resize_ratio

        if shared_camera:
            # If shared_camera, all images share the same camera
            # no need to rescale any more
            rescale_camera = False

    return reconstruction

def process_image_folder(input_folder, output_folder, conf_thres_value=5.0, max_points_for_colmap=100000, split_processing=True):
    """
    处理输入文件夹中的所有图片，并输出COLMAP格式的3D重建结果
    
    Args:
        input_folder (str): 输入图片文件夹路径
        output_folder (str): 输出结果文件夹路径
        conf_thres_value (float): 深度置信度阈值
        max_points_for_colmap (int): 最大3D点数
        split_processing (bool): 是否分奇偶处理
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # bfloat16 is supported on Ampere GPUs (Compute Capability 8.0+) 
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    print(f"使用设备: {device}")
    print(f"使用数据类型: {dtype}")

    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)
    sparse_dir = os.path.join(output_folder, "sparse")
    os.makedirs(sparse_dir, exist_ok=True)

    # Initialize the model and load the pretrained weights.
    print("正在加载VGGT模型...")
    model = VGGT()
    _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
    model.load_state_dict(torch.hub.load_state_dict_from_url(_URL))
    model.eval()
    model = model.to(device)
    print("模型加载完成")

    # 获取所有图片文件
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(input_folder, ext)))
        image_files.extend(glob.glob(os.path.join(input_folder, ext.upper())))
    
    if not image_files:
        print(f"在文件夹 {input_folder} 中没有找到图片文件")
        return
    
    print(f"找到 {len(image_files)} 张图片")
    
    # 排序图片文件以确保一致性
    image_files.sort()
    
    if split_processing and len(image_files) > 50:
        print("图片数量较多，将分奇偶两组处理...")
        
        # 分成奇数组和偶数组
        odd_files = image_files[::2]   # 奇数索引 (0, 2, 4, ...)
        even_files = image_files[1::2] # 偶数索引 (1, 3, 5, ...)
        
        print(f"奇数组: {len(odd_files)} 张图片")
        print(f"偶数组: {len(even_files)} 张图片")
        
        # 处理奇数组
        print("\n=== 处理奇数组 ===")
        odd_results = process_image_batch(odd_files, model, device, dtype, conf_thres_value, max_points_for_colmap//2)
        
        # 处理偶数组
        print("\n=== 处理偶数组 ===")
        even_results = process_image_batch(even_files, model, device, dtype, conf_thres_value, max_points_for_colmap//2)
        
        # 合并结果
        print("\n=== 合并结果 ===")
        merged_results = merge_results(odd_results, even_results, odd_files, even_files)
        
        # 保存合并后的结果
        save_merged_results(merged_results, output_folder, sparse_dir)
        
    else:
        print("直接处理所有图片...")
        results = process_image_batch(image_files, model, device, dtype, conf_thres_value, max_points_for_colmap)
        save_results(results, image_files, output_folder, sparse_dir)

def process_image_batch(image_files, model, device, dtype, conf_thres_value, max_points_for_colmap):
    """处理一批图片"""
    # 获取基础文件名列表
    base_image_path_list = [os.path.basename(path) for path in image_files]
    
    # Load images and original coordinates
    # Load Image in 1024, while running VGGT with 518
    vggt_fixed_resolution = 518
    img_load_resolution = 1024

    print(f"正在加载和预处理 {len(image_files)} 张图片...")
    images, original_coords = load_and_preprocess_images_square(image_files, img_load_resolution)
    images = images.to(device)
    original_coords = original_coords.to(device)
    
    print("正在运行VGGT进行相机和深度估计...")
    # Run VGGT to estimate camera and depth
    # Run with 518x518 images
    extrinsic, intrinsic, depth_map, depth_conf = run_VGGT(model, images, dtype, vggt_fixed_resolution)
    points_3d = unproject_depth_map_to_point_map(depth_map, extrinsic, intrinsic)

    # 使用前向传播模式（不使用BA）
    shared_camera = False  # 在前向传播模式下，我们不支持共享相机
    camera_type = "PINHOLE"  # 在前向传播模式下，我们只支持PINHOLE相机

    image_size = np.array([vggt_fixed_resolution, vggt_fixed_resolution])
    num_frames, height, width, _ = points_3d.shape

    points_rgb = F.interpolate(
        images, size=(vggt_fixed_resolution, vggt_fixed_resolution), mode="bilinear", align_corners=False
    )
    points_rgb = (points_rgb.cpu().numpy() * 255).astype(np.uint8)
    points_rgb = points_rgb.transpose(0, 2, 3, 1)

    # (S, H, W, 3), with x, y coordinates and frame indices
    points_xyf = create_pixel_coordinate_grid(num_frames, height, width)

    # 添加调试信息
    print(f"深度置信度统计:")
    print(f"  最小值: {depth_conf.min():.3f}")
    print(f"  最大值: {depth_conf.max():.3f}")
    print(f"  平均值: {depth_conf.mean():.3f}")
    print(f"  中位数: {np.median(depth_conf):.3f}")
    print(f"  置信度阈值: {conf_thres_value}")
    
    conf_mask = depth_conf >= conf_thres_value
    print(f"  满足阈值的点数: {conf_mask.sum()}")
    
    # 如果点数太少，降低阈值
    if conf_mask.sum() < 1000:
        print(f"  点数太少，降低置信度阈值到 {conf_thres_value * 0.5}")
        conf_thres_value = conf_thres_value * 0.5
        conf_mask = depth_conf >= conf_thres_value
        print(f"  降低阈值后的点数: {conf_mask.sum()}")
    
    # 最多写入指定数量的3d点到colmap重建对象
    conf_mask = randomly_limit_trues(conf_mask, max_points_for_colmap)
    print(f"  最终选择的点数: {conf_mask.sum()}")

    points_3d = points_3d[conf_mask]
    points_xyf = points_xyf[conf_mask]
    points_rgb = points_rgb[conf_mask]

    return {
        'points_3d': points_3d,
        'points_xyf': points_xyf,
        'points_rgb': points_rgb,
        'extrinsic': extrinsic,
        'intrinsic': intrinsic,
        'image_size': image_size,
        'original_coords': original_coords.cpu().numpy(),
        'base_image_path_list': base_image_path_list,
        'shared_camera': shared_camera,
        'camera_type': camera_type,
        'vggt_fixed_resolution': vggt_fixed_resolution
    }

def merge_results(odd_results, even_results, odd_files, even_files):
    """合并奇数组和偶数组的结果"""
    print("合并点云数据...")
    
    # 合并点云数据
    merged_points_3d = np.concatenate([odd_results['points_3d'], even_results['points_3d']], axis=0)
    merged_points_rgb = np.concatenate([odd_results['points_rgb'], even_results['points_rgb']], axis=0)
    
    # 合并相机参数
    merged_extrinsic = np.concatenate([odd_results['extrinsic'], even_results['extrinsic']], axis=0)
    merged_intrinsic = np.concatenate([odd_results['intrinsic'], even_results['intrinsic']], axis=0)
    merged_original_coords = np.concatenate([odd_results['original_coords'], even_results['original_coords']], axis=0)
    
    # 合并图片路径
    merged_image_paths = odd_results['base_image_path_list'] + even_results['base_image_path_list']
    
    # 重新生成points_xyf，需要调整帧索引
    odd_num_frames = len(odd_files)
    even_num_frames = len(even_files)
    total_frames = odd_num_frames + even_num_frames
    
    # 为偶数组的points_xyf调整帧索引
    even_points_xyf = even_results['points_xyf'].copy()
    even_points_xyf[:, 2] += odd_num_frames  # 调整帧索引
    
    merged_points_xyf = np.concatenate([odd_results['points_xyf'], even_points_xyf], axis=0)
    
    print(f"合并后总点数: {len(merged_points_3d)}")
    print(f"合并后总帧数: {total_frames}")
    
    return {
        'points_3d': merged_points_3d,
        'points_xyf': merged_points_xyf,
        'points_rgb': merged_points_rgb,
        'extrinsic': merged_extrinsic,
        'intrinsic': merged_intrinsic,
        'image_size': odd_results['image_size'],  # 使用相同的图像尺寸
        'original_coords': merged_original_coords,
        'base_image_path_list': merged_image_paths,
        'shared_camera': odd_results['shared_camera'],
        'camera_type': odd_results['camera_type'],
        'vggt_fixed_resolution': odd_results['vggt_fixed_resolution']
    }

def save_merged_results(results, output_folder, sparse_dir):
    """保存合并后的结果"""
    print("正在转换为COLMAP格式...")
    
    # 创建COLMAP重建对象
    reconstruction = batch_np_matrix_to_pycolmap_wo_track(
        results['points_3d'],
        results['points_xyf'],
        results['points_rgb'],
        results['extrinsic'],
        results['intrinsic'],
        results['image_size'],
        shared_camera=results['shared_camera'],
        camera_type=results['camera_type'],
    )

    reconstruction_resolution = results['vggt_fixed_resolution']

    reconstruction = rename_colmap_recons_and_rescale_camera(
        reconstruction,
        results['base_image_path_list'],
        results['original_coords'],
        img_size=reconstruction_resolution,
        shift_point2d_to_original_res=True,
        shared_camera=results['shared_camera'],
    )

    print(f"正在保存重建结果到 {sparse_dir}")
    reconstruction.write(sparse_dir)

    # 保存点云用于快速可视化
    points_pc = trimesh.PointCloud(results['points_3d'], colors=results['points_rgb'])
    points_pc.export(os.path.join(sparse_dir, "points.ply"))
    
    print(f"所有图片处理完成！结果已保存到 {output_folder}")
    print(f"COLMAP重建结果保存在: {sparse_dir}")
    print(f"点云文件保存在: {os.path.join(sparse_dir, 'points.ply')}")

def save_results(results, image_files, output_folder, sparse_dir):
    """保存单次处理的结果"""
    print("正在转换为COLMAP格式...")
    
    reconstruction = batch_np_matrix_to_pycolmap_wo_track(
        results['points_3d'],
        results['points_xyf'],
        results['points_rgb'],
        results['extrinsic'],
        results['intrinsic'],
        results['image_size'],
        shared_camera=results['shared_camera'],
        camera_type=results['camera_type'],
    )

    reconstruction_resolution = results['vggt_fixed_resolution']

    reconstruction = rename_colmap_recons_and_rescale_camera(
        reconstruction,
        results['base_image_path_list'],
        results['original_coords'],
        img_size=reconstruction_resolution,
        shift_point2d_to_original_res=True,
        shared_camera=results['shared_camera'],
    )

    print(f"正在保存重建结果到 {sparse_dir}")
    reconstruction.write(sparse_dir)

    # 保存点云用于快速可视化
    points_pc = trimesh.PointCloud(results['points_3d'], colors=results['points_rgb'])
    points_pc.export(os.path.join(sparse_dir, "points.ply"))
    
    print(f"所有图片处理完成！结果已保存到 {output_folder}")
    print(f"COLMAP重建结果保存在: {sparse_dir}")
    print(f"点云文件保存在: {os.path.join(sparse_dir, 'points.ply')}")

if __name__ == "__main__":
    # 设置命令行参数解析
    parser = argparse.ArgumentParser(description='使用VGGT模型处理图片文件夹并输出COLMAP格式的3D重建结果')
    parser.add_argument('--input', '-i', type=str, required=True, 
                       help='输入图片文件夹路径')
    parser.add_argument('--output', '-o', type=str, required=True, 
                       help='输出结果文件夹路径')
    parser.add_argument('--conf_thres', type=float, default=2.0,
                       help='深度置信度阈值 (默认: 1.0)')
    parser.add_argument('--max_points', type=int, default=100000,
                       help='最大3D点数 (默认: 100000)')
    parser.add_argument('--no_split', action='store_true',
                       help='禁用奇偶分组处理')
    
    args = parser.parse_args()
    
    # 检查输入文件夹是否存在
    if not os.path.exists(args.input):
        print(f"错误：输入文件夹 '{args.input}' 不存在")
        exit(1)
    
    # 处理图片文件夹
    process_image_folder(args.input, args.output, args.conf_thres, args.max_points, not args.no_split)