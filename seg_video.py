#!/usr/bin/env python3
"""
基于SAM2的视频分割脚本

使用方法:
    python gaussian_segmenter.py --video_path video.mp4 --output_dir results/

作者: Assistant
"""

import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
import sys
from pathlib import Path
import json
import argparse
import yaml
from utils.graphics import getWorld2View2, getProjectionMatrix

sys.path.append("segment_anything")
from sam2.build_sam import build_sam2_video_predictor

def load_video(video_path):
    """加载视频文件"""
    # 检查视频是否可以打开
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    
    # 获取视频信息
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频总帧数: {total_frames}")
    
    cap.release()
    return video_path

def generate_masks(video_path, sam2_predictor, points=None, negative_points=None, args=None):
    """使用SAM2生成masks"""
    if not video_path.endswith(".mp4"):
        from toolkit.utils import images_to_mp4
        images_to_mp4(video_path, os.path.join(os.path.dirname(video_path), "multiview.mp4"), fps=24)
        video_path = os.path.join(os.path.dirname(video_path), "multiview.mp4")
        if args is not None:
            args.video_path = video_path
    
    # 初始化SAM2（使用视频文件模式）
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = sam2_predictor.init_state(video_path)

        labels = np.ones(len(points), dtype=np.int32)  # 所有点都是前景点
        if negative_points is not None:
            labels = np.concatenate([labels, np.zeros(len(negative_points), dtype=np.int32)])
            points = np.concatenate([points, negative_points])

        # 添加prompt
        frame_idx, object_ids, mask_logits = sam2_predictor.add_new_points_or_box(
            state, 
            0,  # 第一帧
            obj_id=1,
            points=points,
            labels=labels
        )


        
        # 传播到整个视频
        masks_dict = {}
        
        for frame_idx, object_ids, mask_logits in tqdm(
            sam2_predictor.propagate_in_video(state),
            desc="传播masks"
        ):
            if len(mask_logits) > 0:
                # 使用较低的阈值来包含更多的前景区域
                mask = (mask_logits[0] > -0.5).cpu().numpy()  # 降低阈值以包含更多前景
                # 确保mask是2D的
                if mask.ndim == 3:
                    mask = mask[0]  # 取第一个通道
                    
                mask = mask.astype(np.uint8) * 255
                masks_dict[frame_idx] = mask
                
        return masks_dict


def propagate_mask_from_first_frame(video_path, first_frame_mask_path, sam2_predictor, args=None):
    """
    使用已有的第一帧mask直接传播到后续帧
    
    Args:
        video_path: 视频文件路径
        first_frame_mask_path: 第一帧mask图片路径
        sam2_predictor: SAM2预测器
        args: 可选参数
    
    Returns:
        masks_dict: 包含所有帧mask的字典 {frame_idx: mask}
    """
    if not video_path.endswith(".mp4"):
        from toolkit.utils import images_to_mp4
        images_to_mp4(video_path, os.path.join(os.path.dirname(video_path), "multiview.mp4"), fps=24)
        video_path = os.path.join(os.path.dirname(video_path), "multiview.mp4")
        if args is not None:
            args.video_path = video_path
    
    # 加载第一帧的mask
    if not os.path.exists(first_frame_mask_path):
        print(f"错误: 第一帧mask文件不存在: {first_frame_mask_path}")
        return {}
    
    first_mask = cv2.imread(first_frame_mask_path, cv2.IMREAD_GRAYSCALE)
    if first_mask is None:
        print(f"错误: 无法加载第一帧mask: {first_frame_mask_path}")
        return {}
    
    # 将mask转换为二值mask（True/False）
    first_mask_binary = (first_mask > 0)  # 保持为boolean类型
    
    # 确保mask是2D的
    if first_mask_binary.ndim == 3:
        first_mask_binary = first_mask_binary[:, :, 0]  # 取第一个通道
    
    print(f"第一帧mask形状: {first_mask_binary.shape}, 类型: {first_mask_binary.dtype}")
    
    # 初始化SAM2（使用视频文件模式）
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = sam2_predictor.init_state(video_path)
        
        # 将第一帧的mask转换为torch tensor（必须是2D的bool类型）
        first_mask_tensor = torch.from_numpy(first_mask_binary).bool()

        
        # 使用add_new_mask方法添加第一帧的mask
        frame_idx, object_ids, mask_logits = sam2_predictor.add_new_mask(
            state,
            frame_idx=0,  # 第一帧
            obj_id=1,
            mask=first_mask_tensor
        )
        
        print(f"已添加第一帧mask，开始传播到后续帧...")
        
        # 传播到整个视频
        masks_dict = {}
        
        for frame_idx, object_ids, mask_logits in tqdm(
            sam2_predictor.propagate_in_video(state),
            desc="从第一帧mask传播"
        ):
            if len(mask_logits) > 0:
                # 使用阈值将logits转换为二值mask
                mask = (mask_logits[0] > 0.0).cpu().numpy()
                # 确保mask是2D的
                if mask.ndim == 3:
                    mask = mask[0]  # 取第一个通道
                    
                mask = mask.astype(np.uint8) * 255
                masks_dict[frame_idx] = mask
        
        print(f"完成mask传播，共处理 {len(masks_dict)} 帧")
        return masks_dict

def save_results(video_path, masks_dict, output_dir, sky = False):
    """保存分割结果，包括视频和二值mask"""
    print("正在保存结果...")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    if not sky:
        mask_dir = os.path.join(output_dir, "stage1_reconstruction/3d/masks")
        # 定义视频保存路径
        output_path = os.path.join(output_dir, "stage1_reconstruction/segmentation_result.mp4")
    else:
        mask_dir = os.path.join(output_dir, "stage1_reconstruction/3d/sky_masks")
        output_path = os.path.join(output_dir, "sky_segmentation_result.mp4")
    os.makedirs(mask_dir, exist_ok=True)
    
    # 读取视频获取参数
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: fps = 24 # 防止获取不到fps的情况
    
    # --- 修复核心：初始化 out 对象 ---
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # 或者使用 'avc1'
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    # -------------------------------

    # 处理每一帧
    # 注意：这里使用 range(len(masks_dict)) 可能会有问题，因为 masks_dict 的 key 是 frame_idx
    # 建议遍历视频直到结束，或者根据 masks_dict 的最大索引遍历
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    for frame_idx in tqdm(range(num_frames), desc="保存视频和mask"):
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx in masks_dict:
            # 获取mask并确保它是2D的
            mask = masks_dict[frame_idx]
            if mask.ndim == 3:
                mask = mask[0]
            
            # 调整mask大小以匹配视频帧
            if mask.shape[:2] != (height, width):
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            
            # 创建二值mask
            foreground_mask = (mask > 0).astype(np.uint8) * 255
            
            # 保存二值mask图片
            cv2.imwrite(os.path.join(mask_dir, f"{frame_idx:03d}.png"), foreground_mask)
            
            # 创建彩色叠加层用于视频可视化
            colored_mask = np.zeros_like(frame)
            if not sky:
                colored_mask[foreground_mask > 0] = [0, 255, 0]  # 前景用绿色
            else:
                colored_mask[foreground_mask > 0] = [255, 0, 0]  # 天空用蓝色
            
            # 将mask叠加到原始帧上
            alpha = 0.5
            frame = cv2.addWeighted(frame, 1, colored_mask, alpha, 0)
        
        # 写入视频帧
        out.write(frame)
    
    # 释放资源
    cap.release()
    out.release()
    
    print(f"视频已保存到: {output_path}")

def load_colmap_cameras(colmap_dir):
    """加载COLMAP相机参数"""
    cameras = {}
    camera_params = {}
    
    # 读取相机内参
    with open(os.path.join(colmap_dir, "cameras.txt"), "r") as f:
        for line in f:
            if line.startswith("#"):
                continue
            data = line.strip().split()
            camera_id = int(float(data[0]))
            model = data[1]
            width = int(float(data[2]))
            height = int(float(data[3]))
            params = np.array([float(x) for x in data[4:]])
            camera_params[camera_id] = {
                "model": model,
                "width": width,
                "height": height,
                "params": params
            }
    
    # 读取图像位姿
    with open(os.path.join(colmap_dir, "images.txt"), "r") as f:
        for line in f:
            if line.startswith("#"):
                continue
            data = line.strip().split()
            image_id = int(float(data[0]))
            camera_id = int(float(data[8]))
            qw, qx, qy, qz = map(float, data[1:5])
            tx, ty, tz = map(float, data[5:8])
            name = data[9]
            
            # 构建相机外参
            R = np.array([
                [1-2*qy*qy-2*qz*qz, 2*qx*qy-2*qz*qw, 2*qx*qz+2*qy*qw],
                [2*qx*qy+2*qz*qw, 1-2*qx*qx-2*qz*qz, 2*qy*qz-2*qx*qw],
                [2*qx*qz-2*qy*qw, 2*qy*qz+2*qx*qw, 1-2*qx*qx-2*qy*qy]
            ])
            t = np.array([tx, ty, tz])
            
            # 使用image_id作为索引，并合并相机内参
            if camera_id not in camera_params:
                # 使用默认相机参数（SIMPLE_RADIAL模型）
                camera_params[camera_id] = {
                    "model": "SIMPLE_RADIAL",
                    "width": 1920,
                    "height": 1080,
                    "params": np.array([1000.0, 960.0, 540.0, 0.0])  # fx, cx, cy, k1
                }
            
            cameras[image_id] = {
                "R": R,
                "t": t,
                "name": name,
                **camera_params[camera_id]
            }
    
    return cameras

def project_gaussians_to_frame(gaussian_model, camera, width, height):
    """将高斯点投影到图像平面"""
    xyz = gaussian_model["xyz"]  # (N, 3)
    scales = gaussian_model["scales"]  # (N, 3)
    quats = gaussian_model["quats"]  # (N, 4)
    opacities = gaussian_model["opacities"]  # (N)
    
    # 构建相机投影矩阵
    fx, fy = camera["params"][0], camera["params"][0]  # SIMPLE_RADIAL模型
    cx, cy = camera["params"][1], camera["params"][2]
    near, far = 0.1, 100.0
    
    # 构建投影矩阵，确保是float类型
    proj_matrix = torch.tensor([
        [2.0 * fx / width, 0.0, (width - 2.0 * cx) / width, 0.0],
        [0.0, 2.0 * fy / height, (height - 2.0 * cy) / height, 0.0],
        [0.0, 0.0, -(far + near) / (far - near), -2.0 * far * near / (far - near)],
        [0.0, 0.0, -1.0, 0.0]
    ], dtype=torch.float32, device=xyz.device)
    
    # 构建视图矩阵，确保是float类型
    R = camera["R"]  # (3, 3)
    t = camera["t"]  # (3,)
    view_matrix = torch.eye(4, dtype=torch.float32, device=xyz.device)
    view_matrix[:3, :3] = torch.from_numpy(R).float().to(xyz.device)
    view_matrix[:3, 3] = torch.from_numpy(t).float().to(xyz.device)
    
    # 投影变换
    xyz_homo = torch.cat([xyz, torch.ones_like(xyz[:, :1])], dim=-1)  # (N, 4)
    xyz_cam = (view_matrix @ xyz_homo.T).T  # (N, 4)
    
    # 检查点是否在相机前方
    front_mask = xyz_cam[:, 2] > 0  # 在相机前方的点
    
    # 只投影有效的点
    xyz_cam_valid = xyz_cam[front_mask]
    if len(xyz_cam_valid) == 0:
        return torch.zeros((len(xyz), 2), device=xyz.device), torch.zeros(len(xyz), dtype=torch.bool, device=xyz.device)
    
    xyz_proj = (proj_matrix @ xyz_cam_valid.T).T  # (N, 4)
    
    # 透视除法
    xyz_proj = xyz_proj[:, :2] / xyz_proj[:, 2:]  # (N, 2)
    
    # 转换到像素坐标
    x = (xyz_proj[:, 0] * 0.5 + 0.5) * width
    y = (xyz_proj[:, 1] * 0.5 + 0.5) * height
    
    # 创建新的mask
    valid_mask = torch.zeros(len(xyz), dtype=torch.bool, device=xyz.device)
    valid_mask[front_mask] = (
        (x >= 0) & (x < width) &
        (y >= 0) & (y < height)
    )
    
    # 将坐标转换回原始大小
    xyz_proj_full = torch.zeros((len(xyz), 2), device=xyz.device)
    xyz_proj_full[valid_mask] = torch.stack([x[valid_mask[front_mask]], y[valid_mask[front_mask]]], dim=-1)
    
    return xyz_proj_full, valid_mask

def filter_gaussians_by_mask(gaussian_model, masks_dict, cameras, video_path):
    """根据mask筛选高斯点"""
    # 获取视频信息
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    # 初始化计数器
    gaussian_counts = torch.zeros(len(gaussian_model["xyz"]), dtype=torch.int32, device=gaussian_model["xyz"].device)
    
    # 对每一帧进行处理
    for frame_id, mask in tqdm(masks_dict.items(), desc="筛选高斯点"):
        if frame_id not in cameras:
            continue
            
        camera = cameras[frame_id]
        xyz_proj, valid_mask = project_gaussians_to_frame(gaussian_model, camera, width, height)
        
        if valid_mask.any():
            # 将坐标转换为整数索引
            x = xyz_proj[valid_mask, 0].long()
            y = xyz_proj[valid_mask, 1].long()
            
            # 将坐标移到CPU上进行mask索引
            x_cpu = x.cpu().numpy()
            y_cpu = y.cpu().numpy()
            
            # 检查点是否在mask内（mask值为255表示前景）
            mask_values = torch.from_numpy((mask[y_cpu, x_cpu] > 127).astype(np.int32)).to(gaussian_counts.device)
            gaussian_counts[valid_mask] += mask_values
    
    # 计算每个高斯点的属性统计
    scales = gaussian_model["scales"]  # (N, 3)
    opacities = gaussian_model["opacities"]  # (N,)
    xyz = gaussian_model["xyz"]  # (N, 3)
    
    # 计算高斯点的中心位置（使用所有帧的平均位置）
    center_xyz = torch.mean(xyz, dim=0)
    distances = torch.norm(xyz - center_xyz, dim=1)
    
    # 计算scale的统计信息
    max_scales = torch.max(scales, dim=1)[0]
    mean_scale = torch.mean(max_scales)
    std_scale = torch.std(max_scales)
    
    # 计算距离的统计信息
    mean_dist = torch.mean(distances)
    std_dist = torch.std(distances)
    
    # 使用多个条件进行筛选
    # 1. 至少出现在20%的帧中
    min_frames = len(masks_dict) * 0.2
    frame_mask = gaussian_counts >= min_frames
    
    # 2. 不透明度大于阈值
    opacity_mask = opacities > 0.5
    
    # 3. scale在合理范围内（不超过平均值的2个标准差）
    scale_mask = max_scales < (mean_scale + 2 * std_scale)
    
    # 4. 距离在合理范围内（不超过平均值的2个标准差）
    dist_mask = distances < (mean_dist + 2 * std_dist)
    
    # 组合所有条件
    keep_mask = frame_mask & opacity_mask & scale_mask & dist_mask
    
    print(f"原始高斯点数量: {len(gaussian_model['xyz'])}")
    print(f"被mask覆盖的高斯点数量: {keep_mask.sum().item()}")
    print(f"最小帧数要求: {min_frames}帧")
    print(f"不透明度阈值: 0.5")
    print(f"scale阈值: {mean_scale + 2 * std_scale:.4f}")
    print(f"距离阈值: {mean_dist + 2 * std_dist:.4f}")
    
    # 创建新的模型
    filtered_model = {}
    for key in gaussian_model.keys():
        if isinstance(gaussian_model[key], torch.Tensor):
            filtered_model[key] = gaussian_model[key][keep_mask]
    
    result = {
        "splats": filtered_model,
    }
    
    return result

def save_specific_frame(video_path, masks_dict, output_dir, target_frame=121):
    """保存特定帧的分割结果"""
    print(f"正在保存第{target_frame}帧的分割结果...")
    
    # 读取视频
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 跳转到目标帧
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ret, frame = cap.read()
    if not ret:
        print(f"无法读取第{target_frame}帧")
        cap.release()
        return
        
    if target_frame in masks_dict:
        # 获取mask并确保它是2D的
        mask = masks_dict[target_frame]
        if mask.ndim == 3:
            mask = mask[0]  # 取第一个通道
        
        # 调整mask大小以匹配视频帧
        if mask.shape[:2] != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        
        # 创建二值mask
        foreground_mask = (mask > 0).astype(np.uint8)  # 前景mask
        
        # 创建一个全黑的图像
        result = np.zeros_like(frame)
        
        # 只在mask区域内保留原始图像
        result[foreground_mask > 0] = frame[foreground_mask > 0]
        
    else:
        print(f"第{target_frame}帧没有对应的mask")
    
    cap.release()

def save_sky_specific_frame(video_path, masks_dict, output_dir, target_frame=121):
    """保存特定帧的天空分割结果"""
    print(f"正在保存第{target_frame}帧的天空分割结果...")
    
    # 读取视频
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 跳转到目标帧
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ret, frame = cap.read()
    if not ret:
        print(f"无法读取第{target_frame}帧")
        cap.release()
        return
        
    if target_frame in masks_dict:
        # 获取mask并确保它是2D的
        mask = masks_dict[target_frame]
        if mask.ndim == 3:
            mask = mask[0]  # 取第一个通道
        
        # 调整mask大小以匹配视频帧
        if mask.shape[:2] != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        
        # 创建二值mask
        sky_mask = (mask > 0).astype(np.uint8)  # 天空mask
        
        # 创建一个全黑的图像
        result = np.zeros_like(frame)
        
        # 只在天空mask区域内保留原始图像
        result[sky_mask > 0] = frame[sky_mask > 0]
        
        # 保存天空分割结果
        cv2.imwrite(os.path.join(output_dir, "segment_sky.png"), result)
        print(f"已保存天空分割结果到: {os.path.join(output_dir, 'segment_sky.png')}")
        
        # 创建天空mask的可视化（蓝色标记天空区域）
        sky_visualization = frame.copy()
        sky_colored_mask = np.zeros_like(frame)
        sky_colored_mask[sky_mask > 0] = [255, 0, 0]  # 蓝色标记天空
        sky_visualization = cv2.addWeighted(sky_visualization, 0.7, sky_colored_mask, 0.3, 0)
        
        cv2.imwrite(os.path.join(output_dir, "segment_sky_visualization.png"), sky_visualization)
        print(f"已保存天空可视化结果到: {os.path.join(output_dir, 'segment_sky_visualization.png')}")
        
    else:
        print(f"第{target_frame}帧没有对应的天空mask")
    
    cap.release()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, required=False, help="输入视频路径")
    parser.add_argument("--video_path", type=str, required=False, help="输入视频路径")
    parser.add_argument("--output_dir", type=str, required=False, help="输出目录")
    parser.add_argument("--checkpoint", type=str, default="./segment_anything/checkpoints/sam2.1_hiera_large.pt", help="SAM2模型检查点路径")
    parser.add_argument("--model_cfg", type=str, default="configs/sam2.1/sam2.1_hiera_l.yaml", help="SAM2模型配置文件路径")
    args = parser.parse_args()
    if args.config_path is not None:
        with open(args.config_path, "r") as f:
            config = yaml.safe_load(f)
        args.video_path = config["segment_config"]["video_path"]
        args.output_dir = config["work_dir"]
        args.points = config["segment_config"]["points"]
        args.scene_name = config["scene_name"]
        if "negative_points" in config["segment_config"]:
            negative_points = config["segment_config"]["negative_points"]
            print(f"negative_points: {negative_points}")
        else:
            negative_points = None
    
    # 初始化SAM2
    sam2_predictor = build_sam2_video_predictor(args.model_cfg, args.checkpoint)
    
    # 生成前景masks
    print("正在分割前景...")
    foreground_masks_dict = generate_masks(args.video_path, sam2_predictor, args=args, points=args.points, negative_points=negative_points)
    print(args.video_path)
    save_results(args.video_path, foreground_masks_dict, args.output_dir, sky=False)
    
    # 保存第121帧的前景分割结果
    save_specific_frame(args.video_path, foreground_masks_dict, args.output_dir, target_frame=121)

    # 检查是否存在天空示例图片，如果存在则进行天空分割
    examples_sky = f"examples/imgs/{args.scene_name}/sky.png"
    if os.path.exists(examples_sky):
        print("正在分割天空...")
        
        # 获取视频尺寸来设置天空分割点
        cap = cv2.VideoCapture(args.video_path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        
        # 修复：points应该是一个包含点坐标的列表
        # 在图像上方区域添加多个点来更好地分割天空
        sky_points = [
            [width//4, height//10],      # 左上区域
        ]
        
        # 生成天空masks
        sky_masks_dict = generate_masks(args.video_path, sam2_predictor, args=args, points=sky_points, negative_points=None)
        
        # 保存天空分割结果到单独的目录
        save_results(args.video_path, sky_masks_dict, args.output_dir, sky=True)
        
        # 保存第121帧的天空分割结果
        save_sky_specific_frame(args.video_path, sky_masks_dict, args.output_dir, target_frame=121)
        
        print("天空分割完成！")
    else:
        print(f"未找到天空示例图片: {examples_sky}")

 

if __name__ == "__main__":
    main() 