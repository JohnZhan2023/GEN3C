import cv2
import numpy as np
import os
from glob import glob
from typing import Tuple, List
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
from utils.camera import Camera
import math

from depth_diff_gaussian_rasterization_min import GaussianRasterizationSettings, GaussianRasterizer
# this is the own customed in HUGS paper
from diff_gaussian_rasterization import GaussianRasterizer as GaussianRasterizer_hugs
from torchvision.transforms import ToPILImage

def flow_to_rgb(flow: np.ndarray) -> np.ndarray:
    """
    将光流场转换为RGB可视化图像
    
    Args:
        flow: 光流场，shape为(H, W, 2)
        
    Returns:
        RGB图像，shape为(H, W, 3)
    """
    # 计算光流的大小和方向
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    
    # 创建HSV图像
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    
    # 方向映射到色调H
    hsv[..., 0] = angle * 180 / np.pi / 2
    # 大小映射到饱和度S，归一化到[0, 255]
    hsv[..., 1] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    # 值V设为255
    hsv[..., 2] = 255
    
    # 转换为RGB
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return rgb

def compute_flow(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """
    计算两帧之间的光流
    
    Args:
        img1: 第一帧图像
        img2: 第二帧图像
        
    Returns:
        光流场
    """
    # 转换为灰度图
    gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
    
    # 计算光流
    flow = cv2.calcOpticalFlowFarneback(
        gray1, gray2,
        None,
        pyr_scale=0.5,    # 金字塔缩放系数
        levels=3,         # 金字塔层数
        winsize=15,       # 窗口大小
        iterations=3,     # 迭代次数
        poly_n=5,         # 多项式展开的阶数
        poly_sigma=1.2,   # 高斯标准差
        flags=0
    )
    
    return flow

def process_image_sequence(input_dir: str, output_dir: str):
    """
    处理图像序列，计算并可视化光流
    
    Args:
        input_dir: 输入图像目录
        output_dir: 输出目录
    """
    # 获取所有图像文件
    image_files = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        image_files.extend(glob(os.path.join(input_dir, ext)))
    image_files = sorted(image_files)
    
    if len(image_files) < 2:
        print(f"错误：在 {input_dir} 中找到的图像少于2张")
        return
    
    print(f"找到 {len(image_files)} 张图像")
    
    # 处理每对相邻帧
    for i in tqdm(range(len(image_files) - 1), desc="处理图像对"):
        # 读取图像
        img1 = cv2.imread(image_files[i])
        img2 = cv2.imread(image_files[i + 1])
        
        # 确保图像被正确读取
        if img1 is None or img2 is None:
            print(f"警告：无法读取图像 {image_files[i]} 或 {image_files[i + 1]}")
            continue
            
        # 转换为RGB
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
        
        # 计算光流
        flow = compute_flow(img1, img2)
        
        # 保存光流数据
        flow_path = os.path.join(output_dir, f'flow_{i}.npy')
        np.save(flow_path, flow)

        # 可视化光流并保存为图片
        # hsv = np.zeros_like(img1)
        # hsv[..., 1] = 255

        # mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        # hsv[..., 0] = ang * 180 / np.pi / 2
        # hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        # flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

        # flow_vis_path = os.path.join("", f'flow_vis_{i}.png')
        # cv2.imwrite(flow_vis_path, cv2.cvtColor(flow_rgb, cv2.COLOR_RGB2BGR))


def get_optical_flow(gs_data, prev_gs_data, camera: Camera):
    viewmatrix, full_proj_transform, fovx, fovy, campos= camera.get_graphics_camera()
    height, width = camera.height, camera.width
    tanfovx = math.tan(fovx * 0.5)
    tanfovy = math.tan(fovy * 0.5)
    bg_color = torch.zeros(3, device="cuda:0", dtype=torch.float32)


    raster_settings = GaussianRasterizationSettings(
        image_height=height,
        image_width=width,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=viewmatrix,
        projmatrix=full_proj_transform,
        sh_degree=0,  # 使用3阶球谐函数
        campos=campos,
        prefiltered=False,
        debug=True  # 开启调试模式
    )
    rasterizer = GaussianRasterizer_hugs(raster_settings=raster_settings)
    means3D = gs_data['means']
    opacity = gs_data['opacities']
    scales = gs_data['scales']
    rotations = gs_data['quats']
    sh0 = gs_data['sh0']
    shN = gs_data['shN']
    shs = torch.cat([sh0, shN], dim=1)
    # 基本设置
    means2D = torch.zeros(means3D.shape[0], 3, device=means3D.device, dtype=torch.float32, requires_grad=True)
    feats3D = torch.zeros(means3D.shape[0], 20, device=means3D.device, dtype=torch.float32)
    
    uv_curr = proj_uv(means3D, camera)
    prev_means3D = prev_gs_data['means']
    prev_uv = proj_uv(prev_means3D, camera)
    delta_uv = uv_curr - prev_uv

    rendered_image, _, feats, depth, flow = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=None,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None,
        feats3D=feats3D,
        delta=delta_uv
    )

    rendered_image = torch.clamp(rendered_image, 0.0, 1.0)

    # 保存图像
    image_pil = ToPILImage()(rendered_image)
    image_pil.save("rendered_image.png")
    print(f"渲染图像已保存到: rendered_image.png")

    
  
def proj_uv(xyz: torch.Tensor, camera: Camera):
    """
    将3D点投影到相机平面上得到UV坐标
    
    Args:
        xyz: torch.Tensor [N, 3] 世界坐标系下的3D点
        camera: Camera对象，包含相机内外参
        
    Returns:
        torch.Tensor [N, 2] UV坐标
    """
    device = xyz.device
    N = xyz.shape[0]
    
    # 1. 世界坐标转相机坐标
    # 将3D点转换为齐次坐标
    points_3d_homo = torch.cat([xyz, torch.ones(N, 1, device=device)], dim=1)  # [N, 4]
    
    # 应用世界到相机变换
    worldtocam = camera.worldtocam.to(device)
    points_cam = (worldtocam @ points_3d_homo.T).T  # [N, 4]
    
    # 2. 投影到图像平面
    # 提取相机内参
    fx, fy = camera.K[0, 0], camera.K[1, 1]
    cx, cy = camera.K[0, 2], camera.K[1, 2]
    
    # 透视投影
    x_cam = points_cam[:, 0] / (points_cam[:, 2] + 1e-8)  # 防止除零
    y_cam = points_cam[:, 1] / (points_cam[:, 2] + 1e-8)
    
    # 相机坐标转像素坐标
    u = fx * x_cam + cx
    v = fy * y_cam + cy
    
    return torch.stack([u, v], dim=1)  # [N, 2]


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='计算和可视化图像序列的光流')
    parser.add_argument('--input_dir', help='输入图像目录')
    parser.add_argument('--output_dir', help='输出目录')
    
    args = parser.parse_args()
    
    process_image_sequence(args.input_dir, args.output_dir) 