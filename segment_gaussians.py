import torch
import os
import json
from pathlib import Path
import numpy as np
import math
import imageio
from tqdm import tqdm
import yaml
from gsplat.rendering import rasterization_2dgs
from sam2.build_sam import build_sam2_video_predictor
from seg_video import load_video, generate_masks, save_results
import cv2


def generate_circular_rgbd_from_foreground(foreground_splats, cam_pose_folder, masks_folder=None, output_dir="img_and_depth", scene_info_path=None, args=None):
    """
    从前景高斯点生成绕着物体一圈的RGB-D图像，并应用mask
    
    Args:
        foreground_splats: 前景高斯点数据字典
        cam_pose_folder: 相机位姿文件夹路径
        masks_folder: masks文件夹路径，如果提供则应用mask到RGB和深度图像
        output_dir: 输出文件夹路径 (默认"img_and_depth")
        scene_info_path: 场景信息文件路径，用于加载场景尺度
    
    Returns:
        tuple: (rgb_images, depth_images, poses, intrinsics)
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "rgb"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "depth"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "masked_rgb"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "masked_depth_img"), exist_ok=True)
    
    # 加载场景尺度信息和相机ID信息
    scene_scale = 1.0
    camera_ids = []
    if scene_info_path and os.path.exists(scene_info_path):
        with open(scene_info_path, 'r') as f:
            scene_info = json.load(f)
        scene_scale = scene_info.get('final_scale', 1.0)
        camera_ids = scene_info.get('camera_ids', [])
    else:
        print("Warning: No scene info file found, using default scale 1.0")
    
    # 加载相机位姿和内参
    poses = []
    intrinsics = []
    num_views = len(os.listdir(cam_pose_folder))
    
    for i in range(num_views):
        pose_data = np.load(os.path.join(cam_pose_folder, f"camera_{i:04d}.npz"))
        # 假设文件中包含K和camtoworld
        K = pose_data['K']  # 相机内参矩阵 [3, 3]
        camtoworld = pose_data['camtoworld']  # 相机外参矩阵 [4, 4]
        
        # 应用场景尺度修正到相机位姿
        # camtoworld[:3, 3] /= scene_scale
        
        poses.append(camtoworld)
        intrinsics.append(K)
    # camera_path = os.path.join(args.save_dir, "3d", "camera_paths", "default.json")
    # from toolkit.camera import load_cameras_from_path
    # poses, intrinsics = load_cameras_from_path(camera_path)

    
    print(f"Applied scene scale {scene_scale} to camera poses")
    print(f"Loaded {len(poses)} camera poses")

    
    # 获取图像尺寸（从内参矩阵推断）
    K = intrinsics[0]
    width = int(K[0, 2] * 2)  # cx * 2
    height = int(K[1, 2] * 2)  # cy * 2
    image_size = (width, height)
    
    # 渲染RGB-D图像
    rgb_images = []
    depth_images = []
    
    print("预处理高斯点数据...")
    means = foreground_splats['means'].cpu().numpy()
    quats = foreground_splats['quats'].cpu().numpy()
    scales = np.exp(foreground_splats['scales'].cpu().numpy())
    opacities = 1.0 / (1.0 + np.exp(-foreground_splats['opacities'].cpu().numpy()))

    # 处理球谐函数系数

    sh0 = foreground_splats['sh0'].cpu().numpy()
    shN = foreground_splats['shN'].cpu().numpy()
    colors = np.concatenate([sh0, shN], axis=1)

    # 转换为torch张量并移动到GPU（只做一次）
    means_tensor = torch.from_numpy(means).float().cuda()
    quats_tensor = torch.from_numpy(quats).float().cuda()
    scales_tensor = torch.from_numpy(scales).float().cuda()
    opacities_tensor = torch.from_numpy(opacities).float().cuda()
    colors_tensor = torch.from_numpy(colors).float().cuda()
    
    print("正在渲染RGB-D图像...")
    for i, (pose, intrinsic) in enumerate(tqdm(zip(poses, intrinsics), desc="渲染进度")):
        # 只转换相机参数
        viewmat = np.linalg.inv(pose)
        viewmat_tensor = torch.from_numpy(viewmat).float().cuda().unsqueeze(0)
        intrinsic_tensor = torch.from_numpy(intrinsic).float().cuda().unsqueeze(0)
        
        # 渲染RGB和深度 - 参考utils/Scene_3d.py的处理方式
        (
            render_colors,
            render_alphas,
            render_normals,
            normals_from_depth,
            render_distort,
            render_median,
            info,
        ) = rasterization_2dgs(
            means=means_tensor,
            quats=quats_tensor,
            scales=scales_tensor,
            opacities=opacities_tensor,
            colors=colors_tensor,
            viewmats=viewmat_tensor,
            Ks=intrinsic_tensor,
            width=width,
            height=height,
            packed=False,
            absgrad=False,
            sparse_grad=False,
            sh_degree=0,
            render_mode="RGB+ED",
            near_plane=0.2,
            far_plane=200.0,
            radius_clip=0.0,
        )
        
        # 提取RGB和深度
        rgb = render_colors[0, ..., :3].cpu().detach().numpy()  # [H, W, 3]
        depth = render_median[0, ...].cpu().detach().numpy()    # 可能是 [H, W] 或 [H, W, 1]
        
        # 确保depth是2D
        if depth.ndim == 3:
            depth = depth.squeeze(-1)  # 移除最后一个维度，从 [H, W, 1] 变为 [H, W]
        
        rgb_images.append(rgb)
        depth_images.append(depth)
        
        # 保存图像
        rgb_path = os.path.join(output_dir, "rgb", f"rgb_{i:04d}.png")

        # 保存RGB图像
        rgb_uint8 = (rgb * 255).astype(np.uint8)
        imageio.imwrite(rgb_path, rgb_uint8)
        
        # 保存深度图像
        # np.save(depth_path, depth)
    sam2_predictor = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml", "segment_anything/checkpoints/sam2.1_hiera_large.pt")
    rgb_dir = os.path.join(output_dir, "rgb")
    masks = generate_masks(rgb_dir, sam2_predictor, points=args.points, negative_points=args.negative_points)
    kernel = np.ones((2, 2), np.uint8) 
    for i in range(len(masks)):
        mask_path = os.path.join(output_dir, "masked_rgb", f"mask_{i:04d}.png")
        mask = masks[i]
        # 归一化到0~1
        if mask.max() > 1.0:
            mask = mask / 255.0
        # 转成uint8
        mask_uint8 = (mask > 0.5).astype(np.uint8)
        # 膨胀
        mask_dilated = cv2.dilate(mask_uint8, kernel, iterations=1)
        # 再转回float32
        mask = mask_dilated.astype(np.float32)
        # 后续处理...
        # print(f"mask range: {mask.min()}, {mask.max()}")
        mask_path = os.path.join(output_dir, "masked_rgb", f"mask_{i:04d}.png")
        mask_uint8_img = (rgb_images[i]*mask[..., None]*255).astype(np.uint8)
        imageio.imwrite(mask_path, mask_uint8_img)
        # 保存对应的depth为npy
        depth = depth_images[i] * mask
        depth_path = os.path.join(output_dir, "depth", f"depth_{i:04d}.npy")
        np.save(depth_path, depth)
        depth_img_path = os.path.join(output_dir, "masked_depth_img", f"depth_{i:04d}.png")
        depth_vis = depth.copy()
        valid = np.isfinite(depth_vis) & (depth_vis > 0)
        if np.any(valid):
            depth_vis = (depth_vis - depth_vis[valid].min()) / (depth_vis[valid].max() - depth_vis[valid].min())
            depth_vis = (depth_vis * 255).astype(np.uint8)
        else:
            depth_vis = np.zeros_like(depth_vis, dtype=np.uint8)
        imageio.imwrite(depth_img_path, depth_vis)
            
    
    generate_videos(output_dir, fps=24)

    
    return rgb_images, depth_images, poses, intrinsics

def generate_videos(output_dir, fps=30):
    """生成RGB和深度视频"""
    # 生成RGB视频
    rgb_dir = os.path.join(output_dir, "masked_rgb")
    rgb_video_path = os.path.join(output_dir, "rgb_video.mp4")
    generate_video_from_images(rgb_dir, rgb_video_path, fps)
    
def generate_video_from_images(image_dir, video_path, fps=30):
    """从PNG图像生成视频"""
    # 获取所有PNG文件
    png_files = [f for f in os.listdir(image_dir) if f.endswith('.png')]
    png_files.sort()  # 按文件名排序
    
    if not png_files:
        print(f"警告：在 {image_dir} 中没有找到PNG文件")
        return
    
    # 创建视频写入器
    with imageio.get_writer(video_path, fps=fps) as writer:
        for png_file in png_files:
            img_path = os.path.join(image_dir, png_file)
            img = imageio.imread(img_path)
            writer.append_data(img)
    
    print(f"RGB视频已保存到: {video_path}")


def segment_gaussians(splats, classifier_dict):
    """对高斯点进行分割"""
    with torch.no_grad():
        # 获取object_dc特征
        objects_dc = splats['objects_dc']  # [N, 16]
        # 创建与训练时相同的模型结构
        classifier = torch.nn.Linear(3, 2)
        classifier.load_state_dict(classifier_dict)
        classifier.cuda()
        # 使用分类器进行预测
        objects_dc = objects_dc.view(-1, 3)
        objects_dc = classifier(objects_dc)
        objects_dc_cls = torch.softmax(objects_dc, dim=-1)  # [N, 2]
        classification = objects_dc_cls.argmax(dim=-1)  # [N]
        
        # 获取前景和背景的索引
        foreground_mask = classification == 1  # 假设1表示前景
        background_mask = classification == 0  # 假设0表示背景
        
        # 分离前景和背景的高斯点
        foreground_splats = {}
        background_splats = {}
        
        for k, v in splats.items():
            foreground_splats[k] = v[foreground_mask].cpu()
            background_splats[k] = v[background_mask].cpu()
            
        return foreground_splats, background_splats

def save_gaussians(splats, save_path):
    """保存高斯点"""
    # 创建保存目录
    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 将所有张量转换为CPU并保存
    save_dict = {
        'splats': {k: v.cpu() for k, v in splats.items()},
    }
    torch.save(save_dict, save_path)

def main():
    # 设置路径
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_path', type=str, required=False, help='保存结果的目录')
    args = parser.parse_args()
    if args.config_path is not None:
        with open(args.config_path, "r") as f:
            config = yaml.safe_load(f)
        args.save_dir = config["work_dir"]
        args.points = config["segment_config"]["points"]
        if "negative_points" in config["segment_config"]:
            args.negative_points = config["segment_config"]["negative_points"]
        else:
            args.negative_points = None
    save_dir = args.save_dir
    cam_pose_folder = os.path.join(save_dir, "camera_pose")
    ckpt_folder = os.path.join(save_dir, "3d/ckpts")
    masks_folder = os.path.join(save_dir, "3d/masks")  # 添加masks文件夹路径
    scene_info_path = os.path.join(save_dir, "scene_info.json")  # 添加场景信息文件路径
    
    # 加载模型
    print("正在加载模型...")
    ckpt = torch.load(os.path.join(ckpt_folder, "ckpt_9999.pt"))
    splats = ckpt["splats"]
    classifier = ckpt["classifier"]
    
    # 进行分割
    print("正在进行分割...")
    foreground_splats, background_splats = segment_gaussians(splats, classifier)
    
    # 保存分割结果
    print("正在保存分割结果...")
    save_gaussians(foreground_splats, f"{save_dir}/foreground/foreground.pt")
    save_gaussians(background_splats, f"{save_dir}/background/background.pt")
    
    # 打印统计信息
    print(f"分割完成！")
    print(f"前景高斯点数量: {len(foreground_splats['means'])}")
    print(f"背景高斯点数量: {len(background_splats['means'])}")
    
    # 生成RGB-D图像
    print("正在生成RGB-D图像...")
    output_dir = f"{save_dir}/rgbd"
    rgb_images, depth_images, poses, intrinsics = generate_circular_rgbd_from_foreground(
        foreground_splats=foreground_splats,
        cam_pose_folder=cam_pose_folder,
        masks_folder=masks_folder,  # 传递masks文件夹路径
        output_dir=output_dir,
        scene_info_path=scene_info_path,
        args=args
    )
    print(f"RGB-D图像生成完成！共生成 {len(rgb_images)} 张图像")

if __name__ == "__main__":
    main() 