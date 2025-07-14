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

def generate_circular_rgbd_from_foreground(foreground_splats, cam_pose_folder, masks_folder=None, output_dir="img_and_depth", scene_info_path=None):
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
    
    # 加载场景尺度信息和相机ID信息
    scene_scale = 1.0
    camera_ids = []
    if scene_info_path and os.path.exists(scene_info_path):
        with open(scene_info_path, 'r') as f:
            scene_info = json.load(f)
        scene_scale = scene_info.get('final_scale', 1.0)
        camera_ids = scene_info.get('camera_ids', [])
        print(f"Loaded scene scale: {scene_scale}")
        print(f"Loaded camera IDs: {camera_ids}")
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
    
    print(f"Applied scene scale {scene_scale} to camera poses")
    print(f"Loaded {len(poses)} camera poses")
    
    # 验证相机ID匹配
    if camera_ids and len(camera_ids) == len(poses):
        print("Camera ID matching verification:")
        for i, camera_id in enumerate(camera_ids):
            print(f"  Image {i}: Camera ID {camera_id}")
    elif camera_ids:
        print(f"Warning: Camera ID count mismatch. Expected {len(camera_ids)}, got {len(poses)}")
    
    # 获取图像尺寸（从内参矩阵推断）
    K = intrinsics[0]
    width = int(K[0, 2] * 2)  # cx * 2
    height = int(K[1, 2] * 2)  # cy * 2
    image_size = (width, height)
    
    # 加载masks（如果提供）并获取正确的图像尺寸
    masks = []
    if masks_folder and os.path.exists(masks_folder):
        print(f"正在加载masks从: {masks_folder}")
        mask_files = sorted([f for f in os.listdir(masks_folder) if f.endswith('.png')])
        for i in range(num_views):
            mask_file = os.path.join(masks_folder, f"{i:03d}.png")
            if os.path.exists(mask_file):
                mask = imageio.imread(mask_file)
                # 确保mask是二值的
                if len(mask.shape) == 3:
                    mask = mask[:, :, 0]  # 取第一个通道
                mask = (mask > 127).astype(np.uint8)  # 二值化
                masks.append(mask)
                
                # 使用第一个mask的尺寸作为标准
                if i == 0:
                    height, width = mask.shape
                    image_size = (width, height)
                    print(f"使用mask尺寸作为图像尺寸: {image_size}")
            else:
                print(f"警告: mask文件不存在 {mask_file}，使用全1mask")
                masks.append(np.ones((height, width), dtype=np.uint8))
        print(f"加载了 {len(masks)} 个masks")
    else:
        print("未提供masks文件夹或文件夹不存在，将不应用mask")
        masks = None
    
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
        
        # 应用mask（如果可用）
        if masks is not None and i < len(masks):
            mask = masks[i].astype(np.float32)  # 预先转换类型
            
            # 检查mask和rgb的尺寸是否匹配，如果不匹配则调整mask大小
            if mask.shape[:2] != rgb.shape[:2]:
                print(f"警告: mask尺寸 {mask.shape[:2]} 与RGB图像尺寸 {rgb.shape[:2]} 不匹配，正在调整mask大小")
                from skimage.transform import resize
                mask = resize(mask, rgb.shape[:2], order=0, preserve_range=True).astype(np.float32)
            
            rgb *= mask[..., None]  # 广播mask到3个通道 [H, W, 3]
            depth *= mask           # 直接应用到2D深度图 [H, W]
        
        rgb_images.append(rgb)
        depth_images.append(depth)
        
        # 保存图像
        rgb_path = os.path.join(output_dir, "rgb", f"rgb_{i:04d}.png")
        depth_path = os.path.join(output_dir, "depth", f"depth_{i:04d}.npy")
        
        # 保存RGB图像
        rgb_uint8 = (rgb * 255).astype(np.uint8)
        imageio.imwrite(rgb_path, rgb_uint8)
        
        # 保存深度图像
        np.save(depth_path, depth)
    
    # 生成视频
    print("正在生成视频...")
    generate_videos(output_dir, fps=30)
    
    print(f"生成完成！")
    print(f"RGB图像保存在: {os.path.join(output_dir, 'rgb')}")
    print(f"深度图像保存在: {os.path.join(output_dir, 'depth')}")

    print(f"视频保存在: {output_dir}")
    print(f"图像尺寸: {image_size}")
    
    return rgb_images, depth_images, poses, intrinsics

def generate_videos(output_dir, fps=30):
    """生成RGB和深度视频"""
    # 生成RGB视频
    rgb_dir = os.path.join(output_dir, "rgb")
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

def load_model_and_classifier(ckpt_path):
    """加载训练好的模型和分类器"""
    gs_path = os.path.join(ckpt_path, "ckpt_9999.pt")
    classifier_path = os.path.join(ckpt_path, "classifier.pt")
    gs_ckpt = torch.load(gs_path, map_location='cuda')
    classifier_ckpt = torch.load(classifier_path, map_location='cuda')

    # 创建分类器
    classifier = torch.nn.Conv2d(16, 2, kernel_size=1).cuda()
    classifier.load_state_dict(classifier_ckpt)
    classifier.eval()
    
    # 获取高斯点参数
    splats = {}
    for k, v in gs_ckpt['splats'].items():
        splats[k] = v.cuda()
    
    return splats, classifier

def segment_gaussians(splats, classifier):
    """对高斯点进行分割"""
    with torch.no_grad():
        # 获取object_dc特征
        objects_dc = splats['objects_dc']  # [N, 16]
        
        # 使用分类器进行预测
        objects_dc = objects_dc.view(-1, 16)
        objects_dc = classifier(objects_dc.unsqueeze(-1).unsqueeze(-1)).squeeze(-1).squeeze(-1)  # [N, 2]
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
    save_dir = args.save_dir
    cam_pose_folder = os.path.join(save_dir, "camera_pose")
    ckpt_folder = os.path.join(save_dir, "3d/ckpts")
    masks_folder = os.path.join(save_dir, "3d/masks")  # 添加masks文件夹路径
    scene_info_path = os.path.join(save_dir, "scene_info.json")  # 添加场景信息文件路径
    
    # 加载模型和分类器
    print("正在加载模型和分类器...")
    splats, classifier = load_model_and_classifier(ckpt_folder)
    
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
        scene_info_path=scene_info_path  # 传递场景信息文件路径
    )
    print(f"RGB-D图像生成完成！共生成 {len(rgb_images)} 张图像")

if __name__ == "__main__":
    main() 