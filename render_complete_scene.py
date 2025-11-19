import os
import gc
import yaml
import torch
import imageio
import numpy as np
from argparse import ArgumentParser

from scene.gaussian_model_4d import GaussianModel
from utils.Scene_3d import Scene_3d
from toolkit.render import render_concat_gs

from gsplat.exporter import export_splats
from plyfile import PlyData, PlyElement


def empty_cache():
    torch.cuda.empty_cache()
    gc.collect()

def initialize_scene(work_dir, config, camera_list):
    """初始化Scene_3d对象并设置相机参数"""
    scene_3d = Scene_3d(work_dir, config=config)
    scene_3d.load_camera_params([83, 121, 159])
    return scene_3d

def get_camera_sequence(scene_3d):
    """获取完整的相机序列，生成147帧"""
    cameras = scene_3d.interpolate_camera_params(inter_num=74 )  # 生成147帧
    return cameras

def load_round_data(work_dir, round_num, config):
    """加载特定轮次的模型数据"""
    gaussians = GaussianModel(
        sh_degree=0,
        init_scale=config["simulator_config"]["particle_size"],
        sub_gaussian=config["sub-gaussian"],
        simulation_id=config["simulator_config"]["simulation_entity_id"],
        config=config
    )
    
    # 加载特定round的背景数据
    if config["rate"] == 0:
        add_foreground = False
    else:
        add_foreground = True
    gaussians.load_background(work_dir, round_num, add_foreground)
    
    # 加载特定round的模拟数据
    gaussians.load_simulation(round_num)
    
    return gaussians

def save_frame_as_ply(foreground_data, background_data, work_dir, frame_id):
    """
    将前景和背景高斯数据保存为PLY格式
    
    Args:
        foreground_data: 前景高斯数据字典，包含means, quats, scales, opacities, colors
        background_data: 背景高斯数据字典，包含means, quats, scales, opacities, colors
        work_dir: 工作目录
        frame_id: 帧ID
    """
    # 创建输出目录
    ply_output_dir = os.path.join(work_dir, "3dgs_frames_splat")
    os.makedirs(ply_output_dir, exist_ok=True)
    
    # 获取前景和背景数据
    fg_means = foreground_data['means'].detach().cpu()
    fg_quats = foreground_data['quats'].detach().cpu()
    fg_scales = foreground_data['scales'].detach().cpu()
    fg_opacities = foreground_data['opacities'].detach().cpu()
    fg_colors = foreground_data['colors'].detach().cpu()
    
    bg_means = background_data['means'].detach().cpu()
    bg_quats = background_data['quats'].detach().cpu()
    bg_scales = background_data['scales'].detach().cpu()
    bg_opacities = background_data['opacities'].detach().cpu()
    bg_colors = background_data['colors'].detach().cpu()
    
    # 合并前景和背景数据
    # all_means = torch.cat([fg_means, bg_means], dim=0)
    # all_quats = torch.cat([fg_quats, bg_quats], dim=0)
    # all_scales = torch.cat([fg_scales, bg_scales], dim=0)
    # all_opacities = torch.cat([fg_opacities, bg_opacities], dim=0)
    # all_colors = torch.cat([fg_colors, bg_colors], dim=0)
    all_means = fg_means
    all_quats = fg_quats
    all_scales = fg_scales
    all_opacities = fg_opacities
    all_colors = fg_colors
    # all_means = bg_means
    # all_quats = bg_quats
    # all_scales = bg_scales
    # all_opacities = bg_opacities
    # all_colors = bg_colors

    all_scales = torch.log(all_scales)
    all_opacities = torch.logit(all_opacities)
    
    # 准备球谐函数数据
    # 假设colors是(N, 3)格式，需要转换为(N, 1, 3)格式作为sh0
    n_points = all_colors.shape[0]
    if all_colors.ndim == 2 and all_colors.shape[1] == 3:
        sh0 = all_colors.unsqueeze(1)  # (N, 1, 3)
    elif all_colors.ndim == 3:
        sh0 = all_colors[:, :1, :]  # 取第一组作为sh0
    # 高阶球谐函数设为0（如果没有更高阶数据）
    shN = torch.zeros(n_points, 1, 3)
    
    # 保存PLY文件
    ply_path = os.path.join(ply_output_dir, f"{frame_id:03d}_dynamic.splat")
    
    if export_splats is not None:
        # 使用gsplat的export_splats函数

        export_splats(
            means=all_means,
            scales=all_scales,
            quats=all_quats,
            opacities=all_opacities,
            sh0=sh0,
            shN=shN,
            format="splat",
            save_to=ply_path
        )
    else:
      raise NotImplementedError("export_splats is not installed")

def render_sequence(gaussians, cameras, output_dir, work_dir, start_frame):
    """渲染单个序列的图像"""
    for frame_idx, cam in enumerate(cameras):
        # 获取当前帧的前景数据
        fg_means = gaussians.get_xyz(frame_idx)
        fg_quats = gaussians.get_rotation(frame_idx)
        fg_scales = gaussians.get_scaling(frame_idx)
        fg_opacities = gaussians.get_opacity(frame_idx)
        fg_colors = gaussians.get_features(frame_idx)
        
        foreground_data = {
            'means': fg_means,
            'quats': fg_quats,
            'scales': fg_scales,
            'opacities': fg_opacities,
            'colors': fg_colors
        }
        
        # 获取背景数据
        bg_means = gaussians.get_xyz_bg()
        bg_quats = gaussians.get_rotation_bg()
        bg_scales = gaussians.get_scaling_bg()
        bg_opacities = gaussians.get_opacity_bg()
        bg_colors = gaussians.get_features_bg()
        
        background_data = {
            'means': bg_means,
            'quats': bg_quats,
            'scales': bg_scales,
            'opacities': bg_opacities,
            'colors': bg_colors
        }
        
        # 保存PLY文件
        global_frame_idx = start_frame + frame_idx
        save_frame_as_ply(foreground_data, background_data, work_dir, global_frame_idx)
 
        # 渲染图像
        background_color = [0, 0, 0]
        render_image, _ = render_concat_gs(
            cam, 
            foreground_data, 
            background_data=background_data, 
            background_color=background_color
        )
        
        # 处理渲染结果
        render_image = render_image[..., :3].squeeze(0)
        render_image = render_image.detach().cpu().numpy()
        render_image = (render_image * 255).clip(0, 255).astype(np.uint8)
        
        # 保存图像
        imageio.imsave(os.path.join(output_dir, f"{global_frame_idx:04d}.png"), render_image)

def create_video(output_dir, total_frames, fps=24):
    """将渲染的图像序列合成为视频"""
    images = []
    for i in range(total_frames):
        img_path = os.path.join(output_dir, f"{i:04d}.png")
        images.append(imageio.imread(img_path))
    
    # 保存视频
    video_path = os.path.join(output_dir, "complete_scene.mp4")
    imageio.mimsave(video_path, images, fps=fps)
    print(f"Video saved to: {video_path}")

def run(args):
    # 加载配置
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    work_dir = config["work_dir"]
    camera_list = [83, 121, 159]  # 指定的相机位置
    
    # 创建输出目录
    output_dir = os.path.join(work_dir, "render_complete_scene")
    os.makedirs(output_dir, exist_ok=True)
    
    # 初始化场景和相机
    scene_3d = initialize_scene(work_dir, config, camera_list)
    all_cameras = get_camera_sequence(scene_3d)
    
    # 渲染三段序列
    # 规则：
    # round 1: 从 49 到 0（包含）
    # round 2: 从 0 到 49（包含）
    # round 3: 从 49 到 97（包含）
    # sequences = {
    #     1: list(range(49, -1, -1)),
    #     2: list(range(0, 50)),
    #     3: list(range(49, 98)),
    # }
    sequences = {
        1: list(range(0, 49)),
        2: list(range(49, 98)),
        3: list(range(98, 147)),
        # 4: list(range(147, 196)),
    }   

    start_frame = 0
    total_rendered = 0
    for round_num in range(1, 4):
        print(f"Processing round {round_num}...")

        # 加载对应轮次的模型
        gaussians = load_round_data(work_dir, round_num, config)

        # 选择当前轮次的相机序列
        indices = sequences[round_num]
        # 限制每个round渲染49帧
        indices = indices[:49]
        current_cameras = [all_cameras[i] for i in indices]

        # 渲染当前序列
        render_sequence(gaussians, current_cameras, output_dir, work_dir, start_frame)

        # 更新起始帧与统计
        rendered_this_round = len(current_cameras)
        start_frame += rendered_this_round
        total_rendered += rendered_this_round

        # 清理内存
        empty_cache()

    # 生成最终视频（使用实际渲染帧数）
    create_video(output_dir, total_frames=total_rendered, fps=24)

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True,
                      help='Path to config file')
    args = parser.parse_args()
    
    try:
        run(args)
    except KeyboardInterrupt:
        print("\nReceived keyboard interrupt, shutting down...")
    except Exception as e:
        print(f"Error in main thread: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        print("Rendering completed.")
