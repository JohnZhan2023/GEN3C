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
    cameras = scene_3d.interpolate_camera_params(inter_num=74)  # 生成147帧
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

def render_sequence(gaussians, cameras, output_dir, start_frame):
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
        global_frame_idx = start_frame + frame_idx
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
    frames_per_round = 49
    for round_num in range(1, 4):
        print(f"Processing round {round_num}...")
        
        # 加载对应轮次的模型
        gaussians = load_round_data(work_dir, round_num, config)
        
        # 获取当前轮次对应的相机序列
        start_idx = (round_num - 1) * frames_per_round
        end_idx = start_idx + frames_per_round
        current_cameras = all_cameras[start_idx:end_idx]
        
        # 渲染当前序列
        render_sequence(gaussians, current_cameras, output_dir, start_idx)
        
        # 清理内存
        empty_cache()
    
    # 生成最终视频
    create_video(output_dir, total_frames=147, fps=24)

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
