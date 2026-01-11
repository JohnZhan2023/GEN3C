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
from toolkit.camera import Camera
import math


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

def move_camera(camera, direction, distance):
    """
    移动相机位置
    direction: 'forward', 'backward', 'left', 'right'
    distance: 移动距离
    """
    camtoworld = camera.camtoworld.clone()
    
    # 获取相机的局部坐标系方向
    # camtoworld矩阵的前3列分别是：右(x), 上(y), 前(z)
    right_dir = camtoworld[:3, 0]  # 右方向
    up_dir = camtoworld[:3, 1]     # 上方向
    forward_dir = camtoworld[:3, 2]  # 前方向（相机法线）
    
    # 计算移动向量
    if direction == 'forward':
        translation = forward_dir * distance
    elif direction == 'backward':
        translation = -forward_dir * distance
    elif direction == 'left':
        translation = -right_dir * distance
    elif direction == 'right':
        translation = right_dir * distance
    else:
        raise ValueError(f"Unknown direction: {direction}")
    
    # 更新相机位置（第4列是位置）
    camtoworld[:3, 3] += translation
    
    # 创建新相机
    new_camera = Camera(
        img_id=camera.img_id,
        camtoworld=camtoworld,
        K=camera.K.clone()
    )
    return new_camera

def rotate_camera(camera, axis, angle_deg):
    """
    旋转相机方向
    axis: 'up', 'down', 'left', 'right'
    angle_deg: 旋转角度（度）
    """
    camtoworld = camera.camtoworld.clone()
    angle_rad = math.radians(angle_deg)
    
    # 获取相机的局部坐标系方向
    right_dir = camtoworld[:3, 0]  # 右方向
    up_dir = camtoworld[:3, 1]     # 上方向
    forward_dir = camtoworld[:3, 2]  # 前方向
    position = camtoworld[:3, 3]   # 位置
    
    # 确定旋转轴
    if axis == 'up':
        # 向上转：绕右轴逆时针旋转
        rotation_axis = right_dir
        rotation_angle = angle_rad
    elif axis == 'down':
        # 向下转：绕右轴顺时针旋转
        rotation_axis = right_dir
        rotation_angle = -angle_rad
    elif axis == 'left':
        # 向左转：绕上轴逆时针旋转
        rotation_axis = up_dir
        rotation_angle = angle_rad
    elif axis == 'right':
        # 向右转：绕上轴顺时针旋转
        rotation_axis = up_dir
        rotation_angle = -angle_rad
    else:
        raise ValueError(f"Unknown axis: {axis}")
    
    # 使用Rodrigues旋转公式
    rotation_axis = rotation_axis / torch.norm(rotation_axis)
    cos_a = math.cos(rotation_angle)
    sin_a = math.sin(rotation_angle)
    
    # Rodrigues旋转矩阵
    K = torch.tensor([
        [0, -rotation_axis[2], rotation_axis[1]],
        [rotation_axis[2], 0, -rotation_axis[0]],
        [-rotation_axis[1], rotation_axis[0], 0]
    ], device=camtoworld.device, dtype=camtoworld.dtype)
    
    R = torch.eye(3, device=camtoworld.device, dtype=camtoworld.dtype) + \
        sin_a * K + \
        (1 - cos_a) * torch.matmul(K, K)
    
    # 旋转相机的方向向量（保持位置不变）
    new_right = R @ right_dir
    new_up = R @ up_dir
    new_forward = R @ forward_dir
    
    # 更新camtoworld矩阵
    camtoworld[:3, 0] = new_right
    camtoworld[:3, 1] = new_up
    camtoworld[:3, 2] = new_forward
    camtoworld[:3, 3] = position  # 位置不变
    
    # 创建新相机
    new_camera = Camera(
        img_id=camera.img_id,
        camtoworld=camtoworld,
        K=camera.K.clone()
    )
    return new_camera

def generate_camera_path_from_config(scene_3d, path_config):
    """
    根据配置文件生成相机路径
    path_config: 包含start_camera_id和actions的字典
    """
    # 获取起始相机
    start_camera_id = path_config['start_camera_id']
    
    # 找到起始相机在camera_list中的索引
    camera_list = scene_3d.camera_list
    start_idx = None
    for i, cam in enumerate(camera_list):
        if cam.img_id == start_camera_id:
            start_idx = i
            break
    
    if start_idx is None:
        raise ValueError(f"找不到ID为{start_camera_id}的相机")
    
    # 获取起始相机
    start_camera = camera_list[start_idx]
    
    # 生成相机序列
    camera_sequence = []
    current_camera = Camera(
        img_id=start_camera.img_id,
        camtoworld=start_camera.camtoworld.clone(),
        K=start_camera.K.clone()
    )
    
    # 处理每个动作
    for action_idx, action in enumerate(path_config['actions']):
        action_type = action['type']
        frames = action['frames']
        amount = action['amount']
        
        print(f"执行动作 {action_idx + 1}: {action_type}, {frames}帧, 幅度: {amount}")
        
        if action_type.startswith('move_'):
            # 移动动作
            direction = action_type.split('_')[1]  # forward, backward, left, right
            total_distance = amount
            distance_per_frame = total_distance / frames
            
            for frame in range(frames):
                current_camera = move_camera(current_camera, direction, distance_per_frame)
                camera_sequence.append(Camera(
                    img_id=len(camera_sequence),
                    camtoworld=current_camera.camtoworld.clone(),
                    K=current_camera.K.clone()
                ))
                
        elif action_type.startswith('rotate_'):
            # 旋转动作
            axis = action_type.split('_')[1]  # up, down, left, right
            total_angle = amount
            angle_per_frame = total_angle / frames
            
            for frame in range(frames):
                current_camera = rotate_camera(current_camera, axis, angle_per_frame)
                camera_sequence.append(Camera(
                    img_id=len(camera_sequence),
                    camtoworld=current_camera.camtoworld.clone(),
                    K=current_camera.K.clone()
                ))
        else:
            raise ValueError(f"未知的动作类型: {action_type}")
    
    print(f"总共生成了 {len(camera_sequence)} 个相机")
    return camera_sequence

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
    print(f"加载背景数据，round_num: {round_num}, add_foreground: {add_foreground}")
    gaussians.load_background(work_dir, round_num, add_foreground)
    
    # 加载特定round的模拟数据
    gaussians.load_simulation(round_num)
    
    return gaussians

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
        
        # 渲染图像
        global_frame_idx = start_frame + frame_idx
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
    
    # 如果提供了相机路径配置文件，使用配置文件生成相机序列
    if args.camera_path_config:
        print(f"使用相机路径配置文件: {args.camera_path_config}")
        with open(args.camera_path_config, 'r') as f:
            path_config = yaml.safe_load(f)
        all_cameras = generate_camera_path_from_config(scene_3d, path_config)
    else:
        # 否则使用原来的插值方法
        print("使用默认相机插值方法")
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
    
    # 如果使用配置文件，需要根据生成的相机数量来分配
    total_cameras = len(all_cameras)
    if args.camera_path_config:
        # 使用配置文件时，将相机序列平均分配到3个round
        frames_per_round = total_cameras // 3
        if frames_per_round > 49:
            frames_per_round = 49
        sequences = {
            1: list(range(0, frames_per_round)),
            2: list(range(frames_per_round, 2 * frames_per_round)),
            3: list(range(2 * frames_per_round, 3 * frames_per_round)),
        }
    else:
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
        if not args.camera_path_config:
            # 限制每个round渲染49帧（仅在使用默认方法时）
            indices = indices[:49]
        current_cameras = [all_cameras[i] for i in indices if i < len(all_cameras)]

        if len(current_cameras) == 0:
            print(f"Round {round_num} 没有可用的相机，跳过")
            continue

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
    parser.add_argument("--camera_path_config", type=str, default=None,
                      help='Path to camera path config file (optional). If provided, will use this to generate camera sequence instead of interpolation.')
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
