import os
import yaml
import numpy as np
import torch
from argparse import ArgumentParser

from utils.Scene_3d import Scene_3d

def extract_camera_poses(config_path):
    """提取相机外参并保存为N*4*4的numpy数组"""
    
    # 加载配置文件
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    work_dir = config["work_dir"]
    camera_list = config["optimization_config"]["camera_list"]
    
    print(f"工作目录: {work_dir}")
    print(f"相机列表: {camera_list}")
    
    # 初始化Scene_3d
    scene_3d = Scene_3d(work_dir, config=config)
    
    # 加载相机参数
    scene_3d.load_camera_params(camera_list)
    print(f"已加载 {len(scene_3d.camera_list)} 个原始相机")
    
    # 插值49个，生成相机序列
    # 假设有3个原始相机，inter_num=49会生成 49*(3-1) = 98个相机（索引0-97）
    print("正在插值49个相机...")
    cams = scene_3d.interpolate_camera_params(inter_num=49)
    total_cams = len(cams)
    print(f"生成了 {total_cams} 个相机（inter_num=49）")
    
    # 获取最中间的相机索引
    mid_idx = total_cams // 2
    print(f"最中间相机索引: {mid_idx}")
    
    # 从中间往0（倒序）：mid_idx, mid_idx-1, ..., 1, 0
    cams_mid_to_zero = cams[mid_idx::-1]  # 从mid_idx到0，倒序
    print(f"从中间到第0个: {len(cams_mid_to_zero)} 个相机（索引 {mid_idx} 到 0）")
    
    # 从0往后：0, 1, 2, ..., total_cams-1
    # 注意：第0个已经包含在cams_mid_to_zero中，所以从1开始往后
    cams_zero_to_end = cams[1:]  # 从索引1到最后
    print(f"从第0个往后: {len(cams_zero_to_end)} 个相机（索引 1 到 {total_cams-1}）")
    
    # 组合所有相机：从中间到0 + 从0往后（跳过第0个）
    all_cameras = []
    all_cameras.extend(cams_mid_to_zero)  # 从中间到0（包含第0个）
    all_cameras.extend(cams_zero_to_end)  # 从1往后（跳过第0个，因为已经包含）
    
    print(f"总共组合了 {len(all_cameras)} 个相机")
    print(f"  - 从中间到第0个: {len(cams_mid_to_zero)} 个相机")
    print(f"  - 从第0个往后: {len(cams_zero_to_end)} 个相机")
    
    # 提取所有相机的camtoworld矩阵（4x4）
    camera_poses = []
    for i, cam in enumerate(all_cameras):
        # cam.camtoworld是torch.Tensor，需要转换为numpy
        camtoworld = cam.camtoworld
        if isinstance(camtoworld, torch.Tensor):
            camtoworld = camtoworld.cpu().numpy()
        elif not isinstance(camtoworld, np.ndarray):
            camtoworld = np.array(camtoworld)
        
        # 确保是4x4矩阵
        if camtoworld.shape == (4, 4):
            camera_poses.append(camtoworld)
        else:
            raise ValueError(f"相机 {i} 的camtoworld矩阵形状不正确: {camtoworld.shape}")
    
    # 转换为N*4*4的numpy数组
    camera_poses_array = np.stack(camera_poses, axis=0)  # shape: (N, 4, 4)
    
    print(f"相机外参矩阵形状: {camera_poses_array.shape}")
    
    # 保存到work_dir目录下（3d_result目录下）
    output_dir = work_dir
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, "camera_poses.npy")
    np.save(output_path, camera_poses_array)
    print(f"相机外参已保存到: {output_path}")
    
    # 同时保存一个文本文件记录信息
    info_path = os.path.join(output_dir, "camera_poses_info.txt")
    with open(info_path, 'w') as f:
        f.write(f"相机外参信息\n")
        f.write(f"=============\n\n")
        f.write(f"配置文件: {config_path}\n")
        f.write(f"工作目录: {work_dir}\n")
        f.write(f"原始相机列表: {camera_list}\n")
        f.write(f"总相机数量: {len(all_cameras)}\n")
        f.write(f"矩阵形状: {camera_poses_array.shape}\n")
        f.write(f"\n相机序列构成:\n")
        f.write(f"  - 插值参数: inter_num=49\n")
        f.write(f"  - 总插值相机数: {total_cams}\n")
        f.write(f"  - 中间相机索引: {mid_idx}\n")
        f.write(f"  - 从中间到第0个: {len(cams_mid_to_zero)} 个相机（索引 {mid_idx} 到 0）\n")
        f.write(f"  - 从第0个往后: {len(cams_zero_to_end)} 个相机（索引 1 到 {total_cams-1}）\n")
        f.write(f"  - 总相机数量: {len(all_cameras)}\n")
    
    print(f"相机信息已保存到: {info_path}")
    
    return camera_poses_array

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True,
                      help='Path to config file')
    args = parser.parse_args()
    
    try:
        camera_poses = extract_camera_poses(args.config)
        print(f"\n成功提取 {camera_poses.shape[0]} 个相机外参！")
    except Exception as e:
        print(f"错误: {str(e)}")
        import traceback
        traceback.print_exc()

