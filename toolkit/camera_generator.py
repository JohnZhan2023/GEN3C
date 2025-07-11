import os
import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # 需要这个来支持3D绘图
from scipy.spatial.transform import Rotation as R

def parse_matrix(matrix_str):
    """解析相机矩阵字符串为numpy数组"""
    rows = matrix_str.strip().split('] [')
    matrix = []
    for row in rows:
        row = row.replace('[', '').replace(']', '')
        matrix.append(list(map(float, row.split())))
    return np.array(matrix)

def load_and_scale_cameras(json_path, scale_factor=2.0, target_frames=None):
    """
    读取相机位姿并调整旋转半径
    
    Args:
        json_path: JSON文件路径
        scale_factor: 缩放因子，用于调整旋转半径
        target_frames: 指定要处理的帧数范围，如果为None则处理所有帧
    
    Returns:
        dict: 调整后的相机位姿字典，按帧组织
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # 获取所有帧
    frames = sorted(data.keys(), key=lambda x: int(x.replace('frame', '')))
    if target_frames is not None:
        frames = frames[:target_frames]
    
    # 获取所有相机ID
    cam_ids = sorted(data[frames[0]].keys())  # 假设第一帧包含所有相机
    
    # 读取相机位姿
    cameras_dict = {}
    for frame in frames:
        cameras_dict[frame] = {}
        for cam_id in cam_ids:
            matrix_str = data[frame][cam_id]
            matrix = parse_matrix(matrix_str).transpose(1, 0)
            matrix = matrix[:, [1, 2, 0, 3]]
            matrix[:3, 1] *= -1.
            # 将位置缩小100倍（因为原始数据是放大了100倍的）
            matrix[:3, 3] /= 100.0
            cameras_dict[frame][cam_id] = matrix
    
    # 对每个相机调整旋转半径（以原点为中心）
    for cam_id in cam_ids:
        for frame in frames:
            matrix = cameras_dict[frame][cam_id]
            # 获取当前位置（相对于原点）
            pos = matrix[:3, 3]
            # 保持方向不变，调整距离
            pos = pos * scale_factor
            # 更新位置
            matrix[:3, 3] = pos
    
    return cameras_dict

def transform_matrix_to_str(matrix):
    """将4x4矩阵转换为特定格式的字符串"""
    matrix = matrix.copy()  # 创建副本以免修改原始数据
    
    # 1. 位置放大100倍
    matrix[:3, 3] *= 100
    
    # 2. Y轴取反
    matrix[:3, 1] *= -1.
    
    # 3. 轴顺序调整为ZXY
    matrix = matrix[:, [2, 0, 1, 3]].T
    
    # 4. 转换为字符串，保留6位小数
    matrix_str = ""
    for i in range(4):
        row = matrix[i]
        row_str = "[" + " ".join([f"{val:.6f}" for val in row]) + "] "
        matrix_str += row_str
    
    return matrix_str

def save_cameras_to_json(cameras_dict, output_path):
    """保存相机参数为JSON文件"""
    all_frames_data = {}
    
    for frame, cam_dict in cameras_dict.items():
        all_frames_data[frame] = {}
        for cam_id, matrix in cam_dict.items():
            all_frames_data[frame][cam_id] = transform_matrix_to_str(matrix)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(all_frames_data, f, indent=4)

if __name__ == "__main__":
    # 读取并调整相机位姿
    input_path = "submodules/ReCamMaster/example_test_data/cameras/camera_extrinsics.json"
    scale_factor = 2.3  # 将旋转半径放大2倍
    cameras_dict = load_and_scale_cameras(input_path, scale_factor=scale_factor, target_frames=81)
    
    # 保存调整后的相机参数
    output_path = "3d_result/recam_jam/cameras/camera_extrinsics.json"
    save_cameras_to_json(cameras_dict, output_path)
    
  