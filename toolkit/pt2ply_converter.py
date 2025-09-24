#!/usr/bin/env python3
"""
3D Gaussian Splatting PT to PLY Converter

This script converts 3D Gaussian Splatting .pt files to .ply format using gsplat exporter.

Usage:
    python pt2ply_converter.py --pt_path <path_to_pt_file> [--output_name <output_name>]

Example:
    python pt2ply_converter.py --pt_path 3d_result/jar/foreground/foreground.pt
    python pt2ply_converter.py --pt_path 3d_result/jar/foreground/foreground.pt --output_name custom_name.ply
"""

import os
import sys
import argparse
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any

# Add gsplat to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'gsplat'))

try:
    from gsplat.exporter import export_splats
except ImportError:
    print("错误: 无法导入gsplat.exporter模块")
    print("请确保gsplat模块已正确安装")
    sys.exit(1)


def load_gaussian_data(pt_path: str) -> Dict[str, torch.Tensor]:
    """
    从.pt文件加载3D高斯数据
    
    Args:
        pt_path: .pt文件路径
    
    Returns:
        包含高斯参数的字典
    """
    if not os.path.exists(pt_path):
        raise FileNotFoundError(f"PT文件不存在: {pt_path}")
    
    try:
        data = torch.load(pt_path, map_location='cpu')
        print(f"成功加载PT文件: {pt_path}")
        
        # 检查数据结构
        if 'splats' in data:
            splats = data['splats']
            print(f"找到splats数据，包含键: {list(splats.keys())}")
            return splats
        else:
            print(f"数据结构: {list(data.keys())}")
            # 假设数据直接包含高斯参数
            return data
            
    except Exception as e:
        raise RuntimeError(f"加载PT文件失败: {e}")


def validate_gaussian_tensors(splats: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    验证并预处理高斯张量数据
    
    Args:
        splats: 包含高斯参数的字典
    
    Returns:
        验证并处理后的高斯参数字典
    """
    required_keys = ['means', 'scales', 'quats', 'opacities']
    
    # 检查必需的键
    for key in required_keys:
        if key not in splats:
            # 尝试常见的替代键名
            alt_keys = {
                'means': ['xyz', 'positions', 'centers'],
                'scales': ['scaling', 'scale'],
                'quats': ['rotations', 'rotation', 'quaternions'],
                'opacities': ['opacity', 'alpha']
            }
            
            found = False
            for alt_key in alt_keys.get(key, []):
                if alt_key in splats:
                    splats[key] = splats[alt_key]
                    print(f"使用 '{alt_key}' 作为 '{key}'")
                    found = True
                    break
            
            if not found:
                raise ValueError(f"缺少必需的参数: {key}")
    
    # 确保所有张量在CPU上
    for key in required_keys:
        if isinstance(splats[key], torch.Tensor):
            splats[key] = splats[key].detach().cpu()
        else:
            splats[key] = torch.tensor(splats[key])
    
    # 验证张量形状
    n_points = splats['means'].shape[0]
    print(f"检测到 {n_points} 个高斯点")
    
    assert splats['means'].shape == (n_points, 3), f"means形状错误: {splats['means'].shape}"
    assert splats['scales'].shape == (n_points, 3), f"scales形状错误: {splats['scales'].shape}"
    assert splats['quats'].shape == (n_points, 4), f"quats形状错误: {splats['quats'].shape}"
    assert splats['opacities'].shape == (n_points,), f"opacities形状错误: {splats['opacities'].shape}"
    
    return splats


def prepare_spherical_harmonics(splats: Dict[str, torch.Tensor], n_points: int) -> tuple:
    """
    准备球谐函数数据
    
    Args:
        splats: 高斯参数字典
        n_points: 高斯点数量
    
    Returns:
        (sh0, shN) 元组
    """
    # 查找球谐函数数据
    sh_keys = [k for k in splats.keys() if k.startswith('sh') or k.startswith('features') or k == 'colors']
    
    if 'sh0' in splats:
        sh0 = splats['sh0'].detach().cpu()
        if sh0.shape == (n_points, 3):
            sh0 = sh0.unsqueeze(1)  # 转换为 (N, 1, 3)
    elif 'colors' in splats:
        colors = splats['colors'].detach().cpu()
        if colors.shape == (n_points, 3):
            sh0 = colors.unsqueeze(1)  # 转换为 (N, 1, 3)
        else:
            sh0 = torch.zeros(n_points, 1, 3)
    else:
        # 使用默认颜色
        print("未找到颜色/sh0数据，使用默认灰色")
        sh0 = torch.ones(n_points, 1, 3) * 0.5
    
    # 查找高阶球谐函数
    shN_candidates = [k for k in sh_keys if k != 'sh0' and k != 'colors']
    if shN_candidates:
        shN_key = shN_candidates[0]
        shN = splats[shN_key].detach().cpu()
        print(f"使用 {shN_key} 作为高阶球谐函数")
    else:
        # 默认高阶球谐函数 (为0)
        shN = torch.zeros(n_points, 1, 3)
    
    # 确保形状正确
    if shN.ndim == 2 and shN.shape[1] % 3 == 0:
        # 重塑为 (N, K, 3) 格式
        K = shN.shape[1] // 3
        shN = shN.reshape(n_points, K, 3)
    elif shN.ndim == 3:
        # 已经是正确格式
        pass
    else:
        # 使用默认值
        shN = torch.zeros(n_points, 1, 3)
    
    print(f"sh0形状: {sh0.shape}, shN形状: {shN.shape}")
    return sh0, shN


def convert_pt_to_ply(pt_path: str, output_path: Optional[str] = None) -> str:
    """
    将.pt文件转换为.ply格式
    
    Args:
        pt_path: 输入的.pt文件路径
        output_path: 输出的.ply文件路径，如果为None则自动生成
    
    Returns:
        输出文件的路径
    """
    # 加载数据
    print(f"正在加载: {pt_path}")
    splats = load_gaussian_data(pt_path)
    
    # 验证数据
    print("验证高斯数据...")
    splats = validate_gaussian_tensors(splats)
    
    n_points = splats['means'].shape[0]
    
    # 准备球谐函数
    print("准备球谐函数数据...")
    sh0, shN = prepare_spherical_harmonics(splats, n_points)
    
    # 确定输出路径
    if output_path is None:
        pt_file = Path(pt_path)
        output_path = str(pt_file.parent / f"{pt_file.stem}.ply")
    
    # 执行转换
    print(f"正在转换为PLY格式...")
    try:
        export_splats(
            means=splats['means'],
            scales=splats['scales'], 
            quats=splats['quats'],
            opacities=splats['opacities'],
            sh0=sh0,
            shN=shN,
            format="ply",
            save_to=output_path
        )
        print(f"✅ 转换完成: {output_path}")
        print(f"📊 统计信息: {n_points} 个高斯点")
        return output_path
        
    except Exception as e:
        raise RuntimeError(f"PLY导出失败: {e}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="将3D Gaussian Splatting .pt文件转换为.ply格式",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python pt2ply_converter.py --pt_path 3d_result/jar/foreground/foreground.pt
  python pt2ply_converter.py --pt_path foreground.pt --output_name custom.ply
        """
    )
    
    parser.add_argument(
        '--pt_path', 
        type=str, 
        required=True,
        help='输入的.pt文件路径'
    )
    
    parser.add_argument(
        '--output_name',
        type=str,
        help='输出的.ply文件名（可选），如果不指定则使用原文件名'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='显示详细信息'
    )
    
    args = parser.parse_args()
    
    try:
        # 处理输出路径
        output_path = None
        if args.output_name:
            pt_dir = os.path.dirname(os.path.abspath(args.pt_path))
            output_path = os.path.join(pt_dir, args.output_name)
        
        # 执行转换
        result_path = convert_pt_to_ply(args.pt_path, output_path)
        
        if args.verbose:
            file_size = os.path.getsize(result_path) / (1024 * 1024)  # MB
            print(f"📁 输出文件大小: {file_size:.2f} MB")
        
    except Exception as e:
        print(f"❌ 转换失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
