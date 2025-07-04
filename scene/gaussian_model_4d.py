#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import os
import numpy as np
from plyfile import PlyData, PlyElement
import torch
from torch import nn
import torch.nn.functional as F
from io import BytesIO
from simple_knn._C import distCUDA2
from utils.general import inverse_sigmoid, get_expon_lr_func, build_rotation
from utils.graphics import BasicPointCloud
from utils.general import (
    strip_symmetric,
    build_scaling_rotation,
    normal2rotation,
    rotation2normal,
)


class GaussianModel:
    ###### ------------------ Basic Gaussian Attributes ------------------ ######
    def __init__(self, sh_degree=3):
        """
        args:
            previous_gaussian : GaussianModel; We take all of its 3DGS particles, freeze them and use them for rendering only.
        """
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0

        # background gs
        self._xyz_bg = torch.empty(0)
        self._shs_bg = torch.empty(0)
        self._scaling_bg = torch.empty(0)
        self._rotation_bg = torch.empty(0)
        self._opacity_bg = torch.empty(0)
        
        self.setup_functions()

    def setup_functions(self):
        """设置模型使用的函数"""
        pass  # 不再需要任何激活函数

    ###### ------------------ I/O ------------------ ######

    def load_from_work_dir(self, work_dir):
        self.work_dir = work_dir
        self.load_from_ply_frames(work_dir)

    def load_from_ply_frames(self, work_dir):
        """
        从PLY文件加载高斯数据。每一帧都包含完整的高斯参数信息。
        """
        self.work_dir = work_dir

        # load background gs
        background_gs_dir = os.path.join(work_dir, "background/background.pt")

        background_gs = torch.load(background_gs_dir)['splats']
        self._xyz_bg = background_gs['means'].cuda()
        self._shs_bg = torch.cat([background_gs['sh0'], background_gs['shN']], dim=1).cuda()
        self._scaling_bg = background_gs['scales'].cuda()
        self._rotation_bg = background_gs['quats'].cuda()
        self._opacity_bg = background_gs['opacities'].cuda().unsqueeze(1)

        # load foreground gs
        gaussians_dir = os.path.join(work_dir, "gaussians")
        if not os.path.exists(gaussians_dir):
            raise FileNotFoundError(f"Gaussians directory not found: {gaussians_dir}")
            
        # 获取所有PLY文件并按帧号排序
        ply_files = [f for f in os.listdir(gaussians_dir) if f.endswith('.ply')]
        ply_files.sort()  # 确保按帧号顺序排序
        
        if not ply_files:
            raise FileNotFoundError(f"No PLY files found in {gaussians_dir}")
            
        num_frames = len(ply_files)
        print(f"Found {num_frames} PLY files")
        
        # 加载每一帧的完整信息
        for frame_id in range(num_frames):
            frame_path = os.path.join(gaussians_dir, ply_files[frame_id])
            print(f"Loading complete data from frame {frame_id}: {frame_path}")
            
            plydata = PlyData.read(frame_path)
            vertices = plydata['vertex']
            
            # 获取点的数量和球谐系数维度
            num_points = len(vertices['x'])
            sh_properties = [p.name for p in vertices.properties if p.name.startswith('f_dc_')]
            sh_dim = len(sh_properties)
            sh0_dim = 3  # DC项维度固定为3
            shN_dim = sh_dim - sh0_dim  # 剩余的是高阶项
            
            # 提取所有属性
            xyz = torch.tensor(np.stack((vertices['x'], vertices['y'], vertices['z']), axis=1), dtype=torch.float32)
            sh_data = np.stack([vertices[f'f_dc_{i}'] for i in range(sh_dim)], axis=1)
            sh0 = torch.tensor(sh_data[:, :3], dtype=torch.float32).reshape(-1, 1, 3)  # [N, 1, 3]
            shN = torch.tensor(sh_data[:, 3:], dtype=torch.float32).reshape(-1, shN_dim//3, 3)  # [N, K, 3]
            scales = torch.tensor(np.stack((vertices['scale_0'], vertices['scale_1'], vertices['scale_2']), axis=1), dtype=torch.float32)
            rots = torch.tensor(np.stack((vertices['rot_0'], vertices['rot_1'], vertices['rot_2'], vertices['rot_3']), axis=1), dtype=torch.float32)
            opacities = torch.tensor(vertices['opacity'], dtype=torch.float32).reshape(-1, 1)
            
            # 使用setattr存储该帧数据
            setattr(self, f"xyz_{frame_id:03d}", xyz.cuda())
            setattr(self, f"sh0_{frame_id:03d}", sh0.cuda())
            setattr(self, f"shN_{frame_id:03d}", shN.cuda())
            setattr(self, f"scaling_{frame_id:03d}", scales.cuda())
            setattr(self, f"rotation_{frame_id:03d}", rots.cuda())
            setattr(self, f"opacity_{frame_id:03d}", opacities.cuda())
        
        print(f"Successfully loaded {num_frames} frames, each with {num_points} gaussians")
        print(f"SH coefficients: {sh0_dim} (DC) + {shN_dim} (higher-order)")
        
        return True

    def save_first_frame_ply(self, path):
        """保存第一帧的完整高斯信息（包括位置、颜色、不透明度等所有属性）"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # 获取第一帧的数据
        frame_data = self.frame_data[0]
        
        xyz = frame_data['means'].detach().cpu().numpy()
        quats = frame_data['quats'].detach().cpu().numpy()
        scales = frame_data['scales'].detach().cpu().numpy()
        opacities = frame_data['opacities'].detach().cpu().numpy()
        sh0 = frame_data['sh0'].detach().cpu().numpy()  # [N, 1, 3]
        shN = frame_data['shN'].detach().cpu().numpy()  # [N, K, 3]
        
        # 重塑球谐系数
        N = sh0.shape[0]
        sh0 = sh0.reshape(N, -1)  # [N, 3]
        shN = shN.reshape(N, -1)  # [N, K*3]
        all_sh_coeffs = np.concatenate([sh0, shN], axis=1)
        
        # 确保opacities是[N, 1]形状
        if opacities.ndim == 1:
            opacities = opacities[:, None]
            
        normals = np.zeros_like(xyz)  # 占位用的法向量
        
        # 构建数据类型
        dtype_full = [
            ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
        ]
        
        # 添加球谐系数
        for i in range(all_sh_coeffs.shape[1]):
            dtype_full.append((f'f_dc_{i}', 'f4'))
            
        # 添加其他属性
        dtype_full.extend([
            ('opacity', 'f4'),
            ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
            ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4')
        ])
        
        # 合并所有属性
        attributes = np.concatenate([
            xyz, normals, all_sh_coeffs, opacities, scales, quats
        ], axis=1)
        
        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def save_frame_positions_ply(self, frame_id, path):
        """只保存指定帧的位置信息"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # 获取指定帧的位置数据
        frame_data = self.frame_data[frame_id]
        xyz = frame_data['means'].detach().cpu().numpy()
        
        # 构建数据类型（只包含位置信息）
        dtype_simple = [
            ('x', 'f4'), ('y', 'f4'), ('z', 'f4')
        ]
        
        elements = np.empty(xyz.shape[0], dtype=dtype_simple)
        elements[:] = list(map(tuple, xyz))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def save_all_frames(self, output_dir):
        """
        保存所有帧的数据。第一帧保存完整信息，后续帧只保存位置信息。
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存第一帧的完整信息
        first_frame_path = os.path.join(output_dir, f"frame_0000.ply")
        print(f"Saving complete data to first frame: {first_frame_path}")
        self.save_first_frame_ply(first_frame_path)
        
        # 保存后续帧的位置信息
        for frame_id in range(1, len(self.frame_data)):
            frame_path = os.path.join(output_dir, f"frame_{frame_id:04d}.ply")
            print(f"Saving positions to frame {frame_id}: {frame_path}")
            self.save_frame_positions_ply(frame_id, frame_path)
            
        print(f"Successfully saved {len(self.frame_data)} frames")


    ###### ------------------ Basic Gaussian Model ------------------ ######
    def prune_points(self, mask, t=0):
        """对指定帧的点进行剪枝
        
        Args:
            mask: 布尔掩码，True表示要剪枝的点
            t: 时间帧
        """
        valid_points_mask = ~mask
        
        # 获取当前帧的参数名称
        param_names = [f"xyz_{t:03d}", f"sh0_{t:03d}", f"shN_{t:03d}", 
                      f"opacity_{t:03d}", f"scaling_{t:03d}", f"rotation_{t:03d}"]
        
        # 对每个参数进行剪枝
        for param_name in param_names:
            param = getattr(self, param_name)
            setattr(self, param_name, nn.Parameter(param[valid_points_mask].clone()))

        # 更新优化器中的参数
        new_param_groups = []
        for group in self.optimizer.param_groups:
            if any(name in group['name'] for name in param_names):
                old_param = group['params'][0]
                new_param = nn.Parameter(old_param[valid_points_mask].clone())
                group['params'] = [new_param]
            new_param_groups.append(group)
        self.optimizer.param_groups = new_param_groups

        # 更新统计信息
        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def densification_postfix(self, new_xyz, new_features_sh0, new_features_shN, 
                            new_opacities, new_scaling, new_rotation, t=0):
        """在指定帧添加新的高斯点
        
        Args:
            new_xyz: 新的位置
            new_features_sh0: 新的球谐系数DC项
            new_features_shN: 新的球谐系数其他项
            new_opacities: 新的不透明度
            new_scaling: 新的缩放
            new_rotation: 新的旋转
            t: 时间帧
        """
        # 获取当前帧的参数
        xyz = getattr(self, f"xyz_{t:03d}")
        sh0 = getattr(self, f"sh0_{t:03d}")
        shN = getattr(self, f"shN_{t:03d}")
        opacity = getattr(self, f"opacity_{t:03d}")
        scaling = getattr(self, f"scaling_{t:03d}")
        rotation = getattr(self, f"rotation_{t:03d}")

        # 合并新旧参数
        xyz_new = torch.cat([xyz, new_xyz], dim=0)
        sh0_new = torch.cat([sh0, new_features_sh0], dim=0)
        shN_new = torch.cat([shN, new_features_shN], dim=0)
        opacity_new = torch.cat([opacity, new_opacities], dim=0)
        scaling_new = torch.cat([scaling, new_scaling], dim=0)
        rotation_new = torch.cat([rotation, new_rotation], dim=0)

        # 更新参数
        setattr(self, f"xyz_{t:03d}", nn.Parameter(xyz_new))
        setattr(self, f"sh0_{t:03d}", nn.Parameter(sh0_new))
        setattr(self, f"shN_{t:03d}", nn.Parameter(shN_new))
        setattr(self, f"opacity_{t:03d}", nn.Parameter(opacity_new))
        setattr(self, f"scaling_{t:03d}", nn.Parameter(scaling_new))
        setattr(self, f"rotation_{t:03d}", nn.Parameter(rotation_new))

        # 更新优化器
        for group in self.optimizer.param_groups:
            if f"xyz_{t:03d}" in group['name']:
                group['params'] = [getattr(self, f"xyz_{t:03d}")]
            elif f"sh0_{t:03d}" in group['name']:
                group['params'] = [getattr(self, f"sh0_{t:03d}")]
            elif f"shN_{t:03d}" in group['name']:
                group['params'] = [getattr(self, f"shN_{t:03d}")]
            elif f"opacity_{t:03d}" in group['name']:
                group['params'] = [getattr(self, f"opacity_{t:03d}")]
            elif f"scaling_{t:03d}" in group['name']:
                group['params'] = [getattr(self, f"scaling_{t:03d}")]
            elif f"rotation_{t:03d}" in group['name']:
                group['params'] = [getattr(self, f"rotation_{t:03d}")]

        # 更新统计信息
        self.xyz_gradient_accum = torch.zeros((xyz_new.shape[0], 1), device="cuda")
        self.denom = torch.zeros((xyz_new.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((xyz_new.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, t=0, N=2):
        """对指定帧的高斯点进行分裂
        
        Args:
            grads: 梯度
            grad_threshold: 梯度阈值
            scene_extent: 场景范围
            t: 时间帧
            N: 每个点分裂成N个新点
        """
        xyz = getattr(self, f"xyz_{t:03d}")
        sh0 = getattr(self, f"sh0_{t:03d}")
        shN = getattr(self, f"shN_{t:03d}")
        opacity = getattr(self, f"opacity_{t:03d}")
        scaling = getattr(self, f"scaling_{t:03d}")
        rotation = getattr(self, f"rotation_{t:03d}")

        n_init_points = xyz.shape[0]
        # 进一步放宽分裂条件
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[: grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold * 0.2, True, False)  # 进一步降低梯度阈值
        selected_pts_mask = torch.logical_or(  # 使用logical_or而不是logical_and
            selected_pts_mask,
            torch.max(scaling, dim=1).values > self.percent_dense * scene_extent * 0.2,  # 进一步降低缩放阈值
        )

        # 增加分裂的点数
        N = 3  # 每个点分裂成3个新点

        stds = scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N)
        new_rotation = rotation[selected_pts_mask].repeat(N, 1)
        new_sh0 = sh0[selected_pts_mask].repeat(N, 1, 1)
        new_shN = shN[selected_pts_mask].repeat(N, 1, 1)
        new_opacity = opacity[selected_pts_mask].repeat(N, 1)

        self.densification_postfix(
            new_xyz, new_sh0, new_shN, new_opacity, new_scaling, new_rotation, t
        )

        prune_filter = torch.cat(
            (
                selected_pts_mask,
                torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool),
            )
        )
        self.prune_points(prune_filter, t)

    def densify_and_clone(self, grads, grad_threshold, scene_extent, t=0):
        """对指定帧的高斯点进行克隆
        
        Args:
            grads: 梯度
            grad_threshold: 梯度阈值
            scene_extent: 场景范围
            t: 时间帧
        """
        xyz = getattr(self, f"xyz_{t:03d}")
        sh0 = getattr(self, f"sh0_{t:03d}")
        shN = getattr(self, f"shN_{t:03d}")
        opacity = getattr(self, f"opacity_{t:03d}")
        scaling = getattr(self, f"scaling_{t:03d}")
        rotation = getattr(self, f"rotation_{t:03d}")

        # 进一步放宽克隆条件
        selected_pts_mask = torch.where(
            torch.norm(grads, dim=-1) >= grad_threshold * 0.2, True, False  # 进一步降低梯度阈值
        )
        selected_pts_mask = torch.logical_or(  # 使用logical_or而不是logical_and
            selected_pts_mask,
            torch.max(scaling, dim=1).values <= self.percent_dense * scene_extent * 4.0  # 进一步提高缩放阈值
        )

        new_xyz = xyz[selected_pts_mask]
        new_sh0 = sh0[selected_pts_mask]
        new_shN = shN[selected_pts_mask]
        new_opacity = opacity[selected_pts_mask]
        new_scaling = scaling[selected_pts_mask]
        new_rotation = rotation[selected_pts_mask]

        self.densification_postfix(
            new_xyz, new_sh0, new_shN, new_opacity, new_scaling, new_rotation, t
        )

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, t=0):
        """对指定帧的高斯点进行密集化和剪枝
        
        Args:
            max_grad: 最大梯度阈值
            min_opacity: 最小不透明度
            extent: 场景范围
            max_screen_size: 最大屏幕大小
            t: 时间帧
        """
        # 获取当前帧的统计信息
        xyz_gradient_accum = getattr(self, f"xyz_gradient_accum_{t:03d}")
        denom = getattr(self, f"denom_{t:03d}")
        max_radii2D = getattr(self, f"max_radii2D_{t:03d}")
        
        # 打印初始点数
        initial_points = getattr(self, f"xyz_{t:03d}").shape[0]
        print(f"\nFrame {t} - Initial points: {initial_points}")
        
        grads = xyz_gradient_accum / denom
        grads[grads.isnan()] = 0.0

        # 打印克隆前的点数
        points_before_clone = getattr(self, f"xyz_{t:03d}").shape[0]
        self.densify_and_clone(grads, max_grad, extent, t)
        points_after_clone = getattr(self, f"xyz_{t:03d}").shape[0]
        print(f"Frame {t} - After clone: {points_after_clone} (added {points_after_clone - points_before_clone})")

        # 打印分裂前的点数
        points_before_split = getattr(self, f"xyz_{t:03d}").shape[0]
        self.densify_and_split(grads, max_grad, extent, t)
        points_after_split = getattr(self, f"xyz_{t:03d}").shape[0]
        print(f"Frame {t} - After split: {points_after_split} (added {points_after_split - points_before_split})")

        opacity = getattr(self, f"opacity_{t:03d}")
        scaling = getattr(self, f"scaling_{t:03d}")

        # 确保所有张量大小一致
        max_radii2D = getattr(self, f"max_radii2D_{t:03d}")
        if max_radii2D.shape[0] != scaling.shape[0]:
            # 如果大小不一致，重新初始化max_radii2D
            max_radii2D = torch.zeros((scaling.shape[0],), device="cuda")
            setattr(self, f"max_radii2D_{t:03d}", max_radii2D)

        prune_mask = (opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = max_radii2D > max_screen_size
            big_points_ws = scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(
                torch.logical_or(prune_mask, big_points_vs), big_points_ws
            )
            
        # 打印剪枝信息
        points_to_remove = prune_mask.sum().item()
        print(f"Frame {t} - Points to prune: {points_to_remove}")
        
        self.prune_points(prune_mask, t)

        # 打印最终点数和变化
        final_points = getattr(self, f"xyz_{t:03d}").shape[0]
        total_change = final_points - initial_points
        print(f"Frame {t} - Final points: {final_points} (net change: {total_change:+d})")
        print("-" * 50)
        
        # 重置当前帧的统计信息
        num_points = getattr(self, f"xyz_{t:03d}").shape[0]
        setattr(self, f"xyz_gradient_accum_{t:03d}", torch.zeros((num_points, 1), device="cuda"))
        setattr(self, f"denom_{t:03d}", torch.zeros((num_points, 1), device="cuda"))
        setattr(self, f"max_radii2D_{t:03d}", torch.zeros((num_points,), device="cuda"))

    def add_densification_stats(self, viewspace_point_tensor_grad, update_filter, t=0):
        """添加密集化统计信息
        
        Args:
            viewspace_point_tensor_grad: 视空间点张量的梯度
            update_filter: 更新过滤器
            t: 时间帧
        """
        # 获取当前帧的统计信息
        xyz_gradient_accum = getattr(self, f"xyz_gradient_accum_{t:03d}")
        denom = getattr(self, f"denom_{t:03d}")
        
        # 增加梯度累积的强度
        xyz_gradient_accum[update_filter] += torch.norm(
            viewspace_point_tensor_grad[update_filter], dim=-1, keepdim=True  # 使用所有维度的梯度
        ) * 2.0  # 增加梯度权重
        
        denom[update_filter] += 0.5  # 减小分母增长速度，使得梯度累积更显著
        
        # 更新统计信息
        setattr(self, f"xyz_gradient_accum_{t:03d}", xyz_gradient_accum)
        setattr(self, f"denom_{t:03d}", denom)

###### ------------------ Training ------------------ ######

    def training_4d_setup(self, frames_num):
        """为每一帧设置优化参数
        
        Args:
            frames_num: 总帧数
        """
        self.percent_dense = 0.01
        
        # 为每一帧创建独立的统计信息
        for t_idx in range(frames_num):
            # 获取当前帧的点数
            num_points = getattr(self, f"xyz_{t_idx:03d}").shape[0]
            
            # 为每一帧设置独立的统计信息
            setattr(self, f"xyz_gradient_accum_{t_idx:03d}", torch.zeros((num_points, 1), device="cuda"))
            setattr(self, f"denom_{t_idx:03d}", torch.zeros((num_points, 1), device="cuda"))
            setattr(self, f"max_radii2D_{t_idx:03d}", torch.zeros((num_points), device="cuda"))

        optimize_params = []
        
        # 为每一帧设置参数
        for t_idx in range(frames_num):
            # 位置参数
            optimize_params.append({
                "params": [getattr(self, f"xyz_{t_idx:03d}")],
                "lr": 0.01,
                "name": f"xyz_{t_idx:03d}",
            })
            # 球谐系数参数 - sh0
            optimize_params.append({
                "params": [getattr(self, f"sh0_{t_idx:03d}")],
                "lr": 0.01,
                "name": f"sh0_{t_idx:03d}",
            })
            # 球谐系数参数 - shN
            optimize_params.append({
                "params": [getattr(self, f"shN_{t_idx:03d}")],
                "lr": 0.01,
                "name": f"shN_{t_idx:03d}",
            })
            # 不透明度参数
            optimize_params.append({
                "params": [getattr(self, f"opacity_{t_idx:03d}")],
                "lr": 0.01,
                "name": f"opacity_{t_idx:03d}",
            })
            # 缩放参数
            optimize_params.append({
                "params": [getattr(self, f"scaling_{t_idx:03d}")],
                "lr": 0.01,
                "name": f"scaling_{t_idx:03d}",
            })
            # 旋转参数
            optimize_params.append({
                "params": [getattr(self, f"rotation_{t_idx:03d}")],
                "lr": 0.01,
                "name": f"rotation_{t_idx:03d}",
            })

        self.optimizer = torch.optim.Adam(optimize_params, lr=0.0, eps=1e-15, betas=(0.0, 0.99))
        
        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=0.01,
            lr_final=0.01,
            lr_delay_mult=0.01,
            max_steps=1000,
        )

###### ------------------ Getters ------------------ ######

    def get_xyz_at_frame(self, tid):
        """
        获取指定帧的所有高斯点位置
        
        Args:
            tid (int): 时间戳/帧号
            
        Returns:
            torch.Tensor: 所有高斯点的位置，形状为[N, 3]
        """
        # 直接返回tensor，不转换为numpy
        xyz = getattr(self, f"xyz_{tid:03d}")
        return xyz

    def get_xyz(self, t=0):
        """获取指定帧的高斯点位置"""
        return getattr(self, f"xyz_{t:03d}")
    
    def get_features(self, t=0):
        """获取指定帧的特征（球谐系数）"""
        sh0 = getattr(self, f"sh0_{t:03d}")
        shN = getattr(self, f"shN_{t:03d}")
        return torch.cat([sh0, shN], dim=1)
    
    def get_opacity(self, t=0):
        """获取指定帧的不透明度
        
        Args:
            t: 时间帧
        """
        return getattr(self, f"opacity_{t:03d}")
    
    def get_scaling(self, t=0):
        """获取指定帧的缩放
        
        Args:
            t: 时间帧
        """
        return getattr(self, f"scaling_{t:03d}")
    
    def get_rotation(self, t=0):
        """获取指定帧的旋转
        
        Args:
            t: 时间帧
        """
        return getattr(self, f"rotation_{t:03d}")
    
    def get_xyz_bg(self):
        """获取背景高斯点位置"""
        return self._xyz_bg
    
    def get_features_all(self, t=0):
        """获取指定帧的所有特征（包括背景）"""
        features = self.get_features(t)
        return torch.cat([self._shs_bg, features], dim=0)
    
    def get_opacity_all(self, t=0):
        """获取指定帧的所有不透明度（包括背景点）
        
        Args:
            t: 时间帧
        """
        opacity_bg = self._opacity_bg
        opacity = self.get_opacity(t)
        return torch.cat([opacity_bg, opacity], dim=0).squeeze(1)
    
    def get_scaling_all(self, t=0):
        """获取指定帧的所有缩放（包括背景点）
        
        Args:
            t: 时间帧
        """
        scaling_bg = self._scaling_bg
        scaling = self.get_scaling(t)
        return torch.cat([scaling_bg, scaling], dim=0)
    
    def get_rotation_all(self, t=0):
        """获取指定帧的所有旋转（包括背景点）
        
        Args:
            t: 时间帧
        """
        rotation_bg = self._rotation_bg
        rotation = self.get_rotation(t)
        return torch.cat([rotation_bg, rotation], dim=0)
