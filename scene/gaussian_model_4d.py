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
import trimesh
import numpy as np

def load_physical_params(phys_dir: str, frame_id: int) -> torch.Tensor:
    """加载physical_params作为前景高斯点"""
    params_path = os.path.join(phys_dir, f"{frame_id:04d}.npy")
    params = np.load(params_path)[None, ...]
    return torch.from_numpy(params).float()

def analyze_tensor_stats(name, tensor):
    arr = tensor.detach().cpu().numpy()
    print(f"[{name}] shape: {arr.shape}, min: {arr.min():.4f}, max: {arr.max():.4f}, mean: {arr.mean():.4f}, std: {arr.std():.4f}")

class GaussianModel:
    ###### ------------------ Basic Gaussian Attributes ------------------ ######
    def __init__(self, sh_degree=3, sub_gaussian=0, init_scale=0.03, subgaussian_size_min=0.001, subgaussian_size_max=0.01, dt=0.01, simulation_id=None, config=None):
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
        self.init_scale = init_scale  # 添加init_scale参数
        self.subgaussian_size_min = subgaussian_size_min
        self.subgaussian_size_max = subgaussian_size_max
        self.dt = float(dt)
        self.simulation_id = simulation_id
        self.config = config

        # background gs
        self._xyz_bg = torch.empty(0)
        self._shs_bg = torch.empty(0)
        self._scaling_bg = torch.empty(0)
        self._rotation_bg = torch.empty(0)
        self._opacity_bg = torch.empty(0)
        self._original_bg_count = 0  # 记录原始背景高斯球的数量
        
        # 添加梯度统计相关的属性
        self._xyz_bg_grad_accum = None  # 累积的位置梯度
        self._xyz_bg_grad_n = None      # 梯度计数器
        self._last_densification_step = 0  # 上次致密化的步数
        self._densification_interval = 500  # 致密化间隔
        self._grad_threshold = 0.005     # 梯度阈值
        self._max_bg_gaussians = 500000  # 最大背景高斯数量

        self.sub_gaussian = sub_gaussian

        self.setup_functions()

    def setup_functions(self):
        """设置模型使用的函数"""
        pass  # 不再需要任何激活函数

    ###### ------------------ I/O ------------------ ######

    def load_normal_background(self, work_dir, T = 49, simulation_id=None):
        """加载普通的背景高斯（用于优化）
        
        Args:
            work_dir: 工作目录
        """
        self.num_frames = T
        self.work_dir = work_dir
        background_gs_dir = os.path.join(work_dir, "background/background.pt")
        background_gs = torch.load(background_gs_dir)['splats']
        self._xyz_bg = background_gs['means'].cuda().requires_grad_(True)
        self._shs_bg = background_gs['sh0'].cuda().requires_grad_(True)
        self._scaling_bg = background_gs['scales'].cuda().requires_grad_(True)
        self._rotation_bg = background_gs['quats'].cuda().requires_grad_(True)
        self._opacity_bg = background_gs['opacities'].cuda().unsqueeze(1).requires_grad_(True)
        
        # 记录原始背景高斯球的数量
        self._original_bg_count = self._xyz_bg.shape[0]

        # 初始化时间属性，设置为可学习的参数，使用float类型
        num_bg_gaussians = self._xyz_bg.shape[0]
        self._t0_bg = torch.nn.Parameter(torch.ones(num_bg_gaussians, dtype=torch.float32, device=self._xyz_bg.device)*24, requires_grad=True)
        self._duration_bg = torch.nn.Parameter(torch.full((num_bg_gaussians,), 24.0, dtype=torch.float32, device=self._xyz_bg.device), requires_grad=True)

    def load_optimized_background(self, work_dir):
        """加载优化后的背景高斯
        
        Args:
            work_dir: 工作目录
        """
        background_gs_dir = os.path.join(work_dir, "optimized_background/background.pt")
            
        background_gs = torch.load(background_gs_dir)['splats']
        self._xyz_bg = background_gs['means'].cuda().requires_grad_(False)
        self._shs_bg = background_gs['sh0'].cuda().requires_grad_(False)
        self._scaling_bg = background_gs['scales'].cuda().requires_grad_(False)
        self._rotation_bg = background_gs['quats'].cuda().requires_grad_(False)
        self._opacity_bg = background_gs['opacities'].cuda().requires_grad_(False)
        self._t0_bg = background_gs['t0'].cuda().requires_grad_(False)
        self._duration_bg = background_gs['duration'].cuda().requires_grad_(False)
        
        # 记录原始背景高斯球的数量
        self._original_bg_count = self._xyz_bg.shape[0]

    def load_from_work_dir(self, work_dir):
        if self.config['scene_name'] == "venice":
            gs_representation = True
        else:
            gs_representation = False
        self.work_dir = work_dir
        # 加载优化后的背景高斯
        self.load_normal_background(work_dir)

        # set the foreground gs using the first frame
        if not gs_representation:
            gs_dir = os.path.join(work_dir, "3d", "ckpts")
            first_frame_gs = torch.load(os.path.join(gs_dir, "ckpt_9999_rank0.pt"))['splats']
        else:
            gs_dir = os.path.join(work_dir, "foreground", "foreground.pt")
            first_frame_gs = torch.load(gs_dir)['splats']

        scales = first_frame_gs['scales'].cuda()
        rotation = first_frame_gs['quats'].cuda()
        rotation = F.normalize(rotation, dim=-1)

        # 加载所有帧的physical params作为anchor points
        physical_params_dir = os.path.join(work_dir, "physical_params", f"round_1")
        physical_params_files = [f for f in os.listdir(physical_params_dir) if f.endswith('.npy')]
        physical_params_files.sort()
        self.num_frames = len(physical_params_files)

        physic_initial_points = load_physical_params(physical_params_dir, 0)[0]
        if not gs_representation:
            means = first_frame_gs['anchor_points'].cuda().clone()
        else:
            means = first_frame_gs['means'].cuda().clone()
        for frame_id in range(self.num_frames):
            genesis_points = load_physical_params(physical_params_dir, frame_id*8)[0]
            t_xyz = means + genesis_points.cuda() - physic_initial_points.cuda()
            setattr(self, f"t_xyz_{frame_id:03d}", t_xyz)
            setattr(self, f"anchor_points_{frame_id:03d}", t_xyz.clone().detach())

            if frame_id == 0:
                setattr(self, f"scaling_{frame_id:03d}", scales)
                setattr(self, f"sh0_{frame_id:03d}", first_frame_gs['sh0'].cuda())
                setattr(self, f"t_rotation_{frame_id:03d}", rotation)
                num_gaussians = first_frame_gs['opacities'].shape[0]
                setattr(self, f"opacity_{frame_id:03d}", first_frame_gs['opacities'].clone().cuda().unsqueeze(1))
                setattr(self, f"t0_{frame_id:03d}", torch.nn.Parameter(torch.ones(num_gaussians, dtype=torch.float32, device=scales.device)*24, requires_grad=True))
                setattr(self, f"duration_{frame_id:03d}", torch.nn.Parameter(torch.full((num_gaussians,), 24.0, dtype=torch.float32, device=scales.device), requires_grad=True))


        return True

    def load_from_work_dir_further(self, work_dir, round_num = 1):
        self.work_dir = work_dir
        # 加载优化后的背景高斯
        self.load_optimized_background(work_dir)

        # set the foreground gs using the first frame
        print("load generative simulation from ", os.path.join(work_dir, "generative_simulation", f"round_{round_num-1}.pt"))
        first_frame_gs = torch.load(os.path.join(work_dir, "generative_simulation", f"round_{round_num-1}.pt"))


        scales = first_frame_gs['scaling'].cuda() 
        rotation = F.normalize(first_frame_gs['rotation'].cuda(), dim=-1) 
        xyzs = first_frame_gs['xyz'].cuda() 
        opacities = first_frame_gs['opacities'].cuda()
        shs = first_frame_gs['shs'].cuda() 
        combined_opacity = first_frame_gs['combined_opacity'].cuda()
        t0 = first_frame_gs['t0'].cuda()
        duration = first_frame_gs['duration'].cuda()
        # minus the t0 with 49
        offset_t0 = t0 - 49
    
        # 加载所有帧的physical params作为anchor points
        physical_params_dir = os.path.join(work_dir, "physical_params", f"round_{round_num-1}")
        physical_params_files = [f for f in os.listdir(physical_params_dir) if f.endswith('.npy')]
        physical_params_files.sort()
        self.num_frames = len(physical_params_files)

        physic_initial_points = load_physical_params(physical_params_dir, 0)[0]

        # 对每一帧设置anchor points和means
        for frame_id in range(self.num_frames):
            genesis_points = load_physical_params(physical_params_dir, frame_id*8)[0]
            t_xyz = xyzs + genesis_points.cuda() - physic_initial_points.cuda()
            setattr(self, f"t_xyz_{frame_id:03d}", t_xyz)
            setattr(self, f"anchor_points_{frame_id:03d}", t_xyz.clone().detach())
            if frame_id == 0:
                num_gaussians = xyzs.shape[0]
                setattr(self, f"opacity_{frame_id:03d}", torch.nn.Parameter(opacities.clone(), requires_grad=True))
                setattr(self, f"t_rotation_{frame_id:03d}", torch.nn.Parameter(rotation.clone(), requires_grad=False))
                setattr(self, f"sh0_{frame_id:03d}", torch.nn.Parameter(shs.clone(), requires_grad=True))
                setattr(self, f"scaling_{frame_id:03d}", torch.nn.Parameter(scales.clone(), requires_grad=True))
                setattr(self, f"t0_{frame_id:03d}", torch.nn.Parameter(offset_t0.clone(), requires_grad=True))
                setattr(self, f"duration_{frame_id:03d}", torch.nn.Parameter(duration.clone(), requires_grad=True))

        return True

###### ------------------ Training ------------------ ######

    def training_4d_setup(self, frames_num):
        """为每一帧设置优化参数
        
        Args:
            frames_num: 总帧数
        """
        self.percent_dense = 0.01
        
        optimize_params = []
        # set all background gs to be fixed no requires_grad
        self._xyz_bg.requires_grad_(False)
        self._scaling_bg.requires_grad_(False)
        self._rotation_bg.requires_grad_(False)
        self._opacity_bg.requires_grad_(False)
        self._t0_bg.requires_grad_(False)
        self._duration_bg.requires_grad_(False)
        
        # 根据physical_bone_mask设置前景高斯点的优化策略
        for t_idx in range(frames_num):
            xyz = getattr(self, f"t_xyz_{t_idx:03d}")
            optimize_params.append({
                "params": xyz,
                "lr": 3e-5,
                "name": f"xyz_{t_idx:03d}",
            })
            xyz.requires_grad_(True)

            if t_idx == 0:  # 只在第一帧设置其他参数
                sh0 = getattr(self, f"sh0_{t_idx:03d}")
                
                # 球谐系数参数 - 所有点都可以优化
                optimize_params.append({
                    "params": sh0,
                    "lr": 2e-3,
                    "name": f"sh0_{t_idx:03d}",
                })
                sh0.requires_grad_(True)

                opacity = getattr(self, f"opacity_{t_idx:03d}")
                t0 = getattr(self, f"t0_{t_idx:03d}")
                duration = getattr(self, f"duration_{t_idx:03d}")
                
                optimize_params.extend([
                    {
                        "params": opacity,
                        "lr": 2e-3,
                        "name": f"opacity_{t_idx:03d}",
                    },
                    {
                        "params": t0,
                        "lr": 1.0,
                        "name": f"t0_{t_idx:03d}",
                    },
                    {
                        "params": duration,
                        "lr": 1.0,
                        "name": f"duration_{t_idx:03d}",
                    }
                ])
                opacity.requires_grad_(True)
                t0.requires_grad_(True)
                duration.requires_grad_(True)


        self.optimizer = torch.optim.Adam(optimize_params, lr=0.008, eps=1e-15, betas=(0.0, 0.99))

    def accumulate_bg_gradients(self):
        """收集背景高斯的梯度信息，只收集原始高斯球的梯度"""
        if self._xyz_bg.grad is not None:
            if self._xyz_bg_grad_accum is None:
                self._xyz_bg_grad_accum = torch.zeros(self._original_bg_count, 3, device=self._xyz_bg.device)
                self._xyz_bg_grad_n = torch.zeros(self._original_bg_count, device=self._xyz_bg.device)
            
            # 只累积原始高斯球的梯度
            grad = self._xyz_bg.grad.detach()[:self._original_bg_count]
            self._xyz_bg_grad_accum += grad ** 2
            self._xyz_bg_grad_n += 1
            
            # 清除梯度，避免梯度累积
            self._xyz_bg.grad = None

    def get_bg_gradients_stats(self):
        """获取背景高斯的梯度统计信息"""
        if self._xyz_bg_grad_accum is None:
            return None
        
        # 计算平均梯度
        avg_grad = torch.sqrt(self._xyz_bg_grad_accum / self._xyz_bg_grad_n.unsqueeze(1))
        grad_norm = torch.norm(avg_grad, dim=1)  # [N]
        return grad_norm

    def reset_bg_gradients_stats(self):
        """重置梯度统计信息"""
        self._xyz_bg_grad_accum = None
        self._xyz_bg_grad_n = None

    def densify_background_gaussians(self, iteration, min_opacity=0.001):
        """背景高斯球的致密化操作
        
        Args:
            iteration: 当前迭代步数
            min_opacity: 最小不透明度阈值,低于此值的高斯球不参与分裂
        """
        # 检查是否需要进行致密化
        if iteration - self._last_densification_step < self._densification_interval:
            return False
        
        # 获取原始高斯球的梯度统计
        grad_stats = self.get_bg_gradients_stats()
        if grad_stats is None:
            return False
        
        # 获取原始高斯球的参数
        opacity = self._opacity_bg[:self._original_bg_count]
        
        # 选择需要分裂的高斯球
        split_mask = (grad_stats > self._grad_threshold) & (opacity > min_opacity)
        split_indices = torch.where(split_mask)[0]
        
        if len(split_indices) == 0:
            return False
            
        # 限制分裂数量
        if len(split_indices) > 1000:
            split_indices = split_indices[:1000]
        
        # 检查是否超过最大高斯球数量限制
        current_gaussians = len(self._xyz_bg)
        if current_gaussians >= self._max_bg_gaussians:
            return False
            
        # 从原始高斯球中选择要复制的参数
        old_xyz = self._xyz_bg[:self._original_bg_count]
        old_scaling = self._scaling_bg[:self._original_bg_count]
        old_rotation = self._rotation_bg[:self._original_bg_count]
        old_opacity = self._opacity_bg[:self._original_bg_count]
        old_t0 = self._t0_bg[:self._original_bg_count]
        old_duration = self._duration_bg[:self._original_bg_count]
        old_shs = self._shs_bg[:self._original_bg_count]
        
        # 创建新的高斯球
        new_params = {
            'xyz': [],
            'scaling': [],
            'rotation': [],
            'opacity': [],
            't0': [],
            'duration': [],
            'shs': []
        }
        
        # 为每个选中的高斯球创建一个副本，并添加随机扰动
        for idx in split_indices:
            # 获取原始参数
            orig_xyz = old_xyz[idx]
            orig_scaling = old_scaling[idx]
            orig_rotation = old_rotation[idx]
            orig_opacity = old_opacity[idx]
            orig_t0 = old_t0[idx]
            orig_duration = old_duration[idx]
            orig_shs = old_shs[idx]
            
            # 添加随机扰动
            # 1. 位置扰动：根据高斯球的尺度
            xyz_noise = torch.randn_like(orig_xyz) * torch.exp(orig_scaling).mean() * 0.5
            
            # 2. 缩放扰动：在原始缩放的基础上添加小的随机扰动
            scale_noise = torch.randn_like(orig_scaling) * 0.1
            
            # 3. 球谐系数扰动：添加小的随机扰动
            shs_noise = torch.randn_like(orig_shs) * 0.1
            
            # 添加扰动后的参数
            new_params['xyz'].append(orig_xyz + xyz_noise)
            new_params['scaling'].append(orig_scaling + scale_noise)
            new_params['rotation'].append(orig_rotation)
            new_params['opacity'].append(orig_opacity)
            new_params['t0'].append(orig_t0)
            new_params['duration'].append(orig_duration)
            new_params['shs'].append(orig_shs + shs_noise)
        
        # 将列表转换为tensor
        for key in new_params:
            new_params[key] = torch.stack(new_params[key]).clone().detach()
        
        # 如果已经有之前的新高斯球，就合并
        if hasattr(self, '_new_xyz_bg'):
            for key, value in new_params.items():
                new_params[key] = torch.cat([getattr(self, f'_new_{key}_bg'), value], dim=0)
        
        # 将新参数转换为可优化的参数
        self._new_xyz_bg = nn.Parameter(new_params['xyz'], requires_grad=True)
        self._new_scaling_bg = nn.Parameter(new_params['scaling'], requires_grad=True)
        self._new_rotation_bg = nn.Parameter(new_params['rotation'], requires_grad=False)
        self._new_opacity_bg = nn.Parameter(new_params['opacity'], requires_grad=True)
        self._new_t0_bg = nn.Parameter(new_params['t0'], requires_grad=True)
        self._new_duration_bg = nn.Parameter(new_params['duration'], requires_grad=True)
        self._new_shs_bg = nn.Parameter(new_params['shs'], requires_grad=True)
        
        # 更新完整的高斯球参数（原始部分 + 新部分）
        # 使用clone和detach来确保是叶子节点
        self._xyz_bg = nn.Parameter(torch.cat([old_xyz, self._new_xyz_bg], dim=0).clone().detach(), requires_grad=True)
        self._scaling_bg = nn.Parameter(torch.cat([old_scaling, self._new_scaling_bg], dim=0).clone().detach(), requires_grad=True)
        self._rotation_bg = nn.Parameter(torch.cat([old_rotation, self._new_rotation_bg], dim=0).clone().detach(), requires_grad=False)
        self._opacity_bg = nn.Parameter(torch.cat([old_opacity, self._new_opacity_bg], dim=0).clone().detach(), requires_grad=True)
        self._t0_bg = nn.Parameter(torch.cat([old_t0, self._new_t0_bg], dim=0).clone().detach(), requires_grad=True)
        self._duration_bg = nn.Parameter(torch.cat([old_duration, self._new_duration_bg], dim=0).clone().detach(), requires_grad=True)
        self._shs_bg = nn.Parameter(torch.cat([old_shs, self._new_shs_bg], dim=0).clone().detach(), requires_grad=True)
        
        # 重置优化器
        self.training_bg_setup(self.num_frames)
        
        # 更新最后致密化步数
        self._last_densification_step = iteration
        
        # 重置梯度统计
        self.reset_bg_gradients_stats()
        
        return len(split_indices)

    def training_bg_setup(self, frames_num):
        """为背景高斯点设置优化参数"""
        optimize_params = []
        
        # 确保原始高斯球的xyz参数可以计算梯度（用于densify），但不进行优化
        self._xyz_bg.requires_grad_(True)  # 整个tensor都需要计算梯度
        
        # 如果有新添加的高斯球，只优化新的部分
        if hasattr(self, '_new_xyz_bg'):
            optimize_params.extend([
                {"params": self._xyz_bg, "lr": 5e-3, "name": "xyz_bg_new"},
                {"params": self._scaling_bg, "lr": 1e-2, "name": "scaling_bg_new"},
                {"params": self._shs_bg, "lr": 3e-3, "name": "shs_bg_new"},
                {"params": self._opacity_bg, "lr": 1e-2, "name": "opacity_bg_new"},
                {"params": self._t0_bg, "lr": 1.0, "name": "t0_bg_new"},
                {"params": self._duration_bg, "lr": 1.0, "name": "duration_bg_new"}
            ])
            self.optimizer = torch.optim.Adam(optimize_params, lr=0.008, eps=1e-15, betas=(0.0, 0.99))
        else:
            # 如果没有新的高斯球，就创建一个虚拟参数，避免优化器报错
            # dummy_param = nn.Parameter(torch.zeros(1, device=self._xyz_bg.device), requires_grad=False)
            optimize_params.extend([
                {"params": self._xyz_bg, "lr": 5e-3, "name": "xyz_bg"},
                {"params": self._scaling_bg, "lr": 1e-2, "name": "scaling_bg"},
                {"params": self._shs_bg, "lr": 3e-3, "name": "shs_bg"},
                {"params": self._rotation_bg, "lr": 1e-2, "name": "rotation_bg"},
                {"params": self._opacity_bg, "lr": 1e-2, "name": "opacity_bg"},
                {"params": self._t0_bg, "lr": 1.0, "name": "t0_bg"},
                {"params": self._duration_bg, "lr": 1.0, "name": "duration_bg"},
            ])
            self.optimizer = torch.optim.Adam(optimize_params, lr=0.008, eps=1e-15, betas=(0.0, 0.99))
        
        return True



###### ------------------ Getters ------------------ ######

    def get_rotation(self, t=0):
        """获取指定帧的旋转"""
        rotation = getattr(self, f"t_rotation_{0:03d}")
        if hasattr(self, 'tool_gs'):
            tool_rotation = self.tool_gs['quats']
            rotation = torch.cat([rotation, tool_rotation], dim=0)
            return rotation
        return rotation
    
    def get_xyz(self, t=0):
        """获取指定帧的高斯点位置
        
        Returns:
            torch.Tensor: 前景点的实际位置，通过anchor points + tanh(offset) * init_scale计算得到
        """

        xyz = getattr(self, f"t_xyz_{t:03d}")  # [N, 3]
        if hasattr(self, 'tool_gs'):
            tool_xyz = self.tool_gs['means']
            xyz = torch.cat([xyz, tool_xyz], dim=0)
            return xyz
        return xyz

    def get_anchor_points(self, t=0):
        """获取指定帧的anchor points"""
        anchor_points = getattr(self, f"anchor_points_{t:03d}")
        return anchor_points

    def get_features(self, t=0):
        """获取指定帧的特征（球谐系数）"""

        sh0 = getattr(self, f"sh0_{0:03d}")
        features = sh0
        if hasattr(self, 'tool_gs'):
            tool_sh0 = self.tool_gs['sh0']
            features = torch.cat([features, tool_sh0], dim=0)
        return features
    
    def get_opacity(self, t=0):
        """获取指定帧的不透明度，包含空间和时间不透明度
        
        Args:
            t: 当前时间点
            
        Returns:
            torch.Tensor: 最终的不透明度，由空间不透明度和时间不透明度相乘得到
        """
        # 空间不透明度
        opacity = getattr(self, f"opacity_{0:03d}")  # 使用第0帧的opacity
        spatial_opacity = torch.sigmoid(opacity).squeeze(1)
        
        # 时间不透明度：σ(t) = exp(-0.5 * ((t - μt) / s)^2)
        t0 = getattr(self, f"t0_{0:03d}")  # 使用第0帧的t0
        duration = getattr(self, f"duration_{0:03d}")  # 使用第0帧的duration
        t_current = torch.tensor(t, dtype=torch.float32, device=opacity.device)
        temporal_opacity = torch.exp(-0.5 * ((t_current - t0) / duration) ** 2)
        obj_opacity = spatial_opacity * temporal_opacity

        return obj_opacity
    
    def get_scaling(self, t=0):
        """获取指定帧的缩放
        
        Args:
            t: 时间帧
        """
        scaling = getattr(self, f"scaling_{0:03d}")
        scaling = torch.exp(scaling)
        if scaling.shape[1] == 1:
            scaling = scaling.repeat(1, 3)

        if hasattr(self, 'tool_gs'):
            tool_scaling = self.tool_gs['scales']
            scaling = torch.cat([scaling, tool_scaling], dim=0)
        return scaling

    def get_xyz_bg(self):
        """获取背景高斯点位置"""
        if hasattr(self, '_new_xyz_bg'):
            # 确保返回的tensor需要梯度
            result = torch.cat([self._xyz_bg[:self._original_bg_count], self._new_xyz_bg], dim=0)
            result.requires_grad_(True)
            return result
        return self._xyz_bg

    def get_features_all(self, t=0):
        """获取指定帧的所有特征（包括背景）"""
        features = self.get_features(t)
        sh_bg = self.get_features_bg(t)
        return torch.cat([sh_bg.detach(), features], dim=0)
    
    def get_opacity_all(self, t=0):
        """获取指定帧的所有不透明度（包括背景点）
        
        Args:
            t: 时间帧
        """
        opacity_bg = self.get_opacity_bg(t)
        opacity = self.get_opacity(t)
        return torch.cat([opacity_bg.detach(), opacity], dim=0)
    
    def get_scaling_all(self, t=0):
        """获取指定帧的所有缩放（包括背景点）
        
        Args:
            t: 时间帧
        """
        scaling_bg = self.get_scaling_bg()
        scaling = self.get_scaling(t)
        return torch.cat([scaling_bg.detach(), scaling], dim=0)
    
    def get_rotation_all(self, t=0):
        """获取指定帧的所有旋转（包括背景点）
        
        Args:
            t: 时间帧
        """
        rotation_bg = self._rotation_bg
        rotation = self.get_rotation(t)
        return torch.cat([rotation_bg.detach(), rotation], dim=0)

    def get_rotation_bg(self):
        """获取背景高斯点旋转"""
        return self._rotation_bg
    
    def get_scaling_bg(self):
        """获取背景高斯点缩放"""
        scaling_bg = self._scaling_bg
        scaling_bg = torch.exp(scaling_bg).float()
        if scaling_bg.shape[1] == 1:
            scaling_bg = scaling_bg.repeat(1, 3)
        return scaling_bg
    
    def get_opacity_bg(self, t=0):
        """获取背景高斯点不透明度，包含空间和时间不透明度
        
        Args:
            t: 当前时间点
            
        Returns:
            torch.Tensor: 最终的不透明度，由空间不透明度和时间不透明度相乘得到
        """
        # 空间不透明度
        spatial_opacity = torch.sigmoid(self._opacity_bg.squeeze(1)).float()
        
        # 时间不透明度：σ(t) = exp(-0.5 * ((t - μt) / s)^2)
        # 这里μt是高斯球的起始时间，s是duration
        t_current = torch.tensor(t, dtype=torch.float32, device=self._xyz_bg.device)
        temporal_opacity = torch.exp(-0.5 * ((t_current - self._t0_bg) / self._duration_bg) ** 2)
        
        # 最终不透明度是时间不透明度和空间不透明度的乘积
        return spatial_opacity * temporal_opacity
    
    def get_features_bg(self, t=0):
        """获取背景高斯点的特征（现在所有帧共用同一个特征）
        对于新添加的点，返回红色的球谐系数
        """
        if hasattr(self, '_new_xyz_bg'):
            # 分割原始点和新点的特征
            original_features = self._shs_bg[:self._original_bg_count].float()
            # 为新点创建红色的特征
            new_features = torch.zeros_like(self._shs_bg[self._original_bg_count:]).float()
            
            # 设置为红色 [N, 1, 3]
            new_features[:, :, 0] = 5.0  # R通道设置为较大的值
            new_features[:, :, 1] = 0.0  # G通道
            new_features[:, :, 2] = 0.0  # B通道

            
            return torch.cat([original_features, new_features], dim=0)
        return self._shs_bg.float()

    def save_generative_simulation(self, round_num = 1, semi_round = True):
        """
        save the xyz and calculate the velocity
        """
        T = self.num_frames
        xyz = getattr(self, f"t_xyz_{T-1:03d}").clone().detach()
        anchor_points = getattr(self, f"anchor_points_{T-1:03d}").clone().detach()
        velocity = self.get_velocity()
        # 获取原始的opacity参数（未经过sigmoid激活）
        raw_opacity = getattr(self, f"opacity_{0:03d}").clone().detach()
        raw_scaling = getattr(self, f"scaling_{0:03d}").clone().detach()
        raw_rotation = getattr(self, f"t_rotation_{0:03d}").clone().detach()
        raw_shs = getattr(self, f"sh0_{0:03d}").clone().detach()
        t0 = getattr(self, f"t0_{0:03d}")
        duration = getattr(self, f"duration_{0:03d}")
        combined_opacity = self.get_opacity(T-1)
        os.makedirs(os.path.join(self.work_dir, "generative_simulation"), exist_ok=True)
        
        torch.save({'xyz': xyz, 
                    'velocity': velocity,
                    'opacities': raw_opacity,  # 保存未激活的opacity
                    'scaling': raw_scaling,
                    'rotation': raw_rotation,
                    'shs': raw_shs,
                    't0': t0,
                    'duration': duration,
                    'combined_opacity': combined_opacity,
                    },
                    os.path.join(self.work_dir, "generative_simulation", f"round_{round_num}{'_semi' if semi_round else ''}.pt"))
        print("save generative simulation to ", os.path.join(self.work_dir, "generative_simulation", f"round_{round_num-1}.pt"))

    def get_velocity(self):
        """
        calculate the velocity of the gaussian points
        """
        T = self.num_frames
        xyz = self.get_xyz(T-1)
        prev_xyz = self.get_xyz(T-2)
        velocity = (xyz - prev_xyz) / self.dt
        return velocity
        
    def save_optimized_background(self):
        """
        保存优化后的背景高斯到指定目录
        保存路径为：work_dir/optimized_background/background.pt
        """
        # 创建保存目录
        save_dir = os.path.join(self.work_dir, "optimized_background")
        os.makedirs(save_dir, exist_ok=True)
        
        # 准备需要保存的数据
        # 对scales和opacity进行逆激活
        scales = self._scaling_bg.detach()  # scales在模型中使用exp激活
        opacity = self._opacity_bg.detach()  # opacity在模型中使用sigmoid激活
        
        background_data = {
            'splats': {
                'means': self._xyz_bg.detach().cpu(),  # 位置
                'sh0': self._shs_bg.detach().cpu(),    # 球谐系数
                'scales': scales.cpu(),  # 缩放已经是log空间
                'quats': self._rotation_bg.detach().cpu(),  # 旋转
                'opacities': opacity.cpu(),  # 不透明度已经是logit空间
                't0': self._t0_bg.detach().cpu(),  # 时间参数
                'duration': self._duration_bg.detach().cpu()  # 持续时间
            }
        }
        
        # 保存数据
        save_path = os.path.join(save_dir, "background.pt")
        torch.save(background_data, save_path)

    def add_tool(self, transform):
        work_dir = self.work_dir
        tool_gs_dir = os.path.join(work_dir, "tool/tool.pt")
        tool_gs = torch.load(tool_gs_dir)['splats']
        # apply the transform matrix to the tool_gs
        self.tool_gs = self.apply_transform_to_gaussian(tool_gs, transform)
        # move to cuda
        self.tool_gs['means'] = self.tool_gs['means'].cuda()
        self.tool_gs['sh0'] = self.tool_gs['sh0'].cuda()
        self.tool_gs['scales'] = self.tool_gs['scales'].cuda()
        self.tool_gs['quats'] = self.tool_gs['quats'].cuda()
        self.tool_gs['opacities'] = self.tool_gs['opacities'].cuda()

    def apply_transform_to_gaussian(self, gaussian_data, transform):
        """
        对高斯模型应用变换矩阵
        
        Args:
            gaussian_data (dict): 包含高斯模型数据的字典
            transform (torch.Tensor): 4x4 变换矩阵（这里实际上不使用）
            
        Returns:
            dict: 变换后的高斯模型数据
        """
        import torch
        import math
        
        # 复制输入以避免修改原始数据
        transformed_data = {k: v.clone() if isinstance(v, torch.Tensor) else v 
                          for k, v in gaussian_data.items()}
        
        # 缩放means到1/7
        means = transformed_data['means']  # [N, 3]
        transformed_data['means'] = means / 7.0
        
        # 旋转90度（绕z轴）
        angle_rad = torch.tensor(90.0 * math.pi / 180.0)
        
        # 构建旋转矩阵
        cos_theta = torch.cos(angle_rad)
        sin_theta = torch.sin(angle_rad)
        R = torch.tensor([
            [cos_theta, -sin_theta, 0],
            [sin_theta, cos_theta, 0],
            [0, 0, 1]
        ], dtype=torch.float32)
        
        # 旋转位置
        means = transformed_data['means']  # [N, 3]
        means = torch.matmul(means, R.T)  # [N, 3]
        transformed_data['means'] = means
        
        # 旋转方向（四元数）
        quats = transformed_data['quats']  # [N, 4] [w, x, y, z]
        z_quat = torch.tensor([
            torch.cos(angle_rad/2),  # w
            0,                       # x
            0,                       # y
            torch.sin(angle_rad/2)   # z
        ])
        
        # 四元数乘法
        w1, x1, y1, z1 = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
        w2, x2, y2, z2 = z_quat[0], z_quat[1], z_quat[2], z_quat[3]
        
        # 计算四元数乘法
        w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2
        
        new_quats = torch.stack([w, x, y, z], dim=1)
        transformed_data['quats'] = new_quats
        
        return transformed_data

