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
import matplotlib.pyplot as plt
import cv2

def load_physical_params(phys_dir: str, frame_id: int) -> torch.Tensor:
    """加载physical_params作为前景高斯点"""
    params_path = os.path.join(phys_dir, f"{frame_id:04d}.npy")
    params = np.load(params_path)
    if params.shape[0] == 3:
        params = params[None, ...]
    elif len(params.shape) == 2:
        params = params[None, ...]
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
        self.spatial_lr_scale = 0
        self.init_scale = init_scale  # 添加init_scale参数
        self.subgaussian_size_min = subgaussian_size_min
        self.subgaussian_size_max = subgaussian_size_max
        self.dt = float(dt)
        self.simulation_id = simulation_id
        self.config = config
        

        self.sub_gaussian = sub_gaussian

        self.setup_functions()

    def setup_functions(self):
        """设置模型使用的函数"""
        pass  # 不再需要任何激活函数

    ###### ------------------ I/O ------------------ ######

    def load_normal_background(self, work_dir, T = 49, simulation_id=None, add_foreground=False):
        """加载普通的背景高斯（用于优化），同时加载前景并设置为透明
        
        Args:
            work_dir: 工作目录
        """
        self.num_frames = T
        self.work_dir = work_dir
        if self.config['scene_name'] in ["jar"]:
            emitter_representation = True
            background_gs_dir = os.path.join(work_dir, "3d/ckpts/ckpt_9999.pt")

        else:
            emitter_representation = False
            background_gs_dir = os.path.join(work_dir, "background/background.pt")
        background_gs = torch.load(background_gs_dir)['splats']
        

        foreground_gs_dir = os.path.join(work_dir, "foreground", "foreground.pt")
        foreground_gs = torch.load(foreground_gs_dir)['splats']
        # 合并背景和前景的位置
        bg_xyz = background_gs['means'].cuda()
        fg_xyz = foreground_gs['means'].cuda()
        # 直接去掉z_quarter以上的点
        rate = self.config['rate']
        z_values = fg_xyz[:, 2]
        sorted_z, _ = torch.sort(z_values)
        if rate < 0:
            rate = 1 + rate
        idx = int(len(sorted_z) * rate)
        z_quarter = sorted_z[idx].item()
        if rate>0:
            mask = z_values <= z_quarter
        elif rate == 0:
            mask = z_values >= 10000.0
        else:
            mask = z_values >= z_quarter

        fg_xyz = fg_xyz[mask]

        combined_xyz = torch.cat([bg_xyz, fg_xyz], dim=0)
        
        # 记录原始背景高斯球的数量（不包括前景）
        self._original_bg_count = bg_xyz.shape[0]
        # 球谐系数
        bg_shs = background_gs['sh0'].cuda()
        fg_shs = foreground_gs['sh0'].cuda()
        fg_shs = fg_shs[mask]
        # set the fg_shs to be the sky blue
        combined_shs = torch.cat([bg_shs, fg_shs], dim=0)
        
        # 缩放
        bg_scales = background_gs['scales'].cuda()
        fg_scales = foreground_gs['scales'].cuda()
        fg_scales = fg_scales[mask]
        combined_scales = torch.cat([bg_scales, fg_scales], dim=0)
        
        # 旋转
        bg_rotations = background_gs['quats'].cuda()
        fg_rotations = foreground_gs['quats'].cuda()
        fg_rotations = fg_rotations[mask]
        combined_rotations = torch.cat([bg_rotations, fg_rotations], dim=0)
        
        # 不透明度：背景正常，前景设为透明
        bg_opacities = background_gs['opacities'].cuda().unsqueeze(1)
        fg_opacities = foreground_gs['opacities'].cuda().unsqueeze(1)
        fg_opacities = fg_opacities[mask]
        combined_opacities = torch.cat([bg_opacities, fg_opacities], dim=0)
        
        # 时间参数：背景正常，前景设为不可见时间
        num_bg_gaussians = bg_xyz.shape[0]
        num_fg_gaussians = fg_xyz.shape[0]
        
        bg_t0 = torch.ones(num_bg_gaussians, dtype=torch.float32, device=bg_xyz.device) * 24
        fg_t0 = torch.ones(num_fg_gaussians, dtype=torch.float32, device=fg_xyz.device) * (24)  # 负时间
        combined_t0 = torch.cat([bg_t0, fg_t0], dim=0)
        
        bg_duration = torch.full((num_bg_gaussians,), 49.0, dtype=torch.float32, device=bg_xyz.device)
        fg_duration = torch.full((num_fg_gaussians,), 49.0, dtype=torch.float32, device=fg_xyz.device)
        combined_duration = torch.cat([bg_duration, fg_duration], dim=0)
        
        # 创建共享的参数
        if add_foreground:
            for frame_id in range(self.num_frames):
                setattr(self, f"t_xyz_bg_{frame_id:03d}", nn.Parameter(combined_xyz.clone(), requires_grad=True))
            
            self._shs_bg = nn.Parameter(combined_shs, requires_grad=True)
            self._scaling_bg = nn.Parameter(combined_scales, requires_grad=True)
            self._rotation_bg = nn.Parameter(combined_rotations, requires_grad=True)
            self._opacity_bg = nn.Parameter(combined_opacities, requires_grad=True)
            self._t0_bg = nn.Parameter(combined_t0, requires_grad=True)
            self._duration_bg = nn.Parameter(combined_duration, requires_grad=True)
            print(f"Background gaussians: {background_gs['means'].shape[0]}")
            print(f"Foreground gaussians: {foreground_gs['means'].shape[0]}")
        else:
            for frame_id in range(self.num_frames):
                setattr(self, f"t_xyz_bg_{frame_id:03d}", nn.Parameter(bg_xyz.clone(), requires_grad=True))
            
            self._shs_bg = nn.Parameter(bg_shs, requires_grad=True)
            self._scaling_bg = nn.Parameter(bg_scales, requires_grad=True)
            self._rotation_bg = nn.Parameter(bg_rotations, requires_grad=True)
            self._opacity_bg = nn.Parameter(bg_opacities, requires_grad=True)
            self._t0_bg = nn.Parameter(bg_t0, requires_grad=True)
            self._duration_bg = nn.Parameter(bg_duration, requires_grad=True)
            print(f"Background gaussians: {background_gs['means'].shape[0]}")
        self.bg_gs_num = bg_xyz.shape[0]

    def load_optimized_background(self, work_dir, T=49, round_num = 1):
        """加载优化后的背景高斯
        
        Args:
            work_dir: 工作目录
            T: 帧数
            round_num: 轮数
        """
        self.num_frames = T
        background_gs_dir = os.path.join(work_dir, "optimized_background", f"round_{round_num}", "background.pt")
            
        background_gs = torch.load(background_gs_dir)['splats']
        
        # 加载每一帧的xyz
        for frame_id in range(T):
            if f'frame_{frame_id:03d}' in background_gs:
                # 新格式：每帧有独立的数据
                frame_data = background_gs[f'frame_{frame_id:03d}']
                setattr(self, f"t_xyz_bg_{frame_id:03d}", frame_data['means'].cuda().requires_grad_(False))
                if frame_id == 0:  # 只在第一帧加载共享参数
                    self._shs_bg = frame_data['sh0'].cuda().requires_grad_(False)
                    self._scaling_bg = frame_data['scales'].cuda().requires_grad_(False)
                    self._rotation_bg = frame_data['quats'].cuda().requires_grad_(False)
                    self._opacity_bg = frame_data['opacities'].cuda().requires_grad_(False)
            else:
                # 旧格式：所有帧共享同一个数据
                setattr(self, f"t_xyz_bg_{frame_id:03d}", background_gs['means'].cuda().requires_grad_(False))
                if frame_id == 0:  # 只在第一帧加载共享参数
                    self._shs_bg = background_gs['sh0'].cuda().requires_grad_(False)
                    self._scaling_bg = background_gs['scales'].cuda().requires_grad_(False)
                    self._rotation_bg = background_gs['quats'].cuda().requires_grad_(False)
                    self._opacity_bg = background_gs['opacities'].cuda().requires_grad_(False)
        
        # 加载或初始化时间参数
        if 't0' in background_gs and 'duration' in background_gs:
            self._t0_bg = background_gs['t0'].cuda().requires_grad_(False)
            self._duration_bg = background_gs['duration'].cuda().requires_grad_(False)
        else:
            # 如果没有时间参数，则初始化
            num_bg_gaussians = background_gs['means'].shape[0] if 'means' in background_gs else background_gs['frame_000']['means'].shape[0]
            device = background_gs['means'].device if 'means' in background_gs else background_gs['frame_000']['means'].device
            self._t0_bg = torch.ones(num_bg_gaussians, dtype=torch.float32, device=device)*24
            self._duration_bg = torch.full((num_bg_gaussians,), 49.0, dtype=torch.float32, device=device)
        
        # 记录原始背景高斯球的数量
        self._original_bg_count = background_gs['means'].shape[0]

    def load_from_work_dir(self, work_dir):
        if self.config['scene_name'] in "venice":
            gs_representation = True
        else:
            gs_representation = False

        if self.config['scene_name'] in ["jar"]:
            emitter_representation = True
        else:
            emitter_representation = False

        self.work_dir = work_dir
        # 加载优化后的背景高斯

        # set the foreground gs using the first frame
        if not gs_representation and not emitter_representation:
            gs_dir = os.path.join(work_dir, "3d", "ckpts")
            first_frame_gs = torch.load(os.path.join(gs_dir, "ckpt_9999_rank0.pt"))['splats']
        elif emitter_representation:
            first_frame_gs = {}
        else:
            gs_dir = os.path.join(work_dir, "foreground", "foreground.pt")
            first_frame_gs = torch.load(gs_dir)['splats']



        # 加载所有帧的physical params作为anchor points
        physical_params_dir = os.path.join(work_dir, "physical_params", f"round_1")
        physical_params_files = [f for f in os.listdir(physical_params_dir) if f.endswith('.npy')]
        physical_params_files.sort()
        self.num_frames = 49
        physic_initial_points = load_physical_params(physical_params_dir, 0)[0]

        if emitter_representation:
            # 对于jar场景，每个物理粒子对应10个高斯球
            gaussians_per_particle = 30
            num_particles = physic_initial_points.shape[0]
            total_gaussians = num_particles * gaussians_per_particle
            
            print(f"emitter initial points shape: {physic_initial_points.shape}")
            print(f"Creating {gaussians_per_particle} gaussians per particle, total: {total_gaussians}")
            
            # 复制每个物理粒子10次
            means = physic_initial_points.cuda().repeat_interleave(gaussians_per_particle, dim=0)
            
            # 为每个高斯球添加小的随机偏移，使它们不完全重叠
            # 使用固定种子确保每次运行结果一致
            torch.manual_seed(42)
            offset_scale = self.config["simulator_config"]['entities'][0]['particle_size'] * 0.1
            random_offsets = torch.randn_like(means) * offset_scale
            means = means + random_offsets
            
            # 球形缩放 - 所有三个维度相同大小，复制到所有高斯球
            base_scaling = torch.logit(torch.ones(num_particles, 3) * self.config["simulator_config"]['entities'][0]['particle_size']/2.0)
            scaling = base_scaling.repeat_interleave(gaussians_per_particle, dim=0)
            
            # 颜色设置，复制到所有高斯球
            sh0 = torch.zeros(total_gaussians, 1, 3)
            preset_sh0 = self.config["simulator_config"]['entities'][0]['sh0']
            sh0[..., 0] = preset_sh0[0]  # R
            sh0[..., 1] = preset_sh0[1]  # G
            sh0[..., 2] = preset_sh0[2]  # B
            
            # 球形四元数，复制到所有高斯球
            quats = torch.zeros(total_gaussians, 4)
            quats[..., 0] = 1.0  # w分量为1，其他为0表示无旋转
            
            # 完全不透明，复制到所有高斯球
            opacities = torch.logit(torch.ones(total_gaussians) * 0.99)
            
            first_frame_gs = {
                'means': means,
                'scales': scaling,
                'sh0': sh0,
                'quats': quats,
                'opacities': opacities,
            }
        if not gs_representation and not emitter_representation:
            means = first_frame_gs['anchor_points'].cuda().clone()
        else:
            means = first_frame_gs['means'].cuda().clone()
        # 初始化刚体变换参数（如果场景是刚体）
        self.is_rigid_body = self.config['scene_name'] in ["apple"]
        if self.is_rigid_body:
            # 初始化旋转参数（四元数形式）
            for frame_id in range(self.num_frames):
                setattr(self, f"rigid_rotation_{frame_id:03d}", nn.Parameter(
                    torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda"), requires_grad=True
                ))
                # 初始化平移参数
                setattr(self, f"rigid_translation_{frame_id:03d}", nn.Parameter(
                    torch.zeros(3, device="cuda"), requires_grad=True
                ))

        for frame_id in range(self.num_frames):

            genesis_points = load_physical_params(physical_params_dir, frame_id*self.config['simulator_config']['vis_frequency'])[0]
            if not emitter_representation:
                t_xyz = means + genesis_points.cuda() - physic_initial_points.cuda()

                anchor_points = t_xyz.clone().detach().cuda()
                anchor_points.requires_grad_(False)
            else:
                # 复制每个物理粒子的位置10次
                t_xyz = genesis_points.cuda().repeat_interleave(gaussians_per_particle, dim=0)
                
                # 为每个高斯球添加相同的随机偏移（与初始化时保持一致）
                torch.manual_seed(42)  # 使用固定种子确保每帧的偏移保持一致
                self.meta_ball_size = self.config["simulator_config"]['entities'][0]['particle_size']
                random_offsets = torch.randn_like(t_xyz)
                t_xyz = random_offsets
                
                # anchor points也要复制10份，但不加偏移
                anchor_points = genesis_points.clone().detach().cuda().repeat_interleave(gaussians_per_particle, dim=0)

                
                # set the mask to let the extremely large gaussians not be visible
                mask = anchor_points.norm(dim=-1) < 100
                setattr(self, f"mask_{frame_id:03d}", mask)
            setattr(self, f"t_xyz_{frame_id:03d}", nn.Parameter(t_xyz.clone().detach(), requires_grad=True))
            setattr(self, f"anchor_points_{frame_id:03d}", anchor_points)

            if frame_id == 0:
                setattr(self, f"scaling_{frame_id:03d}", nn.Parameter(first_frame_gs['scales'].cuda(), requires_grad=True))
                setattr(self, f"sh0_{frame_id:03d}", nn.Parameter(first_frame_gs['sh0'].cuda(), requires_grad=True))
                setattr(self, f"t_rotation_{frame_id:03d}", nn.Parameter(first_frame_gs['quats'].cuda(), requires_grad=True))
                num_gaussians = first_frame_gs['opacities'].shape[0]
                setattr(self, f"opacity_{frame_id:03d}", nn.Parameter(first_frame_gs['opacities'].clone().cuda().unsqueeze(1), requires_grad=True))
                setattr(self, f"t0_{frame_id:03d}", torch.nn.Parameter(torch.ones(num_gaussians, dtype=torch.float32, device="cuda")*24, requires_grad=True))
                setattr(self, f"duration_{frame_id:03d}", torch.nn.Parameter(torch.full((num_gaussians,), 49.0, dtype=torch.float32, device="cuda"), requires_grad=True))

        return True

    def load_from_work_dir_further(self, work_dir, round_num = 1):
        self.work_dir = work_dir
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
        physical_params_dir = os.path.join(work_dir, "physical_params", f"round_{round_num}")
        physical_params_files = [f for f in os.listdir(physical_params_dir) if f.endswith('.npy')]
        physical_params_files.sort()
        self.num_frames = 49

        physic_initial_points = load_physical_params(physical_params_dir, 0)[0]

        # 初始化刚体变换参数（如果场景是刚体）
        self.is_rigid_body = self.config['scene_name'] in ["apple"]
        if self.is_rigid_body:
            # 初始化旋转参数（四元数形式）
            for frame_id in range(self.num_frames):
                setattr(self, f"rigid_rotation_{frame_id:03d}", nn.Parameter(
                    torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda"), requires_grad=True
                ))
                # 初始化平移参数
                setattr(self, f"rigid_translation_{frame_id:03d}", nn.Parameter(
                    torch.zeros(3, device="cuda"), requires_grad=True
                ))

        # 对每一帧设置anchor points和means
        for frame_id in range(self.num_frames):
            genesis_points = load_physical_params(physical_params_dir, frame_id*8)[0]
            t_xyz = xyzs + genesis_points.cuda() - physic_initial_points.cuda()
            setattr(self, f"t_xyz_{frame_id:03d}", nn.Parameter(t_xyz.clone().detach(), requires_grad=True))
            setattr(self, f"anchor_points_{frame_id:03d}", t_xyz.clone().detach())
            if frame_id == 0:
                num_gaussians = xyzs.shape[0]
                setattr(self, f"opacity_{frame_id:03d}", torch.nn.Parameter(opacities.clone(), requires_grad=True))
                setattr(self, f"t_rotation_{frame_id:03d}", torch.nn.Parameter(rotation.clone(), requires_grad=True))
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

        # set all bg gaussians not to be optimized
        self._shs_bg.requires_grad_(False)
        self._scaling_bg.requires_grad_(False)
        self._rotation_bg.requires_grad_(False)
        self._opacity_bg.requires_grad_(False)
        self._t0_bg.requires_grad_(False)
        self._duration_bg.requires_grad_(False)
        # set bg xyz not to be optimized
        for t_idx in range(frames_num):
            getattr(self, f"t_xyz_bg_{t_idx:03d}").requires_grad_(False)
        
        optimize_params = []
        
        # 根据physical_bone_mask设置前景高斯点的优化策略
        for t_idx in range(frames_num):
            xyz = getattr(self, f"t_xyz_{t_idx:03d}")
            
            # 如果是刚体场景，不优化xyz坐标
            if hasattr(self, 'is_rigid_body') and self.is_rigid_body:
                xyz.requires_grad_(False)
                
                # 添加刚体变换参数的优化
                rigid_rotation = getattr(self, f"rigid_rotation_{t_idx:03d}")
                rigid_translation = getattr(self, f"rigid_translation_{t_idx:03d}")
                
                optimize_params.extend([
                    {
                        "params": rigid_rotation,
                        "lr": 1e-3,
                        "name": f"rigid_rotation_{t_idx:03d}",
                    },
                    {
                        "params": rigid_translation,
                        "lr": 1e-3,
                        "name": f"rigid_translation_{t_idx:03d}",
                    }
                ])
                rigid_rotation.requires_grad_(True)
                rigid_translation.requires_grad_(True)
            else:
                
                optimize_params.append({
                    "params": xyz,
                    "lr": 3e-5,
                    "name": f"xyz_{t_idx:03d}",
                })
                xyz.requires_grad_(True)

            if t_idx == 0:  # 只在第一帧设置其他参数
                sh0 = getattr(self, f"sh0_{t_idx:03d}")
                
                # 调试：检查sh0是否为leaf tensor
                if not sh0.is_leaf:
                    print(f"ERROR: sh0_{t_idx:03d} is not a leaf tensor!")
                    print(f"  - is_leaf: {sh0.is_leaf}")
                    print(f"  - requires_grad: {sh0.requires_grad}")
                    print(f"  - grad_fn: {sh0.grad_fn}")
                    raise ValueError(f"sh0_{t_idx:03d} is not a leaf tensor")
                
                # 球谐系数参数 - 所有点都可以优化
                optimize_params.append({
                    "params": sh0,
                    "lr": 2e-2,
                    "name": f"sh0_{t_idx:03d}",
                })
                sh0.requires_grad_(True)

                opacity = getattr(self, f"opacity_{t_idx:03d}")
                t0 = getattr(self, f"t0_{t_idx:03d}")
                duration = getattr(self, f"duration_{t_idx:03d}")
                scaling = getattr(self, f"scaling_{t_idx:03d}")
                
                # 调试：检查所有参数是否为leaf tensor
                params_to_check = [
                    (opacity, f"opacity_{t_idx:03d}"),
                    (t0, f"t0_{t_idx:03d}"),
                    (duration, f"duration_{t_idx:03d}"),
                    (scaling, f"scaling_{t_idx:03d}")
                ]
                
                for param, name in params_to_check:
                    if not param.is_leaf:
                        print(f"ERROR: {name} is not a leaf tensor!")
                        print(f"  - is_leaf: {param.is_leaf}")
                        print(f"  - requires_grad: {param.requires_grad}")
                        print(f"  - grad_fn: {param.grad_fn}")
                        raise ValueError(f"{name} is not a leaf tensor")
                
                optimize_params.extend([
                    {
                        "params": opacity,
                        "lr": 2e-2,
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
                    },
                    {
                        "params": scaling,
                        "lr": 0,
                        "name": f"scaling_{t_idx:03d}",
                    }
                ])
                opacity.requires_grad_(True)
                t0.requires_grad_(True)
                duration.requires_grad_(True)
                scaling.requires_grad_(True)


        self.optimizer = torch.optim.Adam(optimize_params, lr=0.008, eps=1e-15, betas=(0.0, 0.99))


    def training_bg_setup(self, frames_num):
        """为背景高斯点设置优化参数"""
        optimize_params = []
        
        # 为每一帧的xyz添加优化参数
        for t_idx in range(frames_num):
            xyz = getattr(self, f"t_xyz_bg_{t_idx:03d}")
            optimize_params.append(
                {"params": xyz, "lr": 0, "name": f"xyz_bg_{t_idx:03d}"}
            )
        
        # 添加共享的参数
        optimize_params.extend([
            {"params": self._shs_bg, "lr": 3e-3, "name": "shs_bg"},
            {"params": self._scaling_bg, "lr": 1e-3, "name": "scaling_bg"},
            {"params": self._rotation_bg, "lr": 1e-3, "name": "rotation_bg"},
            {"params": self._opacity_bg, "lr": 1e-3, "name": "opacity_bg"},
            {"params": self._t0_bg, "lr": 0.5, "name": "t0_bg"},
            {"params": self._duration_bg, "lr": 0.5, "name": "duration_bg"},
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
        if hasattr(self, f"mask_{t:03d}"):
            mask = getattr(self, f"mask_{t:03d}")
            rotation = rotation[mask]
        return rotation
    
    def get_xyz(self, t=0):
        """获取指定帧的高斯点位置
        
        Returns:
            torch.Tensor: 前景点的实际位置，通过anchor points + tanh(offset) * init_scale计算得到
        """

        xyz = getattr(self, f"t_xyz_{t:03d}")  # [N, 3]
        if hasattr(self, 'meta_ball_size'):
            anchor_points = getattr(self, f"anchor_points_{t:03d}")
            xyz = anchor_points + torch.tanh(xyz) * self.meta_ball_size
        
        # 如果是刚体场景，应用刚体变换
        if hasattr(self, 'is_rigid_body') and self.is_rigid_body:
            xyz = self.apply_rigid_transform(xyz, t)
        
        if hasattr(self, f"mask_{t:03d}"):
            mask = getattr(self, f"mask_{t:03d}")
            xyz = xyz[mask]
        return xyz

    def apply_rigid_transform(self, xyz, t):
        """应用刚体变换到xyz坐标
        
        Args:
            xyz: 原始xyz坐标 [N, 3]
            t: 时间帧
            
        Returns:
            torch.Tensor: 变换后的xyz坐标
        """
        # 获取旋转和平移参数
        rotation_quat = getattr(self, f"rigid_rotation_{t:03d}")  # [4]
        translation = getattr(self, f"rigid_translation_{t:03d}")  # [3]
        
        # 归一化四元数
        rotation_quat = F.normalize(rotation_quat, dim=0)
        
        # 将四元数转换为旋转矩阵
        rotation_matrix = self.quat_to_rotation_matrix(rotation_quat)  # [3, 3]
        
        # 应用变换：xyz_new = R * xyz + t
        xyz_transformed = torch.matmul(xyz, rotation_matrix.T) + translation.unsqueeze(0)
        
        return xyz_transformed
    
    def quat_to_rotation_matrix(self, quat):
        """将四元数转换为旋转矩阵
        
        Args:
            quat: 四元数 [w, x, y, z]
            
        Returns:
            torch.Tensor: 3x3旋转矩阵
        """
        w, x, y, z = quat[0], quat[1], quat[2], quat[3]
        
        # 构建旋转矩阵
        rotation_matrix = torch.tensor([
            [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]
        ], device=quat.device, dtype=quat.dtype)
        
        return rotation_matrix

    def get_anchor_points(self, t=0):
        """获取指定帧的anchor points"""
        anchor_points = getattr(self, f"anchor_points_{t:03d}")
        if hasattr(self, f"mask_{t:03d}"):
            mask = getattr(self, f"mask_{t:03d}")
            anchor_points = anchor_points[mask]
        return anchor_points

    def get_features(self, t=0):
        """获取指定帧的特征（球谐系数）"""

        sh0 = getattr(self, f"sh0_{0:03d}")
        features = sh0
        if hasattr(self, 'tool_gs'):
            tool_sh0 = self.tool_gs['sh0']
            features = torch.cat([features, tool_sh0], dim=0)
        if hasattr(self, f"mask_{t:03d}"):
            mask = getattr(self, f"mask_{t:03d}")
            features = features[mask]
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
        if hasattr(self, f"mask_{t:03d}"):
            mask = getattr(self, f"mask_{t:03d}")
            obj_opacity = obj_opacity[mask]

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
        
        if hasattr(self, 'meta_ball_size'):
            # 截断scaling的值，使其不超过meta_ball_size
            scaling = torch.clamp(scaling, max=self.meta_ball_size)

        if hasattr(self, f"mask_{t:03d}"):
            mask = getattr(self, f"mask_{t:03d}")
            scaling = scaling[mask]

        return scaling

    def get_xyz_bg(self, t=0):
        """获取背景高斯点位置
        
        Args:
            t: 时间帧
        Returns:
            torch.Tensor: 当前时刻的背景高斯位置
        """
        xyz = getattr(self, f"t_xyz_bg_{t:03d}")
        return xyz

    def get_rotation_bg(self, t=0):
        """获取背景高斯点旋转"""
        return self._rotation_bg
    
    def get_scaling_bg(self, t=0):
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
        t_current = torch.tensor(t, dtype=torch.float32, device=self._opacity_bg.device)
        temporal_opacity = torch.exp(-0.5 * ((t_current - self._t0_bg) / self._duration_bg) ** 2)
        
        # 最终不透明度是时间不透明度和空间不透明度的乘积
        return spatial_opacity * temporal_opacity
    
    def get_features_bg(self, t=0):
        """获取背景高斯点的特征
        """
        return self._shs_bg.float()

    def save_generative_simulation(self, round_num = 1, semi_round = True):
        """
        save the xyz and calculate the velocity
        """
        T = self.num_frames
        # xyz = getattr(self, f"t_xyz_{T-1:03d}").clone().detach()
        xyz = self.get_xyz(T-1)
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
        if not self.is_rigid_body:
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
                        os.path.join(self.work_dir, "generative_simulation", f"round_{round_num}.pt"))
        else:
            rigid_rotation = getattr(self, f"rigid_rotation_{48:03d}")
            rigid_translation = getattr(self, f"rigid_translation_{48:03d}")
            torch.save({'xyz': xyz, 
                        'velocity': velocity,
                        'opacities': raw_opacity,  # 保存未激活的opacity
                        'scaling': raw_scaling,
                        'rotation': raw_rotation,
                        'shs': raw_shs,
                        't0': t0,
                        'duration': duration,
                        'combined_opacity': combined_opacity,
                        'rigid_rotation': rigid_rotation,
                        'rigid_translation': rigid_translation,
                        },
                        os.path.join(self.work_dir, "generative_simulation", f"round_{round_num}.pt"))
        print("save generative simulation to ", os.path.join(self.work_dir, "generative_simulation", f"round_{round_num}.pt"))

    def get_velocity(self):
        """
        calculate the velocity of the gaussian points
        """
        T = self.num_frames
        xyz = self.get_xyz(T-1)
        prev_xyz = self.get_xyz(T-2)
        velocity = (xyz - prev_xyz) / self.dt
        return velocity
        
    def save_optimized_background(self, round_num = 1):
        """
        保存优化后的背景高斯到指定目录
        保存路径为：work_dir/optimized_background/background.pt
        """
        # 创建保存目录
        save_dir = os.path.join(self.work_dir, "optimized_background", f"round_{round_num}")
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存数据：每帧的xyz + 共享的其他参数
        background_data = {'splats': {}}
        
        # 保存每一帧的xyz
        for frame_id in range(self.num_frames):
            frame_data = {
                'means': getattr(self, f"t_xyz_bg_{frame_id:03d}").detach().cpu()
            }
            background_data['splats'][f'frame_{frame_id:03d}'] = frame_data
        
        # 保存共享的参数
        background_data['splats']['sh0'] = self._shs_bg.detach().cpu()
        background_data['splats']['scales'] = self._scaling_bg.detach().cpu()
        background_data['splats']['quats'] = self._rotation_bg.detach().cpu()
        background_data['splats']['opacities'] = self._opacity_bg.detach().cpu()
        background_data['splats']['t0'] = self._t0_bg.detach().cpu()
        background_data['splats']['duration'] = self._duration_bg.detach().cpu()
        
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
