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

def load_physical_params(work_dir: str, frame_id: int) -> torch.Tensor:
    """加载physical_params作为前景高斯点"""
    params_path = os.path.join(work_dir, "physical_params", f"{frame_id:04d}.npy")
    params = np.load(params_path)
    return torch.from_numpy(params).float()

def analyze_tensor_stats(name, tensor):
    arr = tensor.detach().cpu().numpy()
    print(f"[{name}] shape: {arr.shape}, min: {arr.min():.4f}, max: {arr.max():.4f}, mean: {arr.mean():.4f}, std: {arr.std():.4f}")

class GaussianModel:
    ###### ------------------ Basic Gaussian Attributes ------------------ ######
    def __init__(self, sh_degree=3, sub_gaussian=0, init_scale=0.03, subgaussian_size_min=0.001, subgaussian_size_max=0.01):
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

        # background gs
        self._xyz_bg = torch.empty(0)
        self._shs_bg = torch.empty(0)
        self._scaling_bg = torch.empty(0)
        self._rotation_bg = torch.empty(0)
        self._opacity_bg = torch.empty(0)

        self.sub_gaussian = sub_gaussian

        self.setup_functions()

    def setup_functions(self):
        """设置模型使用的函数"""
        pass  # 不再需要任何激活函数

    ###### ------------------ I/O ------------------ ######

    def load_from_work_dir(self, work_dir):
        self.work_dir = work_dir
        # load background gs
        background_gs_dir = os.path.join(work_dir, "background/background.pt")
        background_gs = torch.load(background_gs_dir)['splats']
        self._xyz_bg = background_gs['means'].cuda().requires_grad_(False)
        # self._shs_bg = background_gs['sh0'].cuda().requires_grad_(False)
        self._scaling_bg = background_gs['scales'].cuda().requires_grad_(False)
        self._rotation_bg = background_gs['quats'].cuda().requires_grad_(False)
        self._opacity_bg = background_gs['opacities'].cuda().unsqueeze(1).requires_grad_(False)

        # 初始化时间属性
        num_bg_gaussians = self._xyz_bg.shape[0]
        self._t0_bg = torch.zeros(num_bg_gaussians, device=self._xyz_bg.device)
        self._duration_bg = torch.full((num_bg_gaussians,), 49, device=self._xyz_bg.device)

        # set the foreground gs using the first frame
        gs_dir = os.path.join(work_dir, "3d", "ckpts")
        first_frame_gs = torch.load(os.path.join(gs_dir, "ckpt_9999_rank0.pt"))['splats']


        scales = first_frame_gs['scales'].cuda()
        rotation = first_frame_gs['quats'].cuda()
        rotation = F.normalize(rotation, dim=-1)
        # load the visual_redundancy_mask
        setattr(self, f"t_xyz_{0:03d}", first_frame_gs['means'].cuda())
        setattr(self, f"t_rotation_{0:03d}", rotation)
        setattr(self, f"opacity_{0:03d}", first_frame_gs['opacities'].cuda().unsqueeze(1))
        setattr(self, f"scaling_{0:03d}", scales)
        setattr(self, f"sh0_{0:03d}", first_frame_gs['sh0'].cuda())

        # 加载所有帧的physical params作为anchor points
        physical_params_dir = os.path.join(work_dir, "physical_params")
        physical_params_files = [f for f in os.listdir(physical_params_dir) if f.endswith('.npy')]
        physical_params_files.sort()
        self.num_frames = len(physical_params_files)

        physic_anchor_points = load_physical_params(work_dir, 0)

        offset = first_frame_gs['anchor_points'] - physic_anchor_points.cuda()

        # 对每一帧设置anchor points和means
        for frame_id in range(self.num_frames):
            # 加载当前帧的physical params作为anchor points
            genesis_points = load_physical_params(work_dir, frame_id*8)
            anchor_points = genesis_points.cuda() + offset.cuda()
            setattr(self, f"anchor_points_{frame_id:03d}", anchor_points)
            setattr(self, f"anchor_points_back_{frame_id:03d}", anchor_points.clone().detach())
            
            # 所有帧的means都初始化为first_frame_gs中的值
            means = first_frame_gs['means'].cuda().clone()
            setattr(self, f"t_xyz_{frame_id:03d}", means)
            
            # 设置其他参数
            if frame_id == 0:
                setattr(self, f"opacity_{frame_id:03d}", first_frame_gs['opacities'].cuda().unsqueeze(1))
                setattr(self, f"scaling_{frame_id:03d}", scales)
                setattr(self, f"sh0_{frame_id:03d}", first_frame_gs['sh0'].cuda())
            
            # 旋转参数每一帧都需要
            setattr(self, f"t_rotation_{frame_id:03d}", rotation.clone())

            # 设置背景
            setattr(self, f"t_shs_bg_{frame_id:03d}", background_gs['sh0'].cuda())

        return True

    
    def save_all_frames(self, work_dir):
        """
        保存所有帧的高斯数据。
        """
        simulation_dir = os.path.join(work_dir, "gaussians")
        os.makedirs(simulation_dir, exist_ok=True)
        for t in range(self.num_frames):
            xyz = getattr(self, f"t_xyz_{t:03d}")
            sh0 = getattr(self, f"sh0_{0:03d}")
            scaling = getattr(self, f"scaling_{0:03d}")
            rotation = getattr(self, f"t_rotation_{t:03d}")
            opacity = getattr(self, f"opacity_{0:03d}")

            torch.save({'splats': {'means': xyz, 'sh0': sh0, 'scales': scaling, 'quats': rotation, 'opacities': opacity}}, os.path.join(simulation_dir, f"frame_gs_{t:03d}.pt"))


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
        for t_idx in range(frames_num):
            sh0 = getattr(self, f"t_shs_bg_{t_idx:03d}")
            sh0.requires_grad_(False)
        
        # 根据physical_bone_mask设置前景高斯点的优化策略
        for t_idx in range(frames_num):
            xyz = getattr(self, f"t_xyz_{t_idx:03d}")
            rotation = getattr(self, f"t_rotation_{t_idx:03d}")
            anchor_points = getattr(self, f"anchor_points_{t_idx:03d}")
            
            # 对于physical_bone_mask为1的点，不能优化xyz，其他参数可以优化
            # 对于physical_bone_mask为0的点，所有参数都可以优化
            if t_idx == 0:  # 只在第一帧设置其他参数
                opacity = getattr(self, f"opacity_{t_idx:03d}")
                sh0 = getattr(self, f"sh0_{t_idx:03d}")
                
                # 不透明度参数 - 所有点都可以优化
                optimize_params.append({
                    "params": opacity,
                    "lr": 5e-2,
                    "name": f"opacity_{t_idx:03d}",
                })
                opacity.requires_grad_(True)
                
                # 球谐系数参数 - 所有点都可以优化
                optimize_params.append({
                    "params": sh0,
                    "lr": 2.5e-3,
                    "name": f"sh0_{t_idx:03d}",
                })

                sh0.requires_grad_(True)

                # scales = getattr(self, f"scaling_{t_idx:03d}")
                # scales.requires_grad_(True)
                # optimize_params.append({
                #     "params": scales,
                #     "lr": 1e-3,
                #     "name": f"scales_{t_idx:03d}",
                # })
            
            # 旋转参数 - 所有点都可以优化
            optimize_params.append({
                "params": rotation,
                "lr": 1e-3,
                "name": f"rotation_{t_idx:03d}",
            })
            rotation.requires_grad_(True)
            

            # add the optimizable xyz to the optimize_params
            # optimize_params.append({
            #     "params": xyz,
            #     "lr": 8e-3,
            #     "name": f"xyz_{t_idx:03d}",
            # })
            optimize_params.append({
                "params": anchor_points,
                "lr": 1e-4,
                "name": f"anchor_points_{t_idx:03d}",
            })
            anchor_points.requires_grad_(True)

        self.optimizer = torch.optim.Adam(optimize_params, lr=0.008, eps=1e-15, betas=(0.0, 0.99))

    def training_bg_setup(self, frames_num):
        """为背景高斯点设置优化参数"""
        self._xyz_bg.requires_grad_(False)
        self._scaling_bg.requires_grad_(True)
        self._rotation_bg.requires_grad_(False)
        self._opacity_bg.requires_grad_(True)
        
        optimize_params = []
        optimize_params.append({
            "params": self._scaling_bg,
            "lr": 5e-3,
            "name": "scaling_bg",
        })
        for t_idx in range(frames_num):
            sh0 = getattr(self, f"t_shs_bg_{t_idx:03d}")
            sh0.requires_grad_(True)
            optimize_params.append({
                "params": sh0,
                "lr": 3e-3,
                "name": f"sh0_{t_idx:03d}",
            })
            

        self.optimizer = torch.optim.Adam(optimize_params, lr=0.008, eps=1e-15, betas=(0.0, 0.99))
        return True

    def delete_bg_params(self):
        """删除背景高斯点参数"""
        self._xyz_bg.requires_grad_(False)
        self._shs_bg.requires_grad_(False)
        self._scaling_bg.requires_grad_(False)
        self._rotation_bg.requires_grad_(False)
        self._opacity_bg.requires_grad_(False)
        del self.optimizer

###### ------------------ Getters ------------------ ######

    def get_rotation(self, t=0):
        """获取指定帧的旋转"""
        rotation = getattr(self, f"t_rotation_{t:03d}")
        return rotation
    
    def get_xyz(self, t=0):
        """获取指定帧的高斯点位置
        
        Returns:
            torch.Tensor: 前景点的实际位置，通过anchor points + tanh(offset) * init_scale计算得到
        """
        xyz = getattr(self, f"t_xyz_{t:03d}")  # [N, 3]
        anchor_points = getattr(self, f"anchor_points_{t:03d}")  # [N, 3]
        N = anchor_points.shape[0]
        if self.sub_gaussian > 0:
            anchor_indices = torch.arange(N, device=anchor_points.device).repeat_interleave(self.sub_gaussian)
            corresponding_anchors = anchor_points[anchor_indices]  # [N*10, 3]
            # 直接激活并叠加到当前帧的anchor points上
            actual_xyz = corresponding_anchors + torch.tanh(xyz) * self.init_scale
        else:
            actual_xyz = anchor_points
        return actual_xyz

    def get_anchor_points(self, t=0):
        """获取指定帧的anchor points"""
        anchor_points = getattr(self, f"anchor_points_back_{t:03d}")
        return anchor_points
    
    def get_features(self, t=0):
        """获取指定帧的特征（球谐系数）"""

        sh0 = getattr(self, f"sh0_{0:03d}")
        features = sh0
        return features
    
    def get_opacity(self, t=0):
        """获取指定帧的不透明度
        
        Args:
            t: 时间帧
        # """
        # opacity_list = []
        # for i in range(t+1):
        #     opacity = getattr(self, f"opacity_{i:03d}")
        #     opacity_list.append(opacity)
        # return torch.cat(opacity_list, dim=0).squeeze(1)
        opacity = getattr(self, f"opacity_{0:03d}")
        opacity = torch.sigmoid(opacity)
        return opacity.squeeze(1)
    
    def get_scaling(self, t=0):
        """获取指定帧的缩放
        
        Args:
            t: 时间帧
        """
        # scaling_list = []
        # for i in range(t+1):
        #     scaling = getattr(self, f"scaling_{i:03d}")
        #     scaling_list.append(scaling)
        # return torch.cat(scaling_list, dim=0)
        scaling = getattr(self, f"scaling_{0:03d}")
        scaling = torch.exp(scaling)
        if scaling.shape[1] == 1:
            scaling = scaling.repeat(1, 3)
        return scaling

    def get_xyz_bg(self):
        """获取背景高斯点位置"""
        return self._xyz_bg.detach()
    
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
        opacity_bg = self.get_opacity_bg()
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
        scaling_bg = torch.exp(scaling_bg)
        return scaling_bg
    
    def get_opacity_bg(self):
        """获取背景高斯点不透明度"""
        opacity_bg = self._opacity_bg.squeeze(1)
        opacity_bg = torch.sigmoid(opacity_bg)
        return opacity_bg
    
    def get_features_bg(self, t=0):
        sh0 = getattr(self, f"t_shs_bg_{t:03d}")
        return sh0

    def get_visible_bg_mask(self, t_current):
        """获取在当前时间点可见的背景高斯点mask
        
        Args:
            t_current (float): 当前时间点
            
        Returns:
            torch.Tensor: 布尔mask,表示每个背景高斯是否可见
        """
        # 将连续时间取整为离散帧
        t_frame = torch.floor(t_current).long()
        
        # 将t0限制在0-49范围内
        t0_frame = torch.floor(torch.clamp(self._t0_bg, 0, 49)).long()
        
        # 将duration限制在0到(49-t0)范围内
        max_duration = 49 - t0_frame
        duration_frame = torch.floor(torch.clamp(self._duration_bg, 0, max_duration)).long()
        
        # 计算结束时间
        t_end = t0_frame + duration_frame
        
        # 判断当前帧是否在有效范围内
        visible_mask = (t_frame >= t0_frame) & (t_frame < t_end)
        return visible_mask