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

        # foreground gs
        self._xyz = torch.empty(0)
        self._sh0 = torch.empty(0)
        self._shN = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        
        self.setup_functions()

    def setup_functions(self):
        """设置模型使用的函数"""
        pass  # 不再需要任何激活函数

    ###### ------------------ I/O ------------------ ######

    def load_from_work_dir(self, work_dir):
        self.work_dir = work_dir
        self.load_from_pt_frames(work_dir)

    def load_from_pt_frames(self, work_dir):
        """
        从PT文件加载高斯数据。每一帧都包含完整的高斯参数信息。
        """
        self.work_dir = work_dir

        # load background gs
        background_gs_dir = os.path.join(work_dir, "background/background.pt")
        background_gs = torch.load(background_gs_dir)['splats']
        self._xyz_bg = background_gs['means'].cuda().requires_grad_(False)
        self._shs_bg = torch.cat([background_gs['sh0'], background_gs['shN']], dim=1).cuda().requires_grad_(False)
        self._scaling_bg = background_gs['scales'].cuda().requires_grad_(False)
        self._rotation_bg = background_gs['quats'].cuda().requires_grad_(False)
        self._opacity_bg = background_gs['opacities'].cuda().unsqueeze(1).requires_grad_(False)

        # load foreground gs
        gaussians_dir = os.path.join(work_dir, "simulation")
        # 获取所有PT文件并按帧号排序
        pt_files = [f for f in os.listdir(gaussians_dir) if f.endswith('.pt')]
        pt_files.sort()  # 确保按帧号顺序排序

        self.num_frames = len(pt_files)
        num_frames = len(pt_files)
        
        # set the foreground gs using the first frame
        first_frame_gs = torch.load(os.path.join(gaussians_dir, pt_files[0]))['splats']
        setattr(self, f"t_xyz_{0:03d}", first_frame_gs['means'].cuda())
        setattr(self, f"t_rotation_{0:03d}", first_frame_gs['quats'].cuda())
        setattr(self, f"opacity_{0:03d}", first_frame_gs['opacities'].cuda().unsqueeze(1))
        setattr(self, f"scaling_{0:03d}", first_frame_gs['scales'].cuda())
        setattr(self, f"sh0_{0:03d}", first_frame_gs['sh0'].cuda())
        setattr(self, f"shN_{0:03d}", first_frame_gs['shN'].cuda())

        for frame_id in range(1, num_frames):
            # for the later frames, we only need to store the means and rotation
            frame_gs = torch.load(os.path.join(gaussians_dir, pt_files[frame_id]))['splats']
            setattr(self, f"t_xyz_{frame_id:03d}", frame_gs['means'].cuda())
            setattr(self, f"t_rotation_{frame_id:03d}", frame_gs['quats'].cuda())
            setattr(self, f"opacity_{frame_id:03d}", torch.empty(0, device="cuda"))
            setattr(self, f"scaling_{frame_id:03d}", torch.empty(0, device="cuda"))
            setattr(self, f"sh0_{frame_id:03d}", torch.empty(0, device="cuda"))
            setattr(self, f"shN_{frame_id:03d}", torch.empty(0, device="cuda"))
        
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
            shN = getattr(self, f"shN_{0:03d}")
            scaling = getattr(self, f"scaling_{0:03d}")
            rotation = getattr(self, f"t_rotation_{t:03d}")
            opacity = getattr(self, f"opacity_{0:03d}")

            torch.save({'splats': {'means': xyz, 'sh0': sh0, 'shN': shN, 'scales': scaling, 'quats': rotation, 'opacities': opacity}}, os.path.join(simulation_dir, f"frame_gs_{t:03d}.pt"))


    ###### ------------------ Basic Gaussian Model ------------------ ######
    # here we implement the split and clone operation
    def split_and_clone(self, xyz_grad_accum, denom, t=0, grad_threshold=0.0008):
        """
        基于累积梯度分裂和克隆高斯点。对梯度大的点进行分裂,以增加高梯度区域的细节。

        Args:
            t (int): 时间帧索引
            grad_threshold (float): 梯度阈值,超过此阈值的点将被分裂
        """
        # 计算归一化的梯度
        grads = xyz_grad_accum / (denom + 1e-6)
        grad_vals = grads.norm(dim=-1)  # [N]

        # 选择梯度大于阈值的点进行分裂
        split_mask = grad_vals > grad_threshold
        if not split_mask.any():
            return 0  # 如果没有点需要分裂,直接返回
            
        # 获取需要分裂的点的索引
        split_indices = torch.where(split_mask)[0]
        num_splits = len(split_indices)
        
        # 使用累积梯度作为分裂方向
        split_directions = grads[split_indices]  # 使用归一化后的累积梯度作为分裂方向
        offset = split_directions * 0.005  # 沿梯度方向偏移
        
        # 准备新的张量列表，使用detach()创建新的叶子节点
        new_xyz = torch.cat([xyz.detach(), (xyz[split_indices] + offset).detach()], dim=0)
        new_sh0 = torch.cat([sh0.detach(), sh0[split_indices].detach()], dim=0)
        new_shN = torch.cat([shN.detach(), shN[split_indices].detach()], dim=0)
        new_scaling = torch.cat([scaling.detach(), scaling[split_indices].detach()], dim=0)
        new_rotation = torch.cat([rotation.detach(), rotation[split_indices].detach()], dim=0)
        new_opacity = torch.cat([opacity.detach(), opacity[split_indices].detach()], dim=0)
        
        # 更新被分裂点的不透明度
        new_opacity[split_indices] *= 0.5
        new_opacity[-num_splits:] = new_opacity[split_indices]
        
        # 确保所有新tensor都需要梯度
        new_xyz.requires_grad_(True)
        new_sh0.requires_grad_(True)
        new_shN.requires_grad_(True)
        new_scaling.requires_grad_(True)
        new_rotation.requires_grad_(True)
        new_opacity.requires_grad_(True)
        
        # 更新当前帧的属性
        setattr(self, f"xyz_{t:03d}", new_xyz)
        setattr(self, f"sh0_{t:03d}", new_sh0)
        setattr(self, f"shN_{t:03d}", new_shN)
        setattr(self, f"scaling_{t:03d}", new_scaling)
        setattr(self, f"rotation_{t:03d}", new_rotation)
        setattr(self, f"opacity_{t:03d}", new_opacity)
        
        # 扩展梯度累积张量
        new_grad_accum = torch.zeros((len(new_xyz), 3), device="cuda")  # 改为3维，匹配xyz的维度
        new_grad_accum[:len(xyz)] = xyz_grad_accum
        new_denom = torch.zeros((len(new_xyz), 1), device="cuda")
        new_denom[:len(xyz)] = denom
        
        setattr(self, f"xyz_gradient_accum_{t:03d}", new_grad_accum)
        setattr(self, f"denom_{t:03d}", new_denom)
        
        # 更新优化器中的参数
        optimize_params = []
        optimize_params.append({
            "params": new_xyz,  # 不再需要列表包装
            "lr": 0.0,
            "name": f"xyz_{t:03d}",
        })
        optimize_params.append({
            "params": new_rotation,  # 不再需要列表包装
            "lr": 0.0,
            "name": f"rotation_{t:03d}",
        })
        
        # 重新创建优化器
        self.optimizer = torch.optim.Adam(optimize_params, lr=0.0, eps=1e-15, betas=(0.0, 0.99))
        
        return num_splits  # 返回分裂的点数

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
        self._shs_bg.requires_grad_(False)
        self._scaling_bg.requires_grad_(False)
        self._rotation_bg.requires_grad_(False)
        self._opacity_bg.requires_grad_(False)



        # 为每一帧设置参数
        for t_idx in range(frames_num):
            # 位置参数
            xyz = getattr(self, f"t_xyz_{t_idx:03d}")
            optimize_params.append({
                "params": xyz,
                "lr": 1e-4,
                "name": f"xyz_{t_idx:03d}",
            })
            # requires_grad
            xyz.requires_grad_(True)
            # 旋转参数
            rotation = getattr(self, f"t_rotation_{t_idx:03d}")
            optimize_params.append({
                "params": rotation,
                "lr": 1e-4,
                "name": f"rotation_{t_idx:03d}",
            })
            # requires_grad
            rotation.requires_grad_(True)
            # 缩放参数
            scaling = getattr(self, f"scaling_{t_idx:03d}")
            optimize_params.append({
                "params": scaling,
                "lr": 1e-4,
                "name": f"scaling_{t_idx:03d}",
            })
            # requires_grad
            scaling.requires_grad_(True)
            # 不透明度参数
            opacity = getattr(self, f"opacity_{t_idx:03d}")
            optimize_params.append({
                "params": opacity,
                "lr": 1e-4,
                "name": f"opacity_{t_idx:03d}",
            })
            # requires_grad
            opacity.requires_grad_(True)
            # 球谐系数参数
            sh0 = getattr(self, f"sh0_{t_idx:03d}")
            shN = getattr(self, f"shN_{t_idx:03d}")
            optimize_params.append({
                "params": sh0,
                "lr": 1e-4,
                "name": f"sh0_{t_idx:03d}",
            })
            optimize_params.append({
                "params": shN,
                "lr": 1e-4,
                "name": f"shN_{t_idx:03d}",
            })
            # requires_grad
            sh0.requires_grad_(True)
            shN.requires_grad_(True)
        self.optimizer = torch.optim.Adam(optimize_params, lr=0.008, eps=1e-15, betas=(0.0, 0.99))

###### ------------------ Getters ------------------ ######

    def get_rotation(self, t=0):
        """获取指定帧的旋转"""
        rotation = getattr(self, f"t_rotation_{t:03d}")
        return rotation
    
    def get_xyz(self, t=0):
        """获取指定帧的高斯点位置"""
        xyz = getattr(self, f"t_xyz_{t:03d}")
        return xyz
    
    def get_features(self, t=0):
        """获取指定帧的特征（球谐系数）"""
        sh0_list = []
        shN_list = []
        for i in range(t+1):
            sh0 = getattr(self, f"sh0_{i:03d}")
            shN = getattr(self, f"shN_{i:03d}")
            sh0_list.append(sh0)
            shN_list.append(shN)
        sh0_list = torch.cat(sh0_list, dim=0)
        shN_list = torch.cat(shN_list, dim=0)
        # concat
        features = torch.cat([sh0_list, shN_list], dim=1)
        return features
    
    def get_opacity(self, t=0):
        """获取指定帧的不透明度
        
        Args:
            t: 时间帧
        """
        opacity_list = []
        for i in range(t+1):
            opacity = getattr(self, f"opacity_{i:03d}")
            opacity_list.append(opacity)
        return torch.cat(opacity_list, dim=0).squeeze(1)
    
    def get_scaling(self, t=0):
        """获取指定帧的缩放
        
        Args:
            t: 时间帧
        """
        scaling_list = []
        for i in range(t+1):
            scaling = getattr(self, f"scaling_{i:03d}")
            scaling_list.append(scaling)
        return torch.cat(scaling_list, dim=0)

    def get_xyz_bg(self):
        """获取背景高斯点位置"""
        return self._xyz_bg.detach()
    
    def get_features_all(self, t=0):
        """获取指定帧的所有特征（包括背景）"""
        features = self.get_features(t)
        return torch.cat([self._shs_bg.detach(), features], dim=0)
    
    def get_opacity_all(self, t=0):
        """获取指定帧的所有不透明度（包括背景点）
        
        Args:
            t: 时间帧
        """
        opacity_bg = self._opacity_bg.squeeze(1)
        opacity = self.get_opacity(t)
        return torch.cat([opacity_bg.detach(), opacity], dim=0)
    
    def get_scaling_all(self, t=0):
        """获取指定帧的所有缩放（包括背景点）
        
        Args:
            t: 时间帧
        """
        scaling_bg = self._scaling_bg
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
