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

from io import BytesIO
from simple_knn._C import distCUDA2
from utils.general import inverse_sigmoid, get_expon_lr_func, build_rotation
from utils.system import mkdir_p
from utils.sh import RGB2SH
from utils.graphics import BasicPointCloud
from utils.general import (
    strip_symmetric,
    build_scaling_rotation,
    normal2rotation,
    rotation2normal,
)
from torchvision.transforms import ToTensor, ToPILImage
from PIL import Image
import torch.nn.functional as F
from scene.gaussian_model import GaussianModel
from utils.general import quaternion2rotmat
from segment_gaussians import generate_circular_rgbd_from_foreground
import imageio

def average_scaling_activation(scaling):
    # scaling: [..., 3]
    scaling_average = torch.mean(scaling, dim=-1, keepdim=True)
    scaling_average_threedim = torch.cat([scaling_average, scaling_average, scaling_average], dim=-1)
    scaling_activated = torch.exp(scaling_average_threedim)
    return scaling_activated





class GaussianModel4D(GaussianModel):
    def _load_foreground_pt(self, pt_path):
        gaussian_model = torch.load(pt_path)
        xyzs = gaussian_model['splats']['means']
        opacities = gaussian_model['splats']['opacities']
        features_dcs = gaussian_model['splats']['sh0']
        scalings = gaussian_model['splats']['scales']
        quats = gaussian_model['splats']['quats'] 
        rotmats = build_rotation(quats)

        self._xyz = nn.Parameter(
            torch.tensor(xyzs, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._opacity = nn.Parameter(
            torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._features_dc = nn.Parameter(
            torch.tensor(features_dcs, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._scaling = nn.Parameter(
            torch.tensor(scalings, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._rotation = nn.Parameter(
            torch.tensor(rotmats, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self.max_radii2D = torch.zeros((self._xyz_prev.shape[0]), device="cuda")
        self.visibility_filter_all = torch.ones_like(self._opacity, dtype=torch.bool, device="cuda")
        self.is_sky_filter = torch.zeros_like(self._opacity, dtype=torch.bool, device="cuda")

    def _load_background_pt(self, pt_path):
        gaussian_model = torch.load(pt_path)
        xyzs = gaussian_model['splats']['means']
        opacities = gaussian_model['splats']['opacities']
        features_dcs = gaussian_model['splats']['sh0']
        scalings = gaussian_model['splats']['scales']
        quats = gaussian_model['splats']['quats'] 
        rotmats = build_rotation(quats)
        self._xyz_prev = nn.Parameter(
            torch.tensor(xyzs, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._opacity_prev = nn.Parameter(
            torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._features_dc_prev = nn.Parameter(
            torch.tensor(features_dcs, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._scaling_prev = nn.Parameter(
            torch.tensor(scalings, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._rotation_prev = nn.Parameter(
            torch.tensor(rotmats, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self.max_radii2D = torch.zeros((self._xyz_prev.shape[0]), device="cuda")
        self.visibility_filter_all = torch.ones_like(self._opacity_prev, dtype=torch.bool, device="cuda")
        self.is_sky_filter = torch.zeros_like(self._opacity_prev, dtype=torch.bool, device="cuda")

    def load_pt(self, foreground_pt_path, background_pt_path):
        self._load_foreground_pt(foreground_pt_path)
        self._load_background_pt(background_pt_path)


        


        





