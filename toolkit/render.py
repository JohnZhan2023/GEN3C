import torch
import numpy as np
import imageio
import os
from gsplat.rendering import rasterization_2dgs


def render_gs(cam, means, quats, scales, opacities, colors):
    """渲染3D高斯球"""
    # 确保输入是float32类型
    worldtocam = torch.linalg.inv(cam.camtoworld).float()
    K = cam.K.float()
    # 确保在正确的设备上
    worldtocam = worldtocam.to(cam.device)
    K = cam.K.to(cam.device)

    # unsqueeze the first dimension
    worldtocam = worldtocam.unsqueeze(0)
    K = K.unsqueeze(0)

    # 1. 获取高斯球数据并确保所有张量都在正确的设备上
    means = means.float().to(cam.device)  # [N, 3] 
    quats = quats.float().to(cam.device)  # [N, 4]
    scales = torch.exp(scales.float()).to(cam.device)  # [N, 3]
    opacities = torch.sigmoid(opacities.float()).to(cam.device)  # [N]
    
    # 2. 获取颜色数据并归一化到[0,1]范围
    colors = colors.float().to(cam.device)  # [N, K, 3]

    # 4. 确保所有张量都在同一设备上
    assert means.device == quats.device == scales.device == opacities.device == colors.device == worldtocam.device == K.device, f"设备不匹配: means={means.device}, quats={quats.device}, scales={scales.device}, opacities={opacities.device}, colors={colors.device}, worldtocam={worldtocam.device}, K={K.device}"
    
    (
        render_colors,
        render_alphas,
        render_normals,
        normals_from_depth,
        render_distort,
        render_median,
        info,
    ) = rasterization_2dgs(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=worldtocam,
        Ks=K,
        width=cam.width,
        height=cam.height,
        packed=False,
        absgrad=False,
        sparse_grad=False,
        sh_degree = 3,
        render_mode="RGB+ED",
        near_plane=0.2,
        far_plane=200.0,
        radius_clip=0.0,
    )
    return render_colors