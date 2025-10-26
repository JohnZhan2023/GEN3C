import torch
import numpy as np
import imageio
import os
from gsplat.rendering import rasterization_2dgs, rasterization

"""
混合渲染模块：支持前景3DGS + 背景2DGS的渲染方式

主要功能：
1. render_gs: 原有的2DGS渲染函数
2. render_mixed_gs: 新的混合渲染函数，前景用3DGS，背景用2DGS

使用方法：
# 准备前景和背景高斯数据
foreground_data = {
    'means': fg_means,    # 前景高斯中心点
    'quats': fg_quats,    # 前景高斯旋转
    'scales': fg_scales,  # 前景高斯尺度
    'opacities': fg_opacities,  # 前景高斯不透明度
    'colors': fg_colors   # 前景高斯颜色
}

background_data = {
    'means': bg_means,    # 背景高斯中心点
    'quats': bg_quats,    # 背景高斯旋转
    'scales': bg_scales,  # 背景高斯尺度
    'opacities': bg_opacities,  # 背景高斯不透明度
    'colors': bg_colors   # 背景高斯颜色
}

# 调用混合渲染
render_colors, render_alphas = render_mixed_gs(cam, foreground_data, background_data, background_color)
"""


def render_gs(cam, means, quats, scales, opacities, colors, background_color):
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
    scales = scales.float().to(cam.device)  # [N, 3]
    opacities = opacities.float().to(cam.device)  # [N]
    
    # 2. 获取颜色数据并归一化到[0,1]范围
    colors = colors.float().to(cam.device)  # [N, K, 3]

    # 4. 确保所有张量都在同一设备上
    assert means.device == quats.device == scales.device == opacities.device == colors.device == worldtocam.device == K.device, f"设备不匹配: means={means.device}, quats={quats.device}, scales={scales.device}, opacities={opacities.device}, colors={colors.device}, worldtocam={worldtocam.device}, K={K.device}"
    
    # 确保width和height是int类型
    width = int(cam.width)
    height = int(cam.height)
    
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
        width=width,
        height=height,
        packed=False,
        absgrad=False,
        sparse_grad=False,
        sh_degree = 0,
        render_mode="RGB+ED",
        near_plane=0.2,
        far_plane=200.0,
        radius_clip=0.0,
        backgrounds=torch.tensor(background_color, dtype=torch.float32).to(cam.device).view(1, 3),
    )
    return render_colors, render_alphas


def render_2d_gs(cam, foreground_data, background_data, background_color):
    """
    使用2DGS渲染前景和背景数据
    
    Args:
        cam: 相机对象
        foreground_data: 前景高斯数据字典，包含 means, quats, scales, opacities, colors
        background_data: 背景高斯数据字典，包含 means, quats, scales, opacities, colors  
        background_color: 背景颜色 [R, G, B]
    
    Returns:
        render_colors: 渲染的颜色图像
        render_alphas: 渲染的alpha通道
    """
    # 确保输入是float32类型
    worldtocam = torch.linalg.inv(cam.camtoworld).float()
    K = cam.K.float()
    # 确保在正确的设备上
    worldtocam = worldtocam.to(cam.device)
    K = cam.K.to(cam.device)

    # unsqueeze the first dimension
    worldtocam = worldtocam.unsqueeze(0)
    K = K.unsqueeze(0)

    # 确保width和height是int类型
    width = int(cam.width)
    height = int(cam.height)
    
    # 准备合并的数据列表
    all_means = []
    all_quats = []
    all_scales = []
    all_opacities = []
    all_colors = []

    # 1. 处理背景数据
    if background_data is not None and len(background_data['means']) > 0:
        bg_means = background_data['means'].float().to(cam.device)  # [N, 3]
        bg_quats = background_data['quats'].float().to(cam.device)  # [N, 4]
        bg_scales = background_data['scales'].float().to(cam.device)  # [N, 3]
        bg_opacities = background_data['opacities'].float().to(cam.device)  # [N]
        bg_colors = background_data['colors'].float().to(cam.device)  # [N, K, 3]
        
        # 确保bg_colors是[N, K, 3]的形状
        if len(bg_colors.shape) == 2:  # [N, 3]
            bg_colors = bg_colors.unsqueeze(1)  # [N, 1, 3]
        elif len(bg_colors.shape) > 3:  # [N, 1, 1, 3] or more
            bg_colors = bg_colors.squeeze()  # 移除所有维度为1的维度
            if len(bg_colors.shape) == 2:  # [N, 3]
                bg_colors = bg_colors.unsqueeze(1)  # [N, 1, 3]
        
        all_means.append(bg_means)
        all_quats.append(bg_quats)
        all_scales.append(bg_scales)
        all_opacities.append(bg_opacities)
        all_colors.append(bg_colors)

    # 2. 处理前景数据
    if foreground_data is not None and len(foreground_data['means']) > 0:
        fg_means = foreground_data['means'].float().to(cam.device)  # [N, 3]
        fg_quats = foreground_data['quats'].float().to(cam.device)  # [N, 4]
        fg_scales = foreground_data['scales'].float().to(cam.device)  # [N, 3]
        fg_opacities = foreground_data['opacities'].float().to(cam.device)  # [N]
        fg_colors = foreground_data['colors'].float().to(cam.device)  # [N, K, 3]
        
        # 确保fg_colors是[N, K, 3]的形状
        if len(fg_colors.shape) == 2:  # [N, 3]
            fg_colors = fg_colors.unsqueeze(1)  # [N, 1, 3]
        elif len(fg_colors.shape) > 3:  # [N, 1, 1, 3] or more
            fg_colors = fg_colors.squeeze()  # 移除所有维度为1的维度
            if len(fg_colors.shape) == 2:  # [N, 3]
                fg_colors = fg_colors.unsqueeze(1)  # [N, 1, 3]
        
        all_means.append(fg_means)
        all_quats.append(fg_quats)
        all_scales.append(fg_scales)
        all_opacities.append(fg_opacities)
        all_colors.append(fg_colors)

    # 3. 如果没有任何数据，返回纯色背景
    if not all_means:
        bg_color_tensor = torch.tensor(background_color, dtype=torch.float32, device=cam.device)
        final_colors = bg_color_tensor.view(1, 1, 1, 3).expand(1, height, width, 3)
        final_alpha = torch.zeros(1, height, width, 1, device=cam.device)
        return final_colors, final_alpha

    # 4. 拼接所有数据
    means = torch.cat(all_means, dim=0)
    quats = torch.cat(all_quats, dim=0)
    scales = torch.cat(all_scales, dim=0)
    opacities = torch.cat(all_opacities, dim=0)
    colors = torch.cat(all_colors, dim=0)

    # 5. 确保所有张量都在同一设备上
    assert means.device == quats.device == scales.device == opacities.device == colors.device == worldtocam.device == K.device, f"设备不匹配: means={means.device}, quats={quats.device}, scales={scales.device}, opacities={opacities.device}, colors={colors.device}, worldtocam={worldtocam.device}, K={K.device}"

    # 6. 使用2DGS进行渲染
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
        width=width,
        height=height,
        packed=False,
        absgrad=False,
        sparse_grad=False,
        sh_degree=0,
        render_mode="RGB+ED",
        near_plane=0.2,
        far_plane=200.0,
        radius_clip=0.0,
        backgrounds=torch.tensor(background_color, dtype=torch.float32).to(cam.device).view(1, 3),
    )
    
    return render_colors, render_alphas


def render_mixed_gs(cam, foreground_data=None, background_data=None, background_color=None):
    """
    混合渲染：前景使用3DGS，背景使用2DGS
    """
    # 确保所有输入都在正确的设备上
    worldtocam = cam.worldtocam.float().to(cam.device)
    K = cam.K.float().to(cam.device)
    
    # gsplat需要[N, 4, 4]和[N, 3, 3]的形状，其中N是batch size
    worldtocam = worldtocam.unsqueeze(0)  # [1, 4, 4]
    K = K.unsqueeze(0)  # [1, 3, 3]
    
    # 设置背景颜色
    if background_color is None:
        background_color = [0, 0, 0]
    bg_color_tensor = torch.tensor(background_color, dtype=torch.float32, device=cam.device).view(1, 3)
    
    # 确保width和height是int类型
    width = int(cam.width)
    height = int(cam.height)
    
    # 1. 渲染背景（使用2DGS）
    if background_data is not None and len(background_data['means']) > 0:
        bg_means = background_data['means'].float().to(cam.device)  # [N, 3]
        bg_quats = background_data['quats'].float().to(cam.device)  # [N, 4]
        bg_scales = background_data['scales'].float().to(cam.device)  # [N, 3]
        bg_opacities = background_data['opacities'].float().to(cam.device)  # [N]
        bg_colors = background_data['colors'].float().to(cam.device)  # [N, 3]
        
        # 确保bg_colors是[N, K, 3]的形状
        if len(bg_colors.shape) == 2:  # [N, 3]
            bg_colors = bg_colors.unsqueeze(1)  # [N, 1, 3]
        elif len(bg_colors.shape) > 3:  # [N, 1, 1, 3] or more
            bg_colors = bg_colors.squeeze()  # 移除所有维度为1的维度
            if len(bg_colors.shape) == 2:  # [N, 3]
                bg_colors = bg_colors.unsqueeze(1)  # [N, 1, 3]

        # 检查所有张量的形状是否正确
        assert len(bg_colors.shape) == 3 and bg_colors.shape[-1] == 3, f"bg_colors shape should be [N, K, 3], got {bg_colors.shape}"
        
        (
            bg_render_colors,
            bg_render_alphas,
            bg_render_normals,
            bg_normals_from_depth,
            bg_render_distort,
            bg_render_median,
            bg_info,
        ) = rasterization_2dgs(
            means=bg_means,
            quats=bg_quats,
            scales=bg_scales,
            opacities=bg_opacities,
            colors=bg_colors,
            viewmats=worldtocam,
            Ks=K,
            width=width,
            height=height,
            packed=False,
            absgrad=False,
            sparse_grad=False,
            sh_degree=0,
            render_mode="RGB+ED",
            near_plane=0.2,
            far_plane=200.0,
            radius_clip=0.0,
            backgrounds=bg_color_tensor,
        )
    else:
        # 如果没有背景高斯，使用纯色背景
        bg_render_colors = bg_color_tensor.view(1, 1, 1, 3).expand(1, cam.height, cam.width, 3)
        bg_render_alphas = torch.zeros(1, cam.height, cam.width, 1, device=cam.device)  # 改为0，这样背景完全透明
    
    # 2. 渲染前景（使用3DGS）
    if foreground_data is not None and len(foreground_data['means']) > 0:

        fg_means = foreground_data['means'].float().to(cam.device)
        fg_quats = foreground_data['quats'].float().to(cam.device)
        fg_scales = foreground_data['scales'].float().to(cam.device)
        fg_opacities = foreground_data['opacities'].float().to(cam.device)
        fg_colors = foreground_data['colors'].float().to(cam.device)
        
        # 对于3DGS，使用透明背景以便后续合成
        transparent_bg = torch.zeros(1, 3, device=cam.device)
        
        fg_render_colors, fg_render_alphas, fg_info = rasterization(
            means=fg_means,
            quats=fg_quats,
            scales=fg_scales,
            opacities=fg_opacities,
            colors=fg_colors,
            viewmats=worldtocam,
            Ks=K,
            width=cam.width,
            height=cam.height,
            packed=False,
            sparse_grad=False,
            absgrad=False,
            sh_degree=0,
            render_mode="RGB+ED",
            near_plane=0.2,
            far_plane=200.0,
            radius_clip=0.0,
            backgrounds=transparent_bg,
        )
    else:
        # 如果没有前景高斯，创建透明的前景
        fg_render_colors = torch.zeros(1, cam.height, cam.width, 4, device=cam.device)
        fg_render_alphas = torch.zeros(1, cam.height, cam.width, 1, device=cam.device)
    
    # 3. 合成前景和背景
    # 提取RGB通道
    if fg_render_colors.shape[-1] >= 3:
        fg_rgb = fg_render_colors[..., :3]  # [1, H, W, 3]
    else:
        fg_rgb = torch.zeros(1, cam.height, cam.width, 3, device=cam.device)
        
    if bg_render_colors.shape[-1] >= 3:
        bg_rgb = bg_render_colors[..., :3]  # [1, H, W, 3]
    else:
        bg_rgb = bg_color_tensor.view(1, 1, 1, 3).expand(1, cam.height, cam.width, 3)
    
    # Alpha合成：fg_rgb * fg_alpha + bg_rgb * (1 - fg_alpha)
    fg_alpha = fg_render_alphas  # [1, H, W, 1]
    final_rgb = fg_rgb * fg_alpha + bg_rgb * (1 - fg_alpha)
    # clamp the final_rgb to [0, 1]
    final_rgb = torch.clamp(final_rgb, 0, 1)
    
    # 合成alpha：fg_alpha + bg_alpha * (1 - fg_alpha)
    final_alpha = fg_alpha + bg_render_alphas * (1 - fg_alpha)
    
    # 如果需要深度信息，可以类似地合成深度
    if fg_render_colors.shape[-1] == 4 and bg_render_colors.shape[-1] == 4:
        fg_depth = fg_render_colors[..., 3:4]
        bg_depth = bg_render_colors[..., 3:4]
        final_depth = fg_depth * fg_alpha + bg_depth * (1 - fg_alpha)
        final_colors = torch.cat([final_rgb, final_depth], dim=-1)
    else:
        final_colors = final_rgb
    
    return final_colors, final_alpha


def render_concat_gs(cam, foreground_data=None, background_data=None, background_color=None):
    """
    拼接渲染：将前景和背景的属性拼接后，统一使用3DGS渲染管线
    """
    # 确保所有输入都在正确的设备上
    worldtocam = cam.worldtocam.float().to(cam.device)
    K = cam.K.float().to(cam.device)
    
    # gsplat需要[N, 4, 4]和[N, 3, 3]的形状，其中N是batch size
    worldtocam = worldtocam.unsqueeze(0)  # [1, 4, 4]
    K = K.unsqueeze(0)  # [1, 3, 3]
    
    # 设置背景颜色
    if background_color is None:
        background_color = [0, 0, 0]
    bg_color_tensor = torch.tensor(background_color, dtype=torch.float32, device=cam.device).view(1, 3)
    
    # 确保width和height是int类型
    width = int(cam.width)
    height = int(cam.height)
    
    # 准备前景和背景数据
    all_means = []
    all_quats = []
    all_scales = []
    all_opacities = []
    all_colors = []

    # 1. 收集前景数据
    if foreground_data is not None and len(foreground_data['means']) > 0:
        all_means.append(foreground_data['means'].float().to(cam.device))
        all_quats.append(foreground_data['quats'].float().to(cam.device))
        all_scales.append(foreground_data['scales'].float().to(cam.device))
        all_opacities.append(foreground_data['opacities'].float().to(cam.device))
        all_colors.append(foreground_data['colors'].float().to(cam.device))

    # 2. 收集背景数据
    if background_data is not None and len(background_data['means']) > 0:
        all_means.append(background_data['means'].float().to(cam.device))
        all_quats.append(background_data['quats'].float().to(cam.device))
        all_scales.append(background_data['scales'].float().to(cam.device))
        all_opacities.append(background_data['opacities'].float().to(cam.device).squeeze())
        all_colors.append(background_data['colors'].float().to(cam.device))

    # 3. 如果没有任何数据，返回纯色背景
    if not all_means:
        final_colors = bg_color_tensor.view(1, 1, 1, 3).expand(1, height, width, 3)
        final_alpha = torch.zeros(1, height, width, 1, device=cam.device)
        return final_colors, final_alpha

    # 4. 拼接所有数据
    means = torch.cat(all_means, dim=0)
    quats = torch.cat(all_quats, dim=0)
    scales = torch.cat(all_scales, dim=0)
    opacities = torch.cat(all_opacities, dim=0)
    colors = torch.cat(all_colors, dim=0)


    # 确保colors是[N, K, 3]的形状
    if len(colors.shape) == 2:  # [N, 3]
        colors = colors.unsqueeze(1)  # [N, 1, 3]
    elif len(colors.shape) > 3:  # [N, 1, 1, 3] or more
        colors = colors.squeeze()  # 移除所有维度为1的维度
        if len(colors.shape) == 2:  # [N, 3]
            colors = colors.unsqueeze(1)  # [N, 1, 3]

    # 5. 使用3DGS渲染管线进行渲染
    render_colors, render_alpha, info = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=worldtocam,
        Ks=K,
        width=width,
        height=height,
        packed=False,
        sparse_grad=False,
        absgrad=False,
        sh_degree=0,
        render_mode="RGB+ED",
        near_plane=0.2,
        far_plane=200.0,
        radius_clip=0.0,
        backgrounds=bg_color_tensor,
    )

    return render_colors, render_alpha


if __name__ == "__main__":
    import sys
    sys.path.append("/viscam/projects/neural_wind_tunnel/Wonderplay2/")
    from utils.Scene_3d import Scene_3d
    work_dir = "3d_result/jam"
    optimize_dir = "3d_result/jam_optimize_4d"
    scene = Scene_3d(work_dir)
    scene.load_camera_params([i for i in range(49)])
    # fix the camera and load every frame gs and render
    output_dir = "tmp"
    gaussian_back_path = "3d_result/jam/background/background.pt"
    gaussian_back = torch.load(gaussian_back_path)['splats']
    means_back = gaussian_back['means'].cuda()
    quats_back = gaussian_back['quats'].cuda()
    scales_back = gaussian_back['scales'].cuda()
    opacities_back = gaussian_back['opacities'].cuda()
    sh0_back = gaussian_back['sh0'].cuda()
    shN_back = gaussian_back['shN'].cuda()
    colors_back = torch.cat([sh0_back, shN_back], dim=1)
    os.makedirs(output_dir, exist_ok=True)

    # 收集所有渲染的图像
    all_images = []
    
    for t in range(49):
        cam = scene.get_camera_by_id(25)

        print(f"渲染第 {t} 帧...")
        gaussians_dir = os.path.join(optimize_dir, "gaussians")
        gaussians = torch.load(os.path.join(gaussians_dir, f"frame_gs_{t:03d}.pt"))['splats']
        means = gaussians['means']
        quats = gaussians['quats']
        scales = gaussians['scales']
        opacities = gaussians['opacities'].squeeze(1)
        sh0 = gaussians['sh0']
        shN = gaussians['shN']
        colors = torch.cat([sh0, shN], dim=1)
        means = torch.cat([means_back, means], dim=0)
        quats = torch.cat([quats_back, quats], dim=0)
        scales = torch.cat([scales_back, scales], dim=0)
        opacities = torch.cat([opacities_back, opacities], dim=0)
        colors = torch.cat([colors_back, colors], dim=0)
        render_image = render_gs(cam, means, quats, scales, opacities, colors)[0][..., :3]
        # 调整维度：从 [1, H, W, 3] 到 [H, W, 3]
        render_image = render_image.squeeze(0)  # 移除batch维度
        render_image_np = render_image.cpu().detach().numpy()
        
        # 确保值在0-255范围内
        render_image_np = (render_image_np * 255).clip(0, 255).astype(np.uint8)
        
        # 保存单帧图像
        imageio.imwrite(os.path.join(output_dir, f"render_{t:03d}.png"), render_image_np)
        
        # 添加到视频帧列表
        all_images.append(render_image_np)
    
    # 生成完整视频
    print(f"生成视频，共 {len(all_images)} 帧...")
    video_path = os.path.join(output_dir, "complete_video.mp4")
    imageio.mimsave(video_path, all_images, fps=24)
    print(f"视频已保存到: {video_path}")
    
    # 清理单帧图像文件（可选）
    print("清理临时文件...")
    for t in range(49):
        png_path = os.path.join(output_dir, f"render_{t:03d}.png")
        if os.path.exists(png_path):
            os.remove(png_path)
    
    print("完成！")