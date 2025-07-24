import torch
import numpy as np
import imageio
import os
from gsplat.rendering import rasterization_2dgs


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
        sh_degree = 0,
        render_mode="RGB+ED",
        near_plane=0.2,
        far_plane=200.0,
        radius_clip=0.0,
        backgrounds=torch.tensor(background_color).to(cam.device).view(1, 3),
    )
    return render_colors, render_alphas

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