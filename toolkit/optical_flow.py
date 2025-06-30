import torch
import math
from depth_diff_gaussian_rasterization_min import GaussianRasterizationSettings, GaussianRasterizer
# this is the own customed in HUGS paper
from diff_gaussian_rasterization import GaussianRasterizer as GaussianRasterizer_hugs
import torch.nn.functional as F
import sys
import cv2
import numpy as np
sys.path.append("/viscam/projects/neural_wind_tunnel/Wonderplay2")
from utils.Scene_3d import Scene_3d
from utils.general import build_rotation, rotation2normal
from torchvision.transforms import ToPILImage

def render_optical_flow(camera, gs):

    tanfovx = math.tan(camera.FoVx * 0.5)
    tanfovy = math.tan(camera.FoVy * 0.5)
    bg_color = torch.zeros(3, device="cuda:0", dtype=torch.float32)

    # 使用固定的正确矩阵
    full_proj_matrix = camera.full_proj_transform
    
    raster_settings = GaussianRasterizationSettings(
        image_height=camera.image_height,
        image_width=camera.image_width,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=camera.world_view_transform,
        projmatrix=full_proj_matrix,
        sh_degree=3,  # 使用3阶球谐函数
        campos=camera.camera_center,
        prefiltered=False,
        debug=True  # 开启调试模式
    )
    rasterizer = GaussianRasterizer_hugs(raster_settings=raster_settings)


    # 1. 位置处理
    means3D = gs['means']
    
    # 2. 不透明度处理
    raw_opacities = gs['opacities']
    opacity = torch.sigmoid(raw_opacities).unsqueeze(1)
    
    # 3. 缩放处理
    raw_scales = gs['scales']
    scales = torch.exp(raw_scales)
    
    # 4. 旋转处理
    raw_rotations = gs['quats']
    rotations = F.normalize(raw_rotations, dim=1)
    
    # 5. 球谐函数系数处理
    sh0 = gs['sh0']
    shN = gs['shN']
    
    shs = torch.cat([sh0, shN], dim=1)
    
    # 基本设置
    means2D = torch.zeros(means3D.shape[0], 3, device=means3D.device, dtype=torch.float32)
    feats3D = torch.zeros(means3D.shape[0], 20, device=means3D.device, dtype=torch.float32)
    delta_uv = torch.zeros_like(means2D)
    # 检查相机的世界到视图变换矩阵是否正确指向高斯点
    # 1. 获取相机中心位置
    camera_center = camera.camera_center  # (3,)
    print("\n相机位置信息:")
    print(f"相机中心坐标: {camera_center.cpu().numpy()}")
    
    # 2. 打印高斯点的统计信息
    points_np = means3D.cpu().numpy()
    print("\n高斯点分布统计:")
    print(f"点云中心: {points_np.mean(axis=0)}")
    print("\n点云范围:")
    print(f"X: [{points_np[:, 0].min():.3f}, {points_np[:, 0].max():.3f}]")
    print(f"Y: [{points_np[:, 1].min():.3f}, {points_np[:, 1].max():.3f}]")
    print(f"Z: [{points_np[:, 2].min():.3f}, {points_np[:, 2].max():.3f}]")
    
    # 3. 打印一些示例点
    print("\n前10个高斯点的位置:")
    for i in range(min(10, len(points_np))):
        print(f"点 {i}: {points_np[i]}")
    
    # 4. 计算并打印相对位置信息
    points_to_camera = camera_center.cpu().numpy() - points_np
    distances = np.linalg.norm(points_to_camera, axis=1)
    print("\n相对位置信息:")
    print(f"最近的点距离相机: {distances.min():.3f}")
    print(f"最远的点距离相机: {distances.max():.3f}")
    print(f"平均距离: {distances.mean():.3f}")
    
    # 5. 打印相机朝向
    camera_forward = -camera.world_view_transform[:3, 2].cpu().numpy()
    print("\n相机朝向信息:")
    print(f"相机前向向量: {camera_forward}")
    print(f"相机向上向量: {camera.world_view_transform[:3, 1].cpu().numpy()}")
    
    # 6. 找出距离相机最近和最远的点
    nearest_idx = np.argmin(distances)
    farthest_idx = np.argmax(distances)
    print("\n最近和最远的点:")
    print(f"最近点({nearest_idx}): {points_np[nearest_idx]}, 距离: {distances[nearest_idx]:.3f}")
    print(f"最远点({farthest_idx}): {points_np[farthest_idx]}, 距离: {distances[farthest_idx]:.3f}")
    
    # 渲染
    rendered_image, _, feats, depth, flow = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=None,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None,
        feats3D=feats3D,
        delta=delta_uv
    )
    
    # 渲染结果处理
    rendered_image = torch.clamp(rendered_image, 0.0, 1.0)
    
    # 保存图像
    image_pil = ToPILImage()(rendered_image)
    image_pil.save("rendered_image.png")
    # save depth
    depth_pil = ToPILImage()(depth)
    depth_pil.save("depth.png")
    
    return rendered_image

if __name__ == "__main__":
    scene_3d = Scene_3d(work_dir="3d_result/jam_4")
    scene_3d.load_camera_params([0], 576, 576)
    cam = scene_3d.camera_list[0]
    render_optical_flow(cam, scene_3d.gs_data)
    # rendered_image, depth, flow = render_optical_flow_test()
    print("渲染完成!")