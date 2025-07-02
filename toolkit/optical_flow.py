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
import os

def set_axes_equal(ax):
    '''让matplotlib 3D坐标轴等比例显示'''
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])
    max_range = max([x_range, y_range, z_range])
    x_middle = np.mean(x_limits)
    y_middle = np.mean(y_limits)
    z_middle = np.mean(z_limits)
    ax.set_xlim3d([x_middle - max_range/2, x_middle + max_range/2])
    ax.set_ylim3d([y_middle - max_range/2, y_middle + max_range/2])
    ax.set_zlim3d([z_middle - max_range/2, z_middle + max_range/2])

def count_points_in_view(camera, points_3d, margin=0):
    """
    计算有多少3D点处于相机视图内
    
    Args:
        camera: Camera对象，包含相机内外参
        points_3d: torch.Tensor [N, 3] 世界坐标系下的3D点
        margin: int 图像边界的容差像素，默认为0
        
    Returns:
        dict: {
            'total_points': int 总点数,
            'points_in_view': int 视图内点数,
            'ratio': float 视图内点数比例,
            'mask_in_view': torch.Tensor [N] bool掩码，True表示在视图内,
            'points_2d': torch.Tensor [N, 2] 投影到图像平面的2D坐标,
            'depths': torch.Tensor [N] 相机坐标系下的深度值
        }
    """
    device = points_3d.device
    N = points_3d.shape[0]
    
    # 1. 世界坐标转相机坐标
    # 将3D点转换为齐次坐标
    points_3d_homo = torch.cat([points_3d, torch.ones(N, 1, device=device)], dim=1)  # [N, 4]
    
    # 应用世界到相机变换
    worldtocam = camera.worldtocam.to(device)
    points_cam = (worldtocam @ points_3d_homo.T).T  # [N, 4]
    
    # 2. 检查点是否在相机前方
    depths = points_cam[:, 2]  # z坐标就是深度
    front_mask = depths > camera.znear  # 在相机前方且在近平面之后
    far_mask = depths < camera.zfar     # 在远平面之前
    depth_mask = front_mask & far_mask
    
    # 3. 投影到图像平面
    # 提取相机内参
    fx, fy = camera.K[0, 0], camera.K[1, 1]
    cx, cy = camera.K[0, 2], camera.K[1, 2]
    
    # 透视投影
    x_cam = points_cam[:, 0] / (points_cam[:, 2] + 1e-8)  # 防止除零
    y_cam = points_cam[:, 1] / (points_cam[:, 2] + 1e-8)
    
    # 相机坐标转像素坐标
    u = fx * x_cam + cx
    v = fy * y_cam + cy
    
    points_2d = torch.stack([u, v], dim=1)  # [N, 2]
    
    # 4. 检查是否在图像边界内
    width, height = camera.width, camera.height
    u_valid = (u >= -margin) & (u < width + margin)
    v_valid = (v >= -margin) & (v < height + margin)
    image_mask = u_valid & v_valid
    
    # 5. 综合所有条件
    mask_in_view = depth_mask & image_mask
    points_in_view = mask_in_view.sum().item()
    total_points = N
    ratio = points_in_view / total_points if total_points > 0 else 0.0
    
    return {
        'total_points': total_points,
        'points_in_view': points_in_view,
        'ratio': ratio,
        'mask_in_view': mask_in_view,
        'points_2d': points_2d,
        'depths': depths,
        'front_mask': front_mask,
        'image_mask': image_mask
    }

def analyze_camera_view(camera, gs_data, margin=0):
    """
    分析相机视图内的高斯点分布
    
    Args:
        camera: Camera对象
        gs_data: 高斯数据字典，包含'means'等键
        margin: 图像边界容差
        
    Returns:
        dict: 详细的分析结果
    """
    means_3d = gs_data['means']
    result = count_points_in_view(camera, means_3d, margin)
    
    # 额外分析
    depths_in_view = result['depths'][result['mask_in_view']]
    points_2d_in_view = result['points_2d'][result['mask_in_view']]
    
    print(f"\n=== 相机视图分析 ===")
    print(f"总高斯点数: {result['total_points']}")
    print(f"视图内点数: {result['points_in_view']}")
    print(f"视图内比例: {result['ratio']:.2%}")
    print(f"相机前方点数: {result['front_mask'].sum().item()}")
    print(f"图像边界内点数: {result['image_mask'].sum().item()}")
    
    if len(depths_in_view) > 0:
        print(f"视图内点深度范围: [{depths_in_view.min():.3f}, {depths_in_view.max():.3f}]")
        print(f"视图内点深度均值: {depths_in_view.mean():.3f}")
        
        print(f"视图内点2D坐标范围:")
        print(f"  U: [{points_2d_in_view[:, 0].min():.1f}, {points_2d_in_view[:, 0].max():.1f}]")
        print(f"  V: [{points_2d_in_view[:, 1].min():.1f}, {points_2d_in_view[:, 1].max():.1f}]")
    
    return result

def visualize_means3D_and_camera(means3D, campos, save_path='means3D_camera_3d.png', camtoworld=None):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    means_np = means3D.detach().cpu().numpy()
    campos_np = campos.detach().cpu().numpy()
    print(f"means3D均值: {means_np.mean(axis=0)}")
    print(f"相机中心: {campos_np}")
    fig = plt.figure(figsize=(8,8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(means_np[:,0], means_np[:,1], means_np[:,2], s=1, alpha=0.5, label='means3D')
    ax.scatter([campos_np[0]], [campos_np[1]], [campos_np[2]], c='r', s=100, marker='*', label='Camera Center')
    # 画相机朝向
    if camtoworld is not None:
        # camtoworld是4x4，z轴方向是第三列
        z_axis = camtoworld[:3,2]
        # 画一根箭头，长度为0.2
        ax.quiver(campos_np[0], campos_np[1], campos_np[2],
                  z_axis[0], z_axis[1], z_axis[2],
                  length=0.2, color='g', linewidth=2, arrow_length_ratio=0.2, label='Camera Z (forward)')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    ax.set_title('means3D and Camera Center in World Coordinate')
    set_axes_equal(ax)
    plt.savefig(save_path)
    print(f"means3D和相机中心三维分布已保存到: {save_path}")

def render_optical_flow(camera, gs):
    viewmatrix, full_proj_transform, fovx, fovy, campos= camera.get_graphics_camera()
    height, width = camera.height, camera.width
    tanfovx = math.tan(fovx * 0.5)
    tanfovy = math.tan(fovy * 0.5)
    bg_color = torch.zeros(3, device="cuda:0", dtype=torch.float32)

    raster_settings = GaussianRasterizationSettings(
        image_height=height,
        image_width=width,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=viewmatrix,
        projmatrix=full_proj_transform,
        sh_degree=3,  # 使用3阶球谐函数
        campos=campos,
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
    means2D = torch.zeros(means3D.shape[0], 3, device=means3D.device, dtype=torch.float32, requires_grad=True)
    feats3D = torch.zeros(means3D.shape[0], 20, device=means3D.device, dtype=torch.float32)
    delta_uv = torch.zeros_like(means2D)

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
    print(f"渲染图像已保存到: rendered_image.png")

    return rendered_image

if __name__ == "__main__":
    scene_3d = Scene_3d(work_dir="3d_result/jam_4")
    scene_3d.load_camera_params([20])
    cam = scene_3d.camera_list[0]
    render_optical_flow(cam, scene_3d.gs_data)
    # rendered_image, depth, flow = render_optical_flow_test()
    print("渲染完成!")
