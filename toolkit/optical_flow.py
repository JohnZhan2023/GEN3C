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

def proj_uv(xyz, cam):
    """
    将3D点投影到相机平面上
    
    Args:
        xyz: torch.Tensor [N, 3] 世界坐标系下的3D点
        cam: Camera对象，包含相机内外参
        
    Returns:
        uv: torch.Tensor [N, 2] 投影后的2D坐标
    """
    device = xyz.device
    
    # 1. 世界坐标转相机坐标
    # 将3D点转换为齐次坐标
    N = xyz.shape[0]
    xyz_homo = torch.cat([xyz, torch.ones(N, 1, device=device)], dim=1)  # [N, 4]
    
    # 应用世界到相机变换
    worldtocam = cam.worldtocam.to(device)
    xyz_cam = (worldtocam @ xyz_homo.T).T  # [N, 4]
    xyz_cam = xyz_cam[:, :3]  # [N, 3]
    
    # 2. 相机坐标投影到图像平面
    # 透视除法
    x_cam = xyz_cam[:, 0] / (xyz_cam[:, 2].clip(1e-6))  # 防止除零
    y_cam = xyz_cam[:, 1] / (xyz_cam[:, 2].clip(1e-6))
    
    # 应用相机内参K矩阵
    K = cam.K.to(device)
    u = K[0, 0] * x_cam + K[0, 2]  # fx * x + cx
    v = K[1, 1] * y_cam + K[1, 2]  # fy * y + cy
    
    uv = torch.stack([u, v], dim=1)  # [N, 2]
    return uv




def render_optical_flow(camera, gs, prev_gs = None):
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
        sh_degree=0,  # 使用3阶球谐函数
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
    if prev_gs is None:
        delta_uv = torch.zeros_like(means2D)
    else:
        obj_xyz = gs["means"]
        prev_obj_xyz = prev_gs["means"]
        uv = proj_uv(obj_xyz, camera)
        prev_uv = proj_uv(prev_obj_xyz, camera)
        delta_uv = uv - prev_uv
        delta_uv = torch.cat([delta_uv, torch.zeros_like(delta_uv[:, :1], device=delta_uv.device)], dim=-1)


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


def render_optical_flow_2(camera, gs, prev_gs = None):
    # 降采样到6万个点
    # max_points = 60000
    # if gs['means'].shape[0] > max_points:
    #     indices = torch.randperm(gs['means'].shape[0], device=gs['means'].device)[:max_points]
    #     gs = {k: v[indices] if torch.is_tensor(v) and v.shape[0] == gs['means'].shape[0] else v for k, v in gs.items()}
    #     if prev_gs is not None:
    #         prev_gs = {k: v[indices] if torch.is_tensor(v) and v.shape[0] == prev_gs['means'].shape[0] else v for k, v in prev_gs.items()}
    viewmatrix, full_proj_transform, fovx, fovy, campos= camera.get_graphics_camera()
    height, width = camera.height, camera.width
    tanfovx = math.tan(fovx * 0.5)
    tanfovy = math.tan(fovy * 0.5)
    bg_color = torch.ones(3, device="cuda:0", dtype=torch.float32)

    raster_settings = GaussianRasterizationSettings(
        image_height=height,
        image_width=width,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=viewmatrix,
        projmatrix=full_proj_transform,
        sh_degree=0,
        campos=campos,
        prefiltered=False,
        debug=True  # 开启调试模式
    )
    rasterizer = GaussianRasterizer_hugs(raster_settings=raster_settings)

    # 1. 位置处理
    means3D = gs['means']
    
    # 2. 不透明度处理
    opacities = gs['opacities']

    
    # 3. 缩放处理
    scales = gs['scales']
    
    # 4. 旋转处理
    rotations = gs['quats']
    
    # 5. 球谐函数系数处理
    shs = gs['colors']
    
    # 基本设置
    means2D = torch.zeros(means3D.shape[0], 3, device=means3D.device, dtype=torch.float32, requires_grad=True)
    feats3D = torch.zeros(means3D.shape[0], 20, device=means3D.device, dtype=torch.float32)
    if prev_gs is None:
        delta_uv = torch.zeros_like(means2D)
    else:
        obj_xyz = gs["means"]
        prev_obj_xyz = prev_gs["means"]
        uv = proj_uv(obj_xyz, camera)
        prev_uv = proj_uv(prev_obj_xyz, camera)
        delta_uv = uv - prev_uv
        delta_uv = torch.cat([delta_uv, torch.zeros_like(delta_uv[:, :1], device=delta_uv.device)], dim=-1)


    rendered_image, _, feats, depth, flow = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=None,
        opacities=opacities,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None,
        feats3D=feats3D,
        delta=delta_uv
    )
    # 渲染结果处理
    rendered_image = torch.clamp(rendered_image, 0.0, 1.0)
    

    return rendered_image, flow

def flow_to_image(flow):
    """
    将光流转换为可视化图像
    
    Args:
        flow: torch.Tensor [H, W, 2] 光流场
        
    Returns:
        np.ndarray: [H, W, 3] BGR格式的可视化图像
    """
    # 转换为numpy
    flow_np = flow.detach().cpu().numpy()
    
    # 计算光流的幅值和角度
    mag, ang = cv2.cartToPolar(flow_np[..., 0], flow_np[..., 1])
    
    # 创建HSV图像
    hsv = np.zeros((flow_np.shape[0], flow_np.shape[1], 3), dtype=np.uint8)
    # 角度转换为色调（0-179）
    hsv[..., 0] = ang * 180 / np.pi / 2
    # 幅值归一化后转换为饱和度
    hsv[..., 1] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    # 设置明度为255
    hsv[..., 2] = 255
    
    # HSV转BGR
    flow_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return flow_img

if __name__ == "__main__":
    scene_3d = Scene_3d(work_dir="3d_result/jam_2")
    scene_3d.load_camera_params([0])
    cam = scene_3d.camera_list[0]
    render_optical_flow(cam, scene_3d.gs_data)
    # rendered_image, depth, flow = render_optical_flow_test()
    print("渲染完成!")
