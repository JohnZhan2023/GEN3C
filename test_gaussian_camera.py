import torch
import numpy as np
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

def create_test_gaussians(device="cuda"):
    """创建测试用的高斯点"""
    num_points = 1000
    
    # 在(-2,2)的立方体范围内创建点
    means = torch.randn(num_points, 3, device=device) * 2.0
    
    # 将点云整体移动到相机前方z=10处
    means = means + torch.tensor([0, 0, 10.0], device=device)
    
    # 创建其他高斯参数
    scales = torch.ones_like(means) * 0.02  # 小的均匀尺度
    quats = torch.zeros((num_points, 4), device=device)
    quats[:, 0] = 1.0  # 单位四元数
    opacities = torch.ones((num_points, 1), device=device)  # 完全不透明
    shs = torch.ones((num_points, 3), device=device) * 0.5  # 灰色
    
    print(f"=== 高斯点统计信息 ===")
    print(f"点云中心: {means.mean(dim=0)}")
    print(f"点云范围: \nmin: {means.min(dim=0)[0]}\nmax: {means.max(dim=0)[0]}")
    
    return {
        'means': means,
        'scales': scales,
        'quats': quats,
        'opacities': opacities,
        'shs': shs
    }

def create_test_camera(device="cuda"):
    """创建测试用的相机参数"""
    # 基础参数
    width = 800
    height = 600
    fov = 45.0  # 度数
    near = 0.1
    far = 1000.0
    aspect = width / height
    
    # 计算FOV
    fov_rad = np.deg2rad(fov)
    tanfovx = np.tan(fov_rad/2) * aspect
    tanfovy = np.tan(fov_rad/2)
    
    # 构建投影矩阵 (OpenGL风格)
    projmatrix = torch.zeros(4, 4, device=device)
    f = 1.0 / np.tan(fov_rad / 2)
    projmatrix[0, 0] = f / aspect
    projmatrix[1, 1] = f
    projmatrix[2, 2] = -(far + near) / (far - near)
    projmatrix[2, 3] = -2 * far * near / (far - near)
    projmatrix[3, 2] = -1
    
    # 构建视图矩阵
    viewmatrix = torch.eye(4, device=device)
    viewmatrix[2, 3] = -5  # 相机后退5个单位
    
    # 构建相机参数
    camera_params = {
        'width': width,
        'height': height,
        'fov': fov,
        'near': near,
        'far': far,
        'tanfovx': tanfovx,
        'tanfovy': tanfovy,
        'projmatrix': projmatrix,
        'viewmatrix': viewmatrix,
        'bg_color': torch.zeros(3, device=device)
    }
    
    print(f"\n=== 相机参数 ===")
    print(f"分辨率: {width}x{height}")
    print(f"FOV: {fov}度")
    print(f"近平面: {near}")
    print(f"远平面: {far}")
    print(f"tanfovx: {tanfovx:.4f}")
    print(f"tanfovy: {tanfovy:.4f}")
    print(f"\n投影矩阵:\n{projmatrix}")
    print(f"\n视图矩阵:\n{viewmatrix}")
    
    return camera_params

def check_points_in_frustum(gaussians, camera_params):
    """检查点是否在视锥体内"""
    means = gaussians['means']
    
    # 转换到相机空间
    points_homo = torch.cat([means, torch.ones_like(means[:, :1])], dim=1)
    points_cam = (camera_params['viewmatrix'] @ points_homo.T).T
    
    # 检查z范围
    z_valid = (points_cam[:, 2] > camera_params['near']) & (points_cam[:, 2] < camera_params['far'])
    
    # 检查视锥体
    x_by_z = points_cam[:, 0] / points_cam[:, 2]
    y_by_z = points_cam[:, 1] / points_cam[:, 2]
    x_valid = torch.abs(x_by_z) < camera_params['tanfovx']
    y_valid = torch.abs(y_by_z) < camera_params['tanfovy']
    
    valid_points = (z_valid & x_valid & y_valid).sum().item()
    
    print(f"\n=== 视锥体检查 ===")
    print(f"视锥体内的点数: {valid_points}/{len(means)}")
    print(f"z范围: [{points_cam[:, 2].min():.2f}, {points_cam[:, 2].max():.2f}]")
    print(f"x/z范围: [{x_by_z.min():.2f}, {x_by_z.max():.2f}]")
    print(f"y/z范围: [{y_by_z.min():.2f}, {y_by_z.max():.2f}]")

def render_test_scene():
    """渲染测试场景"""
    device = "cuda"
    
    # 创建测试数据
    gaussians = create_test_gaussians(device)
    camera_params = create_test_camera(device)
    
    # 检查点是否在视锥体内
    check_points_in_frustum(gaussians, camera_params)
    
    # 设置渲染器
    raster_settings = GaussianRasterizationSettings(
        image_height=camera_params['height'],
        image_width=camera_params['width'],
        tanfovx=camera_params['tanfovx'],
        tanfovy=camera_params['tanfovy'],
        bg=camera_params['bg_color'],
        scale_modifier=1.0,
        viewmatrix=camera_params['viewmatrix'],
        projmatrix=camera_params['projmatrix'],
        sh_degree=0,
        campos=camera_params['viewmatrix'][:3, 3],
        prefiltered=False,
        debug=True
    )
    
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    
    # 准备渲染数据
    means3D = gaussians['means']
    means2D = torch.zeros_like(means3D)  # 用于存储2D投影结果
    scales = gaussians['scales']
    rotations = gaussians['quats']
    opacity = gaussians['opacities']
    shs = gaussians['shs']
    
    # 创建特征向量
    num_points = means3D.shape[0]
    feats3D = torch.zeros((num_points, 20), device=device)  # 20维特征向量
    
    # 创建delta UV (用于光流，这里设为0)
    delta_uv = torch.zeros_like(means2D)
    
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
    
    print(f"\n=== 渲染结果 ===")
    print(f"图像形状: {rendered_image.shape}")
    print(f"图像范围: [{rendered_image.min():.4f}, {rendered_image.max():.4f}]")
    
    return rendered_image

if __name__ == "__main__":
    image = render_test_scene()
    
    # 保存结果
    import torchvision
    
    print("\n=== 图像保存调试信息 ===")
    print(f"原始图像形状: {image.shape}")
    print(f"原始图像类型: {image.dtype}")
    print(f"原始图像设备: {image.device}")
    print(f"原始图像范围: [{image.min():.4f}, {image.max():.4f}]")
    
    # 确保图像是在正确的范围内 [0, 1]
    image = image.clamp(0, 1)
    # 转换为CPU并保存
    image_cpu = image.detach().cpu()
    
    print(f"\n处理后图像形状: {image_cpu.shape}")
    print(f"处理后图像类型: {image_cpu.dtype}")
    print(f"处理后图像设备: {image_cpu.device}")
    print(f"处理后图像范围: [{image_cpu.min():.4f}, {image_cpu.max():.4f}]")
    
    torchvision.utils.save_image(image_cpu, "test_render.png")
