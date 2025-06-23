import torch
import numpy as np
import trimesh
import open3d as o3d
from sklearn.neighbors import NearestNeighbors
import os
from scipy.spatial import ConvexHull
import imageio
# from oriented_pbd.diff_simulator_v3 import PRESET_Z_VALUE, gs_to_pt3d, pt3d_to_gs
PRESET_Z_VALUE = 0.0 # 10.0

def pt3d_to_gs(xyz, no_z_offset=False):
    z_offset = 0.0 if no_z_offset else PRESET_Z_VALUE
    # xyz: [..., 3]
    # transform xyz coordinates to genesis coordinates
    # pt3d: x - left, y - up, z - forward
    # genesis: x - right, y - forward, z - up
    if isinstance(xyz, torch.Tensor):
        xyz_new = xyz.clone()
        xyz_new[..., 0] = -1 * xyz[..., 0]
        xyz_new[..., 1] = xyz[..., 2]
        xyz_new[..., 2] = xyz[..., 1]
    elif isinstance(xyz, np.ndarray):
        xyz_new = xyz.copy()
        xyz_new[..., 0] = -1 * xyz[..., 0]
        xyz_new[..., 1] = xyz[..., 2]
        xyz_new[..., 2] = xyz[..., 1]
    else:
        raise ValueError(f"Input type {type(xyz)} is not supported")

    xyz_new[..., 2] += z_offset
    return xyz_new


def gs_to_pt3d(xyz, no_z_offset=False):
    z_offset = 0.0 if no_z_offset else PRESET_Z_VALUE
    # xyz: [..., 3]
    # transform xyz coordinates to pt3d coordinates
    # pt3d: x - left, y - up, z - forward
    # genesis: x - right, y - forward, z - up
    if isinstance(xyz, torch.Tensor):
        xyz_new = xyz.clone()
        xyz_new[..., 0] = -1 * xyz[..., 0]
        xyz_new[..., 1] = xyz[..., 2]
        xyz_new[..., 2] = xyz[..., 1]
    elif isinstance(xyz, np.ndarray):
        xyz_new = xyz.copy()
        xyz_new[..., 0] = -1 * xyz[..., 0]
        xyz_new[..., 1] = xyz[..., 2]
        xyz_new[..., 2] = xyz[..., 1]
    else:
        raise ValueError(f"Input type {type(xyz)} is not supported")

    xyz_new[..., 1] -= z_offset
    return xyz_new


def gaussian2mesh_alpha_shape(gaussian_data, alpha=0.1, output_dir="output"):
    """
    使用Alpha Shape重建生成mesh表面
    基于alpha shape算法，适合处理有噪声的点云数据
    
    Args:
        gaussian_data: 包含高斯点数据的字典
        alpha: alpha shape参数，控制重建的紧密程度 (默认0.1)
        output_dir: 输出文件夹路径 (默认"output")
    
    Returns:
        trimesh.Trimesh: 生成的mesh对象
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 提取高斯点坐标
    vertices = (gaussian_data['means'].detach().cpu().numpy())
    
    # 处理颜色
    if 'features_dc' in gaussian_data:
        features_dc = gaussian_data['features_dc']
        if features_dc.dim() == 3:
            features_dc = features_dc.squeeze(1)
        colors = features_dc.detach().cpu().numpy()
        SH_C0 = 0.28209479177387814
        colors = 0.5 + SH_C0 * colors
        colors = np.clip(colors, 0, 1)
    else:
        colors = np.ones((len(vertices), 3)) * 0.5
    
    # 处理透明度
    if 'opacity' in gaussian_data:
        opacity = gaussian_data['opacity']
        if opacity.dim() == 2:
            opacity = opacity.squeeze(1)
        alpha_values = 1 / (1 + np.exp(-opacity.detach().cpu().numpy()))
        alpha_values = np.clip(alpha_values, 0, 1)
    else:
        alpha_values = np.ones(len(vertices))
    
    print(f"开始Alpha Shape重建，点云数量: {len(vertices)}")
    
    # 创建Open3D点云对象
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(vertices)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # 估计法向量
    print("正在估计法向量...")
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
    )
    
    # Alpha Shape重建
    print("正在进行Alpha Shape重建...")
    mesh_o3d = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)
    
    # 转换为trimesh格式
    mesh_vertices = np.asarray(mesh_o3d.vertices)
    mesh_faces = np.asarray(mesh_o3d.triangles)
    
    print(f"Alpha Shape重建完成，生成 {len(mesh_vertices)} 个顶点，{len(mesh_faces)} 个面")
    
    # 为mesh顶点分配颜色（基于最近邻）
    if len(mesh_vertices) > 0:
        # 找到每个mesh顶点最近的高斯点
        nbrs = NearestNeighbors(n_neighbors=1, algorithm='ball_tree').fit(vertices)
        distances, indices = nbrs.kneighbors(mesh_vertices)
        
        # 分配颜色
        mesh_colors = colors[indices.flatten()]
        mesh_alphas = alpha_values[indices.flatten()]
        mesh_vertex_colors = np.concatenate([mesh_colors, mesh_alphas[:, None]], axis=1)
    else:
        mesh_vertex_colors = np.ones((len(mesh_vertices), 4)) * 0.5
    
    # 创建trimesh对象
    mesh = trimesh.Trimesh(
        vertices=mesh_vertices,
        faces=mesh_faces,
        vertex_colors=(mesh_vertex_colors * 255).astype(np.uint8),
        process=False
    )
    mesh.export(os.path.join(output_dir, "mesh.obj"))
    
    return mesh


def get_gaussian_mesh_mapping(gaussian_data, mesh, output_dir="output"):
    """
    获取高斯点与mesh顶点的映射关系。
    该版本修正了坐标系问题，防止因Y轴翻转导致的映射颠倒。

    匹配流程:
    1. 坐标系转换: 假设Mesh来自标准世界坐标系(Y-up)，将其转换为高斯点所在的pt3d坐标系。
       - 只翻转X轴以统一左右手坐标系。
    2. 质心对齐: 将转换后的Mesh移动到与高斯点云相同的中心位置。
    3. 最近邻匹配: 为每个高斯点找到最近的Mesh顶点。
    
    Args:
        gaussian_data (dict): 包含高斯点数据的字典, 期望有 'means' key。
        mesh (trimesh.Trimesh): trimesh对象。
        output_dir (str): 输出文件夹路径。
    
    Returns:
        dict: 包含 'gaussian_to_mesh' 和 'mesh_to_gaussians' 的映射字典。
    """
    # 1. 设置
    os.makedirs(output_dir, exist_ok=True)
    gaussian_vertices = gaussian_data['means'].detach().cpu().numpy()
    mesh_vertices = np.array(mesh.vertices)
    
    print(f"开始匹配: {len(gaussian_vertices)} 个高斯点 -> {len(mesh_vertices)} 个mesh顶点")

    # 2. 坐标系转换 (核心修复)
    # 假设:
    # - 高斯点 (pt3d): (x-left, y-up, z-forward)
    # - TSDF Mesh (world): (x-right, y-up, z-forward/backward)
    # 转换: 我们只翻转X轴来匹配左右手坐标系，并假设Y轴(up)方向一致。
    # 之前的 y *= -1 是导致上下颠倒问题的根源，现已移除。
    print("正在修正坐标系，仅翻转X轴...")
    mesh_vertices_transformed = mesh_vertices.copy()
    mesh_vertices_transformed[:, 0] *= -1  # X轴翻转: right-hand -> left-hand

    # 3. 质心对齐
    print("正在进行质心对齐...")
    gaussian_center = np.mean(gaussian_vertices, axis=0)
    mesh_center = np.mean(mesh_vertices_transformed, axis=0)
    
    offset = gaussian_center - mesh_center
    mesh_vertices_aligned = mesh_vertices_transformed + offset
    print(f"质心对齐完成，偏移量: {offset}")

    # 4. 最近邻匹配
    print("正在执行最近邻匹配...")
    # 使用 ball_tree/kd_tree 加速大型点云的搜索
    mesh_tree = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(mesh_vertices_aligned)
    distances, mesh_indices = mesh_tree.kneighbors(gaussian_vertices)
    gaussian_to_mesh = mesh_indices.flatten()
    
    # 5. 构建 mesh -> gaussians 的反向映射
    mesh_to_gaussians = [[] for _ in range(len(mesh_vertices_aligned))]
    for gaussian_idx, mesh_idx in enumerate(gaussian_to_mesh):
        mesh_to_gaussians[mesh_idx].append(gaussian_idx)
    
    # 6. 报告和保存
    avg_distance = np.mean(distances)
    matched_vertices_count = sum(1 for g_list in mesh_to_gaussians if g_list)
    print(f"匹配完成! 平均距离: {avg_distance:.4f}。")
    print(f"{matched_vertices_count}/{len(mesh_vertices)} 的Mesh顶点被至少一个高斯点匹配。")
    
    mapping = {
        'gaussian_to_mesh': gaussian_to_mesh,
        'mesh_to_gaussians': mesh_to_gaussians
    }
    
    mapping_file = os.path.join(output_dir, "gaussian_mesh_mapping.pkl")
    import pickle
    with open(mapping_file, 'wb') as f:
        pickle.dump(mapping, f)
    print(f"映射关系已保存到: {mapping_file}")
    
    return mapping

def get_gaussian_mesh_mapping_improved(gaussian_data, mesh, output_dir="output"):
    return get_gaussian_mesh_mapping(gaussian_data, mesh, output_dir)


def check_mapping_coverage(mapping):
    """
    检查映射关系的覆盖情况
    
    Args:
        mapping: 映射关系字典
    
    Returns:
        dict: 覆盖情况统计
    """
    mesh_to_gaussians = mapping['mesh_to_gaussians']
    
    # 统计覆盖情况
    total_mesh_vertices = len(mesh_to_gaussians)
    covered_mesh_vertices = sum(1 for gaussians in mesh_to_gaussians if len(gaussians) > 0)
    uncovered_mesh_vertices = total_mesh_vertices - covered_mesh_vertices
    
    # 统计每个mesh顶点对应的高斯点数量
    gaussians_per_vertex = [len(gaussians) for gaussians in mesh_to_gaussians if len(gaussians) > 0]
    
    coverage_stats = {
        'total_mesh_vertices': total_mesh_vertices,
        'covered_mesh_vertices': covered_mesh_vertices,
        'uncovered_mesh_vertices': uncovered_mesh_vertices,
        'coverage_rate': covered_mesh_vertices / total_mesh_vertices if total_mesh_vertices > 0 else 0,
        'avg_gaussians_per_vertex': np.mean(gaussians_per_vertex) if gaussians_per_vertex else 0,
        'max_gaussians_per_vertex': max(gaussians_per_vertex) if gaussians_per_vertex else 0,
        'min_gaussians_per_vertex': min(gaussians_per_vertex) if gaussians_per_vertex else 0
    }
    
    print(f"\n=== 映射覆盖情况 ===")
    print(f"总Mesh顶点数: {coverage_stats['total_mesh_vertices']}")
    print(f"有对应高斯点的Mesh顶点: {coverage_stats['covered_mesh_vertices']}")
    print(f"没有对应高斯点的Mesh顶点: {coverage_stats['uncovered_mesh_vertices']}")
    print(f"覆盖率: {coverage_stats['coverage_rate']:.2%}")
    print(f"平均每个Mesh顶点对应的高斯点数: {coverage_stats['avg_gaussians_per_vertex']:.2f}")
    print(f"单个Mesh顶点最多对应的高斯点数: {coverage_stats['max_gaussians_per_vertex']}")
    print(f"单个Mesh顶点最少对应的高斯点数: {coverage_stats['min_gaussians_per_vertex']}")
    
    if coverage_stats['uncovered_mesh_vertices'] > 0:
        print(f"\n⚠️  注意: 有 {coverage_stats['uncovered_mesh_vertices']} 个Mesh顶点没有对应的高斯点")
        print("   这通常发生在Mesh重建时产生了额外的顶点，但高斯点分布不均匀")
    else:
        print(f"\n✅ 完美覆盖: 所有Mesh顶点都有对应的高斯点")
    
    return coverage_stats


def rgbd_to_mesh(rgb_images, depth_images, poses, intrinsics, 
                 voxel_length=0.04, sdf_trunc_factor=3.0, 
                 depth_scale=1.0, depth_trunc=5.0,
                 output_dir="output"):
    """
    从RGB-D图像序列和相机位姿生成mesh
    
    Args:
        rgb_images: RGB图像列表，每个元素为numpy数组 (H, W, 3)，值范围[0, 255]
        depth_images: 深度图像列表，每个元素为numpy数组 (H, W)，值范围[0, depth_trunc]
        poses: 相机位姿列表，每个元素为4x4 numpy数组 (camera to world)
        intrinsics: 相机内参列表，每个元素为4x4 numpy数组或3x3 numpy数组
        voxel_length: TSDF体素大小 (默认0.04)
        sdf_trunc_factor: SDF截断因子，相对于voxel_length (默认3.0)
        depth_scale: 深度缩放因子 (默认1.0)
        depth_trunc: 深度截断值 (默认5.0)
        output_dir: 输出文件夹路径 (默认"output")
    
    Returns:
        trimesh.Trimesh: 生成的mesh对象
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建TSDF体积
    sdf_trunc = sdf_trunc_factor * voxel_length
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
    )
    
    # 处理每一帧数据
    for i, (rgb, depth, pose, intrinsic) in enumerate(zip(rgb_images, depth_images, poses, intrinsics)):
        
        # 确保数据类型和格式正确
        if rgb.dtype != np.uint8:
            if rgb.max() <= 1.0:
                rgb = (rgb * 255).astype(np.uint8)
            else:
                rgb = rgb.astype(np.uint8)
        
        # 确保深度图像是float类型
        depth = depth.astype(np.float32)
        
        # 创建Open3D图像对象
        rgb_o3d = o3d.geometry.Image(rgb)
        depth_o3d = o3d.geometry.Image(depth)
        
        # 创建RGBD图像
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            rgb_o3d, depth_o3d, 
            depth_scale=depth_scale, 
            depth_trunc=depth_trunc, 
            convert_rgb_to_intensity=False
        )
        
        # 处理相机内参
        if intrinsic.shape == (3, 3):
            # 如果是3x3矩阵，转换为4x4
            intrinsic_4x4 = np.eye(4)
            intrinsic_4x4[:3, :3] = intrinsic
        else:
            intrinsic_4x4 = intrinsic
        
        # 提取内参参数
        fx, fy = intrinsic_4x4[0, 0], intrinsic_4x4[1, 1]
        cx, cy = intrinsic_4x4[0, 2], intrinsic_4x4[1, 2]
        h, w = rgb.shape[:2]
        
        # 创建Open3D相机内参对象
        intrinsic_o3d = o3d.camera.PinholeCameraIntrinsic(
            width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy
        )
        
        # 计算外参（world to camera）
        extrinsic = np.linalg.inv(pose)
        
        # 积分到TSDF体积
        volume.integrate(rgbd, intrinsic_o3d, extrinsic)
    
    print("正在提取mesh...")
    
    # 提取mesh
    mesh_o3d = volume.extract_triangle_mesh()
    
    # 转换为trimesh格式
    mesh_vertices = np.asarray(mesh_o3d.vertices)
    mesh_faces = np.asarray(mesh_o3d.triangles)
    mesh_colors = np.asarray(mesh_o3d.vertex_colors)
    
    print(f"重建完成: {len(mesh_vertices)} 个顶点, {len(mesh_faces)} 个面")
    
    # 创建trimesh对象
    mesh = trimesh.Trimesh(
        vertices=mesh_vertices,
        faces=mesh_faces,
        vertex_colors=mesh_colors,
        process=False
    )
    
    # 保存mesh
    mesh_path = os.path.join(output_dir, "mesh.obj")
    mesh.export(mesh_path)
    print(f"Mesh已保存到: {mesh_path}")
    
    return mesh


def tsdf_reconstruction_from_saved_data(work_dir, output_dir="output", 
                                       voxel_length=0.04, sdf_trunc_factor=3.0,
                                       depth_scale=1.0, depth_trunc=5.0,
                                       remove_statistical_outlier=True,
                                       remove_duplicate_vertices=True,
                                       fill_holes=True):
    """
    从保存的RGB-D图像和相机位姿进行TSDF重建
    
    Args:
        work_dir: 工作目录，包含以下结构：
            - work_dir/rgbd/rgb/ - RGB图像文件夹
            - work_dir/rgbd/depth/ - 深度图像文件夹  
            - work_dir/camera_pose/ - 相机位姿文件夹
        output_dir: 输出文件夹路径 (默认"output")
        voxel_length: TSDF体素大小 (默认0.04)
        sdf_trunc_factor: SDF截断因子，相对于voxel_length (默认3.0)
        depth_scale: 深度缩放因子 (默认1.0)
        depth_trunc: 深度截断值 (默认5.0)
        remove_statistical_outlier: 是否移除统计离群点 (默认True)
        remove_duplicate_vertices: 是否移除重复顶点 (默认True)
        fill_holes: 是否填充孔洞 (默认True)
    
    Returns:
        trimesh.Trimesh: 生成的mesh对象
    """
    import glob
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 构建路径
    rgb_dir = os.path.join(work_dir, "rgbd", "rgb")
    depth_dir = os.path.join(work_dir, "rgbd", "depth")
    camera_pose_dir = os.path.join(work_dir, "camera_pose")
    
    # 检查路径是否存在
    if not os.path.exists(rgb_dir):
        raise ValueError(f"RGB目录不存在: {rgb_dir}")
    if not os.path.exists(depth_dir):
        raise ValueError(f"深度目录不存在: {depth_dir}")
    if not os.path.exists(camera_pose_dir):
        raise ValueError(f"相机位姿目录不存在: {camera_pose_dir}")
    
    # 获取所有RGB图像文件
    rgb_files = sorted(glob.glob(os.path.join(rgb_dir, "*.png")))
    if not rgb_files:
        raise ValueError(f"在 {rgb_dir} 中没有找到PNG文件")
    
    print(f"找到 {len(rgb_files)} 张RGB图像")
    
    # 加载RGB图像
    rgb_images = []
    for rgb_file in rgb_files:
        rgb = imageio.imread(rgb_file)
        rgb_images.append(rgb)
    
    # 加载深度图像
    depth_images = []
    for i in range(len(rgb_files)):
        depth_file = os.path.join(depth_dir, f"depth_{i:04d}.npy")
        if not os.path.exists(depth_file):
            raise ValueError(f"深度文件不存在: {depth_file}")
        depth = np.load(depth_file)
        depth_images.append(depth)
    
    print(f"加载了 {len(depth_images)} 张深度图像")
    
    # 加载相机位姿和内参
    poses = []
    intrinsics = []
    for i in range(len(rgb_files)):
        pose_file = os.path.join(camera_pose_dir, f"camera_{i:04d}.npz")
        if not os.path.exists(pose_file):
            raise ValueError(f"相机位姿文件不存在: {pose_file}")
        
        pose_data = np.load(pose_file)
        K = pose_data['K']  # 相机内参矩阵 [3, 3]
        camtoworld = pose_data['camtoworld']  # 相机外参矩阵 [4, 4]
        
        poses.append(camtoworld)
        intrinsics.append(K)
    
    print(f"加载了 {len(poses)} 个相机位姿")
    
    # 使用现有的RGB-D到Mesh函数进行重建
    print("开始TSDF重建...")
    mesh = rgbd_to_mesh(
        rgb_images=rgb_images,
        depth_images=depth_images,
        poses=poses,
        intrinsics=intrinsics,
        voxel_length=voxel_length,
        sdf_trunc_factor=sdf_trunc_factor,
        depth_scale=depth_scale,
        depth_trunc=depth_trunc,
        output_dir=output_dir
    )
    
    return mesh

def find_mesh_bottom_surface(mesh, percentile=10, min_support_ratio=0.001):
    """
    智能检测mesh的底面位置
    
    Args:
        mesh: trimesh.Trimesh对象
        percentile: 用于确定底面高度的百分位数 (默认5，即最低5%的点)
        min_support_ratio: 最小支撑比例，确保底面有足够的支撑点 (默认0.3)
    
    Returns:
        float: 底面的z坐标
        dict: 包含底面分析信息的字典
    """
    vertices = mesh.vertices
    faces = mesh.faces
    
    # 1. 获取所有顶点的z坐标
    z_coords = vertices[:, 2]
    
    # 2. 计算z坐标的统计信息
    z_min = z_coords.min()
    z_max = z_coords.max()
    z_mean = z_coords.mean()
    z_std = z_coords.std()
    
    # 3. 使用百分位数方法找到底面候选区域
    z_threshold = np.percentile(z_coords, percentile)
    
    # 4. 找到在阈值以下的顶点
    bottom_vertices_mask = z_coords <= z_threshold
    bottom_vertices = vertices[bottom_vertices_mask]
    
    # 5. 计算底面支撑面积
    # 将底面顶点投影到xy平面
    bottom_xy = bottom_vertices[:, :2]
    
    # 计算底面在xy平面的凸包面积
    if len(bottom_xy) >= 3:
        try:
            hull = ConvexHull(bottom_xy)
            bottom_area = hull.volume  # 在2D中，volume实际上是面积
        except:
            # 如果凸包计算失败，使用简单的边界框面积
            bottom_area = (bottom_xy[:, 0].max() - bottom_xy[:, 0].min()) * \
                         (bottom_xy[:, 1].max() - bottom_xy[:, 1].min())
    else:
        bottom_area = 0
    
    # 6. 计算整个mesh在xy平面的投影面积
    all_xy = vertices[:, :2]
    if len(all_xy) >= 3:
        try:
            hull_all = ConvexHull(all_xy)
            total_area = hull_all.volume
        except:
            total_area = (all_xy[:, 0].max() - all_xy[:, 0].min()) * \
                        (all_xy[:, 1].max() - all_xy[:, 1].min())
    else:
        total_area = 1
    
    # 7. 计算支撑比例
    support_ratio = bottom_area / total_area if total_area > 0 else 0
    
    # 8. 如果支撑比例太小，调整阈值
    if support_ratio < min_support_ratio:
        # 逐步增加百分位数直到找到足够的支撑
        for p in range(percentile + 5, 50, 5):
            z_threshold = np.percentile(z_coords, p)
            bottom_vertices_mask = z_coords <= z_threshold
            bottom_vertices = vertices[bottom_vertices_mask]
            bottom_xy = bottom_vertices[:, :2]
            
            if len(bottom_xy) >= 3:
                try:
                    hull = ConvexHull(bottom_xy)
                    bottom_area = hull.volume
                except:
                    bottom_area = (bottom_xy[:, 0].max() - bottom_xy[:, 0].min()) * \
                                 (bottom_xy[:, 1].max() - bottom_xy[:, 1].min())
            else:
                bottom_area = 0
            
            support_ratio = bottom_area / total_area if total_area > 0 else 0
            if support_ratio >= min_support_ratio:
                break
    
    # 9. 使用密度分析找到最稳定的底面高度
    # 在底面区域内进行密度分析
    bottom_vertices_mask = z_coords <= z_threshold
    bottom_z_coords = z_coords[bottom_vertices_mask]
    
    if len(bottom_z_coords) > 0:
        # 使用直方图找到密度最高的z值
        hist, bin_edges = np.histogram(bottom_z_coords, bins=20)
        max_density_idx = np.argmax(hist)
        stable_bottom_z = (bin_edges[max_density_idx] + bin_edges[max_density_idx + 1]) / 2
    else:
        stable_bottom_z = z_threshold
    
    # 10. 返回分析结果
    analysis_info = {
        'z_min': z_min,
        'z_max': z_max,
        'z_mean': z_mean,
        'z_std': z_std,
        'z_threshold': z_threshold,
        'stable_bottom_z': stable_bottom_z,
        'support_ratio': support_ratio,
        'bottom_area': bottom_area,
        'total_area': total_area,
        'bottom_vertex_count': len(bottom_vertices),
        'total_vertex_count': len(vertices),
        'percentile_used': percentile
    }
    
    return stable_bottom_z, analysis_info


# 使用示例
if __name__ == "__main__":

    work_dir = "3d_result/jam_2"  # 根据实际路径修改
    output_dir = "3d_result/jam_2/mesh_output"
    
    # 基础TSDF重建
    print("正在进行基础TSDF重建...")
    tsdf_mesh = tsdf_reconstruction_from_saved_data(
        work_dir=work_dir,
        output_dir=os.path.join(output_dir, "tsdf_basic")
    )
    print(f"基础TSDF重建完成: {len(tsdf_mesh.vertices)} 个顶点, {len(tsdf_mesh.faces)} 个面")
    
    # # 高级TSDF重建
    # print("正在进行高级TSDF重建...")
    # tsdf_mesh_advanced = tsdf_reconstruction_with_custom_params(
    #     work_dir=work_dir,
    #     output_dir=os.path.join(output_dir, "tsdf_advanced"),
    #     voxel_length=0.02,  # 更精细的体素
    #     sdf_trunc_factor=5.0,  # 更大的截断范围
    #     depth_trunc=10.0,  # 更大的深度截断
    #     smooth_mesh=True,  # 平滑mesh
    #     decimate_mesh=True,  # 简化mesh
    #     target_faces=5000  # 目标面数
    # )
    # print(f"高级TSDF重建完成: {len(tsdf_mesh_advanced.vertices)} 个顶点, {len(tsdf_mesh_advanced.faces)} 个面")

