import torch
import numpy as np
import trimesh
import open3d as o3d
from sklearn.neighbors import NearestNeighbors
import os
from scipy.spatial import ConvexHull
import imageio
import cv2
import json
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
    os.makedirs(output_dir, exist_ok=True)
    gaussian_vertices = gaussian_data['means'].detach().cpu().numpy()
    mesh_vertices = np.array(mesh.vertices)
    
    print(f"开始匹配: {len(gaussian_vertices)} 个高斯点 -> {len(mesh_vertices)} 个mesh顶点")


    mesh_vertices_transformed = mesh_vertices.copy()
    # visualize the points and gaussian_vertices using visualize_3d_points
    sampled_gaussian_vertices = gaussian_vertices[::10]
    visualize_3d_points(
        [mesh_vertices_transformed, sampled_gaussian_vertices], title="Mesh Vertices", save_path=os.path.join(output_dir, "mesh_vertices_and_gaussian_vertices.png")
    )

    # 4. 最近邻匹配
    print("正在执行最近邻匹配...")
    # 使用 ball_tree/kd_tree 加速大型点云的搜索
    mesh_tree = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(mesh_vertices_transformed)
    distances, mesh_indices = mesh_tree.kneighbors(gaussian_vertices)
    gaussian_to_mesh = mesh_indices.flatten()
    
    # 5. 构建 mesh -> gaussians 的反向映射
    mesh_to_gaussians = [[] for _ in range(len(mesh_vertices_transformed))]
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


def get_gaussian_mesh_mapping_v2(gaussian_data, mesh, output_dir="output", distance_threshold=0.03):
    """
    获取高斯点与mesh顶点的映射关系。
    该版本修正了坐标系问题，防止因Y轴翻转导致的映射颠倒。

    匹配流程:
    1. 坐标系转换: 假设Mesh来自标准世界坐标系(Y-up)，将其转换为高斯点所在的pt3d坐标系。
       - 只翻转X轴以统一左右手坐标系。
    2. 质心对齐: 将转换后的Mesh移动到与高斯点云相同的中心位置。
    3. 最近邻匹配: 为每个高斯点找到最近的Mesh顶点。
    4. 距离过滤: 如果高斯点距离最近的mesh点超过阈值就不绑定。
    
    Args:
        gaussian_data (dict): 包含高斯点数据的字典, 期望有 'means' key。
        mesh (trimesh.Trimesh): trimesh对象。
        output_dir (str): 输出文件夹路径。
        distance_threshold (float): 距离阈值，超过此值的高斯点不会被绑定。
    
    Returns:
        dict: 包含 'gaussian_to_mesh' 和 'mesh_to_gaussians' 的映射字典。
    """
    os.makedirs(output_dir, exist_ok=True)
    gaussian_vertices = gaussian_data['means'].detach().cpu().numpy()
    mesh_vertices = np.array(mesh.vertices)
    
    print(f"开始匹配: {len(gaussian_vertices)} 个高斯点 -> {len(mesh_vertices)} 个mesh顶点")
    print(f"距离阈值: {distance_threshold}")

    mesh_vertices_transformed = mesh_vertices.copy()
    # visualize the points and gaussian_vertices using visualize_3d_points
    sampled_gaussian_vertices = gaussian_vertices[::10]
    visualize_3d_points(
        [mesh_vertices_transformed, sampled_gaussian_vertices], title="Mesh Vertices", save_path=os.path.join(output_dir, "mesh_vertices_and_gaussian_vertices.png")
    )

    # 4. 最近邻匹配
    print("正在执行最近邻匹配...")
    # 使用 ball_tree/kd_tree 加速大型点云的搜索
    mesh_tree = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(mesh_vertices_transformed)
    distances, mesh_indices = mesh_tree.kneighbors(gaussian_vertices)
    gaussian_to_mesh = mesh_indices.flatten()
    
    # 5. 距离过滤：超过阈值的高斯点不绑定
    valid_mask = distances.flatten() <= distance_threshold
    filtered_gaussian_to_mesh = gaussian_to_mesh.copy()
    filtered_gaussian_to_mesh[~valid_mask] = -1  # 用-1表示未绑定
    
    # 6. 构建 mesh -> gaussians 的反向映射（只包含有效绑定）
    mesh_to_gaussians = [[] for _ in range(len(mesh_vertices_transformed))]
    for gaussian_idx, mesh_idx in enumerate(filtered_gaussian_to_mesh):
        if mesh_idx != -1:  # 只添加有效绑定
            mesh_to_gaussians[mesh_idx].append(gaussian_idx)
    
    # 7. 报告和保存
    avg_distance = np.mean(distances[valid_mask]) if np.any(valid_mask) else 0
    matched_vertices_count = sum(1 for g_list in mesh_to_gaussians if g_list)
    valid_bindings = np.sum(valid_mask)
    total_gaussians = len(gaussian_vertices)
    
    print(f"匹配完成!")
    print(f"有效绑定: {valid_bindings}/{total_gaussians} 个高斯点 ({(valid_bindings/total_gaussians)*100:.1f}%)")
    print(f"平均距离: {avg_distance:.4f}")
    print(f"{matched_vertices_count}/{len(mesh_vertices)} 的Mesh顶点被至少一个高斯点匹配。")
    
    mapping = {
        'gaussian_to_mesh': filtered_gaussian_to_mesh,
        'mesh_to_gaussians': mesh_to_gaussians,
        'distances': distances.flatten(),
        'valid_mask': valid_mask,
        'distance_threshold': distance_threshold
    }
    
    mapping_file = os.path.join(output_dir, "gaussian_mesh_mapping.pkl")
    import pickle
    with open(mapping_file, 'wb') as f:
        pickle.dump(mapping, f)
    print(f"映射关系已保存到: {mapping_file}")
    
    return mapping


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
    
    # Mesh后处理：去除非主体、接地补全
    mesh = postprocess_mesh_connect_and_ground(mesh)
    # 保存处理后的mesh
    mesh_path = os.path.join(output_dir, "mesh_postprocessed.obj")
    mesh.export(mesh_path)
    print(f"后处理Mesh已保存到: {mesh_path}")
    pass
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
    rgb_dir = os.path.join(work_dir, "rgbd", "masked_rgb")
    depth_dir = os.path.join(work_dir, "rgbd", "depth")
    camera_pose_dir = os.path.join(work_dir, "camera_pose")
    
    # 1. load the rgb images
    # rgb_dir = os.path.join(work_dir, "3d", "images")
    rgb_files = sorted(glob.glob(os.path.join(rgb_dir, "*.png")))
    mask_dir = os.path.join(work_dir, "3d", "masks")
    mask_files = sorted(glob.glob(os.path.join(mask_dir, "*.png")))
    rgb_images = []
    for i, rgb_file in enumerate(rgb_files):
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
    
    camera_path = os.path.join(work_dir, "3d", "camera_paths", "default.json")
    from toolkit.camera import load_cameras_from_path
    poses, intrinsics = load_cameras_from_path(camera_path)

    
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
    
    return mesh, mesh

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

def align_mesh_zy_line_to_horizontal_xonly(mesh, x_thresh=1e-3):
    """
    只允许绕x轴旋转，将mesh投影到zy平面后，
    找到y-z最大的点（左下角）和y+z最小的点（右下角），计算这条直线与水平面的夹角。
    """
    import numpy as np
    import matplotlib.pyplot as plt
    
    vertices = np.array(mesh.vertices)
    
    # 1. 将所有点投影到zy平面（忽略x坐标）
    # 投影后的坐标: [y, z]
    zy_projected = vertices[:, [1, 2]]  # 取y和z分量
    
    # 2. 计算每个点的y-z和y+z
    y_coords = zy_projected[:, 0]  # y坐标
    z_coords = zy_projected[:, 1]  # z坐标
    
    diff_coords = y_coords - z_coords  # y-z
    sum_coords = y_coords + z_coords   # y+z
    
    # 3. 找到y-z最大的点（左下角）和y+z最小的点（右下角）
    left_idx = np.argmax(diff_coords)   # y-z最大的点
    right_idx = np.argmin(sum_coords)   # y+z最小的点
    
    pt1 = zy_projected[left_idx]   # 左下角点 [y1, z1]
    pt2 = zy_projected[right_idx]  # 右下角点 [y2, z2]
    
    # 计算从左到右的向量
    v_yz = pt2 - pt1  # [y2-y1, z2-z1]
    
    # 目标方向是y轴正方向
    target = np.array([1, 0])
    
    # 计算夹角（atan2）
    angle = np.arctan2(v_yz[1], v_yz[0]) - np.arctan2(target[1], target[0])
    if angle > np.pi/2:
        angle -= np.pi
    elif angle < -np.pi/2:
        angle += np.pi
        
    print(f"angle: {angle/np.pi*180:.2f} degrees")
    print(f"左下角点(y-z最大): y={pt1[0]:.3f}, z={pt1[1]:.3f}, diff={pt1[0]-pt1[1]:.3f}")
    print(f"右下角点(y+z最小): y={pt2[0]:.3f}, z={pt2[1]:.3f}, sum={pt2[0]+pt2[1]:.3f}")
    print(f"底边向量: ({v_yz[0]:.3f}, {v_yz[1]:.3f})")

    # 构造旋转矩阵
    cos_a = np.cos(-angle)
    sin_a = np.sin(-angle)
    R = np.array([
        [1,      0,       0],
        [0,  cos_a,  -sin_a],
        [0,  sin_a,   cos_a]
    ])

    verts_rot = (R @ vertices.T).T
    mesh_rotated = mesh.copy()
    mesh_rotated.vertices = verts_rot

    return mesh_rotated, R

def visualize_3d_points(points_list, labels=None, colors=None, point_sizes=None, title="3D Points Visualization", 
                       axis_length=1.0, save_path=None, show_plot=True):
    """
    在3D空间中可视化多组点云和坐标系，从不同视角渲染三张图
    
    Args:
        points_list: 点云列表，每个元素是一个numpy数组，形状为(N, 3)
        labels: 每组点云的标签列表，用于图例
        colors: 每组点云的颜色列表
        point_sizes: 每组点云的点大小列表
        title: 图像标题
        axis_length: 坐标轴长度
        save_path: 保存图像的路径，如果为None则不保存
        show_plot: 是否显示图像
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    
    # 设置默认值
    if not isinstance(points_list, list):
        points_list = [points_list]
    if labels is None:
        labels = [f"Points {i+1}" for i in range(len(points_list))]
    if colors is None:
        colors = ['blue', 'red', 'green', 'purple', 'orange']
        colors = colors[:len(points_list)]
    if point_sizes is None:
        point_sizes = [1] * len(points_list)
    
    # 定义三个不同的视角
    views = [
        {'elev': 20, 'azim': 45, 'name': 'perspective'},  # 透视图
        {'elev': 90, 'azim': 0, 'name': 'top'},          # 俯视图
        {'elev': 0, 'azim': 0, 'name': 'front'}          # 正视图
    ]
    
    # 创建一个大图，包含三个子图
    fig = plt.figure(figsize=(24, 8))
    
    # 计算点云的范围
    all_points = np.concatenate(points_list, axis=0)
    max_range = np.array([
        all_points[:, 0].max() - all_points[:, 0].min(),
        all_points[:, 1].max() - all_points[:, 1].min(),
        all_points[:, 2].max() - all_points[:, 2].min()
    ]).max() / 2.0
    
    mid_x = np.mean(all_points[:, 0])
    mid_y = np.mean(all_points[:, 1])
    mid_z = np.mean(all_points[:, 2])
    
    # 绘制三个不同视角的图
    for i, view in enumerate(views, 1):
        ax = fig.add_subplot(1, 3, i, projection='3d')
        
        # 绘制每组点云
        for points, label, color, size in zip(points_list, labels, colors, point_sizes):
            ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
                      c=color, s=size, label=label, alpha=0.6)
        
        # 绘制坐标系
        origin = np.zeros(3)
        # X轴（红色）
        ax.quiver(origin[0], origin[1], origin[2], 
                 axis_length, 0, 0, color='red', arrow_length_ratio=0.1)
        # Y轴（绿色）
        ax.quiver(origin[0], origin[1], origin[2], 
                 0, axis_length, 0, color='green', arrow_length_ratio=0.1)
        # Z轴（蓝色）
        ax.quiver(origin[0], origin[1], origin[2], 
                 0, 0, axis_length, color='blue', arrow_length_ratio=0.1)
        
        # 设置视角
        ax.view_init(elev=view['elev'], azim=view['azim'])
        
        # 设置标题
        ax.set_title(f"{title} - {view['name'].capitalize()} View")
        
        # 设置坐标轴标签
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
        # 设置相等的坐标轴比例
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        # 添加网格
        ax.grid(True)
        
        # 添加图例
        ax.legend()
    
    # 调整子图之间的间距
    plt.tight_layout()
    
    # 保存图像
    if save_path is not None:
        # 修改保存路径，添加视角信息
        base_path = save_path.rsplit('.', 1)[0]
        ext = save_path.rsplit('.', 1)[1]
        plt.savefig(f"{base_path}_multi_view.{ext}", dpi=300, bbox_inches='tight')
        print(f"多视角图像已保存到: {base_path}_multi_view.{ext}")
    
    # 显示图像
    if show_plot:
        plt.show()
    else:
        plt.close()

def get_gaussian_point_mapping(gaussian_data, points, k_neighbors=10, output_dir="output"):
    """
    获取高斯点与genesis points之间的映射关系。
    每个高斯点会找到k个最近的genesis points。

    匹配流程:
    1. 坐标系转换: 将genesis points转换到高斯点所在的坐标系。
    2. 最近邻匹配: 为每个高斯点找到k个最近的genesis points。
    3. 构建反向映射: 记录每个genesis point对应的高斯点。
    
    Args:
        gaussian_data (dict): 包含高斯点数据的字典, 期望有 'means' key。
        points (np.ndarray or torch.Tensor): genesis points的坐标数组，形状为(N, 3)。
        k_neighbors (int): 每个高斯点要匹配的最近邻点数量。
        output_dir (str): 输出文件夹路径。
    
    Returns:
        dict: 包含 'gaussian_to_points' 和 'point_to_gaussians' 的映射字典。
    """
    # 1. 设置
    os.makedirs(output_dir, exist_ok=True)
    gaussian_vertices = gaussian_data['means'].detach().cpu().numpy()
    
    # 确保points是numpy数组
    if torch.is_tensor(points):
        points = points.detach().cpu().numpy()
    points = np.array(points)
    # y与z交换
    points = points[:, [0,2,1]]
    # 找到points和gaussian_vertices的最高点，按最高点对其
    highest_point_idx = np.argmax(points[:, 2])
    highest_gaussian_idx = np.argmax(gaussian_vertices[:, 2])
    print(f"highest_point_height: {points[highest_point_idx, 2]}, highest_gaussian_height: {gaussian_vertices[highest_gaussian_idx, 2]}")
    height_diff = points[highest_point_idx, 2] - gaussian_vertices[highest_gaussian_idx, 2]
    print(f"height_diff: {height_diff}")
    gaussian_vertices[:, 2] += 0.1
    points[:, 0] *= -1

    print(f"开始匹配: {len(gaussian_vertices)} 个高斯点 -> {len(points)} 个genesis points")

    # 2. 坐标系转换
    # 假设:
    # - 高斯点 (pt3d): (x-left, y-up, z-forward)
    # - Genesis points: (x-right, y-forward, z-up)
    print("正在进行坐标系转换...")
    points_transformed = points.copy()
    points_transformed = pt3d_to_gs(points_transformed)  # 使用已有的转换函数

    # 可视化原始点云和转换后的点云
    visualize_3d_points(
        points_list=[gaussian_vertices, points_transformed],
        labels=['Gaussian Points', 'Genesis Points'],
        colors=['blue', 'red'],
        point_sizes=[2, 2],
        title='Gaussian Points vs Genesis Points',
        save_path=os.path.join(output_dir, 'points_visualization.png')
    )

    # 3. 最近邻匹配
    print(f"正在执行最近邻匹配 (k={k_neighbors})...")
    # 使用 ball_tree/kd_tree 加速大型点云的搜索
    point_tree = NearestNeighbors(n_neighbors=k_neighbors, algorithm='auto').fit(points_transformed)
    distances, point_indices = point_tree.kneighbors(gaussian_vertices)
    
    # 4. 构建映射关系
    gaussian_to_points = point_indices  # 形状为 (n_gaussians, k_neighbors)
    
    # 5. 构建反向映射 (point -> gaussians)
    point_to_gaussians = [[] for _ in range(len(points))]
    for gaussian_idx, point_idxs in enumerate(gaussian_to_points):
        for point_idx in point_idxs:
            point_to_gaussians[point_idx].append(gaussian_idx)
    
    # 6. 报告和保存
    avg_distance = np.mean(distances)
    matched_points_count = sum(1 for g_list in point_to_gaussians if g_list)
    print(f"匹配完成! 平均距离: {avg_distance:.4f}。")
    print(f"{matched_points_count}/{len(points)} 的Genesis points被至少一个高斯点匹配。")
    
    # 计算每个point平均对应的gaussian数量
    points_match_count = [len(g_list) for g_list in point_to_gaussians]
    avg_gaussians_per_point = np.mean(points_match_count)
    max_gaussians_per_point = max(points_match_count)
    print(f"每个Genesis point平均对应 {avg_gaussians_per_point:.2f} 个高斯点")
    print(f"单个Genesis point最多对应 {max_gaussians_per_point} 个高斯点")
    
    mapping = {
        'gaussian_to_points': gaussian_to_points,  # numpy array (n_gaussians, k_neighbors)
        'point_to_gaussians': point_to_gaussians,  # list of lists
        'distances': distances  # 距离信息，可用于后续分析
    }
    
    return mapping

# 使用示例
if __name__ == "__main__":

    work_dir = "3d_result/jam_2"  # 根据实际路径修改
    output_dir = "3d_result/jam_2/mesh_output"
    
    # 基础TSDF重建
    print("正在进行基础TSDF重建...")
    tsdf_mesh, closed_mesh = tsdf_reconstruction_from_saved_data(
        work_dir=work_dir,
        output_dir=os.path.join(output_dir, "tsdf_basic")
    )
    print(f"基础TSDF重建完成: {len(tsdf_mesh.vertices)} 个顶点, {len(tsdf_mesh.faces)} 个面")
    print(f"补洞后的mesh: {len(closed_mesh.vertices)} 个顶点, {len(closed_mesh.faces)} 个面")


# ===================== Mesh后处理：去除非主体、接地补全 =====================

# ===================== x正方向条带布面覆盖 =====================
def cover_mesh_with_cloth_x_positive_strip(mesh, offset=0.01, y_samples=100):
    """
    沿y轴采样，在x正方向找到x+z最大和x-z最大的点，生成布面覆盖x正侧。
    Args:
        mesh: trimesh.Trimesh对象
        offset: 布面与mesh的x最大值的间隔
        y_samples: y轴采样点数
    Returns:
        trimesh.Trimesh: 合并后的mesh
    """
    import numpy as np
    import trimesh

    x_max = mesh.vertices[:, 0].max()
    eps = 0.3 * (x_max - mesh.vertices[:, 0].min())
    mask = mesh.vertices[:, 0] > x_max - eps
    yz_points = mesh.vertices[mask][:, 1:3]
    xz_points = mesh.vertices[mask][:, [0,2]]
    print(f'x正方向点数: {len(yz_points)}')
    if len(yz_points) < 2:
        print("x正方向点太少，无法生成布面")
        return mesh

    y_min, y_max = yz_points[:, 0].min(), yz_points[:, 0].max()
    y_grid = np.linspace(y_min, y_max, y_samples)
    upper_points = []
    lower_points = []

    for y in y_grid:
        idx = np.abs(yz_points[:, 0] - y) < (y_max - y_min) / y_samples * 5.0
        candidates = yz_points[idx]
        candidates_xz = xz_points[idx]
        print(f'y={y:.4f}, 候选点数={len(candidates)}')
        if len(candidates) < 2:
            continue
        xz_sum = candidates_xz[:, 0] + candidates_xz[:, 1]
        xz_diff = candidates_xz[:, 0] - candidates_xz[:, 1]
        upper_idx = np.argmax(xz_sum)
        lower_idx = np.argmax(xz_diff)
        upper_points.append(candidates[upper_idx])
        lower_points.append(candidates[lower_idx])

    print(f'有效采样y数: {len(upper_points)}')
    if len(upper_points) < 2 or len(lower_points) < 2:
        print("有效布面点太少，无法生成布面")
        return mesh

    upper_points = np.array(upper_points)
    lower_points = np.array(lower_points)

    cloth_vertices = np.vstack([
        np.column_stack([np.full(len(upper_points), x_max + offset), upper_points]),
        np.column_stack([np.full(len(lower_points), x_max + offset), lower_points])
    ])
    n = len(upper_points)
    faces = []
    for i in range(n - 1):
        a, b = i, i + 1
        c, d = n + i, n + i + 1
        faces.append([a, b, d])
        faces.append([a, d, c])
    faces = np.array(faces)

    print(f"布面顶点数: {cloth_vertices.shape[0]}, 三角面数: {faces.shape[0]}")
    cloth_mesh = trimesh.Trimesh(vertices=cloth_vertices, faces=faces, process=False)
    mesh_covered = trimesh.util.concatenate([mesh, cloth_mesh])
    print("已在x正方向用条带布面覆盖")
    return mesh_covered

# ===================== 修改postprocess_mesh_connect_and_ground，调用条带布面覆盖 =====================
def postprocess_mesh_connect_and_ground(mesh):
    """
    对mesh进行后处理：
    1. 保留最大连通分量（主体）
    2. x正方向条带布面覆盖
    Args:
        mesh: trimesh.Trimesh对象
    Returns:
        trimesh.Trimesh: 处理后的mesh
    """
    import trimesh

    # 1. 保留最大连通分量
    components = mesh.split(only_watertight=False)
    if len(components) > 1:
        mesh = max(components, key=lambda m: len(m.vertices))
        print(f"已保留最大连通分量: {len(mesh.vertices)} 顶点")

    # 2. x正方向条带布面覆盖
    mesh_combined = cover_mesh_with_cloth_x_positive_strip(mesh)

    return mesh_combined

