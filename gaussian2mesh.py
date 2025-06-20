import torch
import numpy as np
import trimesh
import open3d as o3d
from sklearn.neighbors import NearestNeighbors
import os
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

def gaussian2mesh_naive(gaussian_data, output_dir="output"):
    """
    最naive的2D高斯点转mesh方法
    每个高斯点对应一个顶点，顶点数与高斯点数量一致
    
    Args:
        gaussian_data: 包含高斯点数据的字典，需要包含以下键：
            - 'xyz': 高斯点的3D坐标 (N, 3)
            - 'features_dc': 高斯点的颜色特征 (N, 1, 3) 或 (N, 3) [可选]
            - 'opacity': 高斯点的透明度 (N, 1) 或 (N) [可选]
        output_dir: 输出文件夹路径 (默认"output")
    
    Returns:
        trimesh.Trimesh: 生成的mesh对象
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 提取高斯点坐标作为顶点
    vertices = gaussian_data['means'].detach().cpu().numpy()
    
    # 处理颜色特征
    if 'features_dc' in gaussian_data:
        features_dc = gaussian_data['features_dc']
        if features_dc.dim() == 3:  # (N, 1, 3)
            features_dc = features_dc.squeeze(1)  # (N, 3)
        colors = features_dc.detach().cpu().numpy()
        # 将SH系数转换为RGB颜色
        SH_C0 = 0.28209479177387814
        colors = 0.5 + SH_C0 * colors
        colors = np.clip(colors, 0, 1)
    else:
        colors = np.ones((len(vertices), 3)) * 0.5  # 默认灰色
    
    # 处理透明度
    if 'opacity' in gaussian_data:
        opacity = gaussian_data['opacity']
        if opacity.dim() == 2:  # (N, 1)
            opacity = opacity.squeeze(1)  # (N)
        alpha = 1 / (1 + np.exp(-opacity.detach().cpu().numpy()))
        alpha = np.clip(alpha, 0, 1)
    else:
        alpha = np.ones(len(vertices))
    
    # 组合颜色和透明度
    vertex_colors = np.concatenate([colors, alpha[:, None]], axis=1)
    
    # 创建点云mesh - 每个高斯点对应一个顶点，没有面片
    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=[],  # 空面片列表，保持顶点数与高斯点数量一致
        vertex_colors=(vertex_colors * 255).astype(np.uint8),
        process=False
    )
    
    return mesh


def gaussian2mesh_with_faces(gaussian_data, output_dir="output"):
    """
    带面片的版本：为每个高斯点创建一个小立方体
    顶点数 = 高斯点数 * 8，面数 = 高斯点数 * 12
    
    Args:
        gaussian_data: 包含高斯点数据的字典
        output_dir: 输出文件夹路径 (默认"output")
    
    Returns:
        trimesh.Trimesh: 生成的mesh对象
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 提取高斯点坐标
    gs_vertices = gaussian_data['means'].detach().cpu().numpy()
    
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
        colors = np.ones((len(gs_vertices), 3)) * 0.5
    
    # 处理透明度
    if 'opacity' in gaussian_data:
        opacity = gaussian_data['opacity']
        if opacity.dim() == 2:
            opacity = opacity.squeeze(1)
        alpha = 1 / (1 + np.exp(-opacity.detach().cpu().numpy()))
        alpha = np.clip(alpha, 0, 1)
    else:
        alpha = np.ones(len(gs_vertices))
    
    gs_colors = np.concatenate([colors, alpha[:, None]], axis=1)
    
    # 为每个高斯点创建小立方体
    all_vertices = []
    all_faces = []
    all_colors = []
    
    for i, (pos, color) in enumerate(zip(gs_vertices, gs_colors)):
        # 创建小立方体的8个顶点
        offset = 0.01  # 立方体大小
        cube_vertices = [
            pos + np.array([-offset, -offset, -offset]),
            pos + np.array([offset, -offset, -offset]),
            pos + np.array([offset, offset, -offset]),
            pos + np.array([-offset, offset, -offset]),
            pos + np.array([-offset, -offset, offset]),
            pos + np.array([offset, -offset, offset]),
            pos + np.array([offset, offset, offset]),
            pos + np.array([-offset, offset, offset])
        ]
        
        # 立方体的12个三角形面
        base_idx = len(all_vertices)
        cube_faces = [
            [base_idx, base_idx+1, base_idx+2], [base_idx, base_idx+2, base_idx+3],  # 底面
            [base_idx+4, base_idx+7, base_idx+6], [base_idx+4, base_idx+6, base_idx+5],  # 顶面
            [base_idx, base_idx+4, base_idx+5], [base_idx, base_idx+5, base_idx+1],  # 前面
            [base_idx+2, base_idx+6, base_idx+7], [base_idx+2, base_idx+7, base_idx+3],  # 后面
            [base_idx, base_idx+3, base_idx+7], [base_idx, base_idx+7, base_idx+4],  # 左面
            [base_idx+1, base_idx+5, base_idx+6], [base_idx+1, base_idx+6, base_idx+2]   # 右面
        ]
        
        all_vertices.extend(cube_vertices)
        all_faces.extend(cube_faces)
        all_colors.extend([color] * 8)
    
    # 创建mesh
    mesh = trimesh.Trimesh(
        vertices=np.array(all_vertices),
        faces=np.array(all_faces),
        vertex_colors=(np.array(all_colors) * 255).astype(np.uint8),
        process=False
    )
    
    return mesh


def gaussian2mesh_poisson(gaussian_data, depth=8, width=0.1, scale=1.1, linear_fit=False, output_dir="output"):
    """
    使用柏松重建生成拓扑连续的mesh表面
    
    Args:
        gaussian_data: 包含高斯点数据的字典
        depth: 柏松重建的深度参数 (默认8)
        width: 点云密度参数 (默认0.1)
        scale: 重建尺度参数 (默认1.1)
        linear_fit: 是否使用线性拟合 (默认False)
        output_dir: 输出文件夹路径 (默认"output")
    
    Returns:
        trimesh.Trimesh: 生成的mesh对象
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 提取高斯点坐标
    vertices = gaussian_data['means'].detach().cpu().numpy()
    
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
        alpha = 1 / (1 + np.exp(-opacity.detach().cpu().numpy()))
        alpha = np.clip(alpha, 0, 1)
    else:
        alpha = np.ones(len(vertices))
    
    print(f"开始柏松重建，点云数量: {len(vertices)}")
    
    # 创建Open3D点云对象
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(vertices)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # 估计法向量
    print("正在估计法向量...")
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
    )
    
    # 柏松重建
    print("正在进行柏松重建...")
    mesh_o3d, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth, width=width, scale=scale, linear_fit=linear_fit
    )
    
    # 移除低密度顶点
    if len(densities) > 0:
        vertices_to_remove = densities < np.quantile(densities, 0.1)
        mesh_o3d.remove_vertices_by_mask(vertices_to_remove)
        print(f"移除了 {np.sum(vertices_to_remove)} 个低密度顶点")
    
    # 转换为trimesh格式
    mesh_vertices = np.asarray(mesh_o3d.vertices)
    mesh_faces = np.asarray(mesh_o3d.triangles)
    
    print(f"柏松重建完成，生成 {len(mesh_vertices)} 个顶点，{len(mesh_faces)} 个面")
    
    # 为mesh顶点分配颜色（基于最近邻）
    if len(mesh_vertices) > 0:
        # 找到每个mesh顶点最近的高斯点
        nbrs = NearestNeighbors(n_neighbors=1, algorithm='ball_tree').fit(vertices)
        distances, indices = nbrs.kneighbors(mesh_vertices)
        
        # 分配颜色
        mesh_colors = colors[indices.flatten()]
        mesh_alphas = alpha[indices.flatten()]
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
    
    return mesh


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


def gaussian2mesh_ball_pivoting(gaussian_data, radii=None, output_dir="output", 
                               normal_radius=0.1, normal_max_nn=30, 
                               min_radius_factor=1.0, max_radius_factor=10.0):
    """
    使用Ball Pivoting重建生成mesh表面
    适合处理均匀分布的点云数据
    
    Args:
        gaussian_data: 包含高斯点数据的字典
        radii: 球半径列表，用于不同尺度的重建 (默认None，自动计算)
        output_dir: 输出文件夹路径 (默认"output")
        normal_radius: 法向量估计的搜索半径 (默认0.1)
        normal_max_nn: 法向量估计的最大邻居数 (默认30)
        min_radius_factor: 最小半径因子 (默认1.0)
        max_radius_factor: 最大半径因子 (默认10.0)
    
    Returns:
        trimesh.Trimesh: 生成的mesh对象
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 提取高斯点坐标
    vertices = gaussian_data['means'].detach().cpu().numpy()
    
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
    
    print(f"开始Ball Pivoting重建，点云数量: {len(vertices)}")
    
    # 创建Open3D点云对象
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(vertices)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # 点云预处理：移除离群点
    print("正在移除离群点...")
    pcd_cleaned, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    print(f"移除离群点后剩余点数: {len(pcd_cleaned.points)}")
    
    # 估计法向量
    print("正在估计法向量...")
    pcd_cleaned.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=normal_radius, max_nn=normal_max_nn
        )
    )
    
    # 如果没有提供半径，自动计算
    if radii is None:
        # 计算点云的平均距离作为半径基准
        distances = pcd_cleaned.compute_nearest_neighbor_distance()
        avg_distance = np.mean(distances)
        print(f"平均点距离: {avg_distance}")
        
        # 使用更保守的半径设置
        min_radius = avg_distance * min_radius_factor
        mid_radius = avg_distance * (min_radius_factor + max_radius_factor) / 2
        max_radius = avg_distance * max_radius_factor
        
        radii = [min_radius, mid_radius, max_radius]
        print(f"自动计算的半径: {radii}")
    
    # 尝试不同的半径组合
    best_mesh = None
    best_face_count = 0
    
    # 测试不同的半径组合
    radius_combinations = [
        radii,  # 原始半径
        [r * 0.5 for r in radii],  # 更小的半径
        [r * 1.5 for r in radii],  # 更大的半径
        [r * 2.0 for r in radii],  # 更大的半径
    ]
    
    for i, test_radii in enumerate(radius_combinations):
        print(f"尝试半径组合 {i+1}: {test_radii}")
        
        try:
            # Ball Pivoting重建
            mesh_o3d = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
                pcd_cleaned, o3d.utility.DoubleVector(test_radii)
            )
            
            # 检查重建结果
            mesh_vertices = np.asarray(mesh_o3d.vertices)
            mesh_faces = np.asarray(mesh_o3d.triangles)
            
            print(f"  生成 {len(mesh_vertices)} 个顶点，{len(mesh_faces)} 个面")
            
            # 选择面数最多的结果（通常意味着更好的连接性）
            if len(mesh_faces) > best_face_count and len(mesh_faces) > 0:
                best_mesh = mesh_o3d
                best_face_count = len(mesh_faces)
                best_radii = test_radii
                
        except Exception as e:
            print(f"  半径组合 {i+1} 失败: {e}")
            continue
    
    if best_mesh is None:
        print("所有半径组合都失败了，尝试使用更大的半径...")
        # 最后的尝试：使用更大的半径
        try:
            large_radii = [avg_distance * 5, avg_distance * 10, avg_distance * 20]
            best_mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
                pcd_cleaned, o3d.utility.DoubleVector(large_radii)
            )
            best_radii = large_radii
        except Exception as e:
            print(f"大半径也失败了: {e}")
            # 返回空的mesh
            return trimesh.Trimesh(vertices=np.array([]), faces=np.array([]))
    
    print(f"选择最佳结果，使用半径: {best_radii}")
    print(f"最终结果: {len(best_mesh.vertices)} 个顶点，{len(best_mesh.faces)} 个面")
    
    # 转换为trimesh格式
    mesh_vertices = np.asarray(best_mesh.vertices)
    mesh_faces = np.asarray(best_mesh.triangles)
    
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
    
    return mesh


def get_gaussian_mesh_mapping(gaussian_data, mesh, output_dir="output"):
    """
    获取高斯点与mesh顶点的映射关系（最近邻匹配）
    
    Args:
        gaussian_data: 包含高斯点数据的字典
        mesh: trimesh对象
        output_dir: 输出文件夹路径 (默认"output")
    
    Returns:
        dict: 包含映射关系的字典
            - 'gaussian_to_mesh': 每个高斯点对应的mesh顶点索引
            - 'mesh_to_gaussians': 每个mesh顶点对应的所有高斯点索引
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 提取高斯点坐标
    gaussian_vertices = (gaussian_data['means'].detach().cpu().numpy())
    mesh_vertices = np.array(mesh.vertices)
    
    print(f"开始匹配: {len(gaussian_vertices)} 个高斯点 -> {len(mesh_vertices)} 个mesh顶点")
    
    if len(mesh_vertices) == 0:
        print("警告: mesh没有顶点")
        return {'gaussian_to_mesh': [], 'mesh_to_gaussians': []}
    
    # 构建mesh顶点的KDTree
    mesh_tree = NearestNeighbors(n_neighbors=1, algorithm='ball_tree').fit(mesh_vertices)
    
    # 为每个高斯点找到最近的mesh顶点
    _, mesh_indices = mesh_tree.kneighbors(gaussian_vertices)
    gaussian_to_mesh = mesh_indices.flatten()
    
    # 为每个mesh顶点找到对应的所有高斯点
    mesh_to_gaussians = [[] for _ in range(len(mesh_vertices))]
    for gaussian_idx, mesh_idx in enumerate(gaussian_to_mesh):
        mesh_to_gaussians[mesh_idx].append(gaussian_idx)
    
    # 保存映射关系
    mapping = {
        'gaussian_to_mesh': gaussian_to_mesh,
        'mesh_to_gaussians': mesh_to_gaussians
    }
    
    import pickle
    mapping_file = os.path.join(output_dir, "gaussian_mesh_mapping.pkl")
    with open(mapping_file, 'wb') as f:
        pickle.dump(mapping, f)
    
    print(f"匹配完成!")
    print(f"  映射关系已保存到: {mapping_file}")
    print(f"  有对应高斯点的Mesh顶点: {sum(1 for gaussians in mesh_to_gaussians if len(gaussians) > 0)}")
    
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


# 使用示例
if __name__ == "__main__":
    # 加载实际的高斯数据
    gaussian_ckpt_path = "3d_result/jam/foreground/ckpts/ckpt_9999.pt"
    print(f"正在加载高斯数据: {gaussian_ckpt_path}")
    
    # 加载checkpoint
    ckpt = torch.load(gaussian_ckpt_path, map_location='cpu')
    print(f"Checkpoint keys: {list(ckpt.keys())}")
    
    # 提取高斯数据
    splats_data = ckpt['splats']
    print(f"Splats keys: {list(splats_data.keys())}")
    
    # 设置输出目录
    output_dir = "3d_result/jam/mesh_output"
    
    # 最naive版本 - 顶点数与高斯点数一致
    # mesh_naive = gaussian2mesh_naive(splats_data, output_dir)
    # mesh_naive.export(os.path.join(output_dir, "jam_gaussian_naive.obj"))
    # print(f"Naive版本: {len(mesh_naive.vertices)} 个顶点, {len(mesh_naive.faces)} 个面")
    # print(f"已保存到: {os.path.join(output_dir, 'jam_gaussian_naive.obj')}")
    
    # 带面片版本
    # mesh_with_faces = gaussian2mesh_with_faces(splats_data, output_dir)
    # mesh_with_faces.export(os.path.join(output_dir, "jam_gaussian_with_faces.obj"))
    # print(f"带面片版本: {len(mesh_with_faces.vertices)} 个顶点, {len(mesh_with_faces.faces)} 个面")
    # print(f"已保存到: {os.path.join(output_dir, 'jam_gaussian_with_faces.obj')}")

    # 柏松重建版本
    # mesh_poisson = gaussian2mesh_poisson(splats_data, depth=8, width=0.1, scale=1.1, output_dir=output_dir)
    # mesh_poisson.export(os.path.join(output_dir, "jam_gaussian_poisson.obj"))
    # print(f"柏松重建版本: {len(mesh_poisson.vertices)} 个顶点, {len(mesh_poisson.faces)} 个面")
    # print(f"已保存到: {os.path.join(output_dir, 'jam_gaussian_poisson.obj')}")
    
    # Alpha Shape重建版本
    mesh_alpha = gaussian2mesh_alpha_shape(splats_data, alpha=0.1, output_dir=output_dir)
    mesh_alpha.export(os.path.join(output_dir, "jam_gaussian_alpha_shape.obj"))
    print(f"Alpha Shape重建版本: {len(mesh_alpha.vertices)} 个顶点, {len(mesh_alpha.faces)} 个面")
    print(f"已保存到: {os.path.join(output_dir, 'jam_gaussian_alpha_shape.obj')}")
    
    # # Ball Pivoting重建版本
    # mesh_ball = gaussian2mesh_ball_pivoting(splats_data, output_dir=output_dir)
    # mesh_ball.export(os.path.join(output_dir, "jam_gaussian_ball_pivoting.obj"))
    # print(f"Ball Pivoting重建版本: {len(mesh_ball.vertices)} 个顶点, {len(mesh_ball.faces)} 个面")
    # print(f"已保存到: {os.path.join(output_dir, 'jam_gaussian_ball_pivoting.obj')}")
    
    # 高级匹配
    print("\n=== 高斯点与Mesh顶点匹配 ===")
    
    # 获取映射关系（最近邻匹配）
    mapping = get_gaussian_mesh_mapping(splats_data, mesh_alpha, output_dir=output_dir)
    
    print(f"\n匹配完成！")
    print(f"高斯点数量: {len(mapping['gaussian_to_mesh'])}")
    print(f"Mesh顶点数量: {len(mapping['mesh_to_gaussians'])}")
    print(f"有对应高斯点的Mesh顶点: {sum(1 for gaussians in mapping['mesh_to_gaussians'] if len(gaussians) > 0)}")
    
    # 示例：如何使用映射关系
    print(f"\n映射关系已保存到: {os.path.join(output_dir, 'gaussian_mesh_mapping.pkl')}")
    print("使用方法:")
    print("  mapping['gaussian_to_mesh'][i] - 第i个高斯点对应的mesh顶点索引")
    print("  mapping['mesh_to_gaussians'][j] - 第j个mesh顶点对应的所有高斯点索引列表")
    
    # 检查映射覆盖情况
    coverage_stats = check_mapping_coverage(mapping)
    