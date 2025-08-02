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


def tsdf_reconstruction_from_saved_data(work_dir, output_dir="output", 
                                       voxel_length=0.02, sdf_trunc_factor=3.0,
                                       depth_trunc=5.0,
                                       fill_holes=True, bottom_threshold=-1.0):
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
        bottom_threshold: 底面阈值，大于此值的部分将被切除（可选）
    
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
    
    # camera_path = os.path.join(work_dir, "3d", "camera_paths", "default.json")
    # from toolkit.camera import load_cameras_from_path
    # poses, intrinsics = load_cameras_from_path(camera_path)
    camera_folder = os.path.join(work_dir, "camera_pose")
    num_views = len(os.listdir(camera_folder))
    poses = []
    intrinsics = []
    for i in range(num_views):
        pose_file = os.path.join(camera_folder, f"camera_{i:04d}.npz")
        pose_data = np.load(pose_file)
        poses.append(pose_data['camtoworld'])
        intrinsics.append(pose_data['K'])

    # 使用新的tsdf_fusion_from_rgbd函数
    mesh_o3d = tsdf_fusion_from_rgbd(
        rgb_images=rgb_images,
        depth_images=depth_images,
        poses=poses,
        intrinsics=intrinsics,
        voxel_size=voxel_length,
        sdf_trunc=sdf_trunc_factor * voxel_length,
        depth_trunc=depth_trunc,
        output_dir=output_dir,
        bottom_threshold=bottom_threshold,
        fill_holes=fill_holes
    )
    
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
    
    # Mesh后处理：去除非主体、接地补全
    mesh = postprocess_mesh_connect_and_ground(mesh)
    # 保存处理后的mesh
    mesh_path = os.path.join(output_dir, "mesh_postprocessed.obj")
    mesh.export(mesh_path)
    print(f"后处理Mesh已保存到: {mesh_path}")
    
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


# ===================== Mesh后处理：去除非主体、接地补全 =====================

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
        mesh_combined = max(components, key=lambda m: len(m.vertices))
        print(f"已保留最大连通分量: {len(mesh.vertices)} 顶点")

    return mesh_combined


def tsdf_fusion_from_rgbd(
    rgb_images, depth_images, poses, intrinsics,
    voxel_size=0.004, sdf_trunc=0.02, depth_trunc=3.0,
    output_dir="output", bottom_threshold=0.2, fill_holes=True
):
    """
    使用TSDF体素融合从RGB-D序列重建mesh，支持掩码去除背景。

    Args:
        rgb_images: RGB图像列表，每个元素为numpy数组 (H, W, 3)，值范围[0, 255] 或 [0, 1]
        depth_images: 深度图像列表，每个元素为numpy数组 (H, W)
        poses: 相机位姿列表，每个元素为4x4 numpy数组 (camera to world)
        intrinsics: 相机内参列表，每个元素为3x3或4x4 numpy数组
        voxel_size: TSDF体素大小
        sdf_trunc: SDF截断因子
        depth_trunc: 深度截断值
        output_dir: 输出文件夹路径
        bottom_threshold: 底面阈值，大于此值的部分将被切除（可选）
        fill_holes: 是否填充孔洞（默认True）

    Returns:
        mesh_o3d: open3d.geometry.TriangleMesh对象
    """
    import open3d as o3d
    import numpy as np
    import os

    os.makedirs(output_dir, exist_ok=True)
    print("开始TSDF体素融合 ...")
    print(f"voxel_size: {voxel_size}, sdf_trunc: {sdf_trunc}, depth_trunc: {depth_trunc}")

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
    )

    for i, (rgb, depth, pose, intrinsic) in enumerate(zip(rgb_images, depth_images, poses, intrinsics)):
        # 处理RGB
        if rgb.dtype != np.uint8:
            if rgb.max() <= 1.0:
                rgb = (rgb * 255).astype(np.uint8)
            else:
                rgb = rgb.astype(np.uint8)
        # 处理深度
        depth = depth.astype(np.float32)

        # Open3D图像对象
        rgb_o3d = o3d.geometry.Image(rgb)
        depth_o3d = o3d.geometry.Image(depth)

        # 创建RGBD图像
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            rgb_o3d, depth_o3d,
            depth_scale=1.0,
            depth_trunc=depth_trunc,
            convert_rgb_to_intensity=False
        )

        # 处理内参
        if intrinsic.shape == (3, 3):
            intrinsic_4x4 = np.eye(4)
            intrinsic_4x4[:3, :3] = intrinsic
        else:
            intrinsic_4x4 = intrinsic
        fx, fy = intrinsic_4x4[0, 0], intrinsic_4x4[1, 1]
        cx, cy = intrinsic_4x4[0, 2], intrinsic_4x4[1, 2]
        h, w = rgb.shape[:2]
        intrinsic_o3d = o3d.camera.PinholeCameraIntrinsic(
            width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy
        )

        # 外参
        extrinsic = np.linalg.inv(pose)

        # 融合
        volume.integrate(rgbd, intrinsic_o3d, extrinsic)

    print("提取mesh ...")
    mesh_o3d = volume.extract_triangle_mesh()
    
    # 根据bottom_threshold切除mesh
    if bottom_threshold is not None:
        vertices = np.asarray(mesh_o3d.vertices)
        faces = np.asarray(mesh_o3d.triangles)
        colors = np.asarray(mesh_o3d.vertex_colors)
        
        # 找到z坐标大于等于阈值的顶点
        valid_vertex_mask = vertices[:, 2] >= bottom_threshold
        valid_vertex_indices = np.where(valid_vertex_mask)[0]
        
        # 创建顶点索引映射
        vertex_map = np.full(len(vertices), -1, dtype=int)
        vertex_map[valid_vertex_indices] = np.arange(len(valid_vertex_indices))
        
        # 过滤面：只保留所有顶点都在阈值内的面
        valid_faces = []
        for face in faces:
            if all(vertex_map[vertex_idx] != -1 for vertex_idx in face):
                # 重新映射顶点索引
                new_face = [vertex_map[vertex_idx] for vertex_idx in face]
                valid_faces.append(new_face)
        
        # 创建新的mesh
        new_vertices = vertices[valid_vertex_indices]
        new_faces = np.array(valid_faces)
        new_colors = colors[valid_vertex_indices] if len(colors) > 0 else np.array([])
        
        mesh_o3d = o3d.geometry.TriangleMesh()
        mesh_o3d.vertices = o3d.utility.Vector3dVector(new_vertices)
        mesh_o3d.triangles = o3d.utility.Vector3iVector(new_faces)
        if len(new_colors) > 0:
            mesh_o3d.vertex_colors = o3d.utility.Vector3dVector(new_colors)
        
        print(f"切除后: {len(new_vertices)} 个顶点, {len(new_faces)} 个面")
    
    # 填充孔洞
    if fill_holes and len(mesh_o3d.vertices) > 0:
        print("正在使用trimesh填充孔洞...")
        # 转换为trimesh格式
        vertices = np.asarray(mesh_o3d.vertices)
        faces = np.asarray(mesh_o3d.triangles)
        colors = np.asarray(mesh_o3d.vertex_colors)
        
        # 创建trimesh对象
        mesh_trimesh = trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            vertex_colors=colors if len(colors) > 0 else None,
            process=False
        )
        
        # 使用trimesh填充孔洞
        mesh_trimesh.fill_holes()
        # 转换回Open3D格式
        mesh_o3d = o3d.geometry.TriangleMesh()
        mesh_o3d.vertices = o3d.utility.Vector3dVector(mesh_trimesh.vertices)
        mesh_o3d.triangles = o3d.utility.Vector3iVector(mesh_trimesh.faces)
        
        print(f"填充孔洞后: {len(mesh_o3d.vertices)} 个顶点, {len(mesh_o3d.triangles)} 个面")

    return mesh_o3d

