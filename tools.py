import torch
import open3d as o3d
from pathlib import Path
from pytorch3d.transforms import quaternion_to_matrix
import numpy as np
import random
import gc


def gs_to_mesh(gs_data, config, device="cuda"):
    """
    将高斯点云数据转换为网格
    
    参数:
    gs_data: dict, 包含高斯点云数据
        - xyz: 点云坐标 [N, 3]
        - rotation: 旋转矩阵 [N, 3, 3] 
        - scaling: 缩放参数 [N, 3]
        - opacity: 不透明度 [N, 1]
        - features_dc: 颜色特征 [N, 3]
    config: dict, 配置参数
    device: str, 设备类型
    
    返回:
    mesh_path: str, 生成的网格文件路径
    mesh_translation: list, 网格的平移信息
    """
    # 创建临时网格目录
    tmp_mesh_dir = Path(config["tmp_mesh_dir"])
    tmp_mesh_dir.mkdir(parents=True, exist_ok=True)
    
    # 提取点云数据
    xyz = gs_data["xyz"].cpu().numpy()
    rotations = gs_data["rotation"].cpu().numpy()
    
    # 创建点云对象
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    
    # 使用旋转矩阵的第三列作为法线方向
    normals = rotations[..., 2]  # 取每个旋转矩阵的第三列作为法线
    pcd.normals = o3d.utility.Vector3dVector(normals)
    
    # 估计法线(如果需要更准确的法线)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
    )
    pcd.orient_normals_consistent_tangent_plane(k=30)
    
    # 计算点云中心作为平移参考
    center = np.mean(xyz, axis=0)
    mesh_translation = center.tolist()
    
    # 生成网格
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, 
        depth=8,  # 可以调整深度参数控制网格精度
        width=0,  # 自动计算宽度
        scale=1.1,  # 稍微放大一点以覆盖所有点
        linear_fit=False  # 使用非线性拟合
    )
    
    # 保存网格
    mesh_path = str(tmp_mesh_dir / f"gs_mesh_{hash(str(xyz))}.obj")
    o3d.io.write_triangle_mesh(mesh_path, mesh)
    
    return mesh_path, mesh_translation


def load_2dgs_model(model_path, config, device="cuda"):
    """加载2DGS模型并分离物体和环境高斯点"""
    print(f"Loading 2DGS model from {model_path}...")
    ckpt = torch.load(model_path, map_location=device)
    splats = ckpt['splats']
    
    # 根据type属性分离物体和环境
    type_mask = splats['type'].squeeze() == 0  # type=0 是物体
    
    # 计算旋转矩阵
    splats['rotations_obj'] = quaternion_to_matrix(splats['quats'][type_mask])
    splats['rotations_env'] = quaternion_to_matrix(splats['quats'][~type_mask])
    
    # 准备物体高斯数据
    obj_gs_data = {
        "xyz": splats['means'][type_mask],
        "rotation": splats['rotations_obj'],
        "scaling": splats['scales'][type_mask],
        "features_dc": splats['sh0'][type_mask],
        "opacity": splats['opacities'][type_mask]
    }
    
    # 将物体高斯点云转换为网格
    mesh_path, mesh_translation = gs_to_mesh(obj_gs_data, config, device)
    
    # 分离物体和环境的高斯点
    obj_gaussians = {
        "xyz": splats['means'][type_mask],
        "rotation": splats['rotations_obj'],
        "scaling": splats['scales'][type_mask],
        "features_dc": splats['sh0'][type_mask],
        "opacity": splats['opacities'][type_mask],
        "mesh_path": mesh_path,
        "translation": mesh_translation
    }
    
    env_gaussians = {
        "xyz": splats['means'][~type_mask],
        "rotation": splats['rotations_env'],
        "scaling": splats['scales'][~type_mask],
        "features_dc": splats['sh0'][~type_mask],
        "opacity": splats['opacities'][~type_mask]
    }
    
    return obj_gaussians, env_gaussians


def trajectory_func_forward_backward(step_scale, start, end):
    # step_scale: [0, 1]
    # at 0 and 1, the value is start
    # at 0.5, the value is end
    func_value = -4 * (end - start) * (step_scale - 1) * step_scale + start
    return func_value

def trajectory_func_forward_backward_neg(step_scale, start, end):
    # step_scale: [0, 1]
    # at 0
    # at 0.25, the value is end
    # at 0.5, the value is start
    # at 0.75, the value is -end
    # at 1, the value is start
    if step_scale <= 0.5:
        new_step_scale = step_scale * 2
        func_value = trajectory_func_forward_backward(new_step_scale, start, end)
    else:
        new_step_scale = (step_scale - 0.5) * 2
        func_value = trajectory_func_forward_backward(new_step_scale, start, -end)
    return func_value


def empty_cache():
    torch.cuda.empty_cache()
    gc.collect()


def seeding(seed):
    if seed == -1:
        seed = np.random.randint(2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    print(f"running with seed: {seed}.")
