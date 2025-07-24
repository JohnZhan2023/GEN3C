import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch
from matplotlib.colors import LinearSegmentedColormap


def plot_camera_trajectory(trajectory_matrices, save_path=None, figsize=(20, 15)):
    """
    可视化相机轨迹和朝向，从多个视角展示。
    
    Args:
        trajectory_matrices: shape [N, 4, 4] 的相机轨迹矩阵（world to camera）
        save_path: 保存图像的路径，如果为None则显示图像
        figsize: 图像大小
    """
    if isinstance(trajectory_matrices, torch.Tensor):
        trajectory_matrices = trajectory_matrices.cpu().numpy()
    
    # 创建2x2的子图布局
    fig = plt.figure(figsize=figsize)
    
    # 视角设置
    views = [
        (45, 45, '等轴视图'),    # 等轴视图
        (0, 0, '正视图'),       # 正视图 (X-Y平面)
        (0, 90, '俯视图'),      # 俯视图 (X-Z平面)
        (90, 0, '侧视图'),      # 侧视图 (Y-Z平面)
    ]
    
    for idx, (elev, azim, title) in enumerate(views, 1):
        ax = fig.add_subplot(2, 2, idx, projection='3d')
        
        # 提取相机位置和朝向
        positions = []
        directions = []
        
        for matrix in trajectory_matrices:
            cam2world = np.linalg.inv(matrix)
            position = cam2world[:3, 3]
            direction = -cam2world[:3, 2]
            
            positions.append(position)
            directions.append(direction)
        
        positions = np.array(positions)
        directions = np.array(directions)
        
        # 创建时间渐变色
        num_frames = len(positions)
        colors = plt.cm.viridis(np.linspace(0, 1, num_frames))
        
        # 绘制相机轨迹（使用渐变色）
        for i in range(num_frames - 1):
            ax.plot(positions[i:i+2, 0], positions[i:i+2, 1], positions[i:i+2, 2],
                    color=colors[i], linewidth=2)
        
        # 绘制相机位置点（大小随时间变化）
        sizes = np.linspace(20, 100, num_frames)
        scatter = ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
                            c=np.arange(num_frames), cmap='viridis',
                            s=sizes, alpha=0.6)
        
        # 绘制相机朝向（每个位置画一个箭头）
        arrow_scale = 0.1
        for i, (pos, dir) in enumerate(zip(positions, directions)):
            ax.quiver(pos[0], pos[1], pos[2],
                     dir[0], dir[1], dir[2],
                     length=arrow_scale, normalize=True,
                     color=colors[i], alpha=0.5)
        
        # 添加起点和终点标记
        ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2],
                  c='g', marker='*', s=200, label='起点')
        ax.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2],
                  c='r', marker='*', s=200, label='终点')
        
        # 设置视角
        ax.view_init(elev=elev, azim=azim)
        
        # 添加坐标轴标签
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
        # 设置坐标轴比例相同
        ax.set_box_aspect([1,1,1])
        
        # 添加子图标题
        ax.set_title(title)
    
    # 添加颜色条显示时间顺序
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # 调整颜色条位置
    cbar = plt.colorbar(scatter, cax=cbar_ax)
    cbar.set_label('时间顺序')
    
    # 调整子图间距
    plt.tight_layout()
    
    # 保存或显示
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
    else:
        plt.show()


def plot_multiple_trajectories(trajectories_dict, save_path=None, figsize=(10, 10)):
    """
    可视化多个相机轨迹并进行对比。
    
    Args:
        trajectories_dict: 字典，键为轨迹名称，值为相机矩阵
        save_path: 保存图像的路径，如果为None则显示图像
        figsize: 图像大小
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    
    base_colors = ['b', 'r', 'g', 'c', 'm', 'y']  # 基础颜色
    
    for idx, (name, matrices) in enumerate(trajectories_dict.items()):
        if isinstance(matrices, torch.Tensor):
            matrices = matrices.cpu().numpy()
        
        positions = []
        directions = []
        
        for matrix in matrices:
            cam2world = np.linalg.inv(matrix)
            position = cam2world[:3, 3]
            direction = -cam2world[:3, 2]
            
            positions.append(position)
            directions.append(direction)
        
        positions = np.array(positions)
        directions = np.array(directions)
        
        # 为每条轨迹创建渐变色
        num_frames = len(positions)
        base_color = np.array(plt.cm.colors.to_rgb(base_colors[idx % len(base_colors)]))
        colors = np.array([base_color * (1 - t) + np.array([1, 1, 1]) * t * 0.5 
                          for t in np.linspace(0, 0.8, num_frames)])
        
        # 绘制轨迹（使用渐变色）
        for i in range(num_frames - 1):
            ax.plot(positions[i:i+2, 0], positions[i:i+2, 1], positions[i:i+2, 2],
                    color=colors[i], linewidth=2)
        
        # 绘制相机位置（大小随时间变化）
        sizes = np.linspace(20, 100, num_frames)
        ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
                  c=colors, s=sizes, alpha=0.6, label=name)
        
        # 绘制相机朝向
        arrow_scale = 0.1
        for i, (pos, dir) in enumerate(zip(positions, directions)):
            ax.quiver(pos[0], pos[1], pos[2],
                     dir[0], dir[1], dir[2],
                     length=arrow_scale, normalize=True,
                     color=colors[i], alpha=0.5)
        
        # 添加起点和终点标记
        ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2],
                  c='g', marker='*', s=200, label=f'{name}起点')
        ax.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2],
                  c='r', marker='*', s=200, label=f'{name}终点')
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    ax.set_box_aspect([1,1,1])
    plt.title('Multiple Camera Trajectories Comparison')
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def plot_3d_points(points, save_path=None, figsize=(20, 15), title="3D Points Trajectory"):
    """
    可视化三维点的轨迹，从多个视角展示。
    
    Args:
        points: shape [N, 3] 的numpy数组或torch张量，表示三维点序列
        save_path: 保存图像的路径，如果为None则显示图像
        figsize: 图像大小
        title: 图像标题
    """
    if isinstance(points, torch.Tensor):
        points = points.cpu().numpy()
    
    # 创建2x2的子图布局
    fig = plt.figure(figsize=figsize)
    
    # 视角设置
    views = [
        (45, 45, '等轴视图'),    # 等轴视图
        (0, 0, '正视图'),       # 正视图 (X-Y平面)
        (0, 90, '俯视图'),      # 俯视图 (X-Z平面)
        (90, 0, '侧视图'),      # 侧视图 (Y-Z平面)
    ]
    
    for idx, (elev, azim, view_title) in enumerate(views, 1):
        ax = fig.add_subplot(2, 2, idx, projection='3d')
        
        # 创建时间渐变色
        num_points = len(points)
        colors = plt.cm.viridis(np.linspace(0, 1, num_points))
        
        # 绘制点的轨迹（使用渐变色）
        for i in range(num_points - 1):
            ax.plot(points[i:i+2, 0], points[i:i+2, 1], points[i:i+2, 2],
                    color=colors[i], linewidth=2)
        
        # 绘制点（大小随时间变化）
        sizes = np.linspace(20, 100, num_points)
        scatter = ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                           c=np.arange(num_points), cmap='viridis',
                           s=sizes, alpha=0.6)
        
        # 添加起点和终点标记
        ax.scatter(points[0, 0], points[0, 1], points[0, 2],
                  c='g', marker='*', s=200, label='起点')
        ax.scatter(points[-1, 0], points[-1, 1], points[-1, 2],
                  c='r', marker='*', s=200, label='终点')
        
        # 设置视角
        ax.view_init(elev=elev, azim=azim)
        
        # 添加坐标轴标签
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
        # 设置坐标轴比例相同，保证xyz比例一致
        ax.set_box_aspect([1,1,1])

        # 使x、y、z轴的单位长度视觉上一致
        xyz_min = points.min(axis=0)
        xyz_max = points.max(axis=0)
        xyz_range = xyz_max - xyz_min
        max_range = xyz_range.max() / 2
        mid = (xyz_max + xyz_min) / 2
        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
        
        # 添加子图标题
        ax.set_title(f"{view_title}")
        
        # 添加图例
        ax.legend()
    
    # 添加颜色条显示时间顺序
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # 调整颜色条位置
    cbar = plt.colorbar(scatter, cax=cbar_ax)
    cbar.set_label('时间顺序')
    
    # 添加总标题
    fig.suptitle(title, fontsize=16)
    
    # 调整子图间距
    plt.tight_layout()
    
    # 保存或显示
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
    else:
        plt.show()


if __name__ == "__main__":
    # 示例用法
    from submodules.GEN3C.cosmos_predict1.diffusion.inference.camera_utils import create_spiral_trajectory_360
    import torch
    
    # 创建示例轨迹
    device = "cuda" if torch.cuda.is_available() else "cpu"
    world_to_camera = torch.eye(4).to(device)
    
    # 生成不同参数的轨迹
    traj1 = create_spiral_trajectory_360(world_to_camera, center_depth=1.0, radius_x=0.3,
                                       camera_rotation="center_facing", device=device)
    traj2 = create_spiral_trajectory_360(world_to_camera, center_depth=1.0, radius_x=0.5,
                                       camera_rotation="trajectory_aligned", device=device)
    
    # 可视化单个轨迹
    plot_camera_trajectory(traj1, save_path="camera_trajectory1.png")
    
    # 可视化多个轨迹对比
    trajectories = {
        "Center Facing": traj1,
        "Trajectory Aligned": traj2
    }
    plot_multiple_trajectories(trajectories, save_path="camera_trajectories_comparison.png") 
    
    # 测试plot_3d_points函数
    # 创建一个示例的螺旋线轨迹
    t = np.linspace(0, 10, 100)
    x = np.cos(t)
    y = np.sin(t)
    z = t/10
    points = np.stack([x, y, z], axis=1)
    
    # 可视化轨迹
    plot_3d_points(points, save_path="3d_points_trajectory.png", title="Spiral Trajectory Example") 