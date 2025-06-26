import torch
import os
from utils.gaussian2mesh import get_gaussian_mesh_mapping, get_gaussian_mesh_mapping_v2, gs_to_pt3d, tsdf_reconstruction_from_saved_data, find_mesh_bottom_surface, get_gaussian_point_mapping
import torch.nn.functional as F
import imageio
import numpy as np
import trimesh
import pickle
from depth_diff_gaussian_rasterization_min import GaussianRasterizationSettings, GaussianRasterizer
from gsplat.rendering import rasterization_2dgs
class Scene_3d:
    def __init__(self, 
                 work_dir: str,
                 ):
        # read the gaussian
        self.work_dir = work_dir
        self.foreground_path = os.path.join(work_dir, "foreground/foreground.pt")
        self.background_path = os.path.join(work_dir, "background/background.pt")
        self.merged_gs = os.path.join(work_dir, "final_ckpt.pt")
        self.mesh_dir = os.path.join(work_dir, "mesh_output")
        self.simulation_dir = os.path.join(work_dir, "simulation")
        self.render_dir = os.path.join(work_dir, "render_output")
        self.scene_info_path = os.path.join(work_dir, "scene_info.json")  # 添加场景信息路径
        self.frame_gs = []
        # ensure the directory exists
        os.makedirs(self.mesh_dir, exist_ok=True)
        os.makedirs(self.simulation_dir, exist_ok=True)
        # 0. delete the old render_dir
        import shutil
        if os.path.exists(self.render_dir):
            shutil.rmtree(self.render_dir)
        os.makedirs(self.render_dir, exist_ok=True)
        # 2. generate the mesh
        self.setup_scene()

    def setup_scene(self):
        self.mesh_path = os.path.join(self.mesh_dir, "aligned_mesh.obj")
        foreground_gs = None

        # load the mesh
        foreground_gs = torch.load(self.foreground_path)
        foreground_gs = foreground_gs['splats']
        # mesh = gaussian2mesh_alpha_shape(foreground_gs, alpha=0.1, output_dir=self.mesh_dir)
        mesh, aligned_mesh = tsdf_reconstruction_from_saved_data(
            work_dir=self.work_dir,
            output_dir=self.mesh_dir,
        )
        analysis = find_mesh_bottom_surface(aligned_mesh)
        self.mesh_bottom_z = analysis[0]
        # import ipdb; ipdb.set_trace()
        # 2. get the mapping
        if foreground_gs is None:
            foreground_gs = torch.load(self.foreground_path)
            foreground_gs = foreground_gs['splats']
        mapping = get_gaussian_mesh_mapping(foreground_gs, mesh, output_dir=self.mesh_dir)

        # 3. read the gs data
        gs_data = torch.load(self.foreground_path)
        gs_data = gs_data['splats']
        self.device = "cuda"
        for key in gs_data:
            if isinstance(gs_data[key], torch.Tensor):
                gs_data[key] = gs_data[key].to(self.device)
        self.gs_data = gs_data
        self.mesh = mesh
        self.mesh_mapping = mapping

    def init_mesh_pos(self, mesh_pos):
        # 确保mesh_pos是torch tensor并且在正确的设备上
        if isinstance(mesh_pos, np.ndarray):
            self.mesh_pos = torch.from_numpy(mesh_pos).to(self.device)
        else:
            self.mesh_pos = mesh_pos.clone().to(self.device)
    def init_points_pos(self, points_pos):
        """
        初始化点云位置
        Args:
            points_pos: numpy数组或torch张量，形状为(N, 3)
        """
        import torch
        if isinstance(points_pos, np.ndarray):
            # 如果输入是numpy数组，转换为torch张量
            points_pos = torch.from_numpy(points_pos)
        
        self.points_pos = points_pos.clone().to(self.device)
        mapping = get_gaussian_point_mapping(self.gs_data, points_pos, output_dir=self.mesh_dir)
        self.mesh_mapping = mapping

    def update_gs_pos_from_points(self, points_pos):
        # 1. 获取映射关系
        gaussian_to_points = self.mesh_mapping['gaussian_to_points']
        distances = self.mesh_mapping['distances']
        
        # 2. 计算points的位移
        points_displacement = points_pos - self.points_pos  # [N, 3]
        
        # 3. 坐标系转换
        displacement_transformed = gs_to_pt3d(points_displacement)[:, [0,2,1]]
        displacement_transformed[:, 0] *= -1
        
        # 4. 遍历每个高斯点,计算加权平均位移
        for gaussian_idx, point_indices in enumerate(gaussian_to_points):
            # 获取当前高斯点对应的10个最近点的距离
            point_distances = distances[gaussian_idx]  # [10]
            
            # 计算权重 (使用距离的倒数作为权重)
            weights = 1.0 / (point_distances + 1e-6)  # 避免除零
            weights = weights / weights.sum()  # 归一化权重
            
            # 计算加权平均位移
            weighted_displacement = torch.zeros(3, device=self.device)
            for i, point_idx in enumerate(point_indices):
                weighted_displacement += weights[i] * displacement_transformed[point_idx]
                
            # 更新高斯点位置
            self.gs_data['means'][gaussian_idx] += weighted_displacement

        # 更新points位置记录
        self.points_pos = points_pos
        self.frame_gs.append(self.gs_data)

    def update_gs_pos(self, mesh_pos):
        # 1. get the mapping
        mesh_to_gaussians = self.mesh_mapping['mesh_to_gaussians']
        
        # 确保mesh_pos是torch tensor并且在正确的设备上
        if isinstance(mesh_pos, np.ndarray):
            mesh_pos = torch.from_numpy(mesh_pos).to(self.device)
        else:
            mesh_pos = mesh_pos.to(self.device)
            
        # 2. calculate mesh displacement and update the gs pos
        mesh_displacement = mesh_pos - self.mesh_pos  # 计算网格点的位移

        
        # Perform coordinate transformation once outside the loop for efficiency
        displacement_transformed = mesh_displacement
        
        for mesh_idx, gaussian_indices in enumerate(mesh_to_gaussians):
            if len(gaussian_indices) > 0:
                self.gs_data['means'][gaussian_indices] += displacement_transformed[mesh_idx]
                

        # 更新网格点位置
        self.mesh_pos = mesh_pos
        self.frame_gs.append(self.gs_data)
    
    def save_combined_gs(self, save_name: str = "final_ckpt.pt"):
        # 1. 加载前景和背景的高斯数据
        foreground = torch.load(self.foreground_path)
        background = torch.load(self.background_path)
        foreground_gs = self.gs_data
        background_gs = background['splats']
        
        # 2. 将数据移动到GPU
        for key in foreground_gs:
            if isinstance(foreground_gs[key], torch.Tensor):
                foreground_gs[key] = foreground_gs[key].to(self.device)
        for key in background_gs:
            if isinstance(background_gs[key], torch.Tensor):
                background_gs[key] = background_gs[key].to(self.device)
        
        # 2. 合并前景和背景数据
        merged_splats = {
            'means': torch.cat([foreground_gs['means'], background_gs['means']], dim=0),
            'quats': torch.cat([foreground_gs['quats'], background_gs['quats']], dim=0),
            'scales': torch.cat([foreground_gs['scales'], background_gs['scales']], dim=0),
            'opacities': torch.cat([foreground_gs['opacities'], background_gs['opacities']], dim=0),
            'sh0': torch.cat([foreground_gs['sh0'], background_gs['sh0']], dim=0),
            'shN': torch.cat([foreground_gs['shN'], background_gs['shN']], dim=0)
        }
        merged_gs ={
            'step': foreground['step'],
            'splats': merged_splats
        }

        # 3. 保存合并后的数据 name: final_ckpt.pt
        torch.save(merged_gs, os.path.join(self.simulation_dir, save_name))


    def render_combined_scene(self, worldtocam: torch.Tensor, K: torch.Tensor, width: int, height: int):
        """渲染组合场景（前景+背景）"""
        # 1. 加载前景和背景的高斯数据
        foreground_gs = self.gs_data
        background_gs = torch.load(self.background_path)['splats']
        
        # 2. 将数据移动到GPU
        for key in foreground_gs:
            if isinstance(foreground_gs[key], torch.Tensor):
                foreground_gs[key] = foreground_gs[key].to(self.device)
        for key in background_gs:
            if isinstance(background_gs[key], torch.Tensor):
                background_gs[key] = background_gs[key].to(self.device)
        
        # 3. 合并前景和背景数据
        merged_gs = {
            'means': torch.cat([foreground_gs['means'], background_gs['means']], dim=0),
            'quats': torch.cat([foreground_gs['quats'], background_gs['quats']], dim=0),
            'scales': torch.cat([foreground_gs['scales'], background_gs['scales']], dim=0),
            'opacities': torch.cat([foreground_gs['opacities'], background_gs['opacities']], dim=0),
            'sh0': torch.cat([foreground_gs['sh0'], background_gs['sh0']], dim=0),
            'shN': torch.cat([foreground_gs['shN'], background_gs['shN']], dim=0)
        }
        
        # 4. 保存合并后的数据
        self.merged_gs = merged_gs
        
        # 5. 渲染组合场景
        return self.render_gs(worldtocam, K, width, height)

    def render_gs(self, worldtocam: torch.Tensor, K: torch.Tensor, width: int, height: int):
        """渲染3D高斯球"""
        # 确保输入是float32类型
        worldtocam = worldtocam.float()
        K = K.float()
        # 确保在正确的设备上
        worldtocam = worldtocam.to(self.device)
        K = K.to(self.device)

        # unsqueeze the first dimension
        worldtocam = worldtocam.unsqueeze(0)
        K = K.unsqueeze(0)

        # 1. 获取高斯球数据并确保所有张量都在正确的设备上
        means = self.merged_gs['means'].float().to(self.device)  # [N, 3] 
        quats = self.merged_gs['quats'].float().to(self.device)  # [N, 4]
        scales = torch.exp(self.merged_gs['scales'].float()).to(self.device)  # [N, 3]
        opacities = torch.sigmoid(self.merged_gs['opacities'].float()).to(self.device)  # [N]
        
        # 2. 获取颜色数据并归一化到[0,1]范围
        sh0 = self.merged_gs['sh0'].float().to(self.device)
        shN = self.merged_gs['shN'].float().to(self.device)
        colors = torch.cat([sh0, shN], 1)  # [N, K, 3]
    
        # 4. 确保所有张量都在同一设备上
        assert means.device == quats.device == scales.device == opacities.device == colors.device == worldtocam.device == K.device, f"设备不匹配: means={means.device}, quats={quats.device}, scales={scales.device}, opacities={opacities.device}, colors={colors.device}, worldtocam={worldtocam.device}, K={K.device}"
        
        (
            render_colors,
            render_alphas,
            render_normals,
            normals_from_depth,
            render_distort,
            render_median,
            info,
        ) = rasterization_2dgs(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=worldtocam,
            Ks=K,
            width=width,
            height=height,
            packed=False,
            absgrad=False,
            sparse_grad=False,
            sh_degree = 3,
            render_mode="RGB+ED",
            near_plane=0.2,
            far_plane=200.0,
            radius_clip=0.0,
        )

        results = {
            "render": render_colors
        }
        
        return results
    
    def save_renders(self, camera_id, results, save_name):
        """保存渲染结果

        Args:
            results: 渲染结果字典
            save_name: 保存文件的名称前缀
        """
        # 将tensor转换为numpy数组并确保值在[0,1]范围内
        def process_image(img):
            if torch.is_tensor(img):
                img = img.detach().cpu().numpy()
            if len(img.shape) == 2:
                img = img[..., None]
            if img.shape[-1] == 1:
                img = np.repeat(img, 3, axis=-1)
            return np.clip(img, 0, 1)

        # 保存RGB图像
        rgb = process_image(results['render'].squeeze(0))
        imageio.imwrite(
            os.path.join(self.render_dir, f"camera_{camera_id}_{save_name}_rgb.png"),
            (rgb * 255).astype(np.uint8)
        )
    def save_4dgs(self, save_name):
        # save the frame_gs in one file
        #turn the frame_gs to a np for a npz file
        frame_gs = np.array(self.frame_gs)
        np.savez(os.path.join(self.simulation_dir, f"{save_name}.npz"), frame_gs=frame_gs)

    def load_camera_params(self, img_id=0, load_dir=None, scene_info_path=None):
        """
        加载相机参数，支持相机ID匹配和场景尺度修正
        
        Args:
            img_id: 图像ID
            load_dir: 相机位姿文件夹路径
            scene_info_path: 场景信息文件路径，用于获取相机ID和场景尺度
            
        Returns:
            tuple: (K, camtoworld) 相机内参和外参
        """
        if load_dir is None:
            load_dir = os.path.join(self.work_dir, "camera_pose")
        
        # 使用默认场景信息路径（如果未提供）
        if scene_info_path is None:
            scene_info_path = self.scene_info_path
        
        # 加载场景信息（如果提供）
        scene_scale = 1.0
        camera_ids = []
        if scene_info_path and os.path.exists(scene_info_path):
            import json
            with open(scene_info_path, 'r') as f:
                scene_info = json.load(f)
            scene_scale = scene_info.get('final_scale', 1.0)
            camera_ids = scene_info.get('camera_ids', [])
            print(f"Loaded scene scale: {scene_scale}")
            if camera_ids and img_id < len(camera_ids):
                print(f"Image {img_id} corresponds to camera ID: {camera_ids[img_id]}")
        
        # 加载相机参数
        load_path = os.path.join(load_dir, f"camera_{img_id:04d}.npz")
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"Camera file not found: {load_path}")
        
        data = np.load(load_path)
        K = data["K"]
        camtoworld = data["camtoworld"]
        
        # 应用场景尺度修正到相机位姿
        # if scene_scale != 1.0:
        #     camtoworld[:3, 3] /= scene_scale
        #     print(f"Applied scene scale {scene_scale} to camera pose")
        
        return K, camtoworld

    def imgs2video(self, camera_id=0, fps=30):
        # 获取当前目录下的所有png文件
        png_files = [f for f in os.listdir(self.render_dir) if f.endswith('.png') and f.startswith(f"camera_{camera_id}_")]
        # 按文件名排序
        png_files.sort()
        # 创建视频写入器
        video_path = os.path.join(self.render_dir, f"camera_{camera_id}_render.mp4")
        with imageio.get_writer(video_path, fps=fps) as writer:
            for png_file in png_files:
                img_path = os.path.join(self.render_dir, png_file)
                img = imageio.imread(img_path)
                writer.append_data(img)
                # 删除已处理的图片
                os.remove(img_path)
        print(f"Saved video to {video_path}")

if __name__ == "__main__":
    import torch
    work_dir = "3d_result/jam"
    scene = Scene_3d(work_dir)
    
    # 使用修复后的load_camera_params方法加载相机参数
    # 现在会自动应用场景尺度修正和显示相机ID信息
    K, camtoworld = scene.load_camera_params(1)
    
    # 转换为torch tensor
    camtoworld = torch.from_numpy(camtoworld).float().cuda()
    K = torch.from_numpy(K).float().cuda()

    # 设置渲染分辨率
    width = 576
    height = 576

    # 添加batch维度
    camtoworld = camtoworld.unsqueeze(0)  # [1, 4, 4]
    K = K.unsqueeze(0)  # [1, 3, 3]

    results = scene.render_combined_scene(
        worldtocam=torch.linalg.inv(camtoworld),
        K=K,
        width=width,
        height=height
    )

    scene.save_renders(results, "view_specific")

    print(f"Saved view_specific_rgb.png")