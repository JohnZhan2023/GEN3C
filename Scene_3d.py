import torch
import os
from gaussian2mesh import gaussian2mesh_alpha_shape, get_gaussian_mesh_mapping, gs_to_pt3d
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
        self.foreground_path = os.path.join(work_dir, "foreground/ckpts/ckpt_9999.pt")
        self.background_path = os.path.join(work_dir, "background/ckpts/ckpt_9999.pt")
        self.merged_gs = os.path.join(work_dir, "final_ckpt.pt")
        self.mesh_dir = os.path.join(work_dir, "mesh_output")
        self.simulation_dir = os.path.join(work_dir, "simulation")
        self.render_dir = os.path.join(work_dir, "render_output")

        # ensure the directory exists
        os.makedirs(self.mesh_dir, exist_ok=True)
        os.makedirs(self.simulation_dir, exist_ok=True)
        os.makedirs(self.render_dir, exist_ok=True)
        self.setup_scene()

    def setup_scene(self):
        # 1. generate the mesh
        self.mesh_path = os.path.join(self.mesh_dir, "jam_gaussian_alpha_shape.obj")
        foreground_gs = None
        if not os.path.exists(self.mesh_path):
            # load the mesh
            foreground_gs = torch.load(self.foreground_path)
            foreground_gs = foreground_gs['splats']
            mesh = gaussian2mesh_alpha_shape(foreground_gs, alpha=0.1, output_dir=self.mesh_dir)
        else:
            mesh = trimesh.load(self.mesh_path)
        # 2. get the mapping
        if not os.path.exists(os.path.join(self.mesh_dir, "gaussian_mesh_mapping.pkl")):
            if foreground_gs is None:
                foreground_gs = torch.load(self.foreground_path)
                foreground_gs = foreground_gs['splats']
            mapping = get_gaussian_mesh_mapping(foreground_gs, mesh, output_dir=self.mesh_dir)
        else:
            mapping = pickle.load(open(os.path.join(self.mesh_dir, "gaussian_mesh_mapping.pkl"), "rb"))
        # 3. read the gs data
        gs_data = torch.load(self.foreground_path)
        gs_data = gs_data['splats']
        self.gs_data = gs_data
        self.mesh_mapping = mapping
        self.mesh = mesh
        self.device = gs_data['means'].device

    def init_mesh_pos(self, mesh_pos):
        # 确保mesh_pos是torch tensor并且在正确的设备上
        if isinstance(mesh_pos, np.ndarray):
            self.mesh_pos = torch.from_numpy(mesh_pos).to(self.device)
        else:
            self.mesh_pos = mesh_pos.clone().to(self.device)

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
        for mesh_idx, gaussian_indices in enumerate(mesh_to_gaussians):
            if len(gaussian_indices) > 0:
                # 将网格点的位移应用到绑定的高斯点上
                self.gs_data['means'][gaussian_indices] += gs_to_pt3d(mesh_displacement[mesh_idx])
        
        # 更新网格点位置
        self.mesh_pos = mesh_pos
    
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
        # unsqueeze the first dimension
        worldtocam = worldtocam.unsqueeze(0).to(self.device)
        K = K.unsqueeze(0).to(self.device)

        
        # 打印输入参数
        print("Camera parameters:")
        print("worldtocam:\n", worldtocam)
        print("K:\n", K)
        print("width:", width, "height:", height)
        
        # 1. 获取高斯球数据
        means = self.merged_gs['means'].float()  # [N, 3] 
        quats = self.merged_gs['quats'].float()  # [N, 4]
        scales = torch.exp(self.merged_gs['scales'].float())  # [N, 3]
        opacities = torch.sigmoid(self.merged_gs['opacities'].float())  # [N]
        
        # 2. 获取颜色数据并归一化到[0,1]范围
        colors = torch.cat([self.merged_gs['sh0'].float(), self.merged_gs['shN'].float()], 1)  # [N, K, 3]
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
            viewmats=worldtocam,  # [C, 4, 4]
            Ks=K,  # [C, 3, 3]
            width=width,
            height=height,
            packed=False,
            absgrad=False,
            sparse_grad=False,
            sh_degree = 3,
            render_mode="RGB+ED",
        )

        results = {
            "render": render_colors
        }
        
        return results
    
    def save_renders(self, results, save_name):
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
            os.path.join(self.render_dir, f"{save_name}_rgb.png"),
            (rgb * 255).astype(np.uint8)
        )
    
if __name__ == "__main__":
    import torch
    import numpy as np
    
    # 设置工作目录
    work_dir = "3d_result/jam"
    
    # 创建场景对象
    scene = Scene_3d(work_dir)
    
    # 直接使用给定的相机外参矩阵（worldtocam）
    worldtocam = torch.tensor([
        [-7.7524e-01,  6.3167e-01,  1.6024e-08, -3.4824e-01],
        [ 2.0390e-01,  2.5025e-01, -9.4647e-01,  3.1300e-01],
        [-5.9785e-01, -7.3374e-01, -3.2280e-01,  9.1680e-01],
        [ 0.0000e+00,  0.0000e+00,  0.0000e+00,  1.0000e+00]
    ], device='cuda:0')

    # 使用给定的相机内参矩阵
    K = torch.tensor([
        [605.9998,   0.0000, 641.0000],
        [  0.0000, 605.9998, 465.0000],
        [  0.0000,   0.0000,   1.0000]
    ], device='cuda:0')

    # 设置渲染分辨率（根据K矩阵的主点坐标推测）
    width = 800
    height = 800

    # 渲染场景
    results = scene.render_combined_scene(
        worldtocam=worldtocam,
        K=K,
        width=width,
        height=height
    )

    scene.save_renders(results, "view_specific")

    print(f"Saved view_specific_rgb.png")