import torch
import os
from utils.gaussian2mesh import get_gaussian_mesh_mapping, tsdf_reconstruction_from_saved_data, find_mesh_bottom_surface
import torch.nn.functional as F
import imageio
import numpy as np
import pickle
from gsplat.rendering import rasterization_2dgs
from typing import List
from toolkit.camera import Camera

from toolkit.flow_visualization import process_image_sequence
import sys
import genesis as gs


def proj_uv(xyz, cam):
    device = xyz.device
    intr = torch.eye(3).float().to(device)
    intr[0, 0] = cam.fx
    intr[1, 1] = cam.fy
    intr[0, 2] = cam.cx
    intr[1, 2] = cam.cy
    w2c = torch.eye(4).float().to(device)
    w2c[:3, :3] = torch.tensor(cam.R.T).to(device)
    w2c[:3, 3] = torch.tensor(cam.T).to(device)

    c_xyz = (w2c[:3, :3] @ xyz.T).T + w2c[:3, 3]
    i_xyz = (intr @ c_xyz.mT).mT  # (N, 3)
    uv = i_xyz[:, :2] / i_xyz[:, -1:].clip(1e-3) # (N, 2)
    return uv



class Scene_3d:
    def __init__(self, 
                 work_dir: str,
                 bottom_threshold: float = -1.0,
                 round_num = 1,
                 config = None
                 ):
        # read the gaussian
        self.work_dir = work_dir
        self.foreground_path = os.path.join(work_dir, "foreground/foreground.pt")
        self.background_path = os.path.join(work_dir, "background/background.pt")
        self.merged_gs = os.path.join(work_dir, "final_ckpt.pt")
        self.mesh_dir = os.path.join(work_dir, "mesh_output")
        self.simulation_dir = os.path.join(work_dir, "simulation")
        self.gaussians_dir = os.path.join(work_dir, "gaussians")
        self.render_dir = os.path.join(work_dir, "render_output")
        self.scene_info_path = os.path.join(work_dir, "scene_info.json")  # 添加场景信息路径
        self.mesh_path = os.path.join(self.mesh_dir, "mesh_postprocessed.obj")
        self.config = config
        if round_num == 1:
            self.physical_params_dir = os.path.join(work_dir, "physical_params", "round_1")
        else:
            self.physical_params_dir = os.path.join(work_dir, "physical_params", f"round_{round_num-1}")
        self.bottom_threshold = bottom_threshold
        # ensure the directory exists
        os.makedirs(self.mesh_dir, exist_ok=True)
        os.makedirs(self.simulation_dir, exist_ok=True)
        os.makedirs(self.gaussians_dir, exist_ok=True)
        os.makedirs(self.physical_params_dir, exist_ok=True)
        # 0. delete the old render_dir
        # import shutil
        # if os.path.exists(self.render_dir):
        #     shutil.rmtree(self.render_dir)
        os.makedirs(self.render_dir, exist_ok=True)
        # 2. generate the mesh
        self.setup_scene()
        self.camera_list = []
        self.depth_list = []

    def setup_scene(self):
        # 1. load the foreground gs and build the mesh
        foreground_gs = None
        foreground_gs = torch.load(self.foreground_path)
        foreground_gs = foreground_gs['splats']
        mesh, _ = tsdf_reconstruction_from_saved_data(
            work_dir=self.work_dir,
            output_dir=self.mesh_dir,
            bottom_threshold=self.bottom_threshold,
            voxel_length=self.config['simulator_config']['mesh_config']['voxel_length'],
            sdf_trunc_factor=self.config['simulator_config']['mesh_config']['sdf_trunc_factor'],
            depth_trunc=self.config['simulator_config']['mesh_config']['depth_trunc'],
            fill_holes=self.config['simulator_config']['mesh_config']['fill_holes'],
        )

        # 2. get the mapping
        if foreground_gs is None:
            foreground_gs = torch.load(self.foreground_path)
            foreground_gs = foreground_gs['splats']
        # mapping = get_gaussian_mesh_mapping(foreground_gs, mesh, output_dir=self.mesh_dir)

        # 3. read the gs data
        gs_data = torch.load(self.foreground_path)
        gs_data = gs_data['splats']
        self.device = "cuda"
        self.gs_data = gs_data
        self.background_gs = torch.load(self.background_path)['splats']
        for key in gs_data:
            if isinstance(gs_data[key], torch.Tensor):
                gs_data[key] = gs_data[key].to(self.device)
        for key in self.background_gs:
            if isinstance(self.background_gs[key], torch.Tensor):
                self.background_gs[key] = self.background_gs[key].to(self.device)
        self.mesh = mesh
        # self.mesh_mapping = mapping
        self.merged_gs = None
        
    def init_mesh_pos(self, mesh_pos):
        # 确保mesh_pos是torch tensor并且在正确的设备上
        if isinstance(mesh_pos, np.ndarray):
            self.mesh_pos = torch.from_numpy(mesh_pos).to(self.device)
        else:
            self.mesh_pos = mesh_pos.clone().to(self.device)

        
    def render_gs(self, cam, sid):
        """渲染3D高斯球"""
        # 确保输入是float32类型
        worldtocam = torch.linalg.inv(cam.camtoworld).float()
        K = cam.K.float()
        # 确保在正确的设备上
        worldtocam = worldtocam.to(self.device)
        K = cam.K.to(self.device)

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
            width=cam.width,
            height=cam.height,
            packed=False,
            absgrad=False,
            sparse_grad=False,
            sh_degree = 0,
            render_mode="RGB+ED",
            near_plane=0.2,
            far_plane=200.0,
            radius_clip=0.0,
        )

        def process_image(img):
            if torch.is_tensor(img):
                img = img.detach().cpu().numpy()
            if len(img.shape) == 2:
                img = img[..., None]
            if img.shape[-1] == 1:
                img = np.repeat(img, 3, axis=-1)
            return np.clip(img, 0, 1)
        rgb = process_image(render_colors.squeeze(0))
        imageio.imwrite(
            os.path.join(self.render_dir, f"camera_{cam.img_id}/{sid}_rgb.png"),
            (rgb * 255).astype(np.uint8)
        )


    def load_camera_params(self, img_ids: List[int]):
        """
        加载相机参数，支持相机ID匹配和场景尺度修正
        
        Args:
            img_ids: 图像ID列表
            width: 图像宽度
            height: 图像高度
        """
        load_dir = os.path.join(self.work_dir, "camera_pose")
        camera_list = []
        for img_id in img_ids:
            load_path = os.path.join(load_dir, f"camera_{img_id:04d}.npz")  
            cam = Camera(img_id, load_path)
            camera_list.append(cam)
            # os.makedirs(os.path.join(self.render_dir, f"camera_{img_id}"), exist_ok=True)
            # os.makedirs(os.path.join(self.render_dir, f"camera_{img_id}_flow"), exist_ok=True)
        
        self.camera_list = camera_list

    def imgs2video(self, fps=30):
        for cam in self.camera_list:
            # 获取当前目录下的所有png文件
            png_files = [f for f in os.listdir(os.path.join(self.render_dir, f"camera_{cam.img_id}")) if f.endswith('rgb.png')]
            # 按帧号数字排序
            png_files.sort(key=lambda x: int(x.split('_')[0]))
            # 创建视频写入器
            video_path = os.path.join(self.render_dir, f"camera_{cam.img_id}_render.mp4")
            with imageio.get_writer(video_path, fps=fps) as writer:
                for png_file in png_files:
                    img_path = os.path.join(os.path.join(self.render_dir, f"camera_{cam.img_id}"), png_file)
                    img = imageio.imread(img_path)
                    writer.append_data(img)
            print(f"Saved video to {video_path}")
        # self._save_4d_gs()
        # print("Saved 4d gs")
            process_image_sequence(os.path.join(self.render_dir, f"camera_{cam.img_id}"), os.path.join(self.render_dir, f"camera_{cam.img_id}_flow"))

    def _save_frame_gaussian(self, sid):
        # save as the pt
        torch.save({'splats': self.gs_data}, os.path.join(self.simulation_dir, f"frame_gs_{sid:04d}.pt"))

    def get_camera_by_id(self, cam_id):
        return self.camera_list[cam_id]

    def save_physical_params(self, sid, jam):
        # 获取粒子位置并确保维度正确
        if isinstance(jam.material, gs.materials.Rigid):
            current_mesh_pos = jam.get_pos().cpu().numpy()
            np.save(os.path.join(self.physical_params_dir, f"{sid:04d}.npy"), current_mesh_pos)
        # elif isinstance(jam.material, gs.materials.PBD.Cloth):
        #     # 获取原始mesh信息
        #     mesh_pos = jam.solver.particles.pos.to_numpy()
        #     mesh_vel = jam.solver.particles.vel.to_numpy()
        #     if len(mesh_pos.shape) == 3:
        #         mesh_pos = mesh_pos[0]
        #         mesh_vel = mesh_vel[0]
            
        #     # 获取面片信息
        #     faces = jam.mesh.faces.tolist()
            
        #     # 对每个三角形进行采样
        #     sampled_positions = []
        #     sampled_velocities = []
            
        #     for face in faces:
        #         v1, v2, v3 = mesh_pos[face]
        #         vel1, vel2, vel3 = mesh_vel[face]
                
        #         # 在三角形内部生成10个随机采样点
        #         for _ in range(10):
        #             # 生成重心坐标
        #             r1, r2 = np.random.random(2)
        #             if r1 + r2 > 1:
        #                 r1, r2 = 1 - r1, 1 - r2
        #             r3 = 1 - r1 - r2
                    
        #             # 计算采样点的位置和速度
        #             pos = r1 * v1 + r2 * v2 + r3 * v3
        #             vel = r1 * vel1 + r2 * vel2 + r3 * vel3
                    
        #             sampled_positions.append(pos)
        #             sampled_velocities.append(vel)
            
        #     # 合并原始点和采样点
        #     all_positions = np.concatenate([mesh_pos, np.array(sampled_positions)])
        #     all_velocities = np.concatenate([mesh_vel, np.array(sampled_velocities)])
            
        #     # 保存格式保持一致
        #     all_positions = all_positions[None, ...]
        #     all_velocities = all_velocities[None, ...]
        #     particles = np.concatenate([all_positions, all_velocities], axis=0)
        #     np.save(os.path.join(self.physical_params_dir, f"{sid:04d}.npy"), particles)
        else:
            particles_xyzs = jam.solver.particles.pos.to_numpy()
            particles_vels = jam.solver.particles.vel.to_numpy()
            if len(particles_xyzs.shape) == 3:
                particles_xyzs = particles_xyzs[0]
                particles_vels = particles_vels[0]
            particles_xyzs = particles_xyzs[None, ...]
            particles_vels = particles_vels[None, ...]
            particles = np.concatenate([particles_xyzs, particles_vels], axis=0)
            np.save(os.path.join(self.physical_params_dir, f"{sid:04d}.npy"), particles)

    def update(self, sid, jam):
        # import ipdb; ipdb.set_trace()
        # if isinstance(jam.material, gs.materials.Rigid):
        #     # 对于刚体，尝试从vgeoms获取顶点位置
        #     current_mesh_pos = jam.vgeoms[0].vmesh.verts.to_numpy()  # 获取第一个可视化几何体的顶点位置
        #     current_mesh_pos = torch.from_numpy(current_mesh_pos).to(self.device)
        #     current_mesh_normals = jam.vgeoms[0].vmesh.vertex_normals.to_numpy()
        #     current_mesh_normals = torch.from_numpy(current_mesh_normals).to(self.device)
        # else:
        #     # 对于其他类型（如MPM），使用原来的方式
        #     current_mesh_pos = jam.solver.vverts_render.pos.to_numpy()
        #     current_mesh_pos = torch.from_numpy(current_mesh_pos).to(self.device)
        #     current_mesh_normals = None
        
        self.save_physical_params(sid, jam)
        # self.update_gs_pos

    def interpolate_camera_params(self, inter_num=9):
        """插值相机参数"""
        # from gsplat.examples.datasets.traj import generate_interpolated_path
        import sys
        import os
        sys.path.append(os.path.join(os.path.dirname(__file__), "../gsplat/examples/datasets"))
        from traj import generate_interpolated_path
        # get the current camtoworld
        camtoworlds = []
        Ks = []
        for cam in self.camera_list:
            # 只取前3行，因为generate_interpolated_path需要(n, 3, 4)格式
            camtoworld_3x4 = cam.camtoworld[:3, :]
            camtoworlds.append(camtoworld_3x4)
            Ks.append(cam.K)
        
        # 将列表转换为numpy数组以确保正确的形状
        camtoworlds = np.stack(camtoworlds, axis=0)  # 转换为(n, 3, 4)格式
        
        interpolated_camtoworlds = generate_interpolated_path(camtoworlds, inter_num)
        cams_to_return = []
        for i, (interpolated_camtoworld) in enumerate(interpolated_camtoworlds):
            # 将3x4矩阵转回4x4格式
            full_camtoworld = np.eye(4)
            full_camtoworld[:3, :] = interpolated_camtoworld
            
            # 创建新的相机对象
            cam = Camera(img_id=i, camtoworld=full_camtoworld, K=Ks[0])  # 创建一个临时相机对象
            cams_to_return.append(cam)
            
        return cams_to_return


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