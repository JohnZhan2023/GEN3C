import torch
import os
from utils.gaussian2mesh import get_gaussian_mesh_mapping, get_gaussian_mesh_mapping_v2, gs_to_pt3d, tsdf_reconstruction_from_saved_data, find_mesh_bottom_surface, get_gaussian_point_mapping
import torch.nn.functional as F
import imageio
import numpy as np
import trimesh
from torchvision.utils import flow_to_image
import pickle
from depth_diff_gaussian_rasterization_min import GaussianRasterizationSettings, GaussianRasterizer
# this is the own customed in HUGS paper
from diff_gaussian_rasterization import GaussianRasterizer as GaussianRasterizer_hugs
from gsplat.rendering import rasterization_2dgs
from gaussian_renderer import render_w_shit_flow, render_w_shit_da, render_w_shit
from typing import List
from arguments import GSParams
from utils.general import build_rotation
from PIL import Image
from torchvision.transforms import ToPILImage, ToTensor
from toolkit.camera import Camera
import shutil
import math
import cv2
from toolkit.flow_visualization import process_image_sequence
from plyfile import PlyElement, PlyData
from scipy.spatial.transform import Rotation as R, Slerp
import copy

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
        self.mesh_path = os.path.join(self.mesh_dir, "aligned_mesh.obj")
        # ensure the directory exists
        os.makedirs(self.mesh_dir, exist_ok=True)
        os.makedirs(self.simulation_dir, exist_ok=True)
        os.makedirs(self.gaussians_dir, exist_ok=True)
        # 0. delete the old render_dir
        import shutil
        if os.path.exists(self.render_dir):
            shutil.rmtree(self.render_dir)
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
        mesh, aligned_mesh = tsdf_reconstruction_from_saved_data(
            work_dir=self.work_dir,
            output_dir=self.mesh_dir,
        )
        analysis = find_mesh_bottom_surface(aligned_mesh)
        self.mesh_bottom_z = analysis[0]

        # 2. get the mapping
        if foreground_gs is None:
            foreground_gs = torch.load(self.foreground_path)
            foreground_gs = foreground_gs['splats']
        mapping = get_gaussian_mesh_mapping(foreground_gs, mesh, output_dir=self.mesh_dir)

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
        self.mesh_mapping = mapping
        self.merged_gs = None
    def init_mesh_pos(self, mesh_pos):
        # 确保mesh_pos是torch tensor并且在正确的设备上
        if isinstance(mesh_pos, np.ndarray):
            self.mesh_pos = torch.from_numpy(mesh_pos).to(self.device)
        else:
            self.mesh_pos = mesh_pos.clone().to(self.device)

    def update_gs_pos(self, mesh_pos):
        # 1. get the mapping
        mesh_to_gaussians = self.mesh_mapping['mesh_to_gaussians']
            
        # 2. calculate mesh displacement and update the gs pos
        mesh_displacement = mesh_pos - self.mesh_pos  # 计算网格点的位移

        
        # Perform coordinate transformation once outside the loop for efficiency
        displacement_transformed = mesh_displacement
        
        for mesh_idx, gaussian_indices in enumerate(mesh_to_gaussians):
            if len(gaussian_indices) > 0:
                self.gs_data['means'][gaussian_indices] += displacement_transformed[mesh_idx]
                

        # 更新网格点位置
        self.mesh_pos = mesh_pos
    def _get_frontview_camera(self, img_id):
        # construct a lot of frontview camera
        camera_list_front = []
        key_cams = self.camera_list[0:5]
        return key_cams
    def render_simulation(self, sid):
        """渲染组合场景（前景+背景）"""
        # 1. 加载前景和背景的高斯数据
        foreground_gs = self.gs_data
        background_gs = self.background_gs
        
        # 2. 合并前景和背景数据
        merged_gs = {
            'means': torch.cat([foreground_gs['means'], background_gs['means']], dim=0),
            'quats': torch.cat([foreground_gs['quats'], background_gs['quats']], dim=0),
            'scales': torch.cat([foreground_gs['scales'], background_gs['scales']], dim=0),
            'opacities': torch.cat([foreground_gs['opacities'], background_gs['opacities']], dim=0),
            'sh0': torch.cat([foreground_gs['sh0'], background_gs['sh0']], dim=0),
            'shN': torch.cat([foreground_gs['shN'], background_gs['shN']], dim=0)
        }
        self.prev_merged_gs = self.merged_gs['means'].clone() if self.merged_gs is not None else None
        self.merged_gs = merged_gs
        self._save_frame_gaussian(sid)
        # self.frame_gs.append(merged_gs.copy())
        # for cam in self.camera_list:
        #     # self.render_gs_flow(cam, sid)
        #     self.render_gs(cam, sid)
        self.render_gs(self.frontview_camera_list[sid//8], sid)
        # self.render_gs(self.camera_list[0], sid)
        # prev = merged_gs.copy()
        # self.frame_gs.append(prev)
        # print("frame_gs", len(self.frame_gs))
        


    def render_gs_flow(self, cam, sid):
        viewmatrix, full_proj_transform, fovx, fovy, campos = cam.get_graphics_camera()
        height, width = cam.height, cam.width
        tanfovx = math.tan(fovx * 0.5)
        tanfovy = math.tan(fovy * 0.5)
        bg_color = torch.zeros(3, device="cuda:0", dtype=torch.float32)

        raster_settings = GaussianRasterizationSettings(
            image_height=height,
            image_width=width,
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=bg_color,
            scale_modifier=1.0,
            viewmatrix=viewmatrix,
            projmatrix=full_proj_transform,
            sh_degree=3,  # 使用3阶球谐函数
            campos=campos,
            prefiltered=False,
            debug=False  # 开启调试模式
        )
        rasterizer = GaussianRasterizer_hugs(raster_settings=raster_settings)

        # 1. 位置处理
        means3D = self.merged_gs['means']
        
        # 2. 不透明度处理
        raw_opacities = self.merged_gs['opacities']
        opacity = torch.sigmoid(raw_opacities).unsqueeze(1)
        
        # 3. 缩放处理
        raw_scales = self.merged_gs['scales']
        scales = torch.exp(raw_scales)
        
        # 4. 旋转处理
        raw_rotations = self.merged_gs['quats']
        rotations = F.normalize(raw_rotations, dim=1)
        
        # 5. 球谐函数系数处理
        sh0 = self.merged_gs['sh0']
        shN = self.merged_gs['shN']
        shs = torch.cat([sh0, shN], dim=1)

        # 基本设置
        means2D = torch.zeros(means3D.shape[0], 3, device=means3D.device, dtype=torch.float32, requires_grad=True)
        feats3D = torch.zeros(means3D.shape[0], 20, device=means3D.device, dtype=torch.float32)
        if sid == 0:
            delta_uv = torch.zeros_like(means2D)
        else:
            uv = proj_uv(means3D, cam)
            uv_prev = proj_uv(self.prev_merged_gs, cam)
            delta_uv = uv - uv_prev
            assert delta_uv.device == means2D.device, "delta_uv and means2D are not on the same device"
        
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
        del feats, depth
        # # 渲染结果处理
        # rendered_image = torch.clamp(rendered_image, 0.0, 1.0)
        
        # # 保存图像
        # image_pil = ToPILImage()(rendered_image)
        # image_pil.save(os.path.join(self.render_dir, f"camera_{cam.img_id}/{sid}_rgb.png"))

        flow = flow[:2, :, :]
        flow_actual = flow / 512.0
        flow_actual = (1 + flow_actual) * 0.5
        flow_actual = flow_actual.clamp(0, 1)
        
        # 先进行可视化（需要torch tensor）
        flow_frame = flow_to_image(flow)
        flow_pil = ToPILImage()(flow_frame)
        flow_pil.save(os.path.join(self.render_dir, f"camera_{cam.img_id}_flow/flow_{sid}.png"))
        
        # 然后转换为numpy进行保存
        flow_actual_np = flow_actual.detach().cpu().numpy()
        np.save(os.path.join(self.render_dir, f"camera_{cam.img_id}_flow/flow_{sid}.npy"), flow_actual_np)
        return rendered_image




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
            sh_degree = 3,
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


        # depth = render_median.squeeze().detach().cpu().numpy()
        # self.depth_list.append(depth)
        # if sid > 0:
        #     # compute the optical flow
        #     flow = self._compute_optical_flow(cam, cam, self.depth_list[-2], depth)
        #     # flow_path = os.path.join(self.render_dir, f"camera_{cam.img_id}/{sid}_{sid-1}_flow.npy")
        #     # np.save(flow_path, flow)
        #     flow_vis = self._flow_to_rgb(flow)
        #     flow_vis_path = os.path.join(self.render_dir, f"camera_{cam.img_id}/{sid}_flow.png")
        #     imageio.imwrite(flow_vis_path, flow_vis)

        # if depth.ndim == 3:
        #     depth = depth.squeeze(-1)
        
        # depth_normalized = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        # depth_vis = (depth_normalized * 255).astype(np.uint8)
        # depth_vis = np.repeat(depth_vis[..., None], 3, axis=-1)
        # depth_vis_path = os.path.join(self.render_dir, f"camera_{cam.img_id}/{sid}_depth.png")
        # imageio.imwrite(depth_vis_path, depth_vis)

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
            os.makedirs(os.path.join(self.render_dir, f"camera_{img_id}"), exist_ok=True)
            os.makedirs(os.path.join(self.render_dir, f"camera_{img_id}_flow"), exist_ok=True)
        
        self.camera_list = camera_list

        self.frontview_key_camera_list = self._get_frontview_camera(img_ids)
        self.frontview_camera_list = interpolate_cams(self.frontview_key_camera_list, 81)
      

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

    def get_camera_by_id(self, img_id):
        return self.camera_list[img_id]


def interpolate_cams(key_cams, num):
    """
    一次性生成所有插值相机
    
    Args:
        key_cams: 关键帧相机列表
        num: 总帧数
    
    Returns:
        list: 插值后的相机列表，长度严格等于num
    """
    cams = []
    segs = len(key_cams) - 1
    
    # 提取所有camtoworld
    camtoworlds = [cam.camtoworld.cpu().numpy() for cam in key_cams]
    # 提取R和T
    Rs = [ctw[:3, :3] for ctw in camtoworlds]
    Ts = [ctw[:3, 3] for ctw in camtoworlds]
    quats = [R.from_matrix(r).as_quat() for r in Rs]
    Ts = np.array(Ts)
    
    # 计算每段插值点数（减1是为了留出最后一帧的位置）
    remaining_frames = num - 1
    points_per_seg = [remaining_frames // segs] * segs
    for i in range(remaining_frames % segs):
        points_per_seg[i] += 1
    
    # 一次性生成所有相机
    for seg in range(segs):
        n = points_per_seg[seg]
        # r0, r1 是四元数
        rotations = R.from_quat([quats[seg], quats[seg+1]])
        t0 = Ts[seg]
        t1 = Ts[seg+1]
        slerp = Slerp([0, 1], rotations)
        
        for j in range(n):
            alpha = j / n
            r_interp = slerp([alpha])[0].as_matrix()
            t_interp = (1 - alpha) * t0 + alpha * t1
            # 构造新的camtoworld
            camtoworld_interp = np.eye(4)
            camtoworld_interp[:3, :3] = r_interp
            camtoworld_interp[:3, 3] = t_interp
            # 构造新Camera对象
            cam = copy.deepcopy(key_cams[0])
            cam.camtoworld = torch.from_numpy(camtoworld_interp).float()
            cam.worldtocam = torch.linalg.inv(cam.camtoworld)
            cams.append(cam)
    
    # 添加最后一个关键帧
    cam = copy.deepcopy(key_cams[-1])
    cams.append(cam)
    
    # 一次性保存所有相机参数
    all_frames_data = {}
    for i, cam in enumerate(cams):
        from toolkit.camera import transform_matrix_to_str
        import json
        matrix_str = transform_matrix_to_str(cam.camtoworld)
        json_path = "3d_result/recam_jam/cameras/camera_extrinsics.json"
        
        frame_key = f"frame{i}"
        if frame_key not in all_frames_data:
            all_frames_data[frame_key] = {}
        all_frames_data[frame_key][f"cam{1:02d}"] = matrix_str
    
    # 保存JSON文件
    with open(json_path, 'w') as f:
        json.dump(all_frames_data, f, indent=4)
    
    assert len(cams) == num, f"Generated {len(cams)} cameras but requested {num}"
    return cams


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