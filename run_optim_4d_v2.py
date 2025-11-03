import gc
import random
from argparse import ArgumentParser
from pathlib import Path
from PIL import Image
import imageio
import os
from datetime import datetime
import threading
from flask import Flask, request
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import matplotlib.pyplot as plt

# from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor
import numpy as np
import torch
from tqdm import tqdm
import torch.nn.functional as F

from pytorch3d.renderer import PerspectiveCameras

from gaussian_renderer import render, render_w_shit, render_w_shit_flow, render_w_shit_da, render_dynamic, render_dynamic_4d_single_frame
from scene.gaussian_model_4d import GaussianModel
from utils.loss import l1_loss, ssim
from util.utils import load_example_yaml, convert_pt3d_cam_to_3dgs_cam
import time
import cv2
from scipy.ndimage import distance_transform_edt
import warnings

from utils.Scene_3d import Scene_3d
from toolkit.render import render_gs, render_mixed_gs, render_concat_gs, render_2d_gs
from toolkit.utils import create_gradient_mask
import sys
sys.path.append("segment_anything")
from sam2.build_sam import build_sam2_video_predictor
from seg_video import load_video, generate_masks, save_results
from toolkit.imaging import process_mask_dict, save_mask_comparison 
from toolkit.flow_visualization import process_image_sequence
from toolkit.losses import combined_loss, gaussian_blur, hist_loss
warnings.filterwarnings("ignore")

# background_color=[209/255.0, 173/255.0, 124/255.0]
background_color = [0, 0, 0]


def overlay_mask_on_image(render_image, mask_tensor, alpha=0.3, save_path=None):
    """
    将mask以半透明绿色覆盖在渲染图像上
    
    Args:
        render_image: torch.Tensor, shape [3, H, W] 或 [H, W, 3], 值范围 [0, 1]
        mask_tensor: torch.Tensor, shape [H, W], 值范围 [0, 1]
        alpha: float, 透明度，默认0.3
        save_path: str, 保存路径，如果为None则不保存
    
    Returns:
        overlay_image: numpy.ndarray, shape [H, W, 3], 值范围 [0, 255]
    """
    # 确保render_image是numpy格式，值范围[0, 255]
    if isinstance(render_image, torch.Tensor):
        if render_image.shape[0] == 3:  # [3, H, W]
            render_image = render_image.permute(1, 2, 0)
        render_image = render_image.detach().cpu().numpy()
        render_image = (render_image * 255).astype(np.uint8)
    
    # 确保mask是numpy格式
    if isinstance(mask_tensor, torch.Tensor):
        mask_tensor = mask_tensor.detach().cpu().numpy()
    
    # 创建亮绿色覆盖层 (R=50, G=255, B=50)
    green_overlay = np.zeros_like(render_image)
    green_overlay[:, :, 0] = 50   # 红色通道设为50
    green_overlay[:, :, 1] = 255  # 绿色通道设为255
    green_overlay[:, :, 2] = 50   # 蓝色通道设为50
    
    # 应用mask到绿色覆盖层
    mask_3d = np.stack([mask_tensor, mask_tensor, mask_tensor], axis=2)
    green_overlay = green_overlay * mask_3d
    
    # 混合原图和绿色覆盖层，使用较低的alpha值使其更透明
    alpha = min(alpha, 0.2)  # 限制最大透明度为0.2
    overlay_image = render_image.astype(np.float32) * (1 - alpha * mask_3d) + green_overlay.astype(np.float32) * alpha * mask_3d
    overlay_image = overlay_image.astype(np.uint8)
    
    # 保存图像（如果指定了路径）
    if save_path is not None:
        cv2.imwrite(save_path, cv2.cvtColor(overlay_image, cv2.COLOR_RGB2BGR))
    
    return overlay_image

def create_mask_overlay(render_image, mask_tensor, alpha=0.3):
    """
    创建mask覆盖图像但不保存文件
    
    Args:
        render_image: torch.Tensor, shape [3, H, W] 或 [H, W, 3], 值范围 [0, 1]
        mask_tensor: torch.Tensor, shape [H, W], 值范围 [0, 1]
        alpha: float, 透明度，默认0.3
    
    Returns:
        overlay_image: numpy.ndarray, shape [H, W, 3], 值范围 [0, 255]
    """
    return overlay_mask_on_image(render_image, mask_tensor, alpha, save_path=None)

app = Flask(__name__)
CORS(app)  # Enable CORS on the Flask app
socketio = SocketIO(app, cors_allowed_origins="*")  # Allow all origins for SocketIO

xyz_scale = 1000
client_id = None
scene_name = None
view_matrix = [-1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
view_matrix_wonder = [-1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
background = torch.tensor([0.7, 0.7, 0.7], dtype=torch.float32, device="cuda")
latest_frame = None
latest_viz = None
keep_rendering = True
iter_number = None
kf_gen = None
gaussians = None
opt = None
scene_dict = None
style_prompt = None
pt_gen = None
change_scene_name_by_user = False
exist_obj_names = None

sim = None
movement = None
already_object_pts_num = 0

# Event object used to control the synchronization
start_event = threading.Event()
gen_event = threading.Event()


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

def run(args):
    global client_id, view_matrix, scene_name, latest_frame, keep_rendering, kf_gen, latest_viz, gaussians, opt, background, scene_dict, style_prompt, pt_gen, change_scene_name_by_user
    global sim, movement, exist_obj_names

    if not args.semi_round:
        front_view_id = len(args.camera_list) // 2
        camera_indices = [front_view_id]
    else:
        front_view_id = len(args.camera_list) // 2
        camera_indices = list(range(len(args.camera_list)))

    print(f"camera_indices: {camera_indices}")

    optimized_cam_list = [args.camera_list[i] for i in camera_indices]


    ###### ------------------ Path loading ------------------ ######
    video_path = args.video_path
    work_dir = args.work_dir
    
    # 加载天空图像
    scene_name = args.config["scene_name"]
    background_mask = OPTIMIZE_BG_DYNAMICS
    sam2_predictor = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml", "segment_anything/checkpoints/sam2.1_hiera_large.pt")

    obj_masks_dicts = []
 
    if args.config["scene_name"] == "venice":
        for i, camera_id in enumerate(args.camera_list):
            if i not in camera_indices:
                continue
            video_dir = os.path.join(video_path, f"render_video_{camera_id}_flow/sdedit_{args.sdedit_strength[i]:.3f}/without_mask")
            # video_dir = f"{args.work_dir}/render_output"
            current_mask = os.path.join(args.work_dir, "3d", "masks", f"{camera_id:03d}.png")
            
            # 直接使用第一帧mask传播到后续帧
            from seg_video import propagate_mask_from_first_frame
            masks_dict = propagate_mask_from_first_frame(
                video_dir + "/output.mp4", 
                current_mask, 
                sam2_predictor, 
                args=args
            )
            obj_masks_dicts.append(masks_dict)

    masks_dicts = []
    for i, camera_id in enumerate(args.camera_list):
        if i not in camera_indices:
            continue
        video_dir = os.path.join(video_path, f"render_video_{camera_id}_flow/sdedit_{args.sdedit_strength[i]:.3f}/without_mask")
        print(f"video_dir: {video_dir}")
        points = args.sam_prompt[i]
        masks_dict = generate_masks(video_dir + "/output.mp4", sam2_predictor, points=points)
        masks_dicts.append(masks_dict)
    # save the first mask of each masks_dicts
    for i, masks_dict in enumerate(masks_dicts):
        mask = masks_dict[48]
        mask = mask.astype(np.uint8)
        mask = Image.fromarray(mask)
        mask.save(f"tmp/mask_{i}.png")


    gaussians = GaussianModel(sh_degree=0, sub_gaussian = args.sub_gaussian, init_scale = args.init_scale, dt=args.dt, config=args.config)

    T = 49  # 总帧数
    frames_all = []
    # 加载视频帧
    for i, camera_id in enumerate(args.camera_list):
        if i not in camera_indices:
            continue
        video_dir = os.path.join(video_path, f"render_video_{camera_id}_flow/sdedit_{args.sdedit_strength[i]:.3f}/without_mask/output")
        frames = sorted(os.listdir(video_dir))
        frames = [os.path.join(video_dir, frame) for frame in frames]
        frames_this_traj = []
        for frame in frames:
            # 加载图像并转换为RGB
            img = Image.open(frame).convert('RGB')
            
            # 原始尺寸是720x480
            # 创建新的720x720黑色图像
            new_img = Image.new('RGB', (1280, 704), (0, 0, 0))
            new_img.paste(img, (0, 0))
            
            # 调整大小为512x512
            resized_img = np.array(new_img)
            
            frame_image = torch.Tensor(resized_img).permute(2, 0, 1)
            frame_image = frame_image / 255.0
            frames_this_traj.append(frame_image)
        frames_all.append(frames_this_traj)

    optimize_iterations = args.optimize_iterations

    # 设置输出目录
    output_dir = args.output_dir
    gaussians_dir = os.path.join(output_dir, "gaussians")  # 高斯数据保存目录
    images_dir = os.path.join(output_dir, "images")  # 添加图像保存目录
    if OPTIMIZE_BG_DYNAMICS:
        render_dir = os.path.join(output_dir, "optimization_render_bg", f"round_{args.round_num}")
        os.makedirs(render_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(gaussians_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)  # 创建图像保存目录

    ###### ------------------ Load Scene ------------------ ######
    scene_3d = Scene_3d(work_dir, config=args.config)

    scene_3d.load_camera_params(args.camera_list)

    gaussians.load_normal_background(work_dir, T, add_foreground=True)


    #=========================== 优化背景高斯点 ===========================
    if OPTIMIZE_BG_DYNAMICS:
        print("Optimizing background dynamics...")
        # gaussians.training_bg_setup(T
        gaussians.training_bg_setup(T)
        
        render_step = args.num_inference_steps_bg // 2
        pbar = tqdm(range(args.num_inference_steps_bg))
        for iter_idx in pbar:
            # 用于记录当前迭代的平均loss
            avg_l1_loss = 0
            avg_ssim_loss = 0
            avg_total_loss = 0
            avg_opacity_inside_loss = 0
            n_samples = 0

            for i, cam_id in enumerate(args.camera_list):
                if not args.semi_round and i != front_view_id:
                    continue
                if args.semi_round:
                    frames_this_traj = frames_all[i]
                    masks_list = masks_dicts[i]
 
                else:
                    frames_this_traj = frames_all[0]
                    masks_list = masks_dicts[0]
       
                for tid in range(T):
                    cam = scene_3d.get_camera_by_id(i)
                    bg_means = gaussians.get_xyz_bg(tid)
                    bg_quats = gaussians.get_rotation_bg(tid)
                    bg_scales = gaussians.get_scaling_bg(tid)
                    bg_opacities = gaussians.get_opacity_bg(tid)
                    bg_colors = gaussians.get_features_bg(tid)


                    # use 2dgs rendering
                    render_image, render_alpha = render_gs(cam, bg_means, bg_quats, bg_scales, bg_opacities, bg_colors, background_color)  # [1, H, W, 3]
      
                    render_image = render_image[..., :3]

                    render_image = render_image.squeeze(0).permute(2, 0, 1)  # [3, H, W] for loss computation
                    gt_image = frames_this_traj[tid].cuda()
                    mask_np = masks_list.get(tid)
                    mask_tensor = torch.from_numpy(mask_np).to(render_image.device)/255.0
                    if args.config["scene_name"] == "venice":
                        mask_tensor = 1 - mask_tensor
                    render_image = render_image * (1-mask_tensor)
                    gt_image = gt_image * (1-mask_tensor)
                    l1_loss_val = F.l1_loss(render_image, gt_image)* 20
                    ssim_loss_val = (1 - ssim(render_image.unsqueeze(0), gt_image.unsqueeze(0))) * 5

           
                    loss = l1_loss_val + ssim_loss_val 
                    loss.backward()
                    
                    # 累积loss值
                    avg_l1_loss += l1_loss_val.item()
                    avg_ssim_loss += ssim_loss_val.item()
                    avg_total_loss += loss.item()

                    n_samples += 1
                    
                    # 收集梯度信息
                    # gaussians.accumulate_bg_gradients()
                if iter_idx % render_step == 0:
                    render_bg_dynamics(scene_3d, gaussians, render_dir, iter_idx, fix_camera=i)


            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)

            # 更新进度条
            if n_samples > 0:
                avg_l1_loss /= n_samples
                avg_ssim_loss /= n_samples
                avg_total_loss /= n_samples
                pbar.set_postfix({
                    'L1': f'{avg_l1_loss:.4f}',
                    'SSIM': f'{avg_ssim_loss:.4f}',
                    'Opacity': f'{avg_opacity_inside_loss:.4f}',
                    'Total': f'{avg_total_loss:.4f}'
                })


        gaussians.save_optimized_background(round_num=args.round_num)
        print("Background dynamics optimization finished.")

    #=========================== 优化背景高斯点 ===========================

    if args.round_num > 1:
        gaussians.load_from_work_dir_further(work_dir, args.round_num)
    else:
        gaussians.load_from_work_dir(work_dir)

        # 设置输出目录
    output_dir = args.work_dir

    render_dir = os.path.join(output_dir, "optimization_render", f"round_{args.round_num}")
    os.makedirs(render_dir, exist_ok=True)
    print("output dir:", render_dir)

    # 创建优化器
    gaussians.training_4d_setup(T)
    pbar = tqdm(range(optimize_iterations))
    record_step = optimize_iterations // 2
    for iter_idx in pbar:
        if iter_idx % record_step == 0:
            for i, camera_id in enumerate(args.camera_list):
                img_dir = render_final_result(scene_3d, gaussians, render_dir, iter_idx, fix_camera=i)
                render_final_result(scene_3d, gaussians, render_dir, iter_idx, fix_camera=None)
            if args.semi_round:
                render_final_result(scene_3d, gaussians, render_dir, iter_idx, fix_camera=None)
            optimization_render_dir = os.path.join(output_dir, f"optimization_render")
            render_complete_traj(scene_3d, gaussians, optimization_render_dir, round_num=args.round_num)
        # 用于记录当前迭代的平均loss
        avg_visual_loss = 0
        avg_opacity_loss = 0
        avg_sim_loss = 0
        avg_total_loss = 0
        n_samples = 0
        for i, cam_id in enumerate(args.camera_list):
            if not args.semi_round and i != front_view_id:
                continue
            if args.semi_round:
                frames_this_traj = frames_all[i]
                masks_list = masks_dicts[i]
                if args.config["scene_name"] == "venice":
                    obj_masks_list = obj_masks_dicts[i]
            else:
                frames_this_traj = frames_all[0]
                masks_list = masks_dicts[0]
                if args.config["scene_name"] == "venice":
                    obj_masks_list = obj_masks_dicts[0]

            for tid in range(T):
                cam = scene_3d.get_camera_by_id(i)
                
                # 获取前景高斯数据
                fg_means = gaussians.get_xyz(tid).float()
                fg_quats = gaussians.get_rotation(tid).float()
                fg_scales = gaussians.get_scaling(tid).float()
                fg_opacities = gaussians.get_opacity(tid).float()
                fg_colors = gaussians.get_features(tid).float()
                
                foreground_data = {
                    'means': fg_means,
                    'quats': fg_quats,
                    'scales': fg_scales,
                    'opacities': fg_opacities,
                    'colors': fg_colors
                }

                bg_means = gaussians.get_xyz_bg()
                bg_quats = gaussians.get_rotation_bg()
                bg_scales = gaussians.get_scaling_bg()
                bg_opacities = gaussians.get_opacity_bg(tid)
                bg_colors = gaussians.get_features_bg(tid)
                
                background_data = {
                    'means': bg_means,
                    'quats': bg_quats,
                    'scales': bg_scales,
                    'opacities': bg_opacities,
                    'colors': bg_colors
                }

                # 使用混合渲染：前景3DGS + 背景2DGS
                if gaussians.config["scene_name"] == "venice":
                    render_image, render_alpha = render_2d_gs(cam, foreground_data, background_data, background_color)  # [1, H, W, 3]
                else:
                    render_image, render_alpha = render_concat_gs(cam, foreground_data, background_data=background_data, background_color=background_color)  # [1, H, W, 3]
                # render_image, render_alpha = render_concat_gs(cam, foreground_data, background_data, background_color = background_color)  # [1, H, W, 3]
                
                render_image = render_image[..., :3]
                render_image = render_image.squeeze(0).permute(2, 0, 1)  # [3, H, W] for loss computation

                gt_image = frames_this_traj[tid].cuda()
                
                render_alpha = render_alpha.squeeze() # [H, W]
                mask_np = masks_list.get(tid)
                if args.config["scene_name"] == "venice":
                    obj_mask_np = obj_masks_list.get(tid)
                    mask_np = obj_mask_np | mask_np
                mask_tensor = torch.from_numpy(mask_np).to(render_image.device)/255.0
    
                alpha_with_mask = render_alpha * (1-mask_tensor)
                opacity_outside = alpha_with_mask.mean() * 0.0 # 恢复原始权重

                # render_image = render_image * (mask_tensor)
                # gt_image = gt_image * (mask_tensor)

                # 主视角（camera_id=2）使用L1和SSIM
                if i == 1 or i == 2:  # 主视角
                    l1_loss_val = F.l1_loss(render_image, gt_image) * args.front_l1_loss_weight
                    ssim_loss_val = (1 - ssim(render_image.unsqueeze(0), gt_image.unsqueeze(0))) * args.front_ssim_loss_weight  # SSIM loss
                    visual_loss = l1_loss_val + ssim_loss_val
                else:  # 其他视角
                    l1_loss_val = F.l1_loss(render_image, gt_image) * args.other_l1_loss_weight
                    ssim_loss_val = (1 - ssim(render_image.unsqueeze(0), gt_image.unsqueeze(0))) * args.other_ssim_loss_weight  # SSIM loss
                    visual_loss = l1_loss_val + ssim_loss_val
        
                # physic loss: sim loss and uncompressable loss
                xyzs = gaussians.get_xyz(tid)
                anchor_points = gaussians.get_anchor_points(tid)
                sim_loss = F.l1_loss(xyzs, anchor_points) * args.sim_loss_weight # 适当降低sim_loss的权重
                # merge loss

                loss = visual_loss + opacity_outside + sim_loss
                
                # 累积loss值
                avg_visual_loss += visual_loss.item()
                avg_opacity_loss += opacity_outside.item()
                avg_sim_loss += sim_loss.item()
                avg_total_loss += loss.item()
                n_samples += 1
                
                loss.backward()
            # 优化步骤
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)
        
        # 计算平均loss并更新进度条
        if n_samples > 0:
            avg_visual_loss /= n_samples
            avg_opacity_loss /= n_samples
            avg_sim_loss /= n_samples
            avg_total_loss /= n_samples
            pbar.set_postfix({
                'L1': f'{avg_visual_loss:.4f}',
                'Opacity': f'{avg_opacity_loss:.4f}',
                'Sim': f'{avg_sim_loss:.4f}',
                'Total': f'{avg_total_loss:.4f}'
            })

    gaussians.save_generative_simulation(args.round_num)

def render_bg_dynamics(scene_3d, gaussians, output_dir, iter_idx, fix_camera=1):
    T = 49
    img_dir = os.path.join(output_dir, f"render_bg_{iter_idx}")
    os.makedirs(img_dir, exist_ok=True)
    
    # 固定使用第3个相机
    cam = scene_3d.get_camera_by_id(fix_camera)
    
    for tid in range(T):
        # 获取背景高斯数据
        bg_means = gaussians.get_xyz_bg(tid)
        bg_quats = gaussians.get_rotation_bg(tid)
        bg_scales = gaussians.get_scaling_bg(tid)
        bg_opacities = gaussians.get_opacity_bg(tid)  # 传入时间参数
        bg_colors = gaussians.get_features_bg(tid)  # 使用对应时间步的背景颜色
        
        # 只渲染背景
        render_image, render_alpha = render_gs(cam, bg_means, bg_quats, bg_scales, bg_opacities, bg_colors, background_color)  # [1, H, W, 3]
        render_image = render_image[..., :3]
        render_image = render_image.squeeze(0)  # [H, W, 3]
        render_image = render_image.detach().cpu().numpy()  # 转换为numpy数组
        render_image = (render_image * 255).clip(0, 255).astype(np.uint8)  # 转换到0-255范围
        
        # 确保图像维度是[H, W, 3]
        if render_image.shape[0] == 3:  # 如果维度是[3, H, W]
            render_image = render_image.transpose(1, 2, 0)
        
        # 保存为PNG图像
        imageio.imsave(os.path.join(img_dir, f"{tid:04d}.png"), render_image)
    
    # 把所有PNG合成为视频
    images = []
    for tid in range(T):
        img_path = os.path.join(img_dir, f"{tid:04d}.png")
        images.append(imageio.imread(img_path))
        os.remove(img_path)  # 删除临时PNG文件
    
    # 保存视频
    imageio.mimsave(os.path.join(output_dir, f"render_video_{iter_idx:04d}_{fix_camera}_bg.mp4"), images, fps=24)
    return img_dir

def render_final_result(scene_3d, gaussians, output_dir, iter_idx, fix_camera=None, is_bg=False, masks_dicts=None):
    img_dir = os.path.join(output_dir, f"render_video_{iter_idx}_{fix_camera}")
    os.makedirs(img_dir, exist_ok=True)
    T = 49

    for tid in range(T):
        if fix_camera is not None:
            cam = scene_3d.get_camera_by_id(fix_camera)  # 使用对应帧的相机
        else:
            cams = scene_3d.interpolate_camera_params(inter_num=25)
            redundancy = (len(cams) - T)//2
            cam = cams[tid+redundancy]

            # left
            # cams = scene_3d.interpolate_camera_params(inter_num=49)
            # cams = cams[:T]
            # cams = cams[::-1]
            # cam = cams[tid]
            # right
            # cams = scene_3d.interpolate_camera_params(inter_num=49)
            # cams = cams[-T:]
            # cam = cams[tid]
            
        if not is_bg:
            # 获取前景高斯数据
            fg_means = gaussians.get_xyz(tid)
            fg_quats = gaussians.get_rotation(tid)
            fg_scales = gaussians.get_scaling(tid)
            fg_opacities = gaussians.get_opacity(tid)
            fg_colors = gaussians.get_features(tid)
            
            foreground_data = {
                'means': fg_means,
                'quats': fg_quats,
                'scales': fg_scales,
                'opacities': fg_opacities,
                'colors': fg_colors
            }
            
            # 获取背景高斯数据
            bg_means = gaussians.get_xyz_bg(tid)
            bg_quats = gaussians.get_rotation_bg(tid)
            bg_scales = gaussians.get_scaling_bg(tid)
            bg_opacities = gaussians.get_opacity_bg(tid)  # 传入时间参数
            bg_colors = gaussians.get_features_bg(tid)
            
            background_data = {
                'means': bg_means,
                'quats': bg_quats,
                'scales': bg_scales,
                'opacities': bg_opacities,
                'colors': bg_colors
            }
            
            # 使用混合渲染：前景3DGS + 背景2DGS
            if gaussians.config["scene_name"] == "venice":
                render_image, render_alpha = render_2d_gs(cam, foreground_data, background_data, background_color)  # [1, H, W, 3]
            else:
                render_image, render_alpha = render_concat_gs(cam, foreground_data, background_data, background_color)  # [1, H, W, 3]
          
        else:
            # 只渲染背景
            bg_means = gaussians.get_xyz_bg(tid)
            bg_quats = gaussians.get_rotation_bg()
            bg_scales = gaussians.get_scaling_bg()
            bg_opacities = gaussians.get_opacity_bg(tid)  # 传入时间参数
            bg_colors = gaussians.get_features_bg(tid)
            
            render_image, render_alpha = render_gs(cam, bg_means, bg_quats, bg_scales, bg_opacities, bg_colors, background_color)  # [1, H, W, 3]
        render_image = render_image[..., :3]

        render_image = render_image.squeeze(0)  # [H, W, 3]
        
        # 如果提供了masks_dicts且fix_camera不为None，添加mask覆盖
        if masks_dicts is not None and fix_camera is not None:
            mask_np = masks_dicts[fix_camera].get(tid)
            mask_tensor = torch.from_numpy(mask_np).to(render_image.device)/255.0
            render_image = overlay_mask_on_image(render_image, mask_tensor, alpha=0.3)
        else:
            render_image = render_image.detach().cpu().numpy()  # 转换为numpy数组
            render_image = (render_image * 255).clip(0, 255).astype(np.uint8)  # 转换到0-255范围
        
        # 确保图像维度是[H, W, 3]
        if render_image.shape[0] == 3:  # 如果维度是[3, H, W]
            render_image = render_image.transpose(1, 2, 0)
        
        # 保存为PNG图像
        imageio.imsave(os.path.join(img_dir, f"{tid:04d}.png"), render_image)
    
    # 如果需要，可以把所有PNG合成为视频
    images = []
    for tid in range(T):
        img_path = os.path.join(img_dir, f"{tid:04d}.png")
        images.append(imageio.imread(img_path))
        # rm the image
    
    # 保存视频
    imageio.mimsave(os.path.join(output_dir, f"render_video_{iter_idx:04d}_{fix_camera}.mp4"), images, fps=24)
    return img_dir


def render_complete_traj(scene_3d, gaussians, output_dir, round_num = 1):
    img_dir = os.path.join(output_dir, f"render_video_{round_num}")
    os.makedirs(img_dir, exist_ok=True)
    T = 49

    for tid in range(T):
        cams = scene_3d.interpolate_camera_params(inter_num=74)
        # redundancy = (len(cams) - T)//2
        tid_offset = tid + (round_num - 1) * T
        cam = cams[tid_offset]
            

        # 获取前景高斯数据
        fg_means = gaussians.get_xyz(tid)
        fg_quats = gaussians.get_rotation(tid)
        fg_scales = gaussians.get_scaling(tid)
        fg_opacities = gaussians.get_opacity(tid)
        fg_colors = gaussians.get_features(tid)
    
        foreground_data = {
            'means': fg_means,
            'quats': fg_quats,
            'scales': fg_scales,
            'opacities': fg_opacities,
            'colors': fg_colors
        }
        
        # 获取背景高斯数据
        bg_means = gaussians.get_xyz_bg(tid)
        bg_quats = gaussians.get_rotation_bg(tid)
        bg_scales = gaussians.get_scaling_bg(tid)
        bg_opacities = gaussians.get_opacity_bg(tid)  # 传入时间参数
        bg_colors = gaussians.get_features_bg(tid)
        
        background_data = {
            'means': bg_means,
            'quats': bg_quats,
            'scales': bg_scales,
            'opacities': bg_opacities,
            'colors': bg_colors
        }
        
        # 使用混合渲染：前景3DGS + 背景2DGS
        if gaussians.config["scene_name"] == "venice":
            render_image, render_alpha = render_2d_gs(cam, foreground_data, background_data, background_color)  # [1, H, W, 3]
        else:
            render_image, render_alpha = render_concat_gs(cam, foreground_data, background_data, background_color)  # [1, H, W, 3]
    
        
        render_image = render_image[..., :3]

        render_image = render_image.squeeze(0)  # [H, W, 3]
    
        render_image = render_image.detach().cpu().numpy()  # 转换为numpy数组
        render_image = (render_image * 255).clip(0, 255).astype(np.uint8)  # 转换到0-255范围
        
        # 确保图像维度是[H, W, 3]
        if render_image.shape[0] == 3:  # 如果维度是[3, H, W]
            render_image = render_image.transpose(1, 2, 0)
        
        # 保存为PNG图像
        imageio.imsave(os.path.join(img_dir, f"{tid:04d}.png"), render_image)
    
    # 如果需要，可以把所有PNG合成为视频
    images = []
    for tid in range(T):
        img_path = os.path.join(img_dir, f"{tid:04d}.png")
        images.append(imageio.imread(img_path))
        # rm the image
    
    # 保存视频
    imageio.mimsave(os.path.join(output_dir, f"render_video_{round_num}.mp4"), images, fps=24)
    return img_dir

def start_server():
    socketio.run(app, host="0.0.0.0", port=7776)


@socketio.on("connect")
def handle_connect():
    print("Client connected:", request.sid)
    global client_id
    client_id = request.sid


@socketio.on("disconnect")
def handle_disconnect():
    print("Client disconnected:", request.sid)
    global client_id
    client_id = None


@socketio.on("start")
def handle_start(data):
    print("Client connected:", request.sid)
    print("Received start signal.")
    start_event.set()  # Signal the main program to proceed


@socketio.on("gen")
def handle_gen(data):
    print("Received gen signal. Camera matrix: ", data)
    global view_matrix, keep_rendering
    keep_rendering = False
    view_matrix = data


@socketio.on("render-pose")
def handle_render_pose(data):
    global view_matrix_wonder, keep_rendering
    view_matrix_wonder = data


@socketio.on("scene-prompt")
def handle_new_prompt(data):
    assert isinstance(data, str)
    print("Received new scene prompt: " + data)
    global scene_name, change_scene_name_by_user
    scene_name = data
    change_scene_name_by_user = True



if __name__ == "__main__":
    parser = ArgumentParser()
    # parser.add_argument("--work_dir", type=str, default="3d_result/jam_4")
    # parser.add_argument("--video_path", type=str, default="3d_result/jam_4_flow/sdedit_0.850/without_mask")
    # parser.add_argument("--output_dir", type=str, default="3d_result/jam_4_optimize_3d")
    # parser.add_argument("--optimize_iterations", type=int, default=501)
    parser.add_argument("--config", type=str, required=False,
                      help='Path to config file')
    parser.add_argument("--round_num", type=int, default=1, help='Round number')
    parser.add_argument("--semi_round", type=bool, default=False, help='Semi round')
    args = parser.parse_args()
    if args.config is not None:
        with open(args.config, 'r') as f:
            import yaml
            config = yaml.safe_load(f)
        args.work_dir = config["work_dir"]
        args.video_path = config["optimization_config"]["video_with_flow"]
        args.video_path = os.path.join(args.video_path, f"round_{args.round_num}")
        args.output_dir = config["work_dir"]
        OPTIMIZE_BG_DYNAMICS = config["optimize_bg_dynamics"]
        if not args.semi_round:
            args.optimize_iterations = config["optimization_config"]["num_inference_steps"]
        else:
            args.optimize_iterations = config["optimization_config"]["num_inference_steps_semi_round"]
        args.camera_list = config["optimization_config"]["camera_list"]
        args.sdedit_strength = config["optimization_config"]["round_config"][args.round_num-1]["sdedit_strength"]
        args.sub_gaussian = config["sub-gaussian"]
        args.init_scale = config["simulator_config"]["particle_size"]
        args.sam_prompt = config["optimization_config"]["sam_prompt"]
        args.num_inference_steps_bg = config["optimization_config"]["num_inference_steps_bg"]
        args.front_l1_loss_weight = config["optimization_config"]["front_l1_loss_weight"]
        args.front_ssim_loss_weight = config["optimization_config"]["front_ssim_loss_weight"]
        args.other_l1_loss_weight = config["optimization_config"]["other_l1_loss_weight"]
        args.other_ssim_loss_weight = config["optimization_config"]["other_ssim_loss_weight"]
        args.sim_loss_weight = config["optimization_config"]["sim_loss_weight"]
        args.dt = float(config["simulator_config"]["dt"]) * float(config["simulator_config"]["substeps"])
        args.config = config
        print("args.camera_list", args.camera_list)
        print("args.sdedit_strength", args.sdedit_strength)

    # Start the server on a separate thread
    server_thread = threading.Thread(target=start_server)
    server_thread.daemon = True  # 设置为守护线程，这样主线程退出时它会自动退出
    server_thread.start()

    # Start the rendering loop on a separate thread
    # render_thread = threading.Thread(target=render_dynamic_scene)
    # render_thread.daemon = True  # 设置为守护线程
    # render_thread.start()

    try:
        # 运行主要的优化循环
        run(args)
    except KeyboardInterrupt:
        print("\nReceived keyboard interrupt, shutting down...")
    except Exception as e:
        print(f"Error in main thread: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        print("Shutting down server...")
        # 这里可以添加清理代码
        os._exit(0)  # 强制退出所有线程
