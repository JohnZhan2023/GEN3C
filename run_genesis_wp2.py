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

import numpy as np
import torch
from omegaconf import OmegaConf
from torchvision.transforms import ToPILImage, ToTensor
from torchvision.utils import flow_to_image
from tqdm import tqdm
from huggingface_hub import hf_hub_download
from util.utils import sam_get_amg_kwargs


from util.utils import save_depth_map, prepare_scheduler, soft_stitching, crop_to_square
from util.utils import load_example_yaml, convert_pt3d_cam_to_3dgs_cam


from oriented_pbd.simulator import Simulator
import pyvista as pv
# from oriented_pbd.diff_simulator import DiffSim
# from oriented_pbd.diff_simulator_v2 import DiffSimV2 as DiffSim
from oriented_pbd.diff_simulator_v3 import DiffSimV3 as DiffSim
from arguments import GSParams, CameraParams
from gaussian_renderer import render, render_w_shit, render_w_shit_flow, render_w_shit_da
from scene import Scene, GaussianModel
from utils.loss import l1_loss, ssim
from utils.flow import visualize_flow_as_arrows, camera_traj, wonder_view_matrix_R
from scene.cameras import Camera
from random import randint
import time
import cv2
from kornia.morphology import dilation
import warnings
import importlib
import json
import open3d as o3d
from tools import load_2dgs_model, empty_cache, seeding, trajectory_func_forward_backward, trajectory_func_forward_backward_neg

warnings.filterwarnings("ignore")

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

sim = None
movement = None
already_object_pts_num = 0

# Event object used to control the synchronization
start_event = threading.Event()
gen_event = threading.Event()


def run(config):
    global client_id, view_matrix, scene_name, latest_frame, keep_rendering, kf_gen, latest_viz, gaussians, opt, background, scene_dict, style_prompt, pt_gen, change_scene_name_by_user
    global sim, movement
    
    # 加载2DGS模型
    model_path = "3d_result/jam_seg_2dgs/final_ckpt.pt"
    obj_gaussians, env_gaussians = load_2dgs_model(model_path, config, device=config["device"])
    
    # 设置模拟器
    simulation_steps = config["simulation_steps"]
    dt = config["dt"]
    video_gen_fps = 8
    video_gen_dt = 1 / video_gen_fps
    num_dt = int(video_gen_dt / dt)
    simulation_steps = num_dt * simulation_steps

    if simulation_steps < 1500:
        simulation_steps = 1500
    simulation_steps = 1000

    save_dir_sim = Path(config["runs_dir"]) / "simulation"
    save_dir_sim.mkdir(parents=True, exist_ok=True)

    # 初始化模拟器
    sim = DiffSim(
        config=config,
    obj_gaussians=[obj_gaussians],  # 将物体高斯点作为列表传入
    env_gaussians=env_gaussians,
        delta_time=dt,
        save_dir=save_dir_sim,
    )

    # 保存3D结果
    save_dir_3d = Path(config["runs_dir"]) / "3d_results"
    save_dir_3d.mkdir(parents=True, exist_ok=True)

    # 保存场景信息
    save_info = {
        "particle_num_object": obj_gaussians["xyz"].shape[0],
        "particle_num_env": env_gaussians["xyz"].shape[0],
            "width": 512,
            "height": 512,
        "bbox_min": sim.obj_valid_min.tolist(),
        "bbox_max": sim.obj_valid_max.tolist(),
    }
    
    with open((save_dir_3d / "info.json").as_posix(), "w") as f:
        json.dump(save_info, f, indent=4)
    
    # 开始模拟
    simulation_efficient(
        sim, 
        None,  # 不需要scene参数，因为我们直接使用2DGS模型
        save_dir_sim, 
        config, 
        None,  # 不需要gt_masks
        [obj_gaussians["xyz"].shape[0]],  # 物体点数列表
        simulation_steps, 
        video_gen_fps
    )



def simulation_efficient(simulator, scene, save_dir, config, gt_masks, object_pts_num_list, simulation_steps, video_gen_fps):
    global latest_frame, client_id, iter_number, latest_viz, kf_gen, gaussians, opt, background, view_matrix_wonder
    global movement

    """
    No training of simulation, just simulate N steps, render each step once it's finished so less memory consumption
    """

    if "text_prompt" not in config:
        print("No text prompt in config, using a void text prompt for now, please add it in the text_prompt.txt later")
        text_prompt = " "
    else:
        text_prompt = config["text_prompt"]

    with open((save_dir / "text_prompt.txt").as_posix(), "w") as f:
        f.write(text_prompt)
    f.close()

    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_cam = viewpoint_stack[0]
    gt_image = viewpoint_cam.original_image.cuda()
    ToPILImage()(gt_image).save(save_dir / f"gt.png")

    # object id mask for drag anything
    if 'drag_anything_object' not in config:
        print("No specific object id for drag anything, using the first object")
        da_id = 0
    else:
        print(f"Using object id {config['drag_anything_object']} for drag anything")
        da_id = config['drag_anything_object']

    # render scene in different camera trajectories
    number_traj = 5 # 3

    # for the gaussian renderings, we'll have outputs in:
    # frames / masks / depths / flows / flows_actual / flows_arrows for different camera trajectories
    save_infos = dict()
    save_kwargs = [
        "frames",
        "masks",
        "depths",
        "flows",
        "flows_actual",
        "flows_arrows",
    ]
    for tid in range(number_traj):
        save_traj_dir = save_dir / f"traj_{tid:02d}"
        save_traj_dir.mkdir(parents=True, exist_ok=True)

        traj_save_infos = dict()

        for save_name in save_kwargs:
            (save_traj_dir / save_name).mkdir(parents=True, exist_ok=True)
            traj_save_infos.update({
                save_name: {
                    "path": save_traj_dir / save_name,
                    "data": []
                }
            })
        
        save_infos.update({
            f"traj_{tid:02d}": traj_save_infos,
            f"traj_{tid:02d}_dir": save_traj_dir
        })

    save_genesis_subdir = save_dir / "genesis"
    save_genesis_subdir.mkdir(parents=True, exist_ok=True)

    save_4d_subdir = save_dir / "4d"
    save_4d_subdir.mkdir(parents=True, exist_ok=True)

    render_videos = []
    render_cv2 = []
    render_masks = []
    render_videos_side = []
    render_depths = []
    render_flows = []
    render_flows_arrows = []
    # mask for foreground
    # foreground_num = gaussians._opacity.shape[0] * len(list(sim_out[0].keys()))
    foreground_num = gaussians._opacity.shape[0]
    background_num = gaussians._opacity_prev.shape[0]
    render_mask = torch.zeros(foreground_num + background_num).to(config["device"])
    render_mask[:foreground_num] = 1
    render_mask = render_mask.bool()

    prev_sim_out_step = None
    prev_sim_out_step_cams = [None for _ in range(number_traj)]

    force_function_config = config["force_function"]
    force_function_module, force_function_func_name = force_function_config.rsplit(
        ".", 1
    )
    force_function_module = importlib.import_module(force_function_module)
    force_function = getattr(force_function_module, force_function_func_name)

    # gaussian_vis_freq = num_dt
    # gaussian_vis_freq = 50
    gaussian_vis_freq = 20

    for sid in tqdm(range(simulation_steps)):
        sim_out = simulator.simulate_step(sid, simulation_steps, save_genesis_subdir, gaussian_vis_freq)

        if sid % gaussian_vis_freq == 0:
            # in num_dt steps, record the output frame information
            sim_out_step = sim_out

            for tid in range(number_traj):
                view_point = np.array([0.0, 0.0, 0.5])
                if tid == 0:
                    # fixed in current camera position
                    x_value = 0.0
                    y_value = 0.0
                    z_value = 0.0
                    view_matrix_wonder_here = [
                        -1, 0, 0, 0,
                        0, -1, 0, 0,
                        0, 0, 1, 0,
                        -x_value, -y_value, z_value, 1,
                    ]
                
                elif tid == 1:
                    # a round trajector in x-z plane
                    radius_x = 0.005 # 0.01
                    radius_z = 0.15 # 0.25
                    num_steps = (50 - 1) * gaussian_vis_freq
                    rotate_angle = 2 * np.pi * sid / num_steps
                    x_value = 1 * radius_x * np.sin(rotate_angle)
                    y_value = 0.0
                    z_value = radius_z * np.cos(rotate_angle) - radius_z
                    view_matrix_wonder_here = np.eye(4)
                    view_matrix_wonder_here[:3, :3] = wonder_view_matrix_R(
                        lookat = view_point - np.array([x_value, y_value, z_value]),
                        up = np.array([0, 1, 0]),
                    )
                    view_matrix_wonder_here[3, 0] = -x_value
                    view_matrix_wonder_here[3, 1] = -y_value
                    view_matrix_wonder_here[3, 2] = z_value
                    view_matrix_wonder_here = view_matrix_wonder_here.flatten()
                
                elif tid == 2:
                    # a quadratic interpolation between start and end
                    x_start = 0.0
                    y_start = 0.0
                    z_start = 0.0
                    x_end = 0.0
                    y_end = 0.0
                    z_end = -0.15 # -0.25
                    num_steps = (50 - 1) * gaussian_vis_freq
                    x_value = x_start + (x_end - x_start) * (sid / num_steps) ** 2
                    y_value = y_start + (y_end - y_start) * (sid / num_steps) ** 2
                    # z_value = z_start + (z_end - z_start) * (sid / num_steps) ** 2
                    z_value = -4 * z_end * (sid / num_steps - 1) * (sid / num_steps)
                    z_value = z_value + z_start
                    view_matrix_wonder_here = np.eye(4)
                    view_matrix_wonder_here[:3, :3] = wonder_view_matrix_R(
                        lookat = view_point - np.array([x_value, y_value, z_value]),
                        up = np.array([0, 1, 0]),
                    )
                    view_matrix_wonder_here[3, 0] = -x_value
                    view_matrix_wonder_here[3, 1] = -y_value
                    view_matrix_wonder_here[3, 2] = z_value
                    view_matrix_wonder_here = view_matrix_wonder_here.flatten()

                elif tid == 3:
                    # a trajectory with motion in y, z, and a little x
                    # x from x_start to x_end then back to x_start
                    # y from y_start to y_end then back to y_start
                    # z from z_start to z_end then back to z_start
                    num_steps = (50 - 1) * gaussian_vis_freq
                    x_start = 0.0
                    y_start = 0.0
                    z_start = 0.0
                    x_end = 0.02
                    y_end = -0.01
                    z_end = -0.06
                    x_value = trajectory_func_forward_backward(sid / num_steps, x_start, x_end)
                    y_value = trajectory_func_forward_backward_neg(sid / num_steps, y_start, y_end)
                    z_value = trajectory_func_forward_backward(sid / num_steps, z_start, z_end)

                    view_point_this = np.array([0.0, 0.0, 1.5])

                    view_matrix_wonder_here = np.eye(4)
                    view_matrix_wonder_here[:3, :3] = wonder_view_matrix_R(
                        lookat = view_point_this - np.array([x_value, y_value, z_value]),
                        up = np.array([0, 1, 0]),
                    )
                    view_matrix_wonder_here[3, 0] = -x_value
                    view_matrix_wonder_here[3, 1] = -y_value
                    view_matrix_wonder_here[3, 2] = z_value
                    view_matrix_wonder_here = view_matrix_wonder_here.flatten()
                
                elif tid == 4:
                    # a trajectory with motion in y, z, and a little x
                    # x from x_start to x_end then back to x_start
                    # y from y_start to y_end then back to y_start
                    # z from z_start to z_end then back to z_start
                    
                    num_steps = (50 - 1) * gaussian_vis_freq
                    x_start = 0.0
                    y_start = 0.0
                    z_start = 0.0
                    x_end = -0.02
                    y_end = -0.01
                    z_end = -0.06
                    x_value = trajectory_func_forward_backward(sid / num_steps, x_start, x_end)
                    y_value = trajectory_func_forward_backward_neg(sid / num_steps, y_start, y_end)
                    z_value = trajectory_func_forward_backward(sid / num_steps, z_start, z_end)

                    view_point_this = np.array([0.0, 0.0, 1.5])

                    view_matrix_wonder_here = np.eye(4)
                    view_matrix_wonder_here[:3, :3] = wonder_view_matrix_R(
                        lookat = view_point_this - np.array([x_value, y_value, z_value]),
                        up = np.array([0, 1, 0]),
                    )
                    view_matrix_wonder_here[3, 0] = -x_value
                    view_matrix_wonder_here[3, 1] = -y_value
                    view_matrix_wonder_here[3, 2] = z_value
                    view_matrix_wonder_here = view_matrix_wonder_here.flatten()

                else:
                    raise ValueError(f"Invalid trajectory type: {tid}")

                tdgs_cam_noisy = convert_pt3d_cam_to_3dgs_cam(
                    kf_gen.get_camera_by_js_view_matrix(
                        view_matrix_wonder_here, xyz_scale=xyz_scale
                    ),
                    xyz_scale=xyz_scale,
                )

                # save the camera trajectory sequence in the corresponding foler
                cam_save_path = save_dir / f"traj_{tid:02d}" / "cams"
                if not os.path.exists(cam_save_path.as_posix()):
                    cam_save_path.mkdir(parents=True, exist_ok=True)
                cam_info_save_path = cam_save_path / f"frame_{sid:08d}.txt"
                if isinstance(view_matrix_wonder_here, np.ndarray):
                    view_matrix_wonder_here = view_matrix_wonder_here.tolist()
                np.savetxt(cam_info_save_path.as_posix(), view_matrix_wonder_here + [xyz_scale])

                # also save the simulated xyz sequence once per step
                if tid == 0:
                    simulated_xyz = dict()
                    for obj_name in sim_out_step.keys():
                        simulated_xyz[obj_name] = sim_out_step[obj_name]["xyz"].detach().cpu().numpy()
                    np.savez(save_4d_subdir / f"simulated_xyz_{sid:08d}.npz", **simulated_xyz)

                # view_matrix_wonder_noisy = [
                #     -1,
                #     0,

                #     -1,
                #     0,
                #     0,
                #     0,
                #     0,
                #     1,
                #     0,
                #     -x_value,
                #     y_value,
                #     z_value,
                #     1,
                # ]

                if prev_sim_out_step is None and tid == 0:
                    prev_sim_out_step = {k: {kk: vv.clone().detach() for kk, vv in v.items()} for k, v in sim_out_step.items()}
                
                if prev_sim_out_step_cams[tid] is None:
                    prev_sim_out_step_cams[tid] = tdgs_cam_noisy

                with torch.no_grad():
                    render_pkg = render_w_shit_flow(
                        tdgs_cam_noisy,
                        sim_out_step,
                        gaussians,
                        opt,
                        background,
                        render_visible=True,
                        object_pts_num_list=object_pts_num_list,
                        prev_step=prev_sim_out_step,
                        prev_step_cam=prev_sim_out_step_cams[tid],
                    )
                # render_pkg = render_w_shit(
                #     tdgs_cam_noisy,
                #     sim_out_step,
                #     gaussians,
                #     opt,
                #     background,
                #     render_visible=True,
                #     object_pts_num_list=object_pts_num_list,
                # )
                # render_pkg = render_w_shit(
                #     tdgs_cam_noisy,
                #     sim_out_step,
                #     gaussians,
                #     opt,
                #     background,
                #     render_visible=True,
                #     object_pts_num_list=object_pts_num_list,
                # )
                    render_pkg_foreground = render_w_shit(
                        tdgs_cam_noisy,
                        sim_out_step,
                        gaussians,
                        opt,
                        background,
                        render_visible=True,
                        render_mask=render_mask,
                        object_pts_num_list=object_pts_num_list,
                    )

                    if tid == 0:
                        num_objects = len(sim_out_step.keys())
                        # may exist emitter as new object in sim_out_step
                        render_mask_da = []
                        for obj_id in range(num_objects):
                            obj_pts_num = sim_out_step[f"obj_{obj_id:04d}"]["xyz"].shape[0]
                            if obj_id == da_id:
                                render_mask_da_this = torch.ones(obj_pts_num).to(config["device"])
                            else:
                                render_mask_da_this = torch.zeros(obj_pts_num).to(config["device"])
                            render_mask_da.append(render_mask_da_this)
                        render_mask_da.append(torch.zeros(background_num).to(config["device"]))
                        render_mask_da = torch.cat(render_mask_da, dim=0)
                        render_mask_da = render_mask_da.bool()
                        # TODO: for some design reason I use a new function here to not overwrite the render_mask
                        render_pkg_da = render_w_shit_da(
                            tdgs_cam_noisy,
                            sim_out_step,
                            gaussians,
                            opt,
                            background,
                            render_visible=True,
                            render_mask=render_mask_da,
                            object_pts_num_list=object_pts_num_list,
                        )
                    else:
                        render_pkg_da = None
                    
                    # also render masks for each object
                    num_objects = len(sim_out_step.keys())
                    for obj_id in range(num_objects):
                        obj_pts_num = sim_out_step[f"obj_{obj_id:04d}"]["xyz"].shape[0]
                        render_mask_obj_this = []
                        for obj_id_this in range(num_objects):
                            if obj_id_this == obj_id:
                                render_mask_obj_this.append(torch.ones(obj_pts_num).to(config["device"]))
                            else:
                                render_mask_obj_this.append(torch.zeros(obj_pts_num).to(config["device"]))
                        render_mask_obj_this.append(torch.zeros(background_num).to(config["device"]))
                        render_mask_obj_this = torch.cat(render_mask_obj_this, dim=0)
                        render_mask_obj_this = render_mask_obj_this.bool()
                        render_pkg_obj = render_w_shit_da(
                            tdgs_cam_noisy,
                            sim_out_step,
                            gaussians,
                            opt,
                            background,
                            render_visible=True,
                            render_mask=render_mask_obj_this,
                            object_pts_num_list=object_pts_num_list,
                        )
                        mask_obj = render_pkg_obj["final_opacity"]
                        mask_obj = mask_obj.detach().cpu().permute(1, 2, 0).numpy()
                        mask_obj = (mask_obj > 0.).astype(np.uint8) * 255
                        
                        mask_obj_path = save_infos[f"traj_{tid:02d}"]["masks"]["path"].as_posix()
                        mask_obj_path = mask_obj_path.replace("masks", f"masks_obj_{obj_id:04d}")
                        os.makedirs(mask_obj_path, exist_ok=True)
                        cv2.imwrite(
                            os.path.join(mask_obj_path, f"frame_{sid:08d}.png"), mask_obj
                        )

                
                # frame output
                image = render_pkg["render"]
                image_pil = ToPILImage()(image)
                image_pil.save((save_infos[f"traj_{tid:02d}"]["frames"]["path"] / f"frame_{sid:08d}.png").as_posix())
                save_infos[f"traj_{tid:02d}"]["frames"]["data"].append(image_pil)
                # mask output
                foreground_mask = render_pkg_foreground["final_opacity"]
                foreground_mask = foreground_mask.detach().cpu().permute(1, 2, 0).numpy()
                foreground_mask = (foreground_mask > 0.5).astype(np.uint8) * 255
                cv2.imwrite(
                    (save_infos[f"traj_{tid:02d}"]["masks"]["path"] / f"frame_{sid:08d}.png").as_posix(), foreground_mask
                )
                save_infos[f"traj_{tid:02d}"]["masks"]["data"].append(foreground_mask)

                # drag anything mask output
                if render_pkg_da is not None:
                    foreground_mask_da = render_pkg_da["final_opacity"]
                    foreground_mask_da = foreground_mask_da.detach().cpu().permute(1, 2, 0).numpy()
                    foreground_mask_da = (foreground_mask_da > 0.5).astype(np.uint8) * 255
                    masks_da_path = save_infos[f"traj_{tid:02d}"]["masks"]["path"].as_posix()
                    masks_da_path = masks_da_path.replace("masks", "masks_da")
                    os.makedirs(masks_da_path, exist_ok=True)
                    cv2.imwrite(
                        os.path.join(masks_da_path, f"frame_{sid:08d}.png"), foreground_mask_da
                    )

                # depth output
                depth = render_pkg["depth"]
                save_infos[f"traj_{tid:02d}"]["depths"]["data"].append(depth.cpu().numpy())
                depth_pil = ToPILImage()(depth)
                depth_pil.save((save_infos[f"traj_{tid:02d}"]["depths"]["path"] / f"depth_{sid:08d}.png").as_posix())
                # flow output
                flow = render_pkg["optical_flow"]
                flow = flow[:2, :, :]
                flow_actual = flow / 512.0
                flow_actual = (1 + flow_actual) * 0.5
                flow_actual = flow_actual.clamp(0, 1).detach().cpu().numpy()
                np.save((save_infos[f"traj_{tid:02d}"]["flows_actual"]["path"] / f"flow_{sid:08d}.npy").as_posix(), flow_actual)

                flow_arrows = visualize_flow_as_arrows(flow, image)
                save_infos[f"traj_{tid:02d}"]["flows_arrows"]["data"].append(flow_arrows)
                
                flow_frame = flow_to_image(flow)
                flow_pil = ToPILImage()(flow_frame)
                flow_pil.save((save_infos[f"traj_{tid:02d}"]["flows"]["path"] / f"flow_{sid:08d}.png").as_posix())
                save_infos[f"traj_{tid:02d}"]["flows"]["data"].append(flow)

                if sid == 0 and tid == 0:
                    first_frame_image = image.clone().detach()
                    ToPILImage()(first_frame_image).save(save_dir / f"first_frame.png")

                    all_object_masks = torch.zeros_like(gt_masks[0]).bool()
                    for i in range(len(gt_masks)):
                        all_object_masks = torch.logical_or(
                            all_object_masks, gt_masks[i].bool()
                        )
                    all_object_masks = all_object_masks.int()
                    compose_image = gt_image * all_object_masks + image * (
                        1 - all_object_masks
                    )
                    ToPILImage()(compose_image).save(save_dir / f"compose_first_frame.png")
                
                del render_pkg
                del render_pkg_foreground

                prev_sim_out_step_cams[tid] = None
                prev_sim_out_step_cams[tid] = tdgs_cam_noisy

            del prev_sim_out_step
            prev_sim_out_step = {k: {kk: vv.clone().detach() for kk, vv in v.items()} for k, v in sim_out_step.items()}
            del sim_out_step

            if len(save_infos["traj_00"]["frames"]["data"]) == 50:
                break

    # Save masks as video
    genesis_images = sorted(list(save_genesis_subdir.glob("*_[0-9][0-9][0-9][0-9].png")))
    if len(genesis_images) > 0:
        genesis_frames = []
        for genesis_image in genesis_images:
            genesis_frame = cv2.imread(str(genesis_image))
            genesis_frames.append(genesis_frame)
        imageio.mimsave(
            (save_dir / "genesis_video.mp4").as_posix(),
            genesis_frames,
            fps=video_gen_fps
        )
    
    for tid in range(number_traj):
        traj_save_infos = save_infos[f"traj_{tid:02d}"]
        traj_save_dir = save_infos[f"traj_{tid:02d}_dir"]

        render_videos = traj_save_infos["frames"]["data"]
        render_masks = traj_save_infos["masks"]["data"]
        render_depths = traj_save_infos["depths"]["data"]
        render_flows = traj_save_infos["flows"]["data"]
        render_flows_arrows = traj_save_infos["flows_arrows"]["data"]
    
        render_videos[0].save(
            (traj_save_dir / "render_video.gif").as_posix(),
            save_all=True,
            append_images=render_videos[1:],
            fps=video_gen_fps,
            loop=0,
        )
        imageio.mimsave(
            (traj_save_dir / "render_video.mp4").as_posix(), render_videos, fps=video_gen_fps
        )

        render_depths = np.concatenate(render_depths, axis=0) # [T, H, W]
        render_depths = torch.from_numpy(render_depths).float().cuda()
        render_depths_min = render_depths.min()
        render_depths_max = render_depths.max()
        render_depths = (render_depths - render_depths_min) ** 2 / (render_depths_max - render_depths_min) ** 2
        render_depths = [ToPILImage()(1 - depth) for depth in render_depths]
        imageio.mimsave(
            (traj_save_dir / "render_depths.mp4").as_posix(), render_depths, fps=video_gen_fps
        )
        (traj_save_dir / "depths_compose").mkdir(parents=True, exist_ok=True)
        for i in range(len(render_depths)):
            render_depths[i].save((traj_save_dir / "depths_compose" / f"frame_{i:08d}.png").as_posix())

        render_flows = torch.stack(render_flows, dim=0)
        render_flows = flow_to_image(render_flows)
        render_flows = [ToPILImage()(flow) for flow in render_flows]
        imageio.mimsave(
            (traj_save_dir / "render_flows.mp4").as_posix(), render_flows, fps=video_gen_fps
        )
        (traj_save_dir / "flows_compose").mkdir(parents=True, exist_ok=True)
        for i in range(len(render_flows)):
            render_flows[i].save((traj_save_dir / "flows_compose" / f"frame_{i:08d}.png").as_posix())
    
        render_flows_arrows = torch.stack(render_flows_arrows, dim=0)
        render_flows_arrows = [ToPILImage()(flow_arrow) for flow_arrow in render_flows_arrows]
        imageio.mimsave(
            (traj_save_dir / "render_flows_arrows.mp4").as_posix(), render_flows_arrows, fps=video_gen_fps
        )
        (traj_save_dir / "flows_arrows").mkdir(parents=True, exist_ok=True)
        for i in range(len(render_flows_arrows)):
            render_flows_arrows[i].save((traj_save_dir / "flows_arrows" / f"frame_{i:08d}.png").as_posix())
        
    # simulator.init_simulation_list()
    print("simulation efficient finish")
    from pdb import set_trace

    set_trace()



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


# opt_render = GSParams()
def render_current_scene():
    global latest_frame, client_id, iter_number, latest_viz, kf_gen, gaussians, opt, background, view_matrix_wonder
    global movement
    i_frame = 0
    n_frames = 30
    while True:
        time.sleep(0.1)
        try:
            with torch.no_grad():
                tdgs_cam = convert_pt3d_cam_to_3dgs_cam(
                    kf_gen.get_camera_by_js_view_matrix(
                        view_matrix_wonder, xyz_scale=xyz_scale
                    ),
                    xyz_scale=xyz_scale,
                )
                render_pkg = render(
                    tdgs_cam,
                    gaussians,
                    opt,
                    background,
                    render_visible=True,
                    timestep=i_frame / (n_frames - 1),
                    movement_sim=movement,
                )
            rendered_img = render_pkg["render"]
            rendered_image = rendered_img.permute(1, 2, 0).detach().cpu().numpy()
            rendered_image = (rendered_image * 255).astype(np.uint8)
            rendered_image = rendered_image[..., ::-1]
            latest_frame = rendered_image

            # rendered_normal_map = render_pkg['render_normal'] * 0.5 + 0.5
            # rendered_normal_map = rendered_normal_map.permute(1, 2, 0).detach().cpu().numpy()
            # rendered_normal_map = (rendered_normal_map * 255).astype(np.uint8)
            # rendered_normal_map = rendered_normal_map[..., ::-1]
            # latest_viz = rendered_normal_map
        except Exception as e:
            pass

        if latest_frame is not None and client_id is not None:
            image_bytes = cv2.imencode(".jpg", latest_frame)[1].tobytes()
            socketio.emit("frame", image_bytes, room=client_id)
            socketio.emit("iter-number", f"Iter: {iter_number}", room=client_id)
        if latest_viz is not None and client_id is not None:
            image_bytes = cv2.imencode(".jpg", latest_viz)[1].tobytes()
            socketio.emit("viz", image_bytes, room=client_id)

        i_frame = (i_frame + 1) % n_frames


if __name__ == "__main__":
    import argparse
    import yaml
    from pathlib import Path

    # 解析命令行参数
    parser = argparse.ArgumentParser(description='运行物理模拟')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    args = parser.parse_args()

    # 加载配置文件
    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件 {config_path} 不存在")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 创建保存目录
    save_dir = Path(config['runs_dir'])
    save_dir.mkdir(parents=True, exist_ok=True)

    # 运行模拟
    run(config)
