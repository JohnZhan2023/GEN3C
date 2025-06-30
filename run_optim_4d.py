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

from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor
import numpy as np
import torch
from omegaconf import OmegaConf
from torchvision.transforms import ToPILImage, ToTensor
from torchvision.utils import flow_to_image
from tqdm import tqdm
from segment_anything import SamPredictor, sam_model_registry, SamAutomaticMaskGenerator
from huggingface_hub import hf_hub_download
from util.utils import sam_get_amg_kwargs
from diffusers import (
    AutoencoderKL,
    DDIMScheduler,
    EulerDiscreteScheduler,
    DiffusionPipeline,
    EulerAncestralDiscreteScheduler,
)
from util.stable_diffusion_inpaint import StableDiffusionInpaintPipeline
from diffusers.models.attention_processor import AttnProcessor2_0
from marigold_lcm.marigold_pipeline import (
    MarigoldPipeline,
    MarigoldPipelineNormal,
    MarigoldNormalsPipeline,
)

from pytorch3d.renderer import PerspectiveCameras

from marigold_e2e.Marigold.marigold import MarigoldPipeline as MarigoldPipelineE2E
from diffusers import UNet2DConditionModel, AutoencoderKL, DDIMScheduler
from transformers import CLIPTextModel, CLIPTokenizer

from DepthAnythingV2_module.metric_depth.depth_anything_v2.dpt import DepthAnythingV2

from models.models import KeyframeGen, save_point_cloud_as_ply
from util.gs_utils import save_pc_as_3dgs, convert_pc_to_splat
from util.chatGPT4 import TextpromptGen
from util.general_utils import apply_depth_colormap, save_video
from util.utils import save_depth_map, prepare_scheduler, soft_stitching, crop_to_square
from util.utils import load_example_yaml, convert_pt3d_cam_to_3dgs_cam
from util.segment_utils import create_mask_generator_repvit

from oriented_pbd.simulator import Simulator
import pyvista as pv
# from oriented_pbd.diff_simulator import DiffSim
# from oriented_pbd.diff_simulator_v2 import DiffSimV2 as DiffSim
from oriented_pbd.diff_simulator_v3 import DiffSimV3 as DiffSim
from arguments import GSParams, CameraParams
from gaussian_renderer import render, render_w_shit, render_w_shit_flow, render_w_shit_da, render_dynamic, render_dynamic_4d
from scene import Scene, GaussianModel
from utils.loss import l1_loss, ssim
from utils.flow import visualize_flow_as_arrows, camera_traj, wonder_view_matrix_R
from scene.cameras import Camera
from random import randint
import time
import cv2
from syncdiffusion.syncdiffusion_model import SyncDiffusion
from kornia.morphology import dilation
import warnings
import importlib
import json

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


def run(config):
    global client_id, view_matrix, scene_name, latest_frame, keep_rendering, kf_gen, latest_viz, gaussians, opt, background, scene_dict, style_prompt, pt_gen, change_scene_name_by_user
    global sim, movement, exist_obj_names
    ###### ------------------ Load modules ------------------ ######
    yaml_data = load_example_yaml(config["example_name"], "examples/examples.yaml")
    (
        content_prompt,
        style_prompt,
        adaptive_negative_prompt,
        background_prompt,
        control_text,
        outdoor,
    ) = (
        yaml_data["content_prompt"],
        yaml_data["style_prompt"],
        yaml_data["negative_prompt"],
        yaml_data.get("background", None),
        yaml_data.get("control_text", None),
        yaml_data.get("outdoor", False),
    )
    if adaptive_negative_prompt != "":
        adaptive_negative_prompt += ", "
    

    # pt_gen = TextpromptGen(kf_gen.run_dir, isinstance(control_text, list))

    content_list = content_prompt.split(",")
    scene_name = content_list[0]
    entities = content_list[1:]
    scene_dict = {
        "scene_name": scene_name,
        "entities": entities,
        "style": style_prompt,
        "background": background_prompt,
    }
    inpainting_prompt = content_prompt
    socketio.emit("scene-prompt", scene_name, room=client_id)

    gaussians = GaussianModel(sh_degree=0)
    opt = GSParams()

    T = 49


    base_path = "/svl/u/zzli/projects/wonder_dy/Wonderland2/output/genesis/smoke_1/Gen-03-03_16-32-59"
    video_paths = [
        "",
        "/svl/u/zzli/projects/wonder_dy/gwtf_with_masked_sdedit/result/sdedit_masked_run1/smoke_1/traj_01/sdedit_0.90_again/mask_0.80/",
        "",
        "",
        ""
    ]

    

    # in 720 x 720, where we cropped the video frame
    video_crop_y = [120, 600]
    # video_crop_y = [220, 700] # this is for duck scene
    video_crop_y_512 = [int(video_crop_y[0] * 512 / 720), int(video_crop_y[1] * 512 / 720) + 1]

    # each frame is with independent parameters, so the things that only matters is use how many trajectories
    # use_traj_ids = [0, 1, 2, 3, 4]
    # use_traj_ids = [0]
    use_traj_ids = [1]

    base_gs_path = os.path.join(base_path, "3d_results/gaussians.ply")
    base_json_path = os.path.join(base_path, "3d_results/info.json")
    
    # Load json info
    with open(base_json_path, 'r') as f:
        base_info = json.load(f)
    f.close()

    num_objs = []
    exist_obj_names = []
    for key, value in base_info.items():
        if key.startswith("obj_"):
            exist_obj_names.append(key)
    exist_obj_names = sorted(exist_obj_names)
    for obj_name in exist_obj_names:
        num_objs.append(base_info[obj_name])
    
    num_all_objs = base_info["particle_num_object"]
    num_base = base_info["particle_num_base"]
    num_sky = base_info["particle_num_sky"]
    assert num_all_objs == sum(num_objs)

    dynamic_xyz_dir = os.path.join(base_path, "simulation/4d")
    dynamic_infos = sorted(os.listdir(dynamic_xyz_dir))
    dynamic_xyz = dict()
    for obj_name in exist_obj_names:
        dynamic_xyz.update({obj_name: []})

    emit_obj_name = None
    # do a pass over all the dynamic infos to see if there are new object, i.e. emitting object
    # the new object will have different N_particles for different time steps
    for dynamic_info in dynamic_infos:
        tmp = np.load(os.path.join(dynamic_xyz_dir, dynamic_info))
        # Get list of object keys from the npz file
        npz_keys = list(tmp.files)
        # Check for any new object keys not in exist_obj_names
        for key in npz_keys:
            if key not in exist_obj_names:
                emit_obj_name = key
                exist_obj_names.append(key)
                dynamic_xyz.update({key: []})

    for dynamic_info in dynamic_infos:
        for obj_name in exist_obj_names:
            dynamic_xyz[obj_name].append(np.load(os.path.join(dynamic_xyz_dir, dynamic_info))[obj_name])
    movement = dynamic_xyz

    # the dynamic_xyz contains all objects, will just use for gaussians initialization
    # movement, which is used all over, will abandon the object part
    if emit_obj_name is not None:
        movement.pop(emit_obj_name)
        exist_obj_names.remove(emit_obj_name)

    gaussians.load_ply_for_3dgs(base_gs_path, T, num_all_objs, num_base, num_sky, dynamic_xyz)
    visibility_filter_all = torch.ones(num_all_objs + num_base + num_sky, dtype=torch.bool, device="cuda")
    is_sky_filter = torch.zeros(num_all_objs + num_base + num_sky, dtype=torch.bool, device="cuda")
    is_sky_filter[-num_sky:] = True
    gaussians.visibility_filter_all = visibility_filter_all
    gaussians.is_sky_filter = is_sky_filter
    
    view_traj_names = ['traj_00', 'traj_01', 'traj_02', 'traj_03', 'traj_04']
    view_cams = dict()
    for view_traj_name in view_traj_names:
        cam_paths = os.path.join(base_path, "simulation", f"{view_traj_name}/cams")
        cam_infos = sorted(os.listdir(cam_paths))
        cam_infos = [os.path.join(cam_paths, cam_info) for cam_info in cam_infos]
        cam_infos = [np.loadtxt(cam_info) for cam_info in cam_infos]
        view_cams[view_traj_name] = cam_infos
    
    video_frames = dict()
    for tid in range(len(video_paths)):
        if len(video_paths[tid]) == 0:
            continue
        frames = sorted(os.listdir(os.path.join(video_paths[tid], "frames")))
        frames = [os.path.join(video_paths[tid], "frames", frame) for frame in frames]
        frames_this_traj = []
        for frame in frames:
            # Load image and convert to RGB
            img = Image.open(frame).convert('RGB')
            
            # Original size is 720x480
            # Create new 720x720 black image
            new_img = Image.new('RGB', (720, 720), (0, 0, 0))
            
            # Paste original image centered vertically
            new_img.paste(img, (0, video_crop_y[0]))
            
            # Resize to 512x512
            resized_img = new_img.resize((512, 512), Image.Resampling.LANCZOS)
            resized_img = np.array(resized_img)
            
            frame_image = torch.Tensor(resized_img).permute(2, 0, 1)
            frame_image = frame_image / 255.0
            frames_this_traj.append(frame_image)
        video_frames.update({
            tid: frames_this_traj
        })

    # Create a 512x512 no_loss_mask with top/bottom 86 pixels set to 1
    # should be 85 to 86, 85 should be better so after crop it's fine
    no_loss_mask = torch.zeros((512, 512), device="cuda")
    no_loss_mask[:video_crop_y_512[0], :] = 1
    no_loss_mask[video_crop_y_512[1]:, :] = 1

    # optimize_iterations = 400 * len(use_traj_ids)
    optimize_iterations = 500
    gaussians.training_4d_setup(T)

    output_base_dir = './output_4d/'
    output_base_dir = os.path.join(output_base_dir, base_path.split('/')[-2])
    output_name = 'use_traj_' + '_'.join([f"{x:03d}" for x in use_traj_ids])
    output_dir = os.path.join(output_base_dir, output_name)

    if os.path.exists(output_dir):
        import shutil
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    train_vis_dir = os.path.join(output_dir, "train_vis")
    os.makedirs(train_vis_dir, exist_ok=True)

    # update 3D filter
    # for tid in range(T):
    #     all_train_cameras = []
    #     for use_traj_id in use_traj_ids:
    #         this_cam_info = view_cams[view_traj_names[use_traj_id]][tid]
    #         this_cam_view_matrix = this_cam_info[:-1]
    #         this_cam_xyz_scale = this_cam_info[-1]

    #         tdgs_cam = convert_pt3d_cam_to_3dgs_cam(
    #             get_camera_by_js_view_matrix(
    #                 this_cam_view_matrix, xyz_scale=this_cam_xyz_scale
    #             ),
    #             xyz_scale=this_cam_xyz_scale,
    #         )
    #         all_train_cameras.append(tdgs_cam)
        
    #     dynamic_xyz_this = []
    #     for obj_name in exist_obj_names:
    #         xyz_this = movement[obj_name][tid]
    #         dynamic_xyz_this.append(xyz_this)
    #     dynamic_xyz_this = np.concatenate(dynamic_xyz_this, axis=0)
    #     dynamic_xyz_this = torch.Tensor(dynamic_xyz_this).cuda()
    #     gaussians.compute_3D_filter_4d(all_train_cameras, initialize_scaling=True, frame_id=tid, frame_xyz=dynamic_xyz_this, 
    #                                    num_obj_pts=num_all_objs, num_base_pts=num_base)
    

    for iter_idx in tqdm(range(optimize_iterations)):
        for tid in range(T):
            # each iteration and each time step is an actual iteration
            # and for this iteration we iterate all trajectories we want to use
            for use_traj_id in use_traj_ids:
                this_cam_info = view_cams[view_traj_names[use_traj_id]][tid]
                this_cam_view_matrix = this_cam_info[:-1]
                this_cam_xyz_scale = this_cam_info[-1]

                tdgs_cam = convert_pt3d_cam_to_3dgs_cam(
                    get_camera_by_js_view_matrix(
                        this_cam_view_matrix, xyz_scale=this_cam_xyz_scale
                    ),
                    xyz_scale=this_cam_xyz_scale,
                )

                dynamic_xyz_this = []
                for obj_name in exist_obj_names:
                    xyz_this = movement[obj_name][tid]
                    dynamic_xyz_this.append(xyz_this)
                dynamic_xyz_this = np.concatenate(dynamic_xyz_this, axis=0)

                render_pkg = render_dynamic_4d(
                    tdgs_cam,
                    gaussians,
                    opt,
                    background,
                    render_visible=True,
                    dynamic_xyz=dynamic_xyz_this,
                    frame_id=tid,
                )

                gt_image = video_frames[use_traj_id][tid].cuda()

                render_image = render_pkg["render"]
                
                l1_loss_val = l1_loss(render_image, gt_image, no_loss_mask=no_loss_mask)
                loss = l1_loss_val

                # ssim_loss_val = ssim(render_image, gt_image, no_loss_mask=no_loss_mask)
                # loss = (1.0 - opt.lambda_dssim) * l1_loss_val + opt.lambda_dssim * ssim_loss_val
                
                loss.backward()

                gaussians.optimizer_4d.step()
                gaussians.optimizer_4d.zero_grad(set_to_none=True)

                if iter_idx % 50 == 0 and tid % 10 == 0 and use_traj_id == use_traj_ids[0]:
                    save_render_image = render_image.detach().cpu().permute(1, 2, 0).numpy()
                    save_render_image = (save_render_image * 255).astype(np.uint8)
                    save_render_image = save_render_image[..., ::-1]
                    cv2.imwrite(os.path.join(train_vis_dir, f"iter_{iter_idx:03d}_tid_{tid:03d}_traj_{use_traj_id:03d}.png"), save_render_image)

                    save_gt_image = gt_image.detach().cpu().permute(1, 2, 0).numpy()
                    save_gt_image = (save_gt_image * 255).astype(np.uint8)
                    save_gt_image = save_gt_image[..., ::-1]
                    cv2.imwrite(os.path.join(train_vis_dir, f"iter_{iter_idx:03d}_tid_{tid:03d}_traj_{use_traj_id:03d}_gt.png"), save_gt_image)

    # visualize the frames in all 5 trajectories
    for traj_id in [0, 1, 2, 3, 4]:
        traj_save_dir = os.path.join(output_dir, f"traj_{traj_id:03d}")
        os.makedirs(traj_save_dir, exist_ok=True)
        traj_save_video = os.path.join(output_dir, f"traj_{traj_id:03d}_video.mp4")
        traj_renders = []

        for tid in range(T):
            this_cam_info = view_cams[view_traj_names[traj_id]][tid]
            this_cam_view_matrix = this_cam_info[:-1]
            this_cam_xyz_scale = this_cam_info[-1]

            tdgs_cam = convert_pt3d_cam_to_3dgs_cam(
                get_camera_by_js_view_matrix(
                    this_cam_view_matrix, xyz_scale=this_cam_xyz_scale
                ),
                xyz_scale=this_cam_xyz_scale,
            )

            dynamic_xyz_this = []
            for obj_name in exist_obj_names:
                xyz_this = movement[obj_name][tid]
                dynamic_xyz_this.append(xyz_this)
            dynamic_xyz_this = np.concatenate(dynamic_xyz_this, axis=0)

            with torch.no_grad():
                render_pkg = render_dynamic_4d(
                    tdgs_cam,
                    gaussians,
                    opt,
                    background,
                    render_visible=True,
                    dynamic_xyz=dynamic_xyz_this,
                    frame_id=tid,
                )
            render_image = render_pkg["render"]
            image_pil = ToPILImage()(render_image)
            image_pil = image_pil.resize((720, 720), Image.Resampling.LANCZOS)
            image_pil = image_pil.crop((0, video_crop_y[0], 720, video_crop_y[1]))
            image_pil.save(os.path.join(traj_save_dir, f"traj_{traj_id:03d}_tid_{tid:03d}.png"))
            traj_renders.append(image_pil)
        
        
        imageio.mimsave(
            traj_save_video, traj_renders, fps=8
        )
    
    print("done")


@torch.no_grad()
def get_camera_by_js_view_matrix(view_matrix, xyz_scale=1.0):
    """
    args:
        view_matrix: list of 16 elements, representing the view matrix of the camera
        xyz_scale: This was used to scale the x, y, z coordinates of the camera when converting to 3DGS.
            Need to convert it back.
    return:
        camera: PyTorch3D camera object
    """
    view_matrix = torch.tensor(
        view_matrix, device="cuda", dtype=torch.float
    ).reshape(4, 4)
    xy_negate_matrix = torch.tensor(
        [[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        device="cuda",
        dtype=torch.float,
    )
    view_matrix_negate_xy = view_matrix @ xy_negate_matrix
    R = view_matrix_negate_xy[:3, :3].unsqueeze(0)
    T = view_matrix_negate_xy[3, :3].unsqueeze(0)
    
    K = torch.zeros((1, 4, 4), device="cuda")
    K[0, 0, 0] = 970
    K[0, 1, 1] = 970
    K[0, 0, 2] = 256
    K[0, 1, 2] = 256
    K[0, 2, 3] = 1
    K[0, 3, 2] = 1
    R_init = torch.eye(3, device="cuda").unsqueeze(0)
    T_init = torch.zeros((1, 3), device="cuda")
    camera = PerspectiveCameras(
        K=K, R=R_init, T=T_init, in_ndc=False, image_size=((512, 512),), device="cuda"
    )

    camera.R = R
    camera.T = T / xyz_scale
    return camera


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


def render_dynamic_scene():
    global latest_frame, client_id, iter_number, latest_viz, kf_gen, gaussians, opt, background, view_matrix_wonder
    global movement, exist_obj_names
    i_frame = 0
    n_frames = 50

    while True:
        time.sleep(0.1)

        if exist_obj_names is not None and movement is not None:
            dynamic_xyz_this = []
            for obj_name in exist_obj_names:
                xyz_this = movement[obj_name][i_frame]
                dynamic_xyz_this.append(xyz_this)
            dynamic_xyz_this = np.concatenate(dynamic_xyz_this, axis=0)
        else:
            dynamic_xyz_this = None

        try:
            with torch.no_grad():
                tdgs_cam = convert_pt3d_cam_to_3dgs_cam(
                    get_camera_by_js_view_matrix(
                        view_matrix_wonder, xyz_scale=xyz_scale
                    ),
                    xyz_scale=xyz_scale,
                )
                
                # render_pkg = render_dynamic(
                #     tdgs_cam,
                #     gaussians,
                #     opt,
                #     background,
                #     render_visible=True,
                #     dynamic_xyz=dynamic_xyz_this,
                # )
                render_pkg = render_dynamic_4d(
                    tdgs_cam,
                    gaussians,
                    opt,
                    background,
                    render_visible=True,
                    dynamic_xyz=dynamic_xyz_this,
                    frame_id=i_frame,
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

    parser = ArgumentParser()
    parser.add_argument(
        "--base-config",
        default="./config/base-config.yaml",
        help="Config path",
    )
    parser.add_argument("--example_config")
    args = parser.parse_args()
    base_config = OmegaConf.load(args.base_config)
    example_config = OmegaConf.load(args.example_config)
    config = OmegaConf.merge(base_config, example_config)

    # Start the server on a separate thread
    server_thread = threading.Thread(target=start_server)
    server_thread.start()

    # Start the rendering loop on the main thread
    render_thread = threading.Thread(target=render_dynamic_scene)
    render_thread.start()

    POSTMORTEM = config["debug"]
    POSTMORTEM = False
    if POSTMORTEM:
        try:
            run(config)
        except Exception as e:
            print(e)
            import ipdb

            ipdb.post_mortem()
    else:
        run(config)
