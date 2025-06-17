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
from oriented_pbd.diff_simulator_v4 import DiffSimV3 as DiffSim
from arguments import GSParams, CameraParams
from gaussian_renderer import render, render_w_shit, render_w_shit_flow, render_w_shit_da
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

def run(config):
    global client_id, view_matrix, scene_name, latest_frame, keep_rendering, kf_gen, latest_viz, gaussians, opt, background, scene_dict, style_prompt, pt_gen, change_scene_name_by_user
    global sim, movement
    ###### ------------------ Load modules ------------------ ######

    seeding(config["seed"])
    example = config["example_name"]

    segment_processor = OneFormerProcessor.from_pretrained(
        "shi-labs/oneformer_ade20k_swin_large"
    )
    segment_model = OneFormerForUniversalSegmentation.from_pretrained(
        "shi-labs/oneformer_ade20k_swin_large"
    ).to("cuda")

    mask_generator = create_mask_generator_repvit()

    inpainter_pipeline = StableDiffusionInpaintPipeline.from_pretrained(
        config["stable_diffusion_checkpoint"],
        safety_checker=None,
        torch_dtype=torch.bfloat16,
    ).to(config["device"])
    inpainter_pipeline.scheduler = DDIMScheduler.from_config(
        inpainter_pipeline.scheduler.config
    )
    inpainter_pipeline.unet.set_attn_processor(AttnProcessor2_0())
    inpainter_pipeline.vae.set_attn_processor(AttnProcessor2_0())

    rotation_path = config["rotation_path"][: config["num_scenes"]]
    assert len(rotation_path) == config["num_scenes"]

    if config["depth_model"] == "marigold":
        depth_model = MarigoldPipeline.from_pretrained(
            "prs-eth/marigold-v1-0", torch_dtype=torch.bfloat16
        ).to(config["device"])
        depth_model.scheduler = EulerDiscreteScheduler.from_config(
            depth_model.scheduler.config
        )
        depth_model.scheduler = prepare_scheduler(depth_model.scheduler)

    elif config["depth_model"] == "marigold_e2e":
        checkpoint_path = "GonzaloMG/marigold-e2e-ft-depth"
        variant = None  # "fp16"
        net_dtype = torch.float16 if variant == "fp16" else torch.float32
        depth_model = MarigoldPipelineE2E.from_pretrained(
            pretrained_model_name_or_path=checkpoint_path,
            unet=UNet2DConditionModel.from_pretrained(
                checkpoint_path, subfolder="unet"
            ),
            vae=AutoencoderKL.from_pretrained(checkpoint_path, subfolder="vae"),
            text_encoder=CLIPTextModel.from_pretrained(
                checkpoint_path, subfolder="text_encoder"
            ),
            tokenizer=CLIPTokenizer.from_pretrained(
                checkpoint_path, subfolder="tokenizer"
            ),
            scheduler=DDIMScheduler.from_pretrained(
                checkpoint_path, timestep_spacing="trailing", subfolder="scheduler"
            ),
            variant=variant,
            torch_dtype=net_dtype,
        )
        try:
            depth_model.enable_xformers_memory_efficient_attention()
        except ImportError:
            pass  # run without xformers
        depth_model = depth_model.to(config["device"])
        depth_model.unet.eval()

    elif config["depth_model"] == "depth_anything":
        model_configs = {
            "vits": {
                "encoder": "vits",
                "features": 64,
                "out_channels": [48, 96, 192, 384],
            },
            "vitb": {
                "encoder": "vitb",
                "features": 128,
                "out_channels": [96, 192, 384, 768],
            },
            "vitl": {
                "encoder": "vitl",
                "features": 256,
                "out_channels": [256, 512, 1024, 1024],
            },
            "vitg": {
                "encoder": "vitg",
                "features": 384,
                "out_channels": [1536, 1536, 1536, 1536],
            },
        }
        da_encoder = "vitl"
        da_type = "hypersim" if config["depth_model_indoor"] else "vkitti"
        da_depth = 20 if config["depth_model_indoor"] else 80
        depth_model = DepthAnythingV2(**model_configs[da_encoder], max_depth=da_depth)
        depth_model.load_state_dict(
            torch.load(
                f"/svl/u/zzli/projects/ckpts/depth_anything_v2_metric_{da_type}_{da_encoder}.pth",
                map_location="cpu",
            )
        )
        depth_model = depth_model.to(config["device"]).eval()

    else:
        raise NotImplementedError(
            f"Depth model {config['depth_model']} not implemented"
        )

    normal_estimator = MarigoldNormalsPipeline.from_pretrained(
        "prs-eth/marigold-normals-v0-1", torch_dtype=torch.bfloat16
    ).to(config["device"])

    mvdiffusion = DiffusionPipeline.from_pretrained(
        "sudo-ai/zero123plus-v1.2",
        custom_pipeline="zero123plus",  # custom_pipeline="zero123plus",
        torch_dtype=torch.float16,
    ).to(config["device"])
    mvdiffusion.scheduler = EulerAncestralDiscreteScheduler.from_config(
        mvdiffusion.scheduler.config, timestep_spacing="trailing"
    )
    # load InstantMesh finetuned white-background UNet
    print("Loading custom white-background unet ...")
    unet_ckpt_path = hf_hub_download(
        repo_id="TencentARC/InstantMesh",
        filename="diffusion_pytorch_model.bin",
        repo_type="model",
    )
    state_dict = torch.load(unet_ckpt_path, map_location="cpu")
    mvdiffusion.unet.load_state_dict(state_dict, strict=True)

    # mvdiffusion = None

    # sam_model = sam_model_registry['vit_l'](checkpoint="/viscam/projects/wonder_dy/zzli/ckpts/sam_vit_l_0b3195.pth")
    # _ = sam_model.to(device=config["device"])
    # output_mode = "binary_mask"
    # amg_kwargs = sam_get_amg_kwargs()
    # sam_generator = SamPredictor(sam_model)

    print(
        "###### ------------------ Keyframe (the major part of point clouds) generation ------------------ ######"
    )
    kf_gen = KeyframeGen(
        config=config,
        inpainter_pipeline=inpainter_pipeline,
        mask_generator=mask_generator,
        depth_model=depth_model,
        segment_model=segment_model,
        segment_processor=segment_processor,
        normal_estimator=normal_estimator,
        rotation_path=rotation_path,
        inpainting_resolution=config["inpainting_resolution_gen"],
        mvdiffusion=mvdiffusion,
        sam_model=None,
    ).to(config["device"])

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

    start_keyframe = Image.open(yaml_data["image_filepath"]).convert("RGB")
    start_keyframe = crop_to_square(start_keyframe)
    start_keyframe = start_keyframe.resize((512, 512))
    kf_gen.image_latest = ToTensor()(start_keyframe).unsqueeze(0).to(config["device"])

    syncdiffusion_model = SyncDiffusion(config['device'], sd_version='2.0-inpaint')
    # syncdiffusion_model = None

    # always check if sky image and sky pointcloud are existed or not, if not then generate
    example_name = config["example_name"]

    '''
    if exist an in-painted image, use that for sky mask for sky generation, should generally be better
    if the objects occluded the sky, we should use the in-painted image for sky mask
    if the objects occluded other layers, the in-painted image doesn't effect the sky mask
    '''
    if os.path.exists(f"./tmp/{example_name}_base_layer.png"):
        for_sky_image = Image.open(f"./tmp/{example_name}_base_layer.png").convert("RGB")
        for_sky_image = crop_to_square(for_sky_image)
        for_sky_image = for_sky_image.resize((512, 512))
        for_sky_image = ToTensor()(for_sky_image).unsqueeze(0).to(config["device"])
        sky_mask = kf_gen.generate_sky_mask(input_image = for_sky_image).float()
    else:
        sky_mask = kf_gen.generate_sky_mask().float()
        for_sky_image = kf_gen.image_latest

    if not os.path.exists(f"./sky_image/{example_name}/sky_0.png"):
        config["gen_sky_image"] = True
    else:
        config["gen_sky_image"] = False
    
    if not os.path.exists(f"./sky_image/{example_name}/finished_3dgs_sky_tanh.ply"):
        config["gen_sky"] = True
    else:
        config["gen_sky"] = False

    kf_gen.generate_sky_pointcloud( # the image is actually not used here, just the sky_mask
        syncdiffusion_model,
        image=for_sky_image,
        mask=sky_mask,
        gen_sky=config["gen_sky_image"],
        style=style_prompt,
    )

    kf_gen.recompose_image_latest_and_set_current_pc()

    pt_gen = TextpromptGen(kf_gen.run_dir, isinstance(control_text, list))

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

    kf_gen.increment_kf_idx()
    ###### ------------------ Main loop ------------------ ######

    sky_example = config["example_name"]
    config["gen_sky"] = True
    if config["gen_sky"]:
        traindatas = kf_gen.convert_to_3dgs_traindata(
            xyz_scale=xyz_scale, remove_threshold=None, use_no_loss_mask=False
        )
        if config["gen_layer"]:
            traindata, traindata_sky, traindata_layer = traindatas
        else:
            traindata, traindata_sky = traindatas
        gaussians = GaussianModel(sh_degree=0, floater_dist2_threshold=9e9)
        opt = GSParams()
        opt.max_screen_size = (
            100  # Sky is supposed to be big; set a high max screen size
        )
        opt.scene_extent = 1.5  # Sky is supposed to be big; set a high scene extent
        opt.densify_from_iter = 200  # Need to do some densify
        opt.prune_from_iter = 200  # Don't prune for sky because sky 3DGS are supposed to be big; prevent it by setting a high prune iter
        opt.densify_grad_threshold = (
            1.0  # Do not need to densify; Set a high threshold to prevent densifying
        )
        opt.iterations = 399  # More iterations than 100 needed for sky
        scene = Scene(traindata_sky, gaussians, opt, is_sky=True)
        dt_string = datetime.now().strftime("%d-%m_%H-%M-%S")
        save_dir = Path(config["runs_dir"]) / f"{dt_string}_gaussian_scene_sky"
        train_gaussian(gaussians, scene, opt, save_dir, initialize_scaling=False)
        gaussians.save_ply_with_filter(
            f"sky_image/{sky_example}/finished_3dgs_sky_tanh.ply"
        )
    else:
        gaussians = GaussianModel(sh_degree=0)
        gaussians.load_ply_with_filter(
            f"sky_image/{sky_example}/finished_3dgs_sky_tanh.ply"
        )  # pure sky

    gaussians.visibility_filter_all = torch.zeros(
        gaussians.get_xyz_all.shape[0], dtype=torch.bool, device="cuda"
    )
    gaussians.is_sky_filter = torch.ones(
        gaussians.get_xyz_all.shape[0], dtype=torch.bool, device="cuda"
    )
    opt = GSParams()

    particle_num_sky = gaussians.get_xyz_all.shape[0]
    particle_num_base = 0
    particle_num_object = 0

    ### First scene 3DGS
    if config["gen_layer"]:
        # traindata, traindata_layer = kf_gen.convert_to_3dgs_traindata_latest_layer(xyz_scale=xyz_scale)
        traindata_list, traindata_layer = (
            kf_gen.convert_to_3dgs_traindata_list_latest_layer(xyz_scale=xyz_scale)
        )
        if traindata_layer['pcd_points'].shape[1] > 0:  # [3, N]
            # some scenes, there are no points of base_layer
            gaussians = GaussianModel(sh_degree=0, previous_gaussian=gaussians)
            scene = Scene(traindata_layer, gaussians, opt)
            dt_string = datetime.now().strftime("%d-%m_%H-%M-%S")
            save_dir = Path(config["runs_dir"]) / f"{dt_string}_gaussian_scene_layer{0:02d}"
            train_gaussian(gaussians, scene, opt, save_dir)  # Base layer training
            particle_num_base = gaussians.get_xyz_all.shape[0] - particle_num_sky
    else:
        traindata = kf_gen.convert_to_3dgs_traindata_latest(
            xyz_scale=xyz_scale, use_no_loss_mask=False
        )

    gaussians = GaussianModel(sh_degree=0, previous_gaussian=gaussians)
    i = 0
    config["boundary_rules"] = {"y_min": traindata_layer["ground_value"]}

    total_object_pts_num = 0
    object_pts_num_list = []
    gt_masks = []
    faces = []
    object_meshes_paths = []
    object_meshes_translations = []

    for train_data in traindata_list:
        no_loss_mask = train_data["frames"][0]["no_loss_mask"]
        gt_mask = 1.0 - no_loss_mask
        gt_mask = gt_mask.cuda()
        gt_masks.append(gt_mask)

        scene = Scene(train_data, gaussians, opt, is_obj=True)
        dt_string = datetime.now().strftime("%d-%m_%H-%M-%S")
        save_dir = Path(config["runs_dir"]) / f"{dt_string}_gaussian_scene{i:02d}"
        train_gaussian(
            gaussians, scene, opt, save_dir, initialize_scaling=False, obj=True
        )

        object_pts_num = (
            gaussians._tmp_get_xyz_all_separate()[0].shape[0] - total_object_pts_num
        )
        total_object_pts_num += object_pts_num
        object_pts_num_list.append(object_pts_num)
        faces.append(train_data["faces"])
        object_meshes_paths.append(train_data["mesh_path"])
        object_meshes_translations.append(train_data["mesh_translation"])
        print(f"Object points number: {object_pts_num}")

    # dt_string = datetime.now().strftime("%d-%m_%H-%M-%S")
    # i = 0
    # save_dir = Path(config['runs_dir']) / f"{dt_string}_gaussian_scene{i:02d}"

    # # here train the boat gaussian
    # train_gaussian(gaussians, scene, opt, save_dir, debug=True)

    tdgs_cam = convert_pt3d_cam_to_3dgs_cam(
        kf_gen.get_camera_at_origin(), xyz_scale=xyz_scale
    )
    gaussians.set_inscreen_points_to_visible(tdgs_cam)

    particle_num_object = gaussians.get_xyz_all.shape[0] - particle_num_sky - particle_num_base

    # here the boat gaussians are ready
    if sim is None:
        xyz_obj, xyz_env = (
            gaussians._tmp_get_xyz_all_separate()
        )  # here xyz is boat, xyz_prev is all other
        scaling_obj, scaling_env = gaussians._tmp_get_scaling_all_separate()
        rotation_obj, rotation_env = gaussians._tmp_get_rotation_all_separate()
        opacity_obj, opacity_env = gaussians._tmp_get_opacity_all_separate()
        features_dc_obj, features_dc_env = gaussians._tmp_get_features_dc_all_separate()

        xyz_max_obj = xyz_obj.max(dim=0)[0]
        xyz_min_obj = xyz_obj.min(dim=0)[0]
        y_mean = ((xyz_max_obj[1] + xyz_min_obj[1]) / 2).item()
        z_mean = ((xyz_max_obj[2] + xyz_min_obj[2]) / 2).item()
        x_mean = ((xyz_max_obj[0] + xyz_min_obj[0]) / 2).item()
        x_left_point = x_mean + (xyz_max_obj[0] - x_mean).item() * 5.0
        x_right_point = x_mean + (xyz_min_obj[0] - x_mean).item() * 5.0
        print(f"x_left_point: {x_left_point}, x_right_point: {x_right_point}")
        print(f"y_mean: {y_mean}, z_mean: {z_mean}")
        config['side_cam_x'] = x_left_point
        config['side_cam_y'] = y_mean
        config['side_cam_z'] = z_mean

        object_infos = []
        total_object_pts_num = 0
        for iid in range(len(object_pts_num_list)):
            object_infos.append(
                {
                    "xyz": xyz_obj.data.requires_grad_(False)[
                        total_object_pts_num : total_object_pts_num
                        + object_pts_num_list[iid]
                    ],
                    "rotation": rotation_obj.data.requires_grad_(False)[
                        total_object_pts_num : total_object_pts_num
                        + object_pts_num_list[iid]
                    ],
                    "scaling": scaling_obj.data.requires_grad_(False)[
                        total_object_pts_num : total_object_pts_num
                        + object_pts_num_list[iid]
                    ],
                    "features_dc": features_dc_obj.data.requires_grad_(False)[
                        total_object_pts_num : total_object_pts_num
                        + object_pts_num_list[iid]
                    ],
                    "opacity": opacity_obj.data.requires_grad_(False)[
                        total_object_pts_num : total_object_pts_num
                        + object_pts_num_list[iid]
                    ],
                    "faces": faces[iid],
                    'mesh_path': object_meshes_paths[iid],
                    'translation': object_meshes_translations[iid],
                }
            )
            total_object_pts_num += object_pts_num_list[iid]

        # duplicate the object info for the second object
        # object_infos.append({
        #     'xyz': xyz_obj.data.requires_grad_(False) + torch.tensor([-0.4, 0., 0], device=config['device']),
        #     'rotation': rotation_obj.data.requires_grad_(False),
        #     'scaling': scaling_obj.data.requires_grad_(False),
        #     'features_dc': features_dc_obj.data.requires_grad_(False),
        #     'opacity': opacity_obj.data.requires_grad_(False),
        # })

        simulation_steps = config["simulation_steps"]
        dt = config["dt"]
        video_gen_fps = 8
        video_gen_dt = 1 / video_gen_fps
        num_dt = int(video_gen_dt / dt)
        simulation_steps = num_dt * simulation_steps

        if simulation_steps < 1500:
            simulation_steps = 1500
        simulation_steps = 1000

        save_dir_sim = kf_gen.run_dir / "simulation"
        save_dir_sim.mkdir(parents=True, exist_ok=True)

        # setup simulation
        sim = DiffSim(
            config=config,
            obj_gaussians=object_infos,
            env_gaussians={
                "xyz": xyz_env.data.requires_grad_(False),
                "rotation": rotation_env.data.requires_grad_(False),
                "scaling": scaling_env.data.requires_grad_(False),
                "features_dc": features_dc_env.data.requires_grad_(False),
                "opacity": opacity_env.data.requires_grad_(False),
            },
            delta_time=dt,
            save_dir=save_dir_sim,
        )

        print("SAVING 3D RESULTS")
        save_dir_3d = kf_gen.run_dir / "3d_results"
        save_dir_3d.mkdir(parents=True, exist_ok=True)

        input_view_R = tdgs_cam.R.reshape(-1).tolist()
        input_view_T = tdgs_cam.T.reshape(-1).tolist()
        bbox_min = sim.obj_valid_min.reshape(-1).tolist()
        bbox_max = sim.obj_valid_max.reshape(-1).tolist()
        save_info = {
            "particle_num_object": particle_num_object,
            "particle_num_base": particle_num_base,
            "particle_num_sky": particle_num_sky,
            "width": 512,
            "height": 512,
            "position": input_view_T,
            "rotation": input_view_R,
            "fy": tdgs_cam.focal_y,
            "fx": tdgs_cam.focal_x,
            "bbox_min": bbox_min,
            "bbox_max": bbox_max,
        }

        for tmp_id in range(len(object_pts_num_list)):
            save_info.update({f"obj_{tmp_id:04d}": object_pts_num_list[tmp_id]})
        
        gaussians.save_ply_for_3dgs((save_dir_3d / "gaussians.ply").as_posix())
        with open((save_dir_3d / "info.json").as_posix(), "w") as f:
            json.dump(save_info, f, indent=4)
        f.close()
        # train_simulation(sim, scene, save_dir_sim)

        simulation_efficient(sim, scene, save_dir_sim, config, gt_masks, object_pts_num_list, simulation_steps, video_gen_fps)

    def llm_prompt_generation(event):
        global scene_dict, style_prompt, pt_gen, change_scene_name_by_user, scene_name
        while True:
            event.wait()
            print("-- start llm...")
            scene_dict = pt_gen.wonder_next_scene(
                scene_name=scene_name,
                entities=scene_dict["entities"],
                style=style_prompt,
                background=scene_dict["background"],
                change_scene_name_by_user=change_scene_name_by_user,
            )
            change_scene_name_by_user = False
            print("-- llm done.")
            event.clear()

    if config["use_gpt"]:
        llm_event = threading.Event()
        llm_thread = threading.Thread(target=llm_prompt_generation, args=(llm_event,))
        llm_thread.daemon = True
        llm_thread.start()

    while True:
        inpainting_prompt = pt_gen.generate_prompt(
            style=style_prompt,
            entities=scene_dict["entities"],
            background=scene_dict["background"],
            scene_name=scene_dict["scene_name"],
        )
        scene_name = (
            scene_dict["scene_name"]
            if isinstance(scene_dict["scene_name"], str)
            else scene_dict["scene_name"][0]
        )
        i += 1

        socketio.emit("scene-prompt", scene_name, room=client_id)
        print("Waiting for scene gen signal...")
        socketio.emit(
            "server-state", "Waiting to generate new scenes...", room=client_id
        )

        while keep_rendering:
            time.sleep(0.1)

        socketio.emit("server-state", "Generating new scene...", room=client_id)

        # LLM prompt generation
        if config["use_gpt"]:
            llm_event.set()

        ###### ------------------ Keyframe (the major part of point clouds) generation ------------------ ######
        kf_gen.set_kf_param(
            inpainting_resolution=config["inpainting_resolution_gen"],
            inpainting_prompt=inpainting_prompt,
            adaptive_negative_prompt=adaptive_negative_prompt,
        )
        current_pt3d_cam = kf_gen.get_camera_by_js_view_matrix(
            view_matrix, xyz_scale=xyz_scale
        )
        tdgs_cam = convert_pt3d_cam_to_3dgs_cam(current_pt3d_cam, xyz_scale=xyz_scale)
        kf_gen.set_current_camera(current_pt3d_cam, archive_camera=True)

        with torch.no_grad():
            render_pkg = render(tdgs_cam, gaussians, opt, background)
            render_pkg_nosky = render(
                tdgs_cam, gaussians, opt, background, exclude_sky=True
            )
            # ToPILImage()(render_pkg_visible["render"]).save(kf_gen.run_dir / f'it{i:02d}_render_visible.png')

        side_sky_height = 128
        sky_cond_width = 20

        inpaint_mask_0p5_nosky = render_pkg_nosky["final_opacity"] < 0.6
        inpaint_mask_0p0_nosky = (
            render_pkg_nosky["final_opacity"] < 0.01
        )  # Should not have holes in existing regions
        inpaint_mask_0p5 = render_pkg["final_opacity"] < 0.6
        inpaint_mask_0p0 = (
            render_pkg["final_opacity"] < 0.01
        )  # Should not have holes in existing regions
        fg_mask_0p5_nosky = ~inpaint_mask_0p5_nosky.clone()
        foreground_cols = torch.sum(fg_mask_0p5_nosky == 1, dim=1) > 150  # [1, 512]
        foreground_cols_idx = torch.nonzero(foreground_cols, as_tuple=True)[1]

        mask_using_full_render = torch.zeros(1, 1, 512, 512).to(config["device"])
        if foreground_cols_idx.numel() > 0:
            min_index = foreground_cols_idx.min().item()
            max_index = foreground_cols_idx.max().item()
            mask_using_full_render[:, :, :, min_index : max_index + 1] = 1
        mask_using_full_render[:, :, :sky_cond_width, :] = 1
        mask_using_full_render[:, :, :side_sky_height, :sky_cond_width] = 1
        mask_using_full_render[:, :, :side_sky_height, -sky_cond_width:] = 1

        mask_using_nosky_render = 1 - mask_using_full_render

        outpaint_condition_image = (
            render_pkg_nosky["render"] * mask_using_nosky_render
            + render_pkg["render"] * mask_using_full_render
        )
        viz = outpaint_condition_image[0].permute(1, 2, 0).detach().cpu().numpy()
        viz = (viz * 255).astype(np.uint8)
        viz = viz[..., ::-1]
        latest_viz = viz
        fill_mask = (
            inpaint_mask_0p5_nosky * mask_using_nosky_render
            + inpaint_mask_0p5 * mask_using_full_render
        )
        outpaint_mask = (
            inpaint_mask_0p0_nosky * mask_using_nosky_render
            + inpaint_mask_0p0 * mask_using_full_render
        )
        outpaint_mask = dilation(outpaint_mask, kernel=torch.ones(7, 7).cuda())

        ToPILImage()(outpaint_mask[0]).save("tmp/outpaint_mask.png")
        ToPILImage()(fill_mask[0]).save("tmp/fill_mask.png")

        inpaint_output = kf_gen.inpaint(
            outpaint_condition_image,
            inpaint_mask=outpaint_mask,
            fill_mask=fill_mask,
            inpainting_prompt=inpainting_prompt,
            mask_strategy=np.max,
            diffusion_steps=50,
        )

        sem_seg = kf_gen.update_sky_mask()
        recomposed = soft_stitching(
            render_pkg["render"], kf_gen.image_latest, kf_gen.sky_mask_latest
        )  # Replace generated sky with rendered sky

        depth_should_be = render_pkg["median_depth"][0:1].unsqueeze(0) / xyz_scale
        mask_to_align_depth = (depth_should_be < 0.006 * 0.8) & (
            depth_should_be > 0.001
        )  # If opacity < 0.5, then median_depth = -1

        ground_mask = kf_gen.generate_ground_mask(sem_map=sem_seg)[None, None]
        depth_should_be_ground = kf_gen.compute_ground_depth(camera_height=0.0003)
        ground_outputable_mask = (depth_should_be_ground > 0.001) & (
            depth_should_be_ground < 0.006 * 0.8
        )

        joint_mask = mask_to_align_depth | (ground_mask & ground_outputable_mask)
        depth_should_be_joint = torch.where(
            mask_to_align_depth, depth_should_be, depth_should_be_ground
        )

        with torch.no_grad():
            depth_guide_joint, _ = kf_gen.get_depth(
                kf_gen.image_latest,
                target_depth=depth_should_be_joint,
                mask_align=joint_mask,
                archive_output=True,
                diffusion_steps=30,
                guidance_steps=8,
            )

        kf_gen.refine_disp_with_segments(
            no_refine_mask=ground_mask.squeeze().cpu().numpy()
        )

        kf_gen.image_latest = recomposed
        if config["gen_layer"]:
            kf_gen.generate_layer(pred_semantic_map=sem_seg)

            depth_should_be = kf_gen.depth_latest_init
            mask_to_align_depth = ~(kf_gen.mask_disocclusion.bool()) & (
                depth_should_be < 0.006 * 0.8
            )
            mask_to_farther_depth = kf_gen.mask_disocclusion.bool() & (
                depth_should_be < 0.006 * 0.8
            )
            with torch.no_grad():
                kf_gen.depth, kf_gen.disparity = kf_gen.get_depth(
                    kf_gen.image_latest,
                    archive_output=True,
                    target_depth=depth_should_be,
                    mask_align=mask_to_align_depth,
                    mask_farther=mask_to_farther_depth,
                    diffusion_steps=20,
                    guidance_steps=6,
                )
            kf_gen.refine_disp_with_segments(
                no_refine_mask=ground_mask.squeeze().cpu().numpy(),
                existing_mask=~(kf_gen.mask_disocclusion)
                .bool()
                .squeeze()
                .cpu()
                .numpy(),
                existing_disp=kf_gen.disparity_latest_init.squeeze().cpu().numpy(),
            )
            wrong_depth_mask = kf_gen.depth_latest < kf_gen.depth_latest_init
            kf_gen.depth_latest[wrong_depth_mask] = (
                kf_gen.depth_latest_init[wrong_depth_mask] + 0.0001
            )
            kf_gen.depth_latest = (
                kf_gen.mask_disocclusion * kf_gen.depth_latest
                + (1 - kf_gen.mask_disocclusion) * kf_gen.depth_latest_init
            )
            kf_gen.update_sky_mask()
            valid_px_mask = outpaint_mask * (~kf_gen.sky_mask_latest)
            kf_gen.update_current_pc_by_kf(
                image=kf_gen.image_latest,
                depth=kf_gen.depth_latest,
                valid_mask=valid_px_mask,
            )  # Base only
            kf_gen.update_current_pc_by_kf(
                image=kf_gen.image_latest_init,
                depth=kf_gen.depth_latest_init,
                valid_mask=kf_gen.mask_disocclusion * outpaint_mask,
                gen_layer=True,
            )  # Object layer
        else:
            valid_px_mask = outpaint_mask * (~kf_gen.sky_mask_latest)
            kf_gen.update_current_pc_by_kf(
                image=kf_gen.image_latest,
                depth=kf_gen.depth_latest,
                valid_mask=valid_px_mask,
            )
        kf_gen.archive_latest()

        if config["gen_layer"]:
            traindata, traindata_layer = kf_gen.convert_to_3dgs_traindata_latest_layer(
                xyz_scale=xyz_scale
            )
            gaussians = GaussianModel(sh_degree=0, previous_gaussian=gaussians)
            scene = Scene(traindata_layer, gaussians, opt)
            dt_string = datetime.now().strftime("%d-%m_%H-%M-%S")
            save_dir = (
                Path(config["runs_dir"]) / f"{dt_string}_gaussian_scene_layer{i+1:02d}"
            )
            train_gaussian(gaussians, scene, opt, save_dir)  # Base layer training
        else:
            traindata = kf_gen.convert_to_3dgs_traindata_latest(
                xyz_scale=xyz_scale, use_no_loss_mask=False
            )

        gaussians = GaussianModel(sh_degree=0, previous_gaussian=gaussians)
        scene = Scene(traindata, gaussians, opt)
        dt_string = datetime.now().strftime("%d-%m_%H-%M-%S")
        save_dir = Path(config["runs_dir"]) / f"{dt_string}_gaussian_scene{i+1:02d}"
        train_gaussian(gaussians, scene, opt, save_dir)
        gaussians.set_inscreen_points_to_visible(tdgs_cam)

        kf_gen.increment_kf_idx()
        keep_rendering = True
        # empty_cache()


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


def train_gaussian(
    gaussians: GaussianModel,
    scene: Scene,
    opt: GSParams,
    save_dir: Path,
    initialize_scaling=True,
    obj=False,
):
    global latest_frame, iter_number, view_matrix, latest_viz, already_object_pts_num
    iterable_gauss = range(1, opt.iterations + 1)
    trainCameras = scene.getTrainCameras().copy()
    gaussians.compute_3D_filter(
        cameras=trainCameras, initialize_scaling=initialize_scaling
    )

    if obj:
        opt.densify_from_iter = opt.iterations + 10
        iterable_gauss = range(0, 1)  # TODO: debug how to use mask supervision

    for iteration in iterable_gauss:
        # Pick a random Camera
        viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        # import pdb; pdb.set_trace()
        # Render
        render_pkg = render(viewpoint_cam, gaussians, opt, background)
        image, viewspace_point_tensor, visibility_filter, radii = (
            render_pkg["render"],
            render_pkg["viewspace_points"],
            render_pkg["visibility_filter"],
            render_pkg["radii"],
        )

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()

        # if iteration % 1000 == 0 or iteration == opt.iterations:
        #     ToPILImage()(image).save(save_dir / f'it{iteration:04d}_rendered.png')
        #     ToPILImage()(gt_image).save(save_dir / f'it{iteration:04d}_gt.png')

        if obj:
            no_loss_mask = scene.traindata["frames"][0]["no_loss_mask"]
            # no_loss_mask = None
            gt_mask = 1.0 - no_loss_mask
            gt_mask = gt_mask.cuda()

            n_trainable = scene.traindata["pcd_points"].shape[0]
            n_all = viewspace_point_tensor.shape[0]
            foreground_mask = torch.zeros(n_all).to(config["device"])
            foreground_mask[
                already_object_pts_num : (already_object_pts_num + n_trainable)
            ] = 1
            foreground_mask = foreground_mask.bool()

            render_foreground_pkg = render(
                viewpoint_cam, gaussians, opt, background, render_mask=foreground_mask
            )
            output_mask = render_foreground_pkg["final_opacity"]

            loss = ((output_mask - gt_mask) ** 2).mean()
        else:
            no_loss_mask = None

            Ll1 = l1_loss(image, gt_image, no_loss_mask=no_loss_mask)

            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (
                1.0 - ssim(image, gt_image, no_loss_mask=no_loss_mask)
            )
        if iteration == opt.iterations:
            # if iteration % 5 == 0 or iteration == 1:
            time.sleep(0.1)
            print(f"Iteration {iteration}, Loss: {loss.item()}")
            with torch.no_grad():
                tdgs_cam = convert_pt3d_cam_to_3dgs_cam(
                    kf_gen.get_camera_by_js_view_matrix(
                        view_matrix, xyz_scale=xyz_scale
                    ),
                    xyz_scale=xyz_scale,
                )
                render_pkg = render(tdgs_cam, gaussians, opt, background)
                image = render_pkg["render"]
                # rendered_normal = render_pkg['render_normal']
                # rendered_normal_map = rendered_normal/2-0.5
            rendered_image = image.permute(1, 2, 0).detach().cpu().numpy()
            rendered_image = (rendered_image * 255).astype(np.uint8)
            rendered_image = rendered_image[..., ::-1]
            latest_frame = rendered_image
        loss.backward()
        if iteration == opt.iterations:
            print(f"Final loss: {loss.item()}")

        if not obj:
            # Use variables that related to the trainable GS
            n_trainable = gaussians.get_xyz.shape[0]
            viewspace_point_tensor_grad, visibility_filter, radii = (
                viewspace_point_tensor.grad[:n_trainable],
                visibility_filter[:n_trainable],
                radii[:n_trainable],
            )

            with torch.no_grad():
                # Densification
                if iteration < opt.densify_until_iter:
                    # Keep track of max radii in image-space for pruning
                    gaussians.max_radii2D[visibility_filter] = torch.max(
                        gaussians.max_radii2D[visibility_filter],
                        radii[visibility_filter],
                    )
                    gaussians.add_densification_stats(
                        viewspace_point_tensor_grad, visibility_filter
                    )

                    if (
                        iteration >= opt.densify_from_iter
                        and iteration % opt.densification_interval == 0
                    ):
                        max_screen_size = (
                            opt.max_screen_size
                            if iteration >= opt.prune_from_iter
                            else None
                        )
                        camera_height = 0.0003 * xyz_scale
                        scene_extent = (
                            camera_height * 2
                            if opt.scene_extent is None
                            else opt.scene_extent
                        )
                        opacity_lowest = 0.05
                        gaussians.densify_and_prune(
                            opt.densify_grad_threshold,
                            opacity_lowest,
                            scene_extent,
                            max_screen_size,
                        )
                        gaussians.compute_3D_filter(cameras=trainCameras)

                    # if (iteration % opt.opacity_reset_interval == 0
                    #     or (opt.white_background and iteration == opt.densify_from_iter)
                    # ):
                    #     gaussians.reset_opacity()

                # if iteration % 100 == 0 and iteration > opt.densify_until_iter:
                #     if iteration < opt.iterations - 100:
                #         # don't update in the end of training
                #         gaussians.compute_3D_filter(cameras=trainCameras)

        else:
            if iteration >= 80 and iteration % 100 == 0:
                opacity_lowest = 0.05
                prune_mask = (gaussians.get_opacity < opacity_lowest).squeeze()
                gaussians.prune_points(prune_mask)
                gaussians.compute_3D_filter(cameras=trainCameras)
            pass
        # Optimizer step
        if iteration < opt.iterations:
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)

    if obj:
        already_object_pts_num += n_trainable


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
    render_thread = threading.Thread(target=render_current_scene)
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