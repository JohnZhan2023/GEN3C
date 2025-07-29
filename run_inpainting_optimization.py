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

from pytorch3d.renderer import PerspectiveCameras

from gaussian_renderer import render, render_w_shit, render_w_shit_flow, render_w_shit_da, render_dynamic, render_dynamic_4d_single_frame
from scene.gaussian_model_4d import GaussianModel
from utils.loss import l1_loss, ssim
from util.utils import load_example_yaml, convert_pt3d_cam_to_3dgs_cam
import time
import cv2
import warnings
from utils.Scene_3d import Scene_3d
from toolkit.render import render_gs
import sys
sys.path.append("segment_anything")
from sam2.build_sam import build_sam2_video_predictor
from seg_video import load_video, generate_masks, save_results
from toolkit.imaging import process_mask_dict, save_mask_comparison 
from toolkit.flow_visualization import process_image_sequence

# 添加inpainting相关的导入
from diffusers import FluxFillPipeline
from diffusers.utils import load_image

warnings.filterwarnings("ignore")

background_color=[209/255.0, 173/255.0, 124/255.0]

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
    
    # 创建绿色覆盖层
    green_overlay = np.zeros_like(render_image)
    green_overlay[:, :, 1] = 255  # 绿色通道设为255
    
    # 应用mask到绿色覆盖层
    mask_3d = np.stack([mask_tensor, mask_tensor, mask_tensor], axis=2)
    green_overlay = green_overlay * mask_3d
    
    # 混合原图和绿色覆盖层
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

    ###### ------------------ Path loading ------------------ ######
    video_path = args.video_path
    work_dir = args.work_dir
    masks_dicts = []
    sam2_predictor = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml", "segment_anything/checkpoints/sam2.1_hiera_large.pt")
    for camera_id in args.camera_list:
        video_dir = os.path.join(video_path, f"render_video_{camera_id}_flow/sdedit_{args.sdedit_strength:.3f}/without_mask")
        masks_dict = generate_masks(video_dir+"/output.mp4", sam2_predictor)
        # original_mask = masks_dict[0].copy()
        # save_mask_comparison(original_mask, masks_dict[0], "comparison.png")
        masks_dicts.append(masks_dict)
    
    gaussians = GaussianModel(sh_degree=0)
    gaussians.load_from_work_dir(work_dir)

    T = 49  # 总帧数
    frames_all = []
    # 加载视频帧
    for camera_id in args.camera_list:
        video_dir = os.path.join(video_path, f"render_video_{camera_id}_flow/sdedit_{args.sdedit_strength:.3f}/without_mask/output")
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

    

    # get the first frame of the first camera
    first_frame = frames_all[0][0]
    #get the mask of the first frame
    mask = masks_dicts[0][0]

    # dilate the mask
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
    
    #put the mask to the first frame
    first_frame = first_frame
    
    # 加载Flux Fill pipeline
    print("正在加载Flux Fill模型...")
    
    # 使用Flux Fill作为基础模型
    base_model_id = "black-forest-labs/FLUX.1-Fill-dev"
    print(f"加载基础模型: {base_model_id}")
    
    inpainter_pipeline = FluxFillPipeline.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16
    ).to("cuda")
    
    # 加载Object Removal LoRA
    print("正在加载Object Removal LoRA...")

    lora_path = "lrzjason/ObjectRemovalFluxFill"
    inpainter_pipeline.load_lora_weights(lora_path, weight_name="removal_timestep_alpha-2-1740.safetensors")
    print("Object Removal LoRA加载完成")

    
    print("Flux Fill模型加载完成")
    print("使用Flux Fill - 专门用于图像填充的模型")
    print("该模型针对图像修复和物体移除任务进行了优化")


    # 使用inpainting模型进行补全
    print("开始进行inpainting补全...")
    
    # 准备输入图像和mask
    # 将first_frame转换为PIL图像
    first_frame_pil = Image.fromarray((first_frame.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
    
    # 准备mask图像 - 确保mask格式正确
    # mask应该是白色区域表示要移除的部分
    mask_pil = Image.fromarray(mask.astype(np.uint8))
    
    
    # 打印mask信息
    mask_array = np.array(mask)
    print(f"Mask信息:")
    print(f"  - Mask尺寸: {mask_array.shape}")
    print(f"  - Mask值范围: {mask_array.min()} - {mask_array.max()}")
    print(f"  - Mask中非零像素数量: {np.count_nonzero(mask_array)}")
    print(f"  - Mask覆盖率: {np.count_nonzero(mask_array) / mask_array.size:.2%}")
    
    # 使用单一策略进行inpainting
    print("开始进行inpainting补全...")
    print("使用空prompt，让模型完全基于周围环境")
    print("Guidance scale: 100")
    print("Steps: 50")

    with torch.no_grad():
        # 设置随机种子以确保可重复性
        generator = torch.Generator("cpu").manual_seed(42)
        
        inpainted_result = inpainter_pipeline(
            prompt="nothing, background",  # 空prompt，让模型完全基于周围环境
            image=first_frame_pil,
            mask_image=mask_pil,
            height=704,
            width=1280,
            guidance_scale=100,
            num_inference_steps=50,
            max_sequence_length=512,
            generator=generator
        ).images[0]
    
    # 保存inpainting结果
    inpainted_result.save(os.path.join(args.output_dir, "inpainted_result.png"))
    print(f"inpainting结果已保存到: {os.path.join(args.output_dir, 'inpainted_result.png')}")
    
    # 将结果转换回tensor格式
    inpainted_tensor = torch.from_numpy(np.array(inpainted_result)).permute(2, 0, 1).float() / 255.0
            
    
    exit()
    
    # 更新first_frame为inpainting后的结果
    first_frame = inpainted_tensor.to("cuda")

    optimize_iterations = args.optimize_iterations

    # 设置输出目录
    output_dir = args.output_dir
    gaussians_dir = os.path.join(output_dir, "gaussians")  # 高斯数据保存目录
    images_dir = os.path.join(output_dir, "images")  # 添加图像保存目录
    render_dir = os.path.join(output_dir, "optimization_render")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(gaussians_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)  # 创建图像保存目录

    ###### ------------------ Load Scene ------------------ ######
    scene_3d = Scene_3d(work_dir)

    scene_3d.load_camera_params(args.camera_list)


    # training bg
    gaussians.training_bg_setup(T)



def render_final_result(scene_3d, gaussians, output_dir, iter_idx, fix_camera=None, is_bg=False):
    T = 49
    # camera_list = [0, 10, 65, 108, 45]
    # camera_list = scene_3d.camera_list
    # scene_3d.load_camera_params(camera_list)
    img_dir = os.path.join(output_dir, f"render_video_{iter_idx:04d}_{fix_camera:04d}")
    os.makedirs(img_dir, exist_ok=True)

    for tid in range(T):
        if fix_camera is not None:
            cam = scene_3d.get_camera_by_id(fix_camera)  # 使用对应帧的相机
        else:
            cam = scene_3d.get_camera_by_id(tid)  # 使用对应帧的相机

        if not is_bg:
            means = gaussians.get_xyz(tid)
            means_bg = gaussians.get_xyz_bg()
            means = torch.cat([means_bg, means], dim=0)
            quats = gaussians.get_rotation_all(tid)
            scales = gaussians.get_scaling_all(tid)
            opacities = gaussians.get_opacity_all(tid)
            colors = gaussians.get_features_all(tid)
        else:
            means = gaussians.get_xyz_bg()
            quats = gaussians.get_rotation_bg()
            scales = gaussians.get_scaling_bg()
            opacities = gaussians.get_opacity_bg()
            colors = gaussians.get_features_bg()
        # means = gaussians.get_xyz(tid)
        # quats = gaussians.get_rotation(tid)
        # scales = gaussians.get_scaling(tid)
        # opacities = gaussians.get_opacity(tid)
        # colors = gaussians.get_features(tid)
        
        # 修改这里：调整维度顺序
        render_image, render_alpha = render_gs(cam, means, quats, scales, opacities, colors, background_color)  # [1, H, W, 3]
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
    imageio.mimsave(os.path.join(output_dir, f"render_video_{iter_idx:04d}_{fix_camera}.mp4"), images, fps=24)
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

def render_dynamic_scene():
    global latest_frame, client_id, iter_number, latest_viz, kf_gen, gaussians, opt, background, view_matrix_wonder
    global movement, exist_obj_names
    try:
        i_frame = 0
        n_frames = 50

        while True:
            time.sleep(0.1)
            try:
                with torch.no_grad():
                    cam = scene_3d.get_camera_by_id(0)
                    means = gaussians.get_xyz_at_frame(i_frame)
                    means_bg = gaussians.get_xyz_bg()
                    means = torch.cat([means_bg, means], dim=0)
                    quats = gaussians.get_rotation_all()
                    scales = gaussians.get_scaling_all()
                    opacities = gaussians.get_opacity_all()
                    colors = gaussians.get_features_all()

                rendered_image = render_gs(cam, means, quats, scales, opacities, colors)[..., :3].squeeze(0).permute(2, 0, 1)
                rendered_image = (rendered_image.detach().cpu().permute(1, 2, 0) * 255).astype(np.uint8)
                latest_frame = rendered_image

            except Exception as e:
                print(f"Error in render loop: {str(e)}")
                import traceback
                traceback.print_exc()
                time.sleep(1)  # 出错后等待一秒再继续
            
            if latest_frame is not None and client_id is not None:
                try:
                    image_bytes = cv2.imencode(".jpg", latest_frame)[1].tobytes()
                    socketio.emit("frame", image_bytes, room=client_id)
                    socketio.emit("iter-number", f"Iter: {iter_number}", room=client_id)
                except Exception as e:
                    print(f"Error sending frame to client: {str(e)}")

            if latest_viz is not None and client_id is not None:
                try:
                    image_bytes = cv2.imencode(".jpg", latest_viz)[1].tobytes()
                    socketio.emit("viz", image_bytes, room=client_id)
                except Exception as e:
                    print(f"Error sending viz to client: {str(e)}")

            i_frame = (i_frame + 1) % n_frames
    except Exception as e:
        print(f"Fatal error in render thread: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    parser = ArgumentParser()
    # parser.add_argument("--work_dir", type=str, default="3d_result/jam_4")
    # parser.add_argument("--video_path", type=str, default="3d_result/jam_4_flow/sdedit_0.850/without_mask")
    # parser.add_argument("--output_dir", type=str, default="3d_result/jam_4_optimize_3d")
    # parser.add_argument("--optimize_iterations", type=int, default=501)
    parser.add_argument("--config", type=str, required=False,
                      help='Path to config file')
    args = parser.parse_args()
    if args.config is not None:
        with open(args.config, 'r') as f:
            import yaml
            config = yaml.safe_load(f)
        args.work_dir = config["work_dir"]
        args.video_path = config["optimization_config"]["video_with_flow"]
        args.output_dir = config["work_dir"]
        args.optimize_iterations = config["optimization_config"]["num_inference_steps"]
        args.camera_list = config["optimization_config"]["camera_list"][:1]
        args.sdedit_strength = config["optimization_config"]["sdedit_strength"]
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
