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

from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor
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


def run():
    global client_id, view_matrix, scene_name, latest_frame, keep_rendering, kf_gen, latest_viz, gaussians, opt, background, scene_dict, style_prompt, pt_gen, change_scene_name_by_user
    global sim, movement, exist_obj_names

    ###### ------------------ Path loading ------------------ ######
    video_path = "3d_result/jam_4_flow/sdedit_0.850/without_mask"
    work_dir = "3d_result/jam_4"
    
    gaussians = GaussianModel(sh_degree=0)
    gaussians.load_from_work_dir(work_dir)

    T = 49  # 总帧数

    # 加载视频帧
    frames = sorted(os.listdir(os.path.join(video_path, "frames")))
    frames = [os.path.join(video_path, "frames", frame) for frame in frames]
    frames_this_traj = []
    for frame in frames:
        # 加载图像并转换为RGB
        img = Image.open(frame).convert('RGB')
        
        # 原始尺寸是720x480
        # 创建新的720x720黑色图像
        new_img = Image.new('RGB', (720, 480), (0, 0, 0))
        new_img.paste(img, (0, 0))
        
        # 调整大小为512x512
        resized_img = np.array(new_img)
        
        frame_image = torch.Tensor(resized_img).permute(2, 0, 1)
        frame_image = frame_image / 255.0
        frames_this_traj.append(frame_image)

    optimize_iterations = 100
    gaussians.training_4d_setup(T)

    # 设置输出目录
    output_base_dir = './3d_result/'
    output_name = 'jam_4_optimize_3d'
    output_dir = os.path.join(output_base_dir, output_name)
    gaussians_dir = os.path.join(output_dir, "gaussians")  # 高斯数据保存目录
    images_dir = os.path.join(output_dir, "images")  # 添加图像保存目录

    if os.path.exists(output_dir):
        import shutil
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(gaussians_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)  # 创建图像保存目录

    ###### ------------------ Load Scene ------------------ ######
    scene_3d = Scene_3d("3d_result/jam_4")
    camera_id = [i for i in range(T)]
    scene_3d.load_camera_params(camera_id)

    ###### ------------------ Optimize ------------------ ######
    for iter_idx in tqdm(range(optimize_iterations)):
        # 不再需要在这里重置统计信息，因为每个帧都有自己的统计信息
        # 统计信息的重置已经移到densify_and_prune函数中

        for tid in range(T):
            # 使用与render_dynamic_scene相同的相机设置方式
            cam = scene_3d.get_camera_by_id(0)
            means = gaussians.get_xyz_at_frame(tid)
            means_bg = gaussians.get_xyz_bg()
            means = torch.cat([means_bg, means], dim=0)
            quats = gaussians.get_rotation_all(tid)
            scales = gaussians.get_scaling_all(tid)
            opacities = gaussians.get_opacity_all(tid)
            colors = gaussians.get_features_all(tid)

            render_image = render_gs(cam, means, quats, scales, opacities, colors)[..., :3].squeeze(0).permute(2, 0, 1)
            gt_image = frames_this_traj[tid].cuda()
            
            # 只在tid=40时保存图像
            if tid == 40:
                # 将tensor转换为numpy数组并调整到0-255范围
                render_np = (render_image.detach().cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                gt_np = (gt_image.detach().cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                
                # 创建对比图
                plt.figure(figsize=(12, 6))
                
                # 渲染图像
                plt.subplot(1, 2, 1)
                plt.imshow(render_np)
                plt.title('Rendered Image')
                plt.axis('off')
                
                # GT图像
                plt.subplot(1, 2, 2)
                plt.imshow(gt_np)
                plt.title('Ground Truth')
                plt.axis('off')
                
                # 添加总标题，包含迭代次数
                plt.suptitle(f'Iteration {iter_idx}')
                
                # 保存对比图
                plt.savefig(os.path.join(images_dir, f"comparison_{iter_idx:04d}.png"), 
                           bbox_inches='tight', dpi=150)
                plt.close()
            
            # 计算损失
            l1_loss_val = l1_loss(render_image, gt_image)
            loss = l1_loss_val
            loss.backward()

            # 优化步骤
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)

            # 在每个时间帧的迭代次数达到一定值时执行densify_and_prune
            if iter_idx > 0 and iter_idx % 20 == 0:  # 每20次迭代执行一次
                # 计算当前时间帧的场景范围
                means = gaussians.get_xyz_at_frame(tid)
                scene_extent = torch.max(torch.abs(means)).item()
                
                # 执行densify_and_prune操作，注意传入当前的时间帧tid
                gaussians.densify_and_prune(
                    max_grad=0.0001,  # 降低梯度阈值，使更多点可以被选中
                    min_opacity=0.001,  # 降低不透明度阈值，使更多点可以被保留
                    extent=scene_extent,  # 场景范围
                    max_screen_size=4,  # 增加最大屏幕大小，使更容易触发分裂
                    t=tid  # 传入当前时间帧
                )

        if iter_idx % 30 == 0:
            render_final_result(scene_3d, gaussians, output_dir, iter_idx)

    # 优化结束后保存最终结果
    # final_gaussians_dir = os.path.join(output_dir, "final_gaussians")
    # os.makedirs(final_gaussians_dir, exist_ok=True)
    # gaussians.save_all_frames(final_gaussians_dir)

    ###### ------------------ render final result ------------------ ######

    print("Optimization completed and results saved.")

def render_final_result(scene_3d, gaussians, output_dir, iter_idx):
    T = 49
    camera_id = [i for i in range(T)]
    scene_3d.load_camera_params(camera_id)

    for tid in range(T):
        cam = scene_3d.get_camera_by_id(0)  # 使用对应帧的相机
        means = gaussians.get_xyz_at_frame(tid)
        means_bg = gaussians.get_xyz_bg()
        means = torch.cat([means_bg, means], dim=0)
        quats = gaussians.get_rotation_all(tid)
        scales = gaussians.get_scaling_all(tid)
        opacities = gaussians.get_opacity_all(tid)
        colors = gaussians.get_features_all(tid)
        
        # 修改这里：调整维度顺序
        render_image = render_gs(cam, means, quats, scales, opacities, colors)[..., :3]  # [1, H, W, 3]
        render_image = render_image.squeeze(0)  # [H, W, 3]
        render_image = render_image.detach().cpu().numpy()  # 转换为numpy数组
        render_image = (render_image * 255).astype(np.uint8)  # 转换到0-255范围
        
        # 确保图像维度是[H, W, 3]
        if render_image.shape[0] == 3:  # 如果维度是[3, H, W]
            render_image = render_image.transpose(1, 2, 0)
        
        # 保存为PNG图像
        imageio.imsave(os.path.join(output_dir, f"render_{iter_idx:04d}_{tid:04d}.png"), render_image)
    
    # 如果需要，可以把所有PNG合成为视频
    images = []
    for tid in range(T):
        img_path = os.path.join(output_dir, f"render_{iter_idx:04d}_{tid:04d}.png")
        images.append(imageio.imread(img_path))
        # rm the image
        os.remove(img_path)
    
    # 保存视频
    imageio.mimsave(os.path.join(output_dir, f"render_video_{iter_idx:04d}.mp4"), images, fps=24)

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
        run()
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
