from scene.gaussian_model_4d import GaussianModel
from utils.Scene_3d import Scene_3d
from toolkit.render import render_gs
import torch
import numpy as np
import imageio
import os
import argparse
import yaml
import rp
import video_models.noise_warp as nw
from video_models.cut_and_drag_inference_with_masked_sdedit import get_pipe, load_sample_cartridge, run_pipe
from toolkit.flow_visualization import process_image_sequence
from run_video_model_v2 import resize_flow

def retrieve_timesteps(sdedit_strength, num_inference_steps):
    num_train_timesteps = 1000
    start_step = sdedit_strength * num_train_timesteps
    step_ratio = start_step / num_inference_steps
    timesteps = np.round(np.arange(start_step, 0, -step_ratio)).astype(np.int64)
    timesteps -= 1
    timesteps = timesteps.tolist()
    return timesteps, step_ratio



def sdedit_video(config, sdedit_strength, sample_path, pipeline, prompt, all_images, image, output_mp4_path):
    
    num_inference_steps = config["side_view_config"]["num_inference_steps"]
    guidance_scale = config["side_view_config"]["guidance_scale"]
    noise_downtemp_interp = "nearest"
    degradation = 0.4
    mask_strength = -1
    crop_start = 0
    cartridge_kwargs = rp.broadcast_kwargs(
        rp.gather_vars(
            "sample_path", # done
            "degradation", # done
            "noise_downtemp_interp", # done
            "image", # done
            "prompt", # done
            "num_inference_steps", # done
            "guidance_scale", # done
            "sdedit_strength", # done
            "mask_strength", # done
            "crop_start", # done
            # "v2v_strength",
        )
    )
    cartridges = rp.load_files(lambda x:load_sample_cartridge(**x, model_name="I2V5B"), cartridge_kwargs, show_progress='eta:Loading Cartridges')
    pipe_out = run_pipe(
                pipe=pipeline,
                cartridge=cartridges[0],
                output_mp4_path=output_mp4_path,
            )
    

def warp_flow(video, output_path):
    crop_start = 0
    LATENT = 8
    FRAME = 1
    FLOW = 2 ** 2
    frame_flows = sorted([os.path.join(video, f) for f in os.listdir(video) if f.endswith('.npy')])
    frame_flows = [np.load(flow_file) for flow_file in frame_flows]
    for i in range(len(frame_flows)):
        frame_flows[i] = frame_flows[i] * 2 * 512 - 512
    
    print("Number of frames for optical flow:", len(frame_flows))
    print("Shape of each frame:", frame_flows[0].shape)

    frame_flows = frame_flows[0:48] # rp.resize_list(frame_flows, length=48)
    for i in range(len(frame_flows)):
        frame_flows[i] = resize_flow(frame_flows[i])
    for i in range(len(frame_flows)):
        frame_flows[i] = frame_flows[i] * (720 / 512)
    for i in range(len(frame_flows)):
        frame_flows[i] = frame_flows[i][:, crop_start:crop_start + 480, :]

    frame_flows = rp.as_numpy_array(frame_flows)
    print("Shape of optical flow:", frame_flows.shape)
    video = frame_flows
    input_flow = True
    output = nw.get_noise_from_video(
        video,
        remove_background=False, #Set this to True to matte the foreground - and force the background to have no flow
        visualize=True,          #Generates nice visualization videos and previews in Jupyter notebook
        save_files=True,         #Set this to False if you just want the noises without saving to a numpy file
        input_flow=input_flow,
        noise_channels=16,
        output_folder=output_path,
        resize_frames=FRAME,
        resize_flow=FLOW,
        downscale_factor= round(FRAME * FLOW) * LATENT,
        device="cuda"
    )

def render_side_view(config):
    work_dir = config["work_dir"]
    optimize_dir = config["optimization_config"]["output_folder"]
    output_dir = optimize_dir + "/side_view"
    os.makedirs(output_dir, exist_ok=True)
    scene = Scene_3d(work_dir)
    scene.load_camera_params(config["side_view_config"]["camera_list"])
    # fix the camera and load every frame gs and render
    gaussian_back_path = os.path.join(work_dir, "background", "background.pt")
    gaussian_back = torch.load(gaussian_back_path)['splats']
    means_back = gaussian_back['means'].cuda()
    quats_back = gaussian_back['quats'].cuda()
    scales_back = gaussian_back['scales'].cuda()
    opacities_back = gaussian_back['opacities'].cuda()
    sh0_back = gaussian_back['sh0'].cuda()
    shN_back = gaussian_back['shN'].cuda()
    colors_back = torch.cat([sh0_back, shN_back], dim=1)
    os.makedirs(output_dir, exist_ok=True)

    pipeline = get_pipe(
        model_name="I2V5B_final_i38800_nearest_lora_weights",
        device="cuda",
        low_vram=True,
    )


    # 收集所有渲染的图像
    for i, cam_id in enumerate(config["side_view_config"]["camera_list"]):
        all_images = []
        os.makedirs(os.path.join(output_dir, f"camera_{cam_id}", "images"), exist_ok=True)
        for t in range(49):
            cam = scene.get_camera_by_id(i)
            gaussians_dir = os.path.join(optimize_dir, "gaussians")
            gaussians = torch.load(os.path.join(gaussians_dir, f"frame_gs_{t:03d}.pt"))['splats']
            means = gaussians['means']
            quats = gaussians['quats']
            scales = gaussians['scales']
            opacities = gaussians['opacities'].squeeze(1)
            sh0 = gaussians['sh0']
            shN = gaussians['shN']
            colors = torch.cat([sh0, shN], dim=1)
            means = torch.cat([means_back, means], dim=0)
            quats = torch.cat([quats_back, quats], dim=0)
            scales = torch.cat([scales_back, scales], dim=0)
            opacities = torch.cat([opacities_back, opacities], dim=0)
            colors = torch.cat([colors_back, colors], dim=0)
            render_image, _ = render_gs(cam, means, quats, scales, opacities, colors)
            render_image = render_image[..., :3]
            # 调整维度：从 [1, H, W, 3] 到 [H, W, 3]
            render_image = render_image.squeeze(0)  # 移除batch维度
            render_image_np = render_image.cpu().detach().numpy()
            
            # 确保值在0-255范围内
            render_image_np = (render_image_np * 255).clip(0, 255).astype(np.uint8)
            
            # 保存单帧图像 
            imageio.imwrite(os.path.join(output_dir, f"camera_{cam_id}", "images", f"render_{t:03d}.png"), render_image_np)
            
            # 添加到视频帧列表
            all_images.append(render_image_np)
        
        # generate the flow
        os.makedirs(os.path.join(output_dir, f"camera_{cam_id}", "images_flow"), exist_ok=True)
        process_image_sequence(os.path.join(output_dir, f"camera_{cam_id}", "images"), os.path.join(output_dir, f"camera_{cam_id}", "images_flow"))

        # warp the flow
        warp_flow(os.path.join(output_dir, f"camera_{cam_id}", "images_flow"), os.path.join(output_dir, f"camera_{cam_id}"))
        bg_image = all_images[0]
        work_dir = config["work_dir"]
        first_image_path = os.path.join(work_dir, "3d", "images", f"{cam_id:03d}.png")
        first_image = imageio.imread(first_image_path)
        first_image = torch.from_numpy(first_image).permute(2, 0, 1).unsqueeze(0).to(torch.bfloat16)
    
        # resize到480x480
        first_image = torch.nn.functional.interpolate(first_image, size=(480, 480), mode='bilinear', align_corners=False).squeeze(0)
    
        # 计算居中位置
        start_h = (480 - 480) // 2  # 0
        start_w = (720 - 480) // 2  # 120
        # 将第一帧图像放在中间
        first_image_np = first_image.to(torch.float32).cpu().detach().numpy().transpose(1, 2, 0)
        bg_image[start_h:start_h+480, start_w:start_w+480, :] = first_image_np
        # generate

        # 生成完整视频
        video_path = os.path.join(output_dir, f"camera_{cam_id}", "input.mp4")
        imageio.mimsave(video_path, all_images, fps=24)
        print(f"原始视频已保存到: {video_path}")

        # 使用SDEdit处理视频
        prompt = config["prompt"]
        print(f"开始对相机 {cam_id} 的视频进行SDEdit处理...")
        sample_path = os.path.join(output_dir, f"camera_{cam_id}")
        #genera a random noise and save it as noises.npy
        noise = torch.randn(49, 60, 90, 16).cuda()
        np.save(os.path.join(sample_path, "noises.npy"), noise.cpu().numpy())
        for sdedit_strength in config["side_view_config"]["sdedit_strength"]:
            output_mp4_path = os.path.join(output_dir, f"camera_{cam_id}", f"sdedit_{sdedit_strength}.mp4")
            sdedit_video(config, sdedit_strength, sample_path, pipeline, prompt, all_images, bg_image, output_mp4_path)





if __name__ == "__main__":
    # parse the args
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="examples/configs/jam.yaml")
    args = parser.parse_args()
    with open(args.config, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    render_side_view(config)