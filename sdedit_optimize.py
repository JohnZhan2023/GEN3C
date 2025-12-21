import os
import cv2
import numpy as np
import imageio
import argparse
import torch
from PIL import Image
import rp
from video_models.cut_and_drag_inference_with_masked_sdedit import get_pipe, load_sample_cartridge, run_pipe


def extract_frames_from_video(video_path, num_frames=147):
    """
    从视频中提取指定数量的帧
    
    Args:
        video_path: 视频文件路径
        num_frames: 要提取的帧数
    
    Returns:
        frames: 帧列表，每个元素是numpy数组 (H, W, 3)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    
    frames = []
    frame_count = 0
    
    while len(frames) < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        # 转换为RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
        frame_count += 1
    
    cap.release()
    
    if len(frames) < num_frames:
        print(f"警告: 视频只有 {len(frames)} 帧，少于请求的 {num_frames} 帧")
    
    return frames


def get_last_frame_from_output(output_mp4_path):
    """
    从sdedit输出的视频中提取最后一帧
    
    Args:
        output_mp4_path: 输出视频路径
    
    Returns:
        last_frame: 最后一帧的numpy数组 (H, W, 3)
    """
    # 输出视频的帧会保存在对应的目录中
    frames_dir = os.path.join(os.path.dirname(output_mp4_path), os.path.basename(output_mp4_path).replace(".mp4", ""))
    
    if os.path.exists(frames_dir):
        # 从保存的帧文件中读取最后一帧
        frame_files = sorted([f for f in os.listdir(frames_dir) if f.endswith('.png')])
        if frame_files:
            last_frame_path = os.path.join(frames_dir, frame_files[-1])
            last_frame = imageio.imread(last_frame_path)
            return last_frame
    
    # 如果目录不存在，从视频中读取最后一帧
    cap = cv2.VideoCapture(output_mp4_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {output_mp4_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        raise ValueError(f"无法读取视频的最后一帧: {output_mp4_path}")
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame_rgb


def generate_simple_noise(output_path, num_frames=49):
    """
    生成简单的随机噪声，不使用光流
    噪声格式: (F, H, W, C) = (49, 60, 90, 16)
    """
    # CogVideo5B 的潜在空间尺寸: H=60, W=90 (对应图像尺寸 480x720 的 1/8)
    # 通道数: 16
    # 帧数: 49
    noise = np.random.randn(num_frames, 60, 90, 16).astype(np.float16)
    noise_path = os.path.join(output_path, "noises.npy")
    np.save(noise_path, noise)
    print(f"生成随机噪声，形状: {noise.shape}")
    return noise_path


def sdedit_video_segment(config, sdedit_strength, sample_path, pipeline, prompt, segment_frames, first_frame, output_mp4_path):
    """
    对一段视频进行sdedit处理
    
    Args:
        config: 配置字典
        sdedit_strength: sdedit强度
        sample_path: 样本路径
        pipeline: 管道对象
        prompt: 提示词
        segment_frames: 当前段的帧列表
        first_frame: 第一帧（numpy数组）
        output_mp4_path: 输出视频路径
    """
    num_inference_steps = config.get("num_inference_steps", 30)
    guidance_scale = config.get("guidance_scale", 6)
    noise_downtemp_interp = "nearest"
    degradation = 0.4
    mask_strength = -1
    crop_start = 0
    
    # 保存第一帧作为图像，需要调整大小和格式
    first_frame_pil = Image.fromarray(first_frame)
    # 调整大小到480x720（如果需要）
    if first_frame_pil.size != (720, 480):
        first_frame_pil = first_frame_pil.resize((720, 480), Image.BILINEAR)
    first_frame_path = os.path.join(sample_path, "first_frame.png")
    first_frame_pil.save(first_frame_path)
    
    # 保存当前段的帧为视频（input.mp4）
    temp_video_path = os.path.join(sample_path, "input.mp4")
    # 确保帧的大小一致
    resized_frames = []
    for frame in segment_frames:
        frame_pil = Image.fromarray(frame)
        if frame_pil.size != (720, 480):
            frame_pil = frame_pil.resize((720, 480), Image.BILINEAR)
        resized_frames.append(np.array(frame_pil))
    imageio.mimsave(temp_video_path, resized_frames, fps=24)
    
    # 生成简单的随机噪声（不使用光流）
    generate_simple_noise(sample_path, num_frames=49)
    
    # 准备cartridge参数 - 使用rp.gather_vars的方式
    # 需要将变量赋值给对应的名称，以便rp.gather_vars能够找到它们
    image = first_frame_path  # 将first_frame_path赋值给image变量
    
    cartridge_kwargs = rp.broadcast_kwargs(
        rp.gather_vars(
            "sample_path",
            "degradation",
            "noise_downtemp_interp",
            "image",
            "prompt",
            "num_inference_steps",
            "guidance_scale",
            "sdedit_strength",
            "mask_strength",
            "crop_start",
        )
    )
    
    cartridges = rp.load_files(lambda x: load_sample_cartridge(**x, model_name="I2V5B"), cartridge_kwargs, show_progress='eta:Loading Cartridges')
    
    # 运行管道
    run_pipe(
        pipe=pipeline,
        cartridge=cartridges[0],
        output_mp4_path=output_mp4_path,
    )


def process_video_in_segments(input_video_path, output_dir, config, prompt, segments_to_process=None, prev_segment_sdedit_strength=0.6):
    """
    将147帧视频分成3段，每段49帧，依次进行sdedit处理
    
    Args:
        input_video_path: 输入视频路径（147帧）
        output_dir: 输出目录
        config: 配置字典
        prompt: 提示词
        segments_to_process: 要处理的段列表，如 [1, 2, 3] 或 [1] 或 [2, 3]。如果为None，则处理所有段
        prev_segment_sdedit_strength: 前一个segment的sdedit强度，用于从前一段输出中获取最后一帧（默认0.6）
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载管道
    pipeline = get_pipe(
        model_name="I2V5B_final_i38800_nearest_lora_weights",
        device="cuda",
        low_vram=True,
    )
    
    # 提取所有帧
    print("正在提取视频帧...")
    all_frames = extract_frames_from_video(input_video_path, num_frames=147)
    print(f"成功提取 {len(all_frames)} 帧")
    
    # 将视频分成3段，每段49帧
    segments = [
        all_frames[0:49],      # 第1段: 帧0-48
        all_frames[49:98],     # 第2段: 帧49-97
        all_frames[98:147],    # 第3段: 帧98-146
    ]
    
    # 确保每段都是49帧（如果最后一段不足，用最后一帧填充）
    for i, segment in enumerate(segments):
        if len(segment) < 49:
            last_frame = segment[-1] if segment else all_frames[-1]
            while len(segment) < 49:
                segment.append(last_frame.copy())
        segments[i] = segment
    
    # 确定要处理的段
    if segments_to_process is None:
        segments_to_process = [1, 2, 3]  # 默认处理所有段
    else:
        # 确保段号在有效范围内
        segments_to_process = [s for s in segments_to_process if 1 <= s <= 3]
        if not segments_to_process:
            raise ValueError("没有有效的段号，段号必须在1-3之间")
    
    print(f"将处理以下段: {segments_to_process}")
    
    # 处理每一段
    last_frame = None
    
    for segment_idx, segment_frames in enumerate(segments):
        segment_num = segment_idx + 1  # 段号从1开始
        
        # 如果当前段不在要处理的列表中，跳过
        if segment_num not in segments_to_process:
            print(f"\n跳过第 {segment_num} 段（未在处理列表中）")
            # 如果跳过了一段，需要从该段的输出中获取最后一帧（如果存在）
            # 使用当前段的sdedit_strength或prev_segment_sdedit_strength
            segment_output_dir = os.path.join(output_dir, f"segment_{segment_num}")
            # 尝试使用当前段的sdedit_strength，如果不存在则使用prev_segment_sdedit_strength
            current_sdedit_strength = config.get("sdedit_strength", [0.65])[0] if isinstance(config.get("sdedit_strength"), list) else config.get("sdedit_strength", 0.65)
            output_mp4_path = os.path.join(segment_output_dir, f"sdedit_{current_sdedit_strength:.3f}.mp4")
            if not os.path.exists(output_mp4_path):
                # 如果当前sdedit_strength的文件不存在，尝试使用prev_segment_sdedit_strength
                output_mp4_path = os.path.join(segment_output_dir, f"sdedit_{prev_segment_sdedit_strength:.3f}.mp4")
            if os.path.exists(output_mp4_path):
                try:
                    last_frame = get_last_frame_from_output(output_mp4_path)
                    print(f"从已存在的第 {segment_num} 段输出中获取最后一帧")
                except:
                    pass
            continue
        print(f"\n{'='*60}")
        print(f"处理第 {segment_num} 段 (帧 {segment_idx * 49} - {segment_idx * 49 + 48})")
        print(f"{'='*60}")
        
        segment_output_dir = os.path.join(output_dir, f"segment_{segment_num}")
        os.makedirs(segment_output_dir, exist_ok=True)
        
        # 确定第一帧
        if segment_num == 1:
            # 第一段使用原始视频的第一帧
            first_frame = all_frames[0]
            print("使用原始视频的第一帧作为起始帧")
        else:
            # 后续段使用前一段的最后一帧
            if last_frame is None:
                # 尝试从前一段的输出中获取最后一帧
                prev_segment_num = segment_num - 1
                prev_segment_output_dir = os.path.join(output_dir, f"segment_{prev_segment_num}")
                # 使用prev_segment_sdedit_strength来查找前一段的输出
                prev_output_mp4_path = os.path.join(prev_segment_output_dir, f"sdedit_{prev_segment_sdedit_strength:.3f}.mp4")
                if os.path.exists(prev_output_mp4_path):
                    print(f"从前一段（第 {prev_segment_num} 段，sdedit={prev_segment_sdedit_strength:.3f}）的输出中获取最后一帧")
                    last_frame = get_last_frame_from_output(prev_output_mp4_path)
                else:
                    # 如果使用prev_segment_sdedit_strength找不到，尝试使用当前段的sdedit_strength
                    current_sdedit_strength = config.get("sdedit_strength", [0.65])[0] if isinstance(config.get("sdedit_strength"), list) else config.get("sdedit_strength", 0.65)
                    prev_output_mp4_path = os.path.join(prev_segment_output_dir, f"sdedit_{current_sdedit_strength:.3f}.mp4")
                    if os.path.exists(prev_output_mp4_path):
                        print(f"从前一段（第 {prev_segment_num} 段，sdedit={current_sdedit_strength:.3f}）的输出中获取最后一帧")
                        last_frame = get_last_frame_from_output(prev_output_mp4_path)
                    else:
                        raise ValueError(f"无法获取第 {prev_segment_num} 段的最后一帧（尝试了sdedit={prev_segment_sdedit_strength:.3f}和{current_sdedit_strength:.3f}）。请确保前一段已处理，或先处理前一段。")
            first_frame = last_frame
            print(f"使用第 {segment_num - 1} 段的最后一帧作为起始帧")
        
        # 准备样本路径
        sample_path = os.path.join(segment_output_dir, "sample")
        os.makedirs(sample_path, exist_ok=True)
        
        # 获取sdedit强度
        sdedit_strength = config.get("sdedit_strength", [0.65])[0] if isinstance(config.get("sdedit_strength"), list) else config.get("sdedit_strength", 0.65)
        
        # 输出路径
        output_mp4_path = os.path.join(segment_output_dir, f"sdedit_{sdedit_strength:.3f}.mp4")
        
        # 进行sdedit处理
        print(f"开始SDEdit处理...")
        sdedit_video_segment(
            config=config,
            sdedit_strength=sdedit_strength,
            sample_path=sample_path,
            pipeline=pipeline,
            prompt=prompt,
            segment_frames=segment_frames,
            first_frame=first_frame,
            output_mp4_path=output_mp4_path,
        )
        
        # 获取当前段的最后一帧
        print(f"提取第 {segment_num} 段的最后一帧...")
        last_frame = get_last_frame_from_output(output_mp4_path)
        print(f"第 {segment_num} 段处理完成")
    
    # 合并已处理段的输出
    print(f"\n{'='*60}")
    print("合并已处理段的输出...")
    print(f"{'='*60}")
    
    # 获取sdedit强度（用于构建路径）
    sdedit_strength = config.get("sdedit_strength", [0.65])[0] if isinstance(config.get("sdedit_strength"), list) else config.get("sdedit_strength", 0.65)
    
    final_frames = []
    for segment_num in segments_to_process:
        segment_output_dir = os.path.join(output_dir, f"segment_{segment_num}")
        output_mp4_path = os.path.join(segment_output_dir, f"sdedit_{sdedit_strength:.3f}.mp4")
        
        # 从输出视频中提取所有帧
        frames_dir = os.path.join(os.path.dirname(output_mp4_path), os.path.basename(output_mp4_path).replace(".mp4", ""))
        if os.path.exists(frames_dir):
            frame_files = sorted([f for f in os.listdir(frames_dir) if f.endswith('.png')])
            for frame_file in frame_files:
                frame_path = os.path.join(frames_dir, frame_file)
                frame = imageio.imread(frame_path)
                final_frames.append(frame)
        else:
            # 如果目录不存在，从视频中提取
            cap = cv2.VideoCapture(output_mp4_path)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                final_frames.append(frame_rgb)
            cap.release()
    
    # 保存最终合并的视频
    final_video_path = os.path.join(output_dir, "final_merged_video.mp4")
    print(f"保存最终合并视频到: {final_video_path}")
    imageio.mimsave(final_video_path, final_frames, fps=24)
    print(f"完成！最终视频包含 {len(final_frames)} 帧")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="对147帧视频进行分段sdedit处理")
    parser.add_argument("--input_video", type=str, required=True, help="输入视频路径（147帧）")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录")
    parser.add_argument("--prompt", type=str, required=True, help="提示词")
    parser.add_argument("--sdedit_strength", type=float, default=0.65, help="SDEdit强度")
    parser.add_argument("--num_inference_steps", type=int, default=25, help="推理步数")
    parser.add_argument("--guidance_scale", type=float, default=6, help="引导尺度")
    parser.add_argument("--segments", type=int, nargs="+", default=None, 
                       help="要处理的段号，可以是 1, 2, 3 或它们的组合，如 --segments 1 2 3 或 --segments 1。如果不指定，则处理所有段")
    parser.add_argument("--prev_segment_sdedit_strength", type=float, default=0.6,
                       help="前一个segment的sdedit强度，用于从前一段输出中获取最后一帧（默认0.6）")
    
    args = parser.parse_args()
    
    config = {
        "sdedit_strength": args.sdedit_strength,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
    }
    
    process_video_in_segments(
        input_video_path=args.input_video,
        output_dir=args.output_dir,
        config=config,
        prompt=args.prompt,
        segments_to_process=args.segments,
        prev_segment_sdedit_strength=args.prev_segment_sdedit_strength,
    )

