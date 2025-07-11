#!/usr/bin/env python3
import cv2
import numpy as np
import os
import imageio

def create_static_video(input_path, output_path, total_frames=81, fps=None):
    """
    创建扩展视频（第一帧复制32次 + 原视频后续帧，总共81帧）
    
    Args:
        input_path: 输入视频路径
        output_path: 输出视频路径
        total_frames: 输出视频的总帧数（默认81帧）
        fps: 输出视频的帧率（如果为None，则使用原视频的帧率）
    """
    print(f"正在处理视频: {input_path}")
    
    # 读取输入视频
    cap = cv2.VideoCapture(input_path)
    
    if not cap.isOpened():
        print(f"❌ 无法打开视频: {input_path}")
        return False
    
    # 读取第一帧
    ret, first_frame = cap.read()
    if not ret:
        print("❌ 无法读取第一帧")
        cap.release()
        return False
    
    # 获取原视频参数
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 读取原视频的所有帧
    original_frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        original_frames.append(frame)
    
    cap.release()
    
    # 使用指定的帧率或原视频的帧率
    output_fps = fps if fps is not None else original_fps
    
    print(f"📹 原视频信息:")
    print(f"   - 分辨率: {width}x{height}")
    print(f"   - 帧率: {original_fps:.2f} fps")
    print(f"   - 原视频帧数: {len(original_frames)}")
    print(f"📹 输出视频信息:")
    print(f"   - 总帧数: {total_frames}")
    print(f"   - 第一帧复制次数: 32次")
    print(f"   - 后续帧数: {total_frames - 33}")
    print(f"   - 帧率: {output_fps:.2f} fps")
    print(f"   - 时长: {total_frames/output_fps:.2f} 秒")
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 构建输出帧序列
    frames = []
    
    # 1. 第一帧复制32次（总共33帧）
    for i in range(33):
        frame_rgb = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
    
    # 2. 添加原视频的后续帧
    remaining_frames_needed = total_frames - 33
    if len(original_frames) > 1:  # 如果有后续帧
        # 从第二帧开始取帧
        for i in range(1, min(len(original_frames), remaining_frames_needed + 1)):
            frame_rgb = cv2.cvtColor(original_frames[i], cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
    
    # 3. 如果原视频帧数不够，用最后一帧填充
    while len(frames) < total_frames:
        if len(original_frames) > 1:
            last_frame_rgb = cv2.cvtColor(original_frames[-1], cv2.COLOR_BGR2RGB)
        else:
            last_frame_rgb = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)
        frames.append(last_frame_rgb)
    
    # 使用imageio写入视频
    imageio.mimsave(output_path, frames, fps=output_fps, quality=8)
    
    print(f"✅ 成功创建扩展视频: {output_path}")
    print(f"   - 实际输出帧数: {len(frames)}")
    return True

def downsample_video(input_path, output_path, sample_rate=2):
    """
    将视频按指定比率降采样并保存
    
    Args:
        input_path: 输入视频路径
        output_path: 输出视频路径
        sample_rate: 降采样比率（默认2，表示每sample_rate帧取一帧）
    
    Returns:
        bool: 是否成功处理视频
    """
    print(f"正在处理视频: {input_path}")
    print(f"降采样比率: {sample_rate}")
    
    # 读取输入视频
    cap = cv2.VideoCapture(input_path)
    
    if not cap.isOpened():
        print(f"❌ 无法打开视频: {input_path}")
        return False
    
    # 获取视频参数
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 计算输出参数
    output_fps = original_fps / sample_rate
    expected_output_frames = total_frames // sample_rate
    
    print(f"📹 原视频信息:")
    print(f"   - 分辨率: {width}x{height}")
    print(f"   - 帧率: {original_fps:.2f} fps")
    print(f"   - 总帧数: {total_frames}")
    print(f"📹 输出视频信息:")
    print(f"   - 预期帧率: {output_fps:.2f} fps")
    print(f"   - 预期帧数: {expected_output_frames}")
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 读取并降采样
    frames = []
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # 每sample_rate帧取一帧
        if frame_count % sample_rate == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            
        frame_count += 1
    
    cap.release()
    
    if not frames:
        print("❌ 没有读取到任何帧")
        return False
    
    # 使用imageio写入视频
    imageio.mimsave(output_path, frames, fps=output_fps, quality=8)
    
    print(f"✅ 成功创建降采样视频: {output_path}")
    print(f"   - 实际输出帧数: {len(frames)}")
    print(f"   - 实际输出帧率: {output_fps:.2f} fps")
    print(f"   - 视频时长: {len(frames)/output_fps:.2f} 秒")
    return True

if __name__ == "__main__":
    # 使用示例
    # input_video = "3d_result/recam_jam/videos/output_0.750_camera_0_render.mp4"
    # output_video = "3d_result/recam_jam/videos/output_0.750_camera_0_render_81frames.mp4"
    
    # # 创建81帧的扩展视频（第一帧复制32次 + 原视频后续帧）
    # success = create_static_video(input_video, output_video, total_frames=81)
    
    # if success:
    #     # 验证输出视频
    #     cap = cv2.VideoCapture(output_video)
    #     actual_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    #     cap.release()
    #     print(f"✅ 验证完成: 输出视频有 {actual_frames} 帧")
    #     if actual_frames == 81:
    #         print("✅ 帧数正确：81帧")
    #     else:
    #         print(f"⚠️  警告：期望81帧，实际{actual_frames}帧")
    
    # 降采样视频示例
    input_video = "submodules/GEN3C/outputs/Monet_360_2.mp4"
    output_video = "3d_result/Monet_venice/Monet_360_2.mp4"
    
    # 以2:1的比率降采样视频
    success = downsample_video(input_video, output_video, sample_rate=2)
    
    if success:
        # 验证输出视频
        cap = cv2.VideoCapture(output_video)
        actual_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        print(f"✅ 验证完成:")
        print(f"   - 输出视频有 {actual_frames} 帧")
        print(f"   - 输出帧率为 {actual_fps:.2f} fps")