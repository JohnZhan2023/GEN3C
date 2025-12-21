import os
import cv2
import numpy as np
import imageio
import argparse
from pathlib import Path


def extract_frames_from_video(video_path):
    """
    从视频中提取所有帧
    
    Args:
        video_path: 视频文件路径
    
    Returns:
        frames: 帧列表，每个元素是numpy数组 (H, W, 3)
        fps: 视频帧率
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # 转换为RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
    
    cap.release()
    
    print(f"从 {video_path} 提取了 {len(frames)} 帧，帧率: {fps:.2f} fps")
    return frames, fps


def merge_videos(video1_path, video2_path, video3_path, output_path, fps=None):
    """
    合并三个视频为一个视频
    
    Args:
        video1_path: 第一个视频路径
        video2_path: 第二个视频路径
        video3_path: 第三个视频路径
        output_path: 输出视频路径
        fps: 输出视频帧率（如果为None，使用第一个视频的帧率）
    """
    print("="*60)
    print("开始合并视频")
    print("="*60)
    
    # 提取所有帧
    print("\n提取第一个视频的帧...")
    frames1, fps1 = extract_frames_from_video(video1_path)
    
    print("\n提取第二个视频的帧...")
    frames2, fps2 = extract_frames_from_video(video2_path)
    
    print("\n提取第三个视频的帧...")
    frames3, fps3 = extract_frames_from_video(video3_path)
    
    # 使用指定的fps或第一个视频的fps
    output_fps = fps if fps is not None else fps1
    
    # 合并所有帧
    all_frames = frames1 + frames2 + frames3
    
    print(f"\n合并结果:")
    print(f"  视频1: {len(frames1)} 帧")
    print(f"  视频2: {len(frames2)} 帧")
    print(f"  视频3: {len(frames3)} 帧")
    print(f"  总计: {len(all_frames)} 帧")
    print(f"  输出帧率: {output_fps:.2f} fps")
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    
    # 保存合并后的视频
    print(f"\n保存合并后的视频到: {output_path}")
    imageio.mimsave(output_path, all_frames, fps=output_fps)
    
    print(f"\n完成！合并后的视频已保存到: {output_path}")
    print(f"总帧数: {len(all_frames)}")
    print(f"时长: {len(all_frames) / output_fps:.2f} 秒")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="合并三个视频为一个视频")
    parser.add_argument("--video1", type=str, required=True, help="第一个视频路径")
    parser.add_argument("--video2", type=str, required=True, help="第二个视频路径")
    parser.add_argument("--video3", type=str, required=True, help="第三个视频路径")
    parser.add_argument("--output", type=str, required=True, help="输出视频路径")
    parser.add_argument("--fps", type=float, default=None, help="输出视频帧率（默认使用第一个视频的帧率）")
    
    args = parser.parse_args()
    
    # 检查输入文件是否存在
    for video_path, name in [(args.video1, "video1"), (args.video2, "video2"), (args.video3, "video3")]:
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"错误: {name} 文件不存在: {video_path}")
    
    merge_videos(
        video1_path=args.video1,
        video2_path=args.video2,
        video3_path=args.video3,
        output_path=args.output,
        fps=args.fps,
    )

