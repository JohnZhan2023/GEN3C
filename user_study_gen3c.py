#!/usr/bin/env python3
"""
生成用户研究用的GIF动画
从apple_spin_left_images和apple_spin_right_images中选取图片，生成三段式动画
"""

import os
import sys
import imageio
from pathlib import Path
import argparse
import subprocess
import tempfile
import shutil


def get_image_paths(image_dir, start_idx, end_idx, step=1):
    """
    获取指定范围内的图片路径列表
    
    参数:
        image_dir: 图片目录路径
        start_idx: 起始索引
        end_idx: 结束索引（包含）
        step: 步长，默认为1
    
    返回:
        图片路径列表
    """
    image_paths = []
    # 计算正确的结束索引（确保包含end_idx）
    if step > 0:
        # 正向：end_idx + 1 来包含end_idx
        end = end_idx + 1
    else:
        # 反向：end_idx - 1 来包含end_idx
        end = end_idx - 1
    
    for idx in range(start_idx, end, step):
        img_path = os.path.join(image_dir, f"{idx}.png")
        if os.path.exists(img_path):
            image_paths.append(img_path)
        else:
            print(f"警告: 图片不存在 {img_path}")
    return image_paths


def create_mp4(image_paths, output_path, fps=24, scale_width=720):
    """
    使用ffmpeg生成MP4视频文件
    
    参数:
        image_paths: 图片路径列表
        output_path: 输出MP4路径
        fps: 帧率
        scale_width: 缩放宽度（高度按比例）
    """
    # 创建临时目录存放图片序列
    temp_dir = tempfile.mkdtemp()
    temp_images_dir = os.path.join(temp_dir, "images")
    os.makedirs(temp_images_dir, exist_ok=True)
    
    try:
        # 复制图片到临时目录并按顺序编号
        print("  准备图片序列...")
        for idx, img_path in enumerate(image_paths):
            temp_img_path = os.path.join(temp_images_dir, f"{idx:06d}.png")
            shutil.copy2(img_path, temp_img_path)
        
        # 将图片序列转换为MP4
        print("  生成MP4视频...")
        pattern = os.path.join(temp_images_dir, "%06d.png")
        cmd_video = [
            "ffmpeg", "-y", "-framerate", str(fps),
            "-i", pattern,
            "-vf", f"scale={scale_width}:-1:flags=lanczos",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-r", str(fps),
            "-preset", "medium",
            "-crf", "23",
            output_path
        ]
        subprocess.run(cmd_video, check=True, capture_output=True, text=True)
        
    except subprocess.CalledProcessError as e:
        print(f"  ❌ FFmpeg错误:")
        if e.stderr:
            print(f"  {e.stderr}")
        if e.stdout:
            print(f"  {e.stdout}")
        raise
    finally:
        # 清理临时文件
        shutil.rmtree(temp_dir, ignore_errors=True)


def create_gif_from_mp4(mp4_path, output_path, fps=24, scale_width=720):
    """
    从已有的MP4文件生成压缩的GIF文件（两步法：调色板优化）
    
    参数:
        mp4_path: 输入的MP4文件路径
        output_path: 输出GIF路径
        fps: 帧率
        scale_width: 缩放宽度（高度按比例）
    """
    # 创建临时目录
    temp_dir = tempfile.mkdtemp()
    temp_palette = os.path.join(temp_dir, "palette.png")
    
    try:
        # 步骤1: 生成优化的调色板
        print("  步骤 1/2: 生成优化调色板...")
        cmd_palette = [
            "ffmpeg", "-y", "-i", mp4_path,
            "-vf", f"fps={fps},scale={scale_width}:-1:flags=lanczos,palettegen=stats_mode=full",
            temp_palette
        ]
        subprocess.run(cmd_palette, check=True, capture_output=True, text=True)
        
        # 步骤2: 使用调色板生成压缩的GIF
        print("  步骤 2/2: 生成压缩GIF...")
        cmd_gif = [
            "ffmpeg", "-y", "-i", mp4_path, "-i", temp_palette,
            "-lavfi", f"fps={fps},scale={scale_width}:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
            "-loop", "0",
            output_path
        ]
        subprocess.run(cmd_gif, check=True, capture_output=True, text=True)
        
    except subprocess.CalledProcessError as e:
        print(f"  ❌ FFmpeg错误:")
        if e.stderr:
            print(f"  {e.stderr}")
        if e.stdout:
            print(f"  {e.stdout}")
        raise
    finally:
        # 清理临时文件
        shutil.rmtree(temp_dir, ignore_errors=True)


def create_gif_with_ffmpeg(image_paths, output_path, fps=24, scale_width=720):
    """
    使用ffmpeg生成压缩的GIF文件（两步法：调色板优化）
    
    参数:
        image_paths: 图片路径列表
        output_path: 输出GIF路径
        fps: 帧率
        scale_width: 缩放宽度（高度按比例）
    """
    # 创建临时目录存放图片序列
    temp_dir = tempfile.mkdtemp()
    temp_palette = os.path.join(temp_dir, "palette.png")
    temp_mp4 = os.path.join(temp_dir, "temp.mp4")
    temp_images_dir = os.path.join(temp_dir, "images")
    os.makedirs(temp_images_dir, exist_ok=True)
    
    try:
        # 步骤1: 复制图片到临时目录并按顺序编号
        print("  步骤 1/4: 准备图片序列...")
        for idx, img_path in enumerate(image_paths):
            temp_img_path = os.path.join(temp_images_dir, f"{idx:06d}.png")
            shutil.copy2(img_path, temp_img_path)
        
        # 步骤2: 将图片序列转换为临时MP4
        print("  步骤 2/4: 将图片序列转换为临时视频...")
        pattern = os.path.join(temp_images_dir, "%06d.png")
        cmd_video = [
            "ffmpeg", "-y", "-framerate", str(fps),
            "-i", pattern,
            "-vf", f"scale={scale_width}:-1:flags=lanczos",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-r", str(fps),
            "-preset", "medium",
            "-crf", "23",
            temp_mp4
        ]
        subprocess.run(cmd_video, check=True, capture_output=True, text=True)
        
        # 步骤3: 生成优化的调色板
        print("  步骤 3/4: 生成优化调色板...")
        cmd_palette = [
            "ffmpeg", "-y", "-i", temp_mp4,
            "-vf", f"fps={fps},scale={scale_width}:-1:flags=lanczos,palettegen=stats_mode=full",
            temp_palette
        ]
        subprocess.run(cmd_palette, check=True, capture_output=True, text=True)
        
        # 步骤4: 使用调色板生成压缩的GIF
        print("  步骤 4/4: 生成压缩GIF...")
        cmd_gif = [
            "ffmpeg", "-y", "-i", temp_mp4, "-i", temp_palette,
            "-lavfi", f"fps={fps},scale={scale_width}:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
            "-loop", "0",
            output_path
        ]
        subprocess.run(cmd_gif, check=True, capture_output=True, text=True)
        
    except subprocess.CalledProcessError as e:
        print(f"  ❌ FFmpeg错误:")
        if e.stderr:
            print(f"  {e.stderr}")
        if e.stdout:
            print(f"  {e.stdout}")
        raise
    finally:
        # 清理临时文件
        shutil.rmtree(temp_dir, ignore_errors=True)


def create_gif(input_folder, output_dir="tmp", scale_width=720, compress=True):
    """
    从输入文件夹中查找apple_spin_left_images和apple_spin_right_images，
    生成三段式GIF动画
    
    参数:
        input_folder: 输入文件夹路径
        output_dir: 输出目录，默认为tmp
        scale_width: 缩放宽度（像素），默认720
        compress: 是否使用ffmpeg压缩，默认True
    """
    input_folder = Path(input_folder)
    
    # 检查输入文件夹是否存在
    if not input_folder.exists():
        print(f"错误: 输入文件夹不存在: {input_folder}")
        return
    
    # 查找两个子文件夹
    left_dir = input_folder / f"{input_folder.name}_spin_left_images"
    right_dir = input_folder / f"{input_folder.name}_spin_right_images"
    
    if not left_dir.exists():
        print(f"错误: 找不到 {input_folder.name}_spin_left_images 文件夹: {left_dir}")
        return
    
    if not right_dir.exists():
        print(f"错误: 找不到 {input_folder.name}_spin_right_images 文件夹: {right_dir}")
        return
    
    # 检查图片数量
    left_images = sorted([f for f in os.listdir(left_dir) if f.endswith('.png')])
    right_images = sorted([f for f in os.listdir(right_dir) if f.endswith('.png')])
    
    if len(left_images) < 121:
        print(f"警告: apple_spin_left_images 只有 {len(left_images)} 张图片，期望121张")
    
    if len(right_images) < 121:
        print(f"警告: apple_spin_right_images 只有 {len(right_images)} 张图片，期望121张")
    
    print(f"开始处理: {input_folder}")
    print(f"  - left文件夹: {len(left_images)} 张图片")
    print(f"  - right文件夹: {len(right_images)} 张图片")
    
    # 第一段：left从0到48（即0, 1, ..., 48，共49帧）
    print("\n第一段: left从0到48...")
    segment1_images = get_image_paths(left_dir, 0, 48, step=1)
    
    # 第二段：left从48回到0（即48, 47, ..., 0，共49帧）
    print("第二段: left从48回到0...")
    segment2_images = get_image_paths(left_dir, 48, 0, step=-1)
    
    # 第三段：right从0到48（即0, 1, ..., 48，共49帧）
    print("第三段: right从0到48...")
    segment3_images = get_image_paths(right_dir, 0, 48, step=1)
    
    # 合并三段
    all_image_paths = segment1_images + segment2_images + segment3_images
    
    print(f"\n总共 {len(all_image_paths)} 帧")
    
    if len(all_image_paths) != 147:
        print(f"警告: 期望147帧，实际得到{len(all_image_paths)}帧")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成GIF文件名（使用输入文件夹的名称）
    gif_filename = f"{input_folder.name}.gif"
    output_path = os.path.join(output_dir, gif_filename)
    
    # 生成MP4文件（保存到input_folder目录）
    mp4_filename = f"{input_folder.name}.mp4"
    mp4_output_path = str(input_folder / mp4_filename)
    print(f"\n正在生成MP4: {mp4_output_path}")
    print(f"  - 帧数: {len(all_image_paths)}")
    print(f"  - 帧率: 24fps")
    print(f"  - 缩放宽度: {scale_width}px")
    create_mp4(all_image_paths, mp4_output_path, fps=24, scale_width=scale_width)
    mp4_file_size_mb = os.path.getsize(mp4_output_path) / 1024 / 1024
    print(f"  ✅ MP4生成成功! 文件大小: {mp4_file_size_mb:.2f} MB")
    
    # 生成GIF（帧率24fps）
    print(f"\n正在生成GIF: {output_path}")
    print(f"  - 帧数: {len(all_image_paths)}")
    print(f"  - 帧率: 24fps")
    print(f"  - 压缩: {'是' if compress else '否'}")
    if compress:
        print(f"  - 缩放宽度: {scale_width}px")
    
    if compress:
        # 使用ffmpeg压缩方法，复用已生成的MP4文件
        print("  复用已生成的MP4文件生成GIF...")
        create_gif_from_mp4(mp4_output_path, output_path, fps=24, scale_width=scale_width)
    else:
        # 使用imageio方法（不压缩）
        print("正在读取图片...")
        images = []
        for img_path in all_image_paths:
            img = imageio.imread(img_path)
            images.append(img)
        imageio.mimsave(output_path, images, fps=24, loop=0)
    
    print(f"\n✅ GIF生成成功!")
    print(f"  - 输出文件: {output_path}")
    file_size_mb = os.path.getsize(output_path) / 1024 / 1024
    print(f"  - 文件大小: {file_size_mb:.2f} MB")


def main():
    parser = argparse.ArgumentParser(description="生成用户研究用的GIF动画")
    parser.add_argument("--input_folder", type=str, help="输入文件夹路径（包含apple_spin_left_images和apple_spin_right_images）")
    parser.add_argument("--output_dir", type=str, default="tmp", help="输出目录，默认为tmp")
    parser.add_argument("--scale_width", type=int, default=720, help="缩放宽度（像素），默认720。更小的值会进一步减小文件大小")
    parser.add_argument("--no_compress", action="store_true", help="不使用ffmpeg压缩（文件会更大但质量更好）")
    
    args = parser.parse_args()
    
    create_gif(args.input_folder, args.output_dir, scale_width=args.scale_width, compress=not args.no_compress)


if __name__ == "__main__":
    main()

