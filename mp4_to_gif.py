import os
import sys
import subprocess
import shutil

def mp4_to_high_quality_gif(mp4_path, output_gif_path=None, target_fps=15, scale_width=480):
    """
    将一个MP4文件转换为一个高质量的GIF。

    此方法采用两步法，以获得最佳的色彩质量：
    1. 从源视频生成一个优化的调色板。
    2. 使用这个调色板来创建GIF。

    参数:
        mp4_path (str): 输入MP4文件的路径。
        output_gif_path (str, optional): 输出GIF文件的路径。如果为None，将自动生成。
        target_fps (int, optional): 输出GIF的帧率。较低的帧率会减小文件大小。默认为15。
        scale_width (int, optional): 输出GIF的宽度（像素）。高度将按比例自动调整。默认为480。
    """
    print("==============================================")
    print(f"开始任务: 将MP4转换为高质量GIF")
    print(f"  - 输入文件: {os.path.basename(mp4_path)}")
    print(f"  - 目标帧率: {target_fps}fps")
    print(f"  - 目标宽度: {scale_width}px")
    print("----------------------------------------------")

    # --- 1. 准备路径 ---
    if not os.path.exists(mp4_path):
        print(f"❌ 错误: 输入文件不存在 -> {mp4_path}")
        return

    # 如果未提供输出路径，则自动生成
    if not output_gif_path:
        base_name = os.path.splitext(os.path.basename(mp4_path))[0]
        output_dir = "tmp"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        output_gif_path = os.path.join(output_dir, f"{base_name}_{target_fps}fps_{scale_width}w.gif")

    # 临时调色板文件路径
    palette_path = "palette.png"

    try:
        # --- 步骤 1: 生成优化的调色板 ---
        # -vf "fps=...,scale=...": 设置过滤器，指定帧率和缩放
        # palettegen: 生成调色板
        print("步骤 1/2: 正在生成优化调色板...")
        cmd_palette = [
            "ffmpeg",
            "-i", mp4_path,
            "-vf", f"fps={target_fps},scale={scale_width}:-1:flags=lanczos,palettegen=stats_mode=full",
            "-y", palette_path
        ]
        subprocess.run(cmd_palette, check=True, capture_output=True, text=True)
        print("  > 调色板生成成功!")

        # --- 步骤 2: 使用调色板合成GIF ---
        # -lavfi "fps...,scale...[x];[x][1:v]paletteuse": 复杂的过滤器图
        #   - [x] 是一个临时链接名
        #   - [x][1:v]paletteuse: 将处理后的视频流[x]和第二个输入流(调色板)一起传给paletteuse
        # -loop 0: 设置GIF无限循环
        print("\n步骤 2/2: 正在使用调色板合成最终的GIF...")
        cmd_assemble_gif = [
            "ffmpeg",
            "-i", mp4_path,
            "-i", palette_path,
            "-lavfi", f"fps={target_fps},scale={scale_width}:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
            "-loop", "0",
            "-y", output_gif_path
        ]
        subprocess.run(cmd_assemble_gif, check=True, capture_output=True, text=True)
        
        print("\n==============================================")
        print(f"✅ GIF制作成功!")
        print(f"  > 输出文件: {output_gif_path}")
        print("==============================================")

    except subprocess.CalledProcessError as e:
        print("\n❌ 转换过程中发生错误。")
        print(f"  > FFmpeg 命令: {' '.join(e.cmd)}")
        print(f"  > FFmpeg 错误日志:\n{e.stderr}")
    except Exception as e:
        print(f"\n❌ 发生未知错误: {e}")
    finally:
        # --- 清理临时文件 ---
        if os.path.exists(palette_path):
            os.remove(palette_path)
            print("  > 临时调色板文件已清理。")

if __name__ == "__main__":
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        print("\n用法: python <脚本名.py> <输入mp4文件> [可选: 输出gif文件路径]")
        print("\n示例 1 (自动命名输出文件):")
        print("  python convert_to_gif.py my_video.mp4")
        print("\n示例 2 (指定输出文件名):")
        print("  python convert_to_gif.py my_video.mp4 cool_animation.gif")
        sys.exit(1)

    mp4_input_path = sys.argv[1]
    output_gif = sys.argv[2] if len(sys.argv) > 2 else None

    # 调用转换函数，可以根据需要修改这里的fps和宽度
    mp4_to_high_quality_gif(mp4_input_path, output_gif_path=output_gif, target_fps=15, scale_width=480)