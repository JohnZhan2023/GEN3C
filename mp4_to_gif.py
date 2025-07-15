import os
import sys
import subprocess

def mp4_to_gif_ffmpeg(mp4_path, gif_path=None, fps=10, width=320):
    if not gif_path:
        base_name = os.path.splitext(os.path.basename(mp4_path))[0]
        gif_path = f"tmp/{base_name}.gif"
    cmd = [
        "ffmpeg",
        "-i", mp4_path,
        "-vf", f"fps={fps},scale={width}:-1:flags=lanczos",
        "-gifflags", "-transdiff",
        "-y",  # 覆盖输出
        gif_path
    ]
    subprocess.run(cmd, check=True)
    print(f"GIF 已保存到: {gif_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python mp4_to_gif_ffmpeg.py <mp4文件路径> [gif输出路径]")
        sys.exit(1)
    mp4_path = sys.argv[1]
    gif_path = sys.argv[2] if len(sys.argv) > 2 else None
    mp4_to_gif_ffmpeg(mp4_path, gif_path)