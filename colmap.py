import os
import subprocess
import argparse
import shutil
from pathlib import Path

def copy_images(input_dir, output_dir):
    """
    将输入文件夹中的图片复制到输出目录的3d/images文件夹下
    """
    # 创建目标目录
    images_dir = os.path.join(output_dir, '3d', 'images')
    os.makedirs(images_dir, exist_ok=True)
    
    # 复制所有图片文件
    for img in os.listdir(input_dir):
        if img.endswith(('.jpg', '.png', '.jpeg')):
            src = os.path.join(input_dir, img)
            dst = os.path.join(images_dir, img)
            shutil.copy2(src, dst)
    
    return images_dir

def run_colmap_auto(images_dir, workspace_dir, use_gpu=True):
    """
    Runs the COLMAP automatic reconstructor on a folder of sequential images.

    Args:
        images_dir (str): Directory containing the sequential image files.
        workspace_dir (str): Directory to store the COLMAP project and results.
        use_gpu (bool): Whether to use GPU for reconstruction.
    """
    print("\n开始运行 COLMAP 自动重建...")
    print(f"工作空间: {workspace_dir}")
    print(f"图像目录: {images_dir}")
    print(f"使用 GPU: {'是' if use_gpu else '否'}")

    # 确保工作空间目录存在
    os.makedirs(workspace_dir, exist_ok=True)

    # 构建 COLMAP 命令
    # --workspace_path: 指定所有输出（数据库、稀疏/密集模型）的存放位置
    # --image_path: 输入图像目录
    # --data_type 'video': 提示COLMAP数据是连续的，这将使用 sequential_matcher
    # --quality: 重建质量 (low, medium, high, extreme)
    # --use_gpu: 是否使用GPU
    command = [
        'colmap', 'automatic_reconstructor',
        '--workspace_path', str(workspace_dir),
        '--image_path', str(images_dir),
        '--data_type', 'video',  #  <--  这对于有序图像文件夹是关键
        '--quality', 'high',
        '--use_gpu', '1' if use_gpu else '0'
    ]

    try:
        # 运行 COLMAP 命令并实时显示输出
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8')
        while True:
            output = process.stdout.readline()
            if output == '' and process.poll() is not None:
                break
            if output:
                print(output.strip())
        
        rc = process.poll()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, command)

        print(f"\nCOLMAP 重建完成。")
        print(f"结果保存在: {os.path.join(workspace_dir, 'sparse')}")

    except FileNotFoundError:
        print("\n[错误] COLMAP 未找到。")
        print("请确保 COLMAP 已安装并已添加到系统的 PATH 环境变量中。")
        exit(1)
    except subprocess.CalledProcessError:
        print(f"\n[错误] COLMAP 运行时出错。请检查上面的日志输出。")
        exit(1)


def main():
    parser = argparse.ArgumentParser(description='从有序的图像文件夹使用 COLMAP 进行三维重建')
    parser.add_argument('image_dir', type=str, help='包含有序图像文件的文件夹路径')
    parser.add_argument('output_dir', type=str, help='存放所有输出（COLMAP项目）的目录')
    parser.add_argument('--no_gpu', action='store_true', help='禁用 GPU 加速')
    
    args = parser.parse_args()
    
    # 将路径转换为绝对路径
    image_dir = Path(args.image_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not image_dir.exists() or not image_dir.is_dir():
        print(f"[错误] 图像文件夹不存在: {image_dir}")
        return
    
    # 复制图片到输出目录的3d/images文件夹下
    print("\n正在复制图片...")
    images_dir = copy_images(image_dir, output_dir)
    print(f"图片已复制到: {images_dir}")

    # 直接运行 COLMAP
    # COLMAP 的工作空间将是主输出目录
    run_colmap_auto(images_dir, output_dir, use_gpu=not args.no_gpu)

    print("\n所有处理已完成！")
    print(f"你现在可以在 COLMAP GUI 中打开项目: {os.path.join(output_dir, 'project.ini')}")
    print(f"或者查看稀疏重建结果: {os.path.join(output_dir, 'sparse', '0')}")


if __name__ == "__main__":
    main()