import os
import subprocess
import argparse
import shutil
import cv2
from pathlib import Path

def merge_images(input_dir1, input_dir2, output_dir):
    """
    将两个输入文件夹中的图片合并到输出目录的3d/images文件夹下
    文件夹1的图片倒序排列，文件夹2的图片正序排列
    所有图片按0-N重新命名
    """
    # 创建目标目录
    images_dir = os.path.join(output_dir, '3d', 'images')
    os.makedirs(images_dir, exist_ok=True)

    # 获取两个输入文件夹中的图片列表并排序
    def get_number(filename):
        # 从文件名中提取数字
        return int(''.join(filter(str.isdigit, filename)))

    # 获取并排序图片
    images1 = sorted(
        [f for f in os.listdir(input_dir1) if f.endswith(('.jpg', '.png', '.jpeg'))],
        key=get_number,
        reverse=True  # 文件夹1倒序
    )
    images2 = sorted(
        [f for f in os.listdir(input_dir2) if f.endswith(('.jpg', '.png', '.jpeg'))],
        key=get_number
    )

    # 复制并重命名图片
    idx = 0
    # 首先处理文件夹1的图片（倒序）
    for img in images1:
        src = os.path.join(input_dir1, img)
        dst = os.path.join(images_dir, f'{idx:06d}.jpg')  # 使用6位数字命名
        shutil.copy2(src, dst)
        idx += 1

    # 然后处理文件夹2的图片
    for img in images2:
        src = os.path.join(input_dir2, img)
        dst = os.path.join(images_dir, f'{idx:06d}.jpg')  # 使用6位数字命名
        shutil.copy2(src, dst)
        idx += 1

    return images_dir

def create_video(images_dir, output_dir, fps=30):
    """
    从图片序列创建视频
    """
    # 获取所有图片并按数字顺序排序
    images = sorted(
        [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))],
        key=lambda x: int(os.path.splitext(x)[0])  # 按文件名中的数字排序
    )

    if not images:
        raise ValueError("没有找到图片文件")

    # 读取第一张图片获取尺寸
    first_image = cv2.imread(os.path.join(images_dir, images[0]))
    height, width = first_image.shape[:2]

    # 创建视频写入器
    video_path = os.path.join(output_dir, 'merged_video.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

    # 将图片写入视频
    print("\n正在生成视频...")
    for i, img_name in enumerate(images):
        img_path = os.path.join(images_dir, img_name)
        frame = cv2.imread(img_path)
        if frame is not None:
            video_writer.write(frame)
            print(f"\r处理进度: {i+1}/{len(images)}", end="", flush=True)
        else:
            print(f"\n警告：无法读取图片 {img_path}")

    video_writer.release()
    print(f"\n视频已生成: {video_path}")
    return video_path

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

def run_command(command):
    """运行命令并实时显示输出"""
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8'
    )
    
    while True:
        output = process.stdout.readline()
        if output == '' and process.poll() is not None:
            break
        if output:
            print(output.strip())
    
    rc = process.poll()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, command)

def run_colmap(images_dir, workspace_dir, use_gpu=True):
    """
    运行COLMAP重建，使用分步骤的方式以获得更好的控制
    """
    print("\n开始运行 COLMAP 重建...")
    print(f"工作空间: {workspace_dir}")
    print(f"图像目录: {images_dir}")
    print(f"使用 GPU: {'是' if use_gpu else '否'}")

    # 创建必要的目录
    sparse_dir = os.path.join(workspace_dir, '3d', 'sparse')
    os.makedirs(sparse_dir, exist_ok=True)
    
    # 数据库路径
    database_path = os.path.join(workspace_dir, 'database.db')
    
    try:
        # 1. 特征提取
        print("\n1. 正在进行特征提取...")
        feature_extractor_cmd = [
            'colmap', 'feature_extractor',
            '--database_path', database_path,
            '--image_path', images_dir,
            '--SiftExtraction.use_gpu', '1' if use_gpu else '0',
            '--SiftExtraction.max_num_features', '4096',
            '--SiftExtraction.max_image_size', '1600'
        ]
        run_command(feature_extractor_cmd)

        # 2. 特征匹配
        print("\n2. 正在进行特征匹配...")
        matcher_cmd = [
            'colmap', 'sequential_matcher',
            '--database_path', database_path,
            '--SiftMatching.use_gpu', '1' if use_gpu else '0',
            '--SiftMatching.max_ratio', '0.8',
            '--SiftMatching.max_distance', '0.7',
            '--SiftMatching.max_num_matches', '10000',
            '--SequentialMatching.overlap', '10',
            '--SequentialMatching.quadratic_overlap', '0'
        ]
        run_command(matcher_cmd)

        # 3. 稀疏重建
        print("\n3. 正在进行稀疏重建...")
        mapper_cmd = [
            'colmap', 'mapper',
            '--database_path', database_path,
            '--image_path', images_dir,
            '--output_path', sparse_dir,
            '--Mapper.ba_global_max_num_iterations', '10',
            '--Mapper.ba_local_max_num_iterations', '10',
            '--Mapper.ba_global_max_refinements', '2',
            '--Mapper.ba_local_max_refinements', '2',
            '--Mapper.max_num_models', '1',
            '--Mapper.extract_colors', '1'
        ]
        run_command(mapper_cmd)

        print(f"\nCOLMAP 重建完成。")
        print(f"结果保存在: {sparse_dir}")

    except FileNotFoundError:
        print("\n[错误] COLMAP 未找到。")
        print("请确保 COLMAP 已安装并已添加到系统的 PATH 环境变量中。")
        exit(1)
    except subprocess.CalledProcessError:
        print(f"\n[错误] COLMAP 运行时出错。请检查上面的日志输出。")
        exit(1)

def main():
    parser = argparse.ArgumentParser(description='合并两个图片文件夹并生成视频')
    parser.add_argument('input_dir1', help='第一个输入图片文件夹（将被倒序排列）')
    parser.add_argument('input_dir2', help='第二个输入图片文件夹')
    parser.add_argument('output_dir', help='输出目录')
    parser.add_argument('--fps', type=int, default=30, help='视频帧率')
    
    args = parser.parse_args()
    if args.input_dir1 != args.input_dir2:
        # 将路径转换为绝对路径
        input_dir1 = Path(args.input_dir1).resolve()
        input_dir2 = Path(args.input_dir2).resolve()
        output_dir = Path(args.output_dir).resolve()

        # 检查输入目录是否存在
        if not input_dir1.exists() or not input_dir1.is_dir():
            print(f"[错误] 输入文件夹1不存在: {input_dir1}")
            return
        if not input_dir2.exists() or not input_dir2.is_dir():
            print(f"[错误] 输入文件夹2不存在: {input_dir2}")
            return

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        # 合并并重命名图片
        print("\n正在合并和重命名图片...")
        images_dir = merge_images(input_dir1, input_dir2, output_dir)
        print(f"图片已合并到: {images_dir}")

        # 生成视频
        create_video(images_dir, output_dir, args.fps)
    else:
        images_dir = args.input_dir1
        output_dir = args.output_dir
    run_colmap(images_dir, output_dir)

if __name__ == "__main__":
    main()