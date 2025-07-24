import os
import subprocess
import argparse

def run_colmap(image_folder, output_folder, use_automatic_reconstructor=True, use_sequential_matcher=False):
    """
    使用COLMAP处理图片文件夹并生成稀疏重建结果。

    参数:
        image_folder (str): 包含输入图片的文件夹路径。
        output_folder (str): 用于存放COLMAP输出结果的文件夹路径。
        use_automatic_reconstructor (bool): 是否使用 automatic_reconstructor。
        use_sequential_matcher (bool): 在手动流程中，是否使用 sequential_matcher 替代 exhaustive_matcher。
    """

    # 检查colmap可执行文件是否存在
    colmap_executable = "colmap"
    try:
        subprocess.run([colmap_executable, "help"], capture_output=True, check=True, text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("错误: 'colmap' 可执行文件未找到。")
        print("请确保COLMAP已安装并已将其添加到系统的PATH环境变量中。")
        return

    # 确保输出文件夹存在，并建议清空
    if os.path.exists(output_folder) and len(os.listdir(output_folder)) > 0:
        print(f"警告: 输出文件夹 '{output_folder}' 不为空。为避免参数冲突导致的错误，强烈建议清空该文件夹后再运行。")
        # input("按 Enter 继续，或按 Ctrl+C 退出并手动清空文件夹...") # 如果需要交互式确认，可以取消此行注释

    os.makedirs(output_folder, exist_ok=True)
    
    database_path = os.path.join(output_folder, "database.db")

    if use_automatic_reconstructor:
        print("--- 使用 COLMAP Automatic Reconstructor ---")
        # 注意: automatic_reconstructor 已经很快了，质量参数是主要的速度/精度控制器
        # --quality low 会非常快
        cmd = [
            colmap_executable, "automatic_reconstructor",
            "--workspace_path", output_folder,
            "--image_path", image_folder,
            "--data_type", "video",  # 如果是序列图像，'video' 选项会启用序列匹配，从而提速
            "--quality", "high", # 追求速度可以改为 "medium" 或 "low"
            "--single_camera", "1" # 强制所有图片使用同一个相机模型
        ]
        print(f"执行命令: {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"自动重建失败，错误码: {e.returncode}")
            return
    else:
        print("--- 手动执行 COLMAP 重建流程 ---")
        sparse_folder = os.path.join(output_folder, "sparse")
        os.makedirs(sparse_folder, exist_ok=True)

        # 1. 特征提取 (关键改动在这里)
        print("\n--- 1. 特征提取 ---")
        cmd_feature_extractor = [
            colmap_executable, "feature_extractor",
            "--database_path", database_path,
            "--image_path", image_folder,
            "--ImageReader.camera_model", "PINHOLE",
            "--ImageReader.single_camera", "1",  # <--- 这是关键！强制所有图片共享一个内参模型
            "--SiftExtraction.use_gpu", "1"
        ]
        print(f"执行命令: {' '.join(cmd_feature_extractor)}")
        try:
            subprocess.run(cmd_feature_extractor, check=True)
        except subprocess.CalledProcessError as e:
            print(f"特征提取失败，错误码: {e.returncode}")
            return

        # 2. 特征匹配 (关键改动在这里)
        print("\n--- 2. 特征匹配 ---")
        if use_sequential_matcher:
            print("--- 使用 Sequential Matcher (快速，适用于有序图像) ---")
            cmd_matcher = [
                colmap_executable, "sequential_matcher",
                "--database_path", database_path,
                "--SequentialMatching.overlap", "10",  # 匹配当前图片和它之后的10张图片，可根据需要调整
                "--SiftMatching.use_gpu", "1"
            ]
        else:
            print("--- 使用 Exhaustive Matcher (慢速，适用于无序图像) ---")
            cmd_matcher = [
                colmap_executable, "exhaustive_matcher",
                "--database_path", database_path,
                "--SiftMatching.use_gpu", "1"
            ]
        
        print(f"执行命令: {' '.join(cmd_matcher)}")
        try:
            subprocess.run(cmd_matcher, check=True)
        except subprocess.CalledProcessError as e:
            print(f"特征匹配失败，错误码: {e.returncode}")
            return

        # 3. 稀疏重建 (建图)
        print("\n--- 3. 稀疏重建 ---")
        cmd_mapper = [
            colmap_executable, "mapper",
            "--database_path", database_path,
            "--image_path", image_folder,
            "--output_path", sparse_folder
        ]
        print(f"执行命令: {' '.join(cmd_mapper)}")
        try:
            subprocess.run(cmd_mapper, check=True)
        except subprocess.CalledProcessError as e:
            print(f"稀疏重建失败，错误码: {e.returncode}")
            return

    print(f"\n处理完成！COLMAP格式的数据已生成在: {output_folder}")
    print(f"你现在可以使用COLMAP的GUI来查看结果: colmap gui --project_path {output_folder}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="使用COLMAP处理图片文件夹并生成稀疏重建数据。")
    parser.add_argument("image_folder", help="包含输入图片的文件夹路径。")
    parser.add_argument("output_folder", help="用于存放COLMAP输出结果的文件夹路径。")
    parser.add_argument("--manual", action="store_true", help="使用手动的分步重建流程，而不是自动重建器。")
    parser.add_argument("--use_sequential_matcher", action="store_true", 
                        help="在手动流程(--manual)中，使用快速的序列匹配器。要求图片大致按顺序排列。")

    args = parser.parse_args()

    use_auto = not args.manual

    run_colmap(args.image_folder, args.output_folder, 
               use_automatic_reconstructor=use_auto, 
               use_sequential_matcher=args.use_sequential_matcher)