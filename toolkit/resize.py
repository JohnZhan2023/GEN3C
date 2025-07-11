import os
import cv2
import numpy as np
import argparse
from typing import Tuple, Union


def crop_image(image: Union[str, np.ndarray], target_height: int, target_width: int) -> np.ndarray:
    """
    将图片裁剪到指定尺寸，保持宽高比并居中裁剪。
    
    Args:
        image: 输入图片路径或numpy数组
        target_height: 目标高度
        target_width: 目标宽度
    
    Returns:
        裁剪后的图片numpy数组
    """
    # 如果输入是路径，读取图片
    if isinstance(image, str):
        img = cv2.imread(image)
        if img is None:
            raise FileNotFoundError(f"无法读取图片: {image}")
    else:
        img = image.copy()

    # 获取原始尺寸
    height, width = img.shape[:2]
    
    # 计算目标宽高比和原始宽高比
    target_ratio = target_width / target_height
    original_ratio = width / height
    
    if original_ratio > target_ratio:
        # 原图过宽，需要在宽度上裁剪
        new_width = int(height * target_ratio)
        start_x = (width - new_width) // 2
        img = img[:, start_x:start_x + new_width]
    else:
        # 原图过高，需要在高度上裁剪
        new_height = int(width / target_ratio)
        start_y = (height - new_height) // 2
        img = img[start_y:start_y + new_height]
    
    # 调整到目标尺寸
    img = cv2.resize(img, (target_width, target_height))
    
    return img


def process_directory(input_path: str, output_path: str, target_height: int, target_width: int) -> None:
    """
    处理整个目录下的图片。
    
    Args:
        input_path: 输入目录或单个图片路径
        output_path: 输出目录
        target_height: 目标高度
        target_width: 目标宽度
    """
    # 确保输出目录存在
    os.makedirs(output_path, exist_ok=True)
    
    # 如果输入是目录
    if os.path.isdir(input_path):
        # 获取所有图片文件
        image_files = [f for f in os.listdir(input_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        for image_file in image_files:
            input_image_path = os.path.join(input_path, image_file)
            output_image_path = os.path.join(output_path, image_file)
            
            try:
                # 裁剪图片
                cropped_image = crop_image(input_image_path, target_height, target_width)
                # 保存图片
                cv2.imwrite(output_image_path, cropped_image)
                print(f"处理成功: {image_file}")
            except Exception as e:
                print(f"处理失败 {image_file}: {str(e)}")
    
    # 如果输入是单个文件
    elif os.path.isfile(input_path):
        filename = os.path.basename(input_path)
        output_image_path = os.path.join(output_path, filename)
        
        try:
            # 裁剪图片
            cropped_image = crop_image(input_path, target_height, target_width)
            # 保存图片
            cv2.imwrite(output_image_path, cropped_image)
            print(f"处理成功: {filename}")
        except Exception as e:
            print(f"处理失败 {filename}: {str(e)}")
    
    else:
        raise ValueError(f"无效的输入路径: {input_path}")


def main():
    parser = argparse.ArgumentParser(description='将图片裁剪为指定尺寸')
    parser.add_argument('--input_path', type=str, help='输入图片路径或目录')
    parser.add_argument('--output_path', type=str, help='输出目录')
    parser.add_argument('--height', type=int, default=704, help='目标高度 (默认: 704)')
    parser.add_argument('--width', type=int, default=1280, help='目标宽度 (默认: 1080)')
    
    args = parser.parse_args()
    
    try:
        process_directory(args.input_path, args.output_path, args.height, args.width)
        print("所有图片处理完成！")
    except Exception as e:
        print(f"发生错误: {str(e)}")


if __name__ == "__main__":
    main() 