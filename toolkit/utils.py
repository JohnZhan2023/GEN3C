import os
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

def create_gradient_mask(mask, max_distance=50, alpha=1.0):
    """
    创建一个基于距离的渐变mask
    
    Args:
        mask (np.ndarray): 原始二值mask，形状为[H, W]，值为0或1/255
        max_distance (int): 最大距离阈值，超过此距离的权重将保持不变
        alpha (float): 控制渐变的陡峭程度的参数
    
    Returns:
        np.ndarray: 渐变mask，形状为[H, W]，值范围[0,1]
    """
    # 确保mask是二值的
    binary_mask = (mask > 0).astype(np.uint8)
    
    # 计算到mask边界的距离
    distance = distance_transform_edt(1 - binary_mask)
    
    # 将距离归一化到[0,1]范围，并应用sigmoid函数使渐变更平滑
    distance = np.clip(distance, 0, max_distance)
    gradient = distance / max_distance
    gradient = 1 / (1 + np.exp(-alpha * (gradient - 0.5)))
    
    return gradient.astype(np.float32)

def images_to_mp4(images_dir, output_mp4, fps=30, size=None):
    # 获取所有图片文件并排序
    images = [img for img in os.listdir(images_dir) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
    images.sort()
    if not images:
        raise ValueError("images目录下没有图片！")
    # 读取第一张图片确定分辨率
    first_image = cv2.imread(os.path.join(images_dir, images[0]))
    if size is None:
        h, w = first_image.shape[:2]
        size = (w, h)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_mp4, fourcc, fps, size)
    for img_name in images:
        img_path = os.path.join(images_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.resize(img, size)
        out.write(img)
    out.release()
    print(f"视频已保存到: {output_mp4}")