import cv2
import numpy as np
import torch


def erode_mask(mask, kernel_size=3, iterations=1, kernel_type='ellipse'):
    """
    对mask进行腐蚀操作
    
    Args:
        mask: 输入的mask，可以是numpy array或torch tensor，值为0或255
        kernel_size: 腐蚀核的大小，必须是奇数
        iterations: 腐蚀迭代次数
        kernel_type: 腐蚀核类型，'ellipse', 'rect', 'cross' 或 'diamond'
    
    Returns:
        腐蚀后的mask，与输入类型相同
    """
    # 确保kernel_size是奇数
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    # 转换为numpy array进行处理
    if torch.is_tensor(mask):
        mask_np = mask.detach().cpu().numpy()
        is_tensor = True
    else:
        mask_np = mask.copy()
        is_tensor = False
    
    # 确保mask是2D的
    if mask_np.ndim == 3:
        if mask_np.shape[0] == 1:  # [1, H, W]
            mask_np = mask_np.squeeze(0)
        elif mask_np.shape[2] == 1:  # [H, W, 1]
            mask_np = mask_np.squeeze(-1)
        elif mask_np.shape[0] == 3:  # [3, H, W] - 取第一个通道
            mask_np = mask_np[0]
        else:
            raise ValueError(f"Unsupported mask shape: {mask_np.shape}")
    
    # 确保mask是uint8类型
    if mask_np.dtype != np.uint8:
        mask_np = mask_np.astype(np.uint8)
    
    # 创建腐蚀核
    if kernel_type == 'ellipse':
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    elif kernel_type == 'rect':
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    elif kernel_type == 'cross':
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel_size, kernel_size))
    elif kernel_type == 'diamond':
        # 创建菱形核
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.uint8)
        center = kernel_size // 2
        for i in range(kernel_size):
            for j in range(kernel_size):
                if abs(i - center) + abs(j - center) <= center:
                    kernel[i, j] = 1
    else:
        raise ValueError(f"Unsupported kernel type: {kernel_type}")
    
    # 执行腐蚀操作
    eroded_mask = cv2.erode(mask_np, kernel, iterations=iterations)
    
    # 转换回原始类型
    if is_tensor:
        eroded_mask = torch.from_numpy(eroded_mask).to(mask.device)
        if mask.dtype != torch.uint8:
            eroded_mask = eroded_mask.to(mask.dtype)
    
    return eroded_mask


def dilate_mask(mask, kernel_size=3, iterations=1, kernel_type='ellipse'):
    """
    对mask进行膨胀操作
    
    Args:
        mask: 输入的mask，可以是numpy array或torch tensor，值为0或255
        kernel_size: 膨胀核的大小，必须是奇数
        iterations: 膨胀迭代次数
        kernel_type: 膨胀核类型，'ellipse', 'rect', 'cross' 或 'diamond'
    
    Returns:
        膨胀后的mask，与输入类型相同
    """
    # 确保kernel_size是奇数
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    # 转换为numpy array进行处理
    if torch.is_tensor(mask):
        mask_np = mask.detach().cpu().numpy()
        is_tensor = True
    else:
        mask_np = mask.copy()
        is_tensor = False
    
    # 确保mask是2D的
    if mask_np.ndim == 3:
        if mask_np.shape[0] == 1:  # [1, H, W]
            mask_np = mask_np.squeeze(0)
        elif mask_np.shape[2] == 1:  # [H, W, 1]
            mask_np = mask_np.squeeze(-1)
        elif mask_np.shape[0] == 3:  # [3, H, W] - 取第一个通道
            mask_np = mask_np[0]
        else:
            raise ValueError(f"Unsupported mask shape: {mask_np.shape}")
    
    # 确保mask是uint8类型
    if mask_np.dtype != np.uint8:
        mask_np = mask_np.astype(np.uint8)
    
    # 创建膨胀核
    if kernel_type == 'ellipse':
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    elif kernel_type == 'rect':
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    elif kernel_type == 'cross':
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel_size, kernel_size))
    elif kernel_type == 'diamond':
        # 创建菱形核
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.uint8)
        center = kernel_size // 2
        for i in range(kernel_size):
            for j in range(kernel_size):
                if abs(i - center) + abs(j - center) <= center:
                    kernel[i, j] = 1
    else:
        raise ValueError(f"Unsupported kernel type: {kernel_type}")
    
    # 执行膨胀操作
    dilated_mask = cv2.dilate(mask_np, kernel, iterations=iterations)
    
    # 转换回原始类型
    if is_tensor:
        dilated_mask = torch.from_numpy(dilated_mask).to(mask.device)
        if mask.dtype != torch.uint8:
            dilated_mask = dilated_mask.to(mask.dtype)
    
    return dilated_mask


def morphological_operations(mask, operation='erode', kernel_size=3, iterations=1, kernel_type='ellipse'):
    """
    对mask进行形态学操作
    
    Args:
        mask: 输入的mask，可以是numpy array或torch tensor，值为0或255
        operation: 操作类型，'erode', 'dilate', 'open', 'close'
        kernel_size: 核的大小，必须是奇数
        iterations: 迭代次数
        kernel_type: 核类型，'ellipse', 'rect', 'cross' 或 'diamond'
    
    Returns:
        处理后的mask，与输入类型相同
    """
    if operation == 'erode':
        return erode_mask(mask, kernel_size, iterations, kernel_type)
    elif operation == 'dilate':
        return dilate_mask(mask, kernel_size, iterations, kernel_type)
    elif operation == 'open':
        # 开运算：先腐蚀后膨胀
        eroded = erode_mask(mask, kernel_size, iterations, kernel_type)
        return dilate_mask(eroded, kernel_size, iterations, kernel_type)
    elif operation == 'close':
        # 闭运算：先膨胀后腐蚀
        dilated = dilate_mask(mask, kernel_size, iterations, kernel_type)
        return erode_mask(dilated, kernel_size, iterations, kernel_type)
    else:
        raise ValueError(f"Unsupported operation: {operation}")


def process_mask_dict(masks_dict, operation='erode', kernel_size=3, iterations=1, kernel_type='ellipse'):
    """
    对masks_dict中的所有mask进行形态学操作
    
    Args:
        masks_dict: 包含多个mask的字典，key为frame_idx，value为mask
        operation: 操作类型，'erode', 'dilate', 'open', 'close'
        kernel_size: 核的大小，必须是奇数
        iterations: 迭代次数
        kernel_type: 核类型，'ellipse', 'rect', 'cross' 或 'diamond'
    
    Returns:
        处理后的masks_dict
    """
    processed_masks = {}
    
    for frame_idx, mask in masks_dict.items():
        processed_mask = morphological_operations(
            mask, operation, kernel_size, iterations, kernel_type
        )
        processed_masks[frame_idx] = processed_mask
    
    return processed_masks


def save_mask_comparison(original_mask, processed_mask, save_path):
    """
    保存原始mask和处理后mask的对比图
    
    Args:
        original_mask: 原始mask，numpy array或torch tensor
        processed_mask: 处理后的mask，numpy array或torch tensor
        save_path: 保存路径
    """
    import matplotlib.pyplot as plt
    
    # 转换为numpy array
    if torch.is_tensor(original_mask):
        original_np = original_mask.detach().cpu().numpy()
    else:
        original_np = original_mask.copy()
    
    if torch.is_tensor(processed_mask):
        processed_np = processed_mask.detach().cpu().numpy()
    else:
        processed_np = processed_mask.copy()
    
    # 确保是2D的
    if original_np.ndim == 3:
        if original_np.shape[0] == 1:
            original_np = original_np.squeeze(0)
        elif original_np.shape[2] == 1:
            original_np = original_np.squeeze(-1)
        elif original_np.shape[0] == 3:
            original_np = original_np[0]
    
    if processed_np.ndim == 3:
        if processed_np.shape[0] == 1:
            processed_np = processed_np.squeeze(0)
        elif processed_np.shape[2] == 1:
            processed_np = processed_np.squeeze(-1)
        elif processed_np.shape[0] == 3:
            processed_np = processed_np[0]
    
    # 创建图像
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 显示原始mask
    axes[0].imshow(original_np, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title('Original Mask')
    axes[0].axis('off')
    
    # 显示处理后的mask
    axes[1].imshow(processed_np, cmap='gray', vmin=0, vmax=255)
    axes[1].set_title('Processed Mask')
    axes[1].axis('off')
    
    # 显示叠加对比
    overlay = np.zeros((*original_np.shape, 3), dtype=np.uint8)
    original_bool = original_np > 127
    processed_bool = processed_np > 127
    overlap = original_bool & processed_bool
    
    overlay[original_bool, 0] = 255  # 红色：原始mask
    overlay[processed_bool, 1] = 255  # 绿色：处理后mask
    overlay[overlap, 0] = 255  # 黄色：重叠区域
    overlay[overlap, 1] = 255
    
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay (Red: Original, Green: Processed, Yellow: Overlap)')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Mask comparison saved to: {save_path}")


def visualize_mask_dict_comparison(original_masks_dict, processed_masks_dict, save_dir=None, 
                                  sample_frames=None, **kwargs):
    """
    可视化masks_dict的对比
    
    Args:
        original_masks_dict: 原始masks字典
        processed_masks_dict: 处理后的masks字典
        save_dir: 保存目录，如果为None则显示图像
        sample_frames: 要可视化的帧索引列表，如果为None则显示所有帧
        **kwargs: 传递给visualize_mask_comparison的参数
    """
    import os
    
    if sample_frames is None:
        sample_frames = list(original_masks_dict.keys())
    
    for frame_idx in sample_frames:
        if frame_idx in original_masks_dict and frame_idx in processed_masks_dict:
            original_mask = original_masks_dict[frame_idx]
            processed_mask = processed_masks_dict[frame_idx]
            
            title = f"Frame {frame_idx} Mask Comparison"
            
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, f"mask_comparison_frame_{frame_idx:03d}.png")
            else:
                save_path = None
            
            visualize_mask_comparison(
                original_mask, processed_mask, 
                save_path=save_path, title=title, **kwargs
            )


def create_mask_animation(original_masks_dict, processed_masks_dict, save_path, fps=10, **kwargs):
    """
    创建mask对比的动画
    
    Args:
        original_masks_dict: 原始masks字典
        processed_masks_dict: 处理后的masks字典
        save_path: 保存路径
        fps: 帧率
        **kwargs: 传递给visualize_mask_comparison的参数
    """
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    from matplotlib.patches import Patch
    
    # 获取所有帧
    frame_indices = sorted(list(original_masks_dict.keys()))
    
    # 创建图像
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    def animate(frame_idx):
        if frame_idx not in original_masks_dict or frame_idx not in processed_masks_dict:
            return
        
        original_mask = original_masks_dict[frame_idx]
        processed_mask = processed_masks_dict[frame_idx]
        
        # 转换为numpy array
        if torch.is_tensor(original_mask):
            original_np = original_mask.detach().cpu().numpy()
        else:
            original_np = original_mask.copy()
        
        if torch.is_tensor(processed_mask):
            processed_np = processed_mask.detach().cpu().numpy()
        else:
            processed_np = processed_mask.copy()
        
        # 确保是2D的
        if original_np.ndim == 3:
            if original_np.shape[0] == 1:
                original_np = original_np.squeeze(0)
            elif original_np.shape[2] == 1:
                original_np = original_np.squeeze(-1)
            elif original_np.shape[0] == 3:
                original_np = original_np[0]
        
        if processed_np.ndim == 3:
            if processed_np.shape[0] == 1:
                processed_np = processed_np.squeeze(0)
            elif processed_np.shape[2] == 1:
                processed_np = processed_np.squeeze(-1)
            elif processed_np.shape[0] == 3:
                processed_np = processed_np[0]
        
        # 清除之前的图像
        for ax in axes:
            ax.clear()
        
        # 显示原始mask
        axes[0].imshow(original_np, cmap='gray', vmin=0, vmax=255)
        axes[0].set_title(f'Original Mask - Frame {frame_idx}')
        axes[0].axis('off')
        
        # 显示处理后的mask
        axes[1].imshow(processed_np, cmap='gray', vmin=0, vmax=255)
        axes[1].set_title(f'Processed Mask - Frame {frame_idx}')
        axes[1].axis('off')
        
        # 显示叠加对比
        overlay = np.zeros((*original_np.shape, 3), dtype=np.uint8)
        original_bool = original_np > 127
        processed_bool = processed_np > 127
        overlap = original_bool & processed_bool
        
        overlay[original_bool, 0] = 255
        overlay[processed_bool, 1] = 255
        overlay[overlap, 0] = 255
        overlay[overlap, 1] = 255
        
        axes[2].imshow(overlay)
        axes[2].set_title(f'Overlay - Frame {frame_idx}')
        axes[2].axis('off')
        
        # 添加图例
        legend_elements = [
            Patch(color='red', label='Original Only'),
            Patch(color='green', label='Processed Only'),
            Patch(color='yellow', label='Overlap')
        ]
        axes[2].legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.0, 1.0))
    
    # 创建动画
    anim = animation.FuncAnimation(fig, animate, frames=frame_indices, interval=1000//fps, repeat=True)
    
    # 保存动画
    anim.save(save_path, writer='pillow', fps=fps)
    print(f"Animation saved to: {save_path}")
    
    plt.close() 