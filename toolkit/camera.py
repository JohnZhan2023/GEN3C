import numpy as np
import torch

class Camera:
    def __init__(self, img_id, load_path):
        data = np.load(load_path)
        self.K = torch.from_numpy(data["K"]).float()
        self.camtoworld = torch.from_numpy(data["camtoworld"]).float()
        self.worldtocam = torch.linalg.inv(self.camtoworld)
        self.img_id = img_id
        self.width = 720
        self.height = 480
        # 保存原始的内参矩阵，用于后续缩放
        self.K_original = self.K.clone()
        self.set_resolution(self.width, self.height)


    def set_resolution(self, width, height):
        # 原始分辨率是576x576
        original_width = 576
        original_height = 576
        
        # 计算缩放比例 - 使用统一的缩放因子避免变形
        scale_x = width / original_width
        scale_y = height / original_height
        
        # 使用较小的缩放因子来保持宽高比，避免图像变形
        scale = min(scale_x, scale_y)
        
        # 更新内参矩阵K，保持图像中心不变
        # 焦距按统一比例缩放
        self.K[0, 0] = self.K_original[0, 0] * scale  # fx
        self.K[1, 1] = self.K_original[1, 1] * scale  # fy
        
        # 主点坐标需要调整以保持图像中心不变
        # 原始主点相对于原始图像中心的偏移
        original_center_x = original_width / 2
        original_center_y = original_height / 2
        original_offset_x = self.K_original[0, 2] - original_center_x
        original_offset_y = self.K_original[1, 2] - original_center_y
        
        # 新的图像中心
        new_center_x = width / 2
        new_center_y = height / 2
        
        # 新的主点坐标 = 新中心 + 统一缩放后的偏移
        self.K[0, 2] = new_center_x + original_offset_x * scale  # cx
        self.K[1, 2] = new_center_y + original_offset_y * scale  # cy
        
        # 更新分辨率
        self.width = width
        self.height = height

    def to(self, device):
        self.K = self.K.to(device)
        self.K_original = self.K_original.to(device)
        self.camtoworld = self.camtoworld.to(device)
        self.worldtocam = self.worldtocam.to(device)
        return self