# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
from einops import rearrange

from cosmos_predict1.diffusion.inference.forward_warp_utils_pytorch import (
    forward_warp,
    reliable_depth_mask_range_batch,
    unproject_points,
)
from cosmos_predict1.diffusion.inference.camera_utils import align_depth

class Cache3D_Base:
    def __init__(
        self,
        input_image,
        input_depth,
        input_w2c,
        input_intrinsics,
        input_mask=None,
        input_format=None,
        input_points=None,
        weight_dtype=torch.float32,
        is_depth=True,
        device="cuda",
        filter_points_threshold=1.0,
        foreground_masking=False,
    ):
        # 添加相机参数列表
        self.camera_extrinsics = []  # 存储所有相机外参 [w2c matrices]
        self.camera_intrinsics = []  # 存储所有相机内参 [intrinsics matrices]
        self.image_names = []        # 存储图像名称
        self.next_image_id = 1       # COLMAP中图像ID从1开始

        # 存储初始相机参数
        self.camera_extrinsics.append(input_w2c.cpu().numpy())
        self.camera_intrinsics.append(input_intrinsics.cpu().numpy())
        self.image_names.append(f"frame_{self.next_image_id:05d}.jpg")
        self.next_image_id += 1

        """
        input_image: Tensor with varying dimensions.
        input_format: List of dimension labels corresponding to input_image's dimensions.
                      E.g., ['B', 'C', 'H', 'W'], ['B', 'F', 'C', 'H', 'W'], etc.
        """
        self.weight_dtype = weight_dtype
        self.is_depth = is_depth
        self.device = device
        self.filter_points_threshold = filter_points_threshold
        self.foreground_masking = foreground_masking
        if input_format is None:
            assert input_image.dim() == 4
            input_format = ["B", "C", "H", "W"]

        # Map dimension names to their indices in input_image
        format_to_indices = {dim: idx for idx, dim in enumerate(input_format)}
        input_shape = input_image.shape
        if input_mask is not None:
            input_image = torch.cat([input_image, input_mask], dim=format_to_indices.get("C"))

        # B (batch size), F (frame count), N dimensions: no aggregation during warping.
        # Only broadcasting over F to match the target w2c.
        # V: aggregate via concatenation or duster
        B = input_shape[format_to_indices.get("B", 0)] if "B" in format_to_indices else 1  # batch
        F = input_shape[format_to_indices.get("F", 0)] if "F" in format_to_indices else 1  # frame
        N = input_shape[format_to_indices.get("N", 0)] if "N" in format_to_indices else 1  # buffer
        V = input_shape[format_to_indices.get("V", 0)] if "V" in format_to_indices else 1  # view
        H = input_shape[format_to_indices.get("H", 0)] if "H" in format_to_indices else None
        W = input_shape[format_to_indices.get("W", 0)] if "W" in format_to_indices else None

        # Desired dimension order
        desired_dims = ["B", "F", "N", "V", "C", "H", "W"]

        # Build permute order based on input_format
        permute_order = []
        for dim in desired_dims:
            idx = format_to_indices.get(dim)
            if idx is not None:
                permute_order.append(idx)
            else:
                # Placeholder for dimensions to be added later
                permute_order.append(None)

        # Remove None values for permute operation
        permute_indices = [idx for idx in permute_order if idx is not None]
        input_image = input_image.permute(*permute_indices)

        # Insert dimensions of size 1 where necessary
        for i, idx in enumerate(permute_order):
            if idx is None:
                input_image = input_image.unsqueeze(i)

        # Now input_image has the shape B x F x N x V x C x H x W
        if input_mask is not None:
            self.input_image, self.input_mask = input_image[:, :, :, :, :3], input_image[:, :, :, :, 3:]
            self.input_mask = self.input_mask.to("cpu")
        else:
            self.input_mask = None
            self.input_image = input_image
        self.input_image = self.input_image.to(weight_dtype).to("cpu")

        if input_points is not None:
            self.input_points = input_points.reshape(B, F, N, V, H, W, 3).to("cpu")
            self.input_depth = None
        else:
            input_depth = torch.nan_to_num(input_depth, nan=100)
            input_depth = torch.clamp(input_depth, min=0, max=100)
            if weight_dtype == torch.float16:
                input_depth = torch.clamp(input_depth, max=70)
            self.input_points = (
                self._compute_input_points(
                    input_depth.reshape(-1, 1, H, W),
                    input_w2c.reshape(-1, 4, 4),
                    input_intrinsics.reshape(-1, 3, 3),
                )
                .to(weight_dtype)
                .reshape(B, F, N, V, H, W, 3)
                .to("cpu")
            )
            self.input_depth = input_depth

        if self.filter_points_threshold < 1.0 and input_depth is not None:
            input_depth = input_depth.reshape(-1, 1, H, W)
            depth_mask = reliable_depth_mask_range_batch(input_depth, ratio_thresh=self.filter_points_threshold).reshape(B, F, N, V, 1, H, W)
            if self.input_mask is None:
                self.input_mask = depth_mask.to("cpu")
            else:
                self.input_mask = self.input_mask * depth_mask.to(self.input_mask.device)
        self.boundary_mask = None
        if foreground_masking:
            input_depth = input_depth.reshape(-1, 1, H, W)
            depth_mask = reliable_depth_mask_range_batch(input_depth)
            self.boundary_mask = (~depth_mask).reshape(B, F, N, V, 1, H, W).to("cpu")

    def _compute_input_points(self, input_depth, input_w2c, input_intrinsics):
        input_points = unproject_points(
            input_depth,
            input_w2c,
            input_intrinsics,
            is_depth=self.is_depth,
        )
        return input_points

    def update_cache(self):
        raise NotImplementedError

    def input_frame_count(self) -> int:
        return self.input_image.shape[1]

    def render_cache(self, target_w2cs, target_intrinsics, render_depth=False, start_frame_idx=0):
        bs, F_target, _, _ = target_w2cs.shape

        B, F, N, V, C, H, W = self.input_image.shape
        assert bs == B

        target_w2cs = target_w2cs.reshape(B, F_target, 1, 4, 4).expand(B, F_target, N, 4, 4).reshape(-1, 4, 4)
        target_intrinsics = (
            target_intrinsics.reshape(B, F_target, 1, 3, 3).expand(B, F_target, N, 3, 3).reshape(-1, 3, 3)
        )

        first_images = rearrange(self.input_image[:, start_frame_idx:start_frame_idx+F_target].expand(B, F_target, N, V, C, H, W), "B F N V C H W-> (B F N) V C H W").to(self.device)
        first_points = rearrange(
            self.input_points[:, start_frame_idx:start_frame_idx+F_target].expand(B, F_target, N, V, H, W, 3), "B F N V H W C-> (B F N) V H W C"
        ).to(self.device)
        first_masks = rearrange(
            self.input_mask[:, start_frame_idx:start_frame_idx+F_target].expand(B, F_target, N, V, 1, H, W), "B F N V C H W-> (B F N) V C H W"
        ).to(self.device) if self.input_mask is not None else None
        boundary_masks = rearrange(
            self.boundary_mask.expand(B, F_target, N, V, 1, H, W), "B F N V C H W-> (B F N) V C H W"
        ) if self.boundary_mask is not None else None

        if first_images.shape[1] == 1:
            warp_chunk_size = 2
            rendered_warp_images = []
            rendered_warp_masks = []
            rendered_warp_depth = []
            rendered_warped_flows = []

            first_images = first_images.squeeze(1)
            first_points = first_points.squeeze(1)
            first_masks = first_masks.squeeze(1) if first_masks is not None else None
            for i in range(0, first_images.shape[0], warp_chunk_size):
                (
                    rendered_warp_images_chunk,
                    rendered_warp_masks_chunk,
                    rendered_warp_depth_chunk,
                    rendered_warped_flows_chunk,
                ) = forward_warp(
                    first_images[i : i + warp_chunk_size],
                    mask1=first_masks[i : i + warp_chunk_size] if first_masks is not None else None,
                    depth1=None,
                    transformation1=None,
                    transformation2=target_w2cs[i : i + warp_chunk_size],
                    intrinsic1=target_intrinsics[i : i + warp_chunk_size],
                    intrinsic2=target_intrinsics[i : i + warp_chunk_size],
                    render_depth=render_depth,
                    world_points1=first_points[i : i + warp_chunk_size],
                    foreground_masking=self.foreground_masking,
                    boundary_mask=boundary_masks[i : i + warp_chunk_size, 0, 0] if boundary_masks is not None else None
                )
                rendered_warp_images.append(rendered_warp_images_chunk)
                rendered_warp_masks.append(rendered_warp_masks_chunk)
                rendered_warp_depth.append(rendered_warp_depth_chunk)
                rendered_warped_flows.append(rendered_warped_flows_chunk)
            rendered_warp_images = torch.cat(rendered_warp_images, dim=0)
            rendered_warp_masks = torch.cat(rendered_warp_masks, dim=0)
            if render_depth:
                rendered_warp_depth = torch.cat(rendered_warp_depth, dim=0)
            rendered_warped_flows = torch.cat(rendered_warped_flows, dim=0)

        else:
            raise NotImplementedError

        pixels = rearrange(rendered_warp_images, "(b f n) c h w -> b f n c h w", b=bs, f=F_target, n=N)
        masks = rearrange(rendered_warp_masks, "(b f n) c h w -> b f n c h w", b=bs, f=F_target, n=N)
        if render_depth:
            pixels = rearrange(rendered_warp_depth, "(b f n) h w -> b f n h w", b=bs, f=F_target, n=N)
        return pixels, masks




class Cache3D_Buffer(Cache3D_Base):
    def __init__(self, frame_buffer_max=0, noise_aug_strength=0, generator=None, **kwargs):
        super().__init__(**kwargs)
        self.frame_buffer_max = frame_buffer_max
        self.noise_aug_strength = noise_aug_strength
        self.generator = generator

    def update_cache(self, new_image, new_depth, new_w2c, new_mask=None, new_intrinsics=None, depth_alignment=True, alignment_method="non_rigid"):  # 3D cache
        # 存储新的相机参数
        self.camera_extrinsics.append(new_w2c.cpu().numpy())
        self.camera_intrinsics.append(new_intrinsics.cpu().numpy())
        self.image_names.append(f"frame_{self.next_image_id:05d}.jpg")
        self.next_image_id += 1

        new_image = new_image.to(self.weight_dtype).to(self.device)
        new_depth = new_depth.to(self.weight_dtype).to(self.device)
        new_w2c = new_w2c.to(self.weight_dtype).to(self.device)
        if new_intrinsics is not None:
            new_intrinsics = new_intrinsics.to(self.weight_dtype).to(self.device)

        new_depth = torch.nan_to_num(new_depth, nan=1e4)
        new_depth = torch.clamp(new_depth, min=0, max=1e4)

        if depth_alignment:
            target_depth, target_mask = self.render_cache(
                new_w2c.unsqueeze(1), new_intrinsics.unsqueeze(1), render_depth=True
            )
            target_depth, target_mask = target_depth[:, :, 0], target_mask[:, :, 0]
            if alignment_method == "rigid":
                new_depth = (
                    align_depth(
                        new_depth.squeeze(),
                        target_depth.squeeze(),
                        target_mask.bool().squeeze(),
                    )
                    .reshape_as(new_depth)
                    .detach()
                )
            elif alignment_method == "non_rigid":
                with torch.enable_grad():
                    new_depth = (
                        align_depth(
                            new_depth.squeeze(),
                            target_depth.squeeze(),
                            target_mask.bool().squeeze(),
                            k=new_intrinsics.squeeze(),
                            c2w=torch.inverse(new_w2c.squeeze()),
                            alignment_method="non_rigid",
                            num_iters=100,
                            lambda_arap=0.1,
                            smoothing_kernel_size=3,
                        )
                        .reshape_as(new_depth)
                        .detach()
                    )
            else:
                raise NotImplementedError
        new_points = unproject_points(new_depth, new_w2c, new_intrinsics, is_depth=self.is_depth).cpu()
        new_image = new_image.cpu()

        if self.filter_points_threshold < 1.0:
            B, F, N, V, C, H, W = self.input_image.shape
            new_depth = new_depth.reshape(-1, 1, H, W)
            depth_mask = reliable_depth_mask_range_batch(new_depth, ratio_thresh=self.filter_points_threshold).reshape(B, 1, H, W)
            if new_mask is None:
                new_mask = depth_mask.to("cpu")
            else:
                new_mask = new_mask * depth_mask.to(new_mask.device)
        if new_mask is not None:
            new_mask = new_mask.cpu()
        if self.frame_buffer_max > 1:  # newest frame first
            if self.input_image.shape[2] < self.frame_buffer_max:
                self.input_image = torch.cat([new_image[:, None, None, None], self.input_image], 2)
                self.input_points = torch.cat([new_points[:, None, None, None], self.input_points], 2)
                if self.input_mask is not None:
                    self.input_mask = torch.cat([new_mask[:, None, None, None], self.input_mask], 2)
            else:
                self.input_image[:, :, 0] = new_image[:, None, None]
                self.input_points[:, :, 0] = new_points[:, None, None]
                if self.input_mask is not None:
                    self.input_mask[:, :, 0] = new_mask[:, None, None]
        else:
            self.input_image = new_image[:, None, None, None]
            self.input_points = new_points[:, None, None, None]

    def render_cache(
        self,
        target_w2cs,
        target_intrinsics,
        render_depth: bool = False,
        start_frame_idx: int = 0,  # For consistency with Cache4D
    ):
        assert start_frame_idx == 0, "start_frame_idx must be 0 for Cache3D_Buffer"

        output_device = target_w2cs.device
        target_w2cs = target_w2cs.to(self.weight_dtype).to(self.device)
        target_intrinsics = target_intrinsics.to(self.weight_dtype).to(self.device)
        pixels, masks = super().render_cache(
            target_w2cs, target_intrinsics, render_depth
        )
        if not render_depth:
            noise = torch.randn(pixels.shape, generator=self.generator, device=pixels.device, dtype=pixels.dtype)
            per_buffer_noise = (
                torch.arange(start=pixels.shape[2] - 1, end=-1, step=-1, device=pixels.device)
                * self.noise_aug_strength
            )
            pixels = pixels + noise * per_buffer_noise.reshape(1, 1, -1, 1, 1, 1)  # B, F, N, C, H, W
        return pixels.to(output_device), masks.to(output_device)

    def export_to_colmap(self, output_dir, sample_rate=10):
        """将缓存的相机参数和3D点云导出为COLMAP格式。
        
        Args:
            output_dir: 输出目录路径，将在其下创建sparse文件夹
            sample_rate: 点云采样率，每sample_rate个像素采样一个点
        """
        import os
        import numpy as np
        from scipy.spatial.transform import Rotation

        # 创建输出目录
        sparse_dir = os.path.join(output_dir, "sparse")
        os.makedirs(sparse_dir, exist_ok=True)

        # 1. 导出cameras.txt
        with open(os.path.join(sparse_dir, "cameras.txt"), "w") as f:
            f.write("# Camera list with one line of data per camera:\n")
            f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
            f.write("# Number of cameras: 1\n")
            
            # 使用第一个相机的内参作为参考
            intrinsics = self.camera_intrinsics[0]  # shape: (1, 3, 3) or (3, 3)
            H, W = self.input_image.shape[-2:]
            
            # 添加维度检查和调试信息
            print(f"Camera intrinsics shape: {intrinsics.shape}")
            
            # 处理批次维度
            if len(intrinsics.shape) == 3:
                intrinsics = intrinsics[0]  # 移除批次维度，现在应该是(3, 3)
            
            # 确保是numpy数组以便进行索引操作
            if not isinstance(intrinsics, np.ndarray):
                intrinsics = intrinsics.detach().cpu().numpy()
            
            print(f"Processed intrinsics shape: {intrinsics.shape}")
            print(f"Intrinsics matrix:\n{intrinsics}")
            
            # 安全地获取内参值
            fx = float(intrinsics[0, 0])
            fy = float(intrinsics[1, 1])
            cx = float(intrinsics[0, 2])
            cy = float(intrinsics[1, 2])
            
            print(f"Camera parameters: fx={fx}, fy={fy}, cx={cx}, cy={cy}")
            
            # 使用PINHOLE模型
            f.write(f"1 PINHOLE {W} {H} {fx} {fy} {cx} {cy}\n")

        # 2. 导出images.txt
        with open(os.path.join(sparse_dir, "images.txt"), "w") as f:
            f.write("# Image list with two lines of data per image:\n")
            f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
            f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
            
            point_tracks = {}  # 记录每个3D点在不同图像中的观测
            point_id = 1
            
            for img_id, (w2c, name) in enumerate(zip(self.camera_extrinsics, self.image_names), 1):
                # 从w2c矩阵提取旋转和平移
                R = w2c[:3, :3]
                t = w2c[:3, 3]
                
                # 转换为四元数
                rot = Rotation.from_matrix(R)
                quat = rot.as_quat()  # [x, y, z, w]
                qw, qx, qy, qz = quat[3], quat[0], quat[1], quat[2]  # 调整顺序为[w, x, y, z]
                
                # 生成2D观测点
                point2d_list = []
                if img_id <= len(self.camera_extrinsics):  # 只为有缓存数据的帧生成观测
                    # 采样像素位置来生成观测点
                    for y in range(0, H, sample_rate):
                        for x in range(0, W, sample_rate):
                            if img_id == 1:  # 只在第一帧创建新的3D点
                                track_key = (y, x)
                                if track_key not in point_tracks:
                                    point_tracks[track_key] = {'point_id': point_id, 'observations': []}
                                    point_id += 1
                                
                                point_tracks[track_key]['observations'].append((img_id, x, y))
                                point2d_list.append(f"{x} {y} {point_tracks[track_key]['point_id']}")
                            else:
                                # 对于后续帧，添加对已有3D点的观测
                                track_key = (y, x)
                                if track_key in point_tracks:
                                    point_tracks[track_key]['observations'].append((img_id, x, y))
                                    point2d_list.append(f"{x} {y} {point_tracks[track_key]['point_id']}")
                
                # 写入相机位姿和2D观测
                f.write(f"{img_id} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]} 1 {name}\n")
                f.write(" ".join(point2d_list) + "\n")

        # 3. 导出points3D.txt
        with open(os.path.join(sparse_dir, "points3D.txt"), "w") as f:
            f.write("# 3D point list with one line of data per point:\n")
            f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
            
            # 获取第一帧的3D点云和图像数据
            if len(self.camera_extrinsics) > 0:
                # 获取第一帧数据 [B, F, N, V, ...]
                first_points = self.input_points[0, 0, 0, 0]  # [H, W, 3]
                first_image = self.input_image[0, 0, 0, 0]    # [C, H, W]
                first_mask = self.input_mask[0, 0, 0, 0, 0] if self.input_mask is not None else None  # [H, W]
                
                H, W, _ = first_points.shape
                
                valid_points = 0
                for track_key, track_info in point_tracks.items():
                    y, x = track_key
                    if y < H and x < W:
                        # 获取3D坐标
                        point_3d = first_points[y, x].numpy()
                        
                        # 检查点是否有效
                        if first_mask is not None:
                            mask_value = first_mask[y, x].item()
                            if mask_value < 0.5:  # 如果被mask掉则跳过
                                continue
                        
                        # 检查深度是否有效
                        if np.any(np.isnan(point_3d)) or np.any(np.isinf(point_3d)):
                            continue
                        
                        # 获取RGB颜色
                        rgb = (first_image[:3, y, x].numpy() * 255).astype(np.uint8)
                        rgb = np.clip(rgb, 0, 255)
                        
                        # 构建观测列表
                        observations = []
                        for obs_img_id, obs_x, obs_y in track_info['observations']:
                            # 计算在该图像中的2D点索引（简化处理）
                            point2d_idx = obs_y * (W // sample_rate) + obs_x // sample_rate
                            observations.append(f"{obs_img_id} {point2d_idx}")
                        
                        # 写入3D点
                        track_str = " ".join(observations)
                        f.write(f"{track_info['point_id']} {point_3d[0]} {point_3d[1]} {point_3d[2]} "
                               f"{rgb[0]} {rgb[1]} {rgb[2]} 0.0 {track_str}\n")
                        valid_points += 1
                
                print(f"导出了 {valid_points} 个有效的3D点")
            else:
                f.write("# Number of points: 0\n")


class Cache4D(Cache3D_Base):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def update_cache(self, **kwargs):
        raise NotImplementedError

    def render_cache(self, target_w2cs, target_intrinsics, render_depth=False, start_frame_idx=0):
        rendered_warp_images, rendered_warp_masks = super().render_cache(target_w2cs, target_intrinsics, render_depth, start_frame_idx)
        return rendered_warp_images, rendered_warp_masks
