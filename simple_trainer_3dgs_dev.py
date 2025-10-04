import json
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import imageio
import yaml
# import asdict
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
import tyro
import viser
import yaml

import sys
sys.path.append("gsplat/examples")
# 去掉当前目录
sys.path.remove(os.getcwd())
from datasets.colmap import Dataset, Parser
from datasets.traj import (
    generate_ellipse_path_z,
    generate_interpolated_path,
    generate_spiral_path,
)
from fused_ssim import fused_ssim
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from typing_extensions import Literal
from utils import AppearanceOptModule, CameraOptModule, knn, rgb_to_sh, set_random_seed

from gsplat import export_splats
from gsplat.compression import PngCompression
from gsplat.distributed import cli
from gsplat.optimizers import SelectiveAdam
from gsplat.rendering import rasterization
from gsplat_viewer import GsplatViewer, GsplatRenderTabState
from nerfview import CameraState, RenderTabState, apply_float_colormap


@dataclass
class Config:
    # Disable viewer
    disable_viewer: bool = False
    # Path to the .pt files. If provide, it will skip training and run evaluation only.
    ckpt: Optional[List[str]] = None
    # Name of compression strategy to use
    compression: Optional[Literal["png"]] = None
    # Render trajectory path
    render_traj_path: str = "interp"

    # Path to the Mip-NeRF 360 dataset
    data_dir: str = "data/360_v2/garden"
    # Downsample factor for the dataset
    data_factor: int = 1
    # Directory to save results
    result_dir: str = "results/garden"
    # Every N images there is a test image
    test_every: int = 8
    # Random crop size for training  (experimental)
    patch_size: Optional[int] = None
    # A global scaler that applies to the scene size related parameters
    global_scale: float = 1.0
    # Normalize the world space
    normalize_world_space: bool = True
    # Camera model
    camera_model: Literal["pinhole", "ortho", "fisheye"] = "pinhole"

    # Add YAML configuration file path
    config: Optional[str] = None
    # Add bottom threshold parameter
    bottom_threshold: float = 0.0

    # Port for the viewer server
    port: int = 8088

    # Batch size for training. Learning rates are scaled automatically
    batch_size: int = 1
    # A global factor to scale the number of training steps
    steps_scaler: float = 1.0

    # Number of training steps
    max_steps: int = 10_000
    # Steps to evaluate the model
    eval_steps: List[int] = field(default_factory=lambda: [5_000, 10_000])
    # Steps to save the model
    save_steps: List[int] = field(default_factory=lambda: [5_000, 10_000])
    # Whether to save ply file (storage size can be large)
    save_ply: bool = False
    # Steps to save the model as ply
    ply_steps: List[int] = field(default_factory=lambda: [5_000, 10_000])
    # Whether to disable video generation during training and evaluation
    disable_video: bool = False

    # Initialization strategy
    init_type: str = "sfm"
    # Initial number of GSs. Ignored if using sfm
    init_num_pts: int = 100_000
    # Initial extent of GSs as a multiple of the camera extent. Ignored if using sfm
    init_extent: float = 3.0
    # Degree of spherical harmonics
    sh_degree: int = 0
    # Turn on another SH degree every this steps
    sh_degree_interval: int = 1000
    # Initial opacity of GS
    init_opa: float = 0.5  # 初始化为0.5，这样更容易学习
    # Initial scale of GS
    init_scale: float = 0.005
    # Weight for SSIM loss
    ssim_lambda: float = 0.2
    # Weight for alpha loss outside mask
    alpha_loss_weight: float = 1.0

    # Near plane clipping distance
    near_plane: float = 0.01
    # Far plane clipping distance
    far_plane: float = 1e10

    # Use packed mode for rasterization, this leads to less memory usage but slightly slower.
    packed: bool = False
    # Use sparse gradients for optimization. (experimental)
    sparse_grad: bool = False
    # Use visible adam from Taming 3DGS. (experimental)
    visible_adam: bool = False
    # Anti-aliasing in rasterization. Might slightly hurt quantitative metrics.
    antialiased: bool = False

    # Use random background for training to discourage transparency
    random_bkgd: bool = False

    # LR for 3D point positions
    means_lr: float = 1.6e-4
    # LR for Gaussian scale factors
    scales_lr: float = 5e-3
    # LR for alpha blending weights
    opacities_lr: float = 1e-2  # 降低学习率，使学习更稳定
    # LR for orientation (quaternions)
    quats_lr: float = 1e-3
    # LR for SH band 0 (brightness)
    sh0_lr: float = 2.5e-3
    # LR for higher-order SH (detail)
    shN_lr: float = 2.5e-3 / 20

    # Opacity regularization
    opacity_reg: float = 0.0
    # Scale regularization
    scale_reg: float = 0.0

    # Enable camera optimization.
    pose_opt: bool = False
    # Learning rate for camera optimization
    pose_opt_lr: float = 1e-5
    # Regularization for camera optimization as weight decay
    pose_opt_reg: float = 1e-6
    # Add noise to camera extrinsics. This is only to test the camera pose optimization.
    pose_noise: float = 0.0

    # Enable appearance optimization. (experimental)
    app_opt: bool = False
    # Appearance embedding dimension
    app_embed_dim: int = 16
    # Learning rate for appearance optimization
    app_opt_lr: float = 1e-3
    # Regularization for appearance optimization as weight decay
    app_opt_reg: float = 1e-6

    # Enable bilateral grid. (experimental)
    use_bilateral_grid: bool = False
    # Shape of the bilateral grid (X, Y, W)
    bilateral_grid_shape: Tuple[int, int, int] = (16, 16, 8)

    # Enable depth loss. (experimental)
    depth_loss: bool = False
    # Weight for depth loss
    depth_lambda: float = 1e-2

    # Dump information to tensorboard every this steps
    tb_every: int = 100
    # Save training images to tensorboard
    tb_save_image: bool = False

    lpips_net: Literal["vgg", "alex"] = "alex"

    # 3DGUT (uncented transform + eval 3D)
    with_ut: bool = False
    with_eval3d: bool = False

    # Whether use fused-bilateral grid
    use_fused_bilagrid: bool = False
    # Whether use sub-gaussian
    sub_gaussian: int = 0
    # Whether enable move
    enable_move: bool = False
    

    def adjust_steps(self, factor: float):
        self.eval_steps = [int(i * factor) for i in self.eval_steps]
        self.save_steps = [int(i * factor) for i in self.save_steps]
        self.ply_steps = [int(i * factor) for i in self.ply_steps]
        self.max_steps = int(self.max_steps * factor)
        self.sh_degree_interval = int(self.sh_degree_interval * factor)


def load_physical_params(work_dir: str, round: int) -> List[torch.Tensor]:
    """加载多个entity的physical_params作为前景高斯点"""
    entity_params = []
    entity_idx = 0
    
    while True:
        entity_dir = os.path.join(work_dir, f"physical_params/round_{round}/entity_{entity_idx}")
        if not os.path.exists(entity_dir):
            break
            
        params_path = os.path.join(entity_dir, "0000.npy")
        if not os.path.exists(params_path):
            break
            
        params = np.load(params_path)
        if os.path.exists(os.path.join(entity_dir, "0000_normals.npy")):
            normals = np.load(os.path.join(entity_dir, "0000_normals.npy"))
            params = np.concatenate([params, normals], axis=0)
        if len(params.shape) == 2:
            params = params[None, ...]
        entity_params.append(torch.from_numpy(params).float())
        entity_idx += 1
    
    return entity_params

def create_splats_with_optimizers(
    parser: Parser,
    init_type: str = "sfm",
    init_num_pts: int = 100_000,
    init_extent: float = 3.0,
    init_opacity: float = 10,
    init_scale: float = 1.0,
    means_lr: float = 1.6e-4,
    scales_lr: float = 5e-3,
    opacities_lr: float = 5e-2,
    quats_lr: float = 1e-3,
    sh0_lr: float = 2.5e-3,
    shN_lr: float = 2.5e-3 / 20,
    scene_scale: float = 1.0,
    sh_degree: int = 3,
    sparse_grad: bool = False,
    visible_adam: bool = False,
    batch_size: int = 1,
    feature_dim: Optional[int] = None,
    device: str = "cuda",
    world_rank: int = 0,
    world_size: int = 1,
    bottom_threshold: float = 0.0,
    physical_params: Optional[torch.Tensor] = None,
    sub_gaussian: int = 0,
    subgaussian_size: float = 0.02,
    enable_move: bool = False,

) -> Tuple[torch.nn.ParameterDict, Dict[str, torch.optim.Optimizer]]:
    if physical_params is not None:
        # 处理多个entity的参数
        all_anchor_points = []
        all_points = []
        all_rgbs = []
        all_translations = []
        all_rotations = []
        all_scales = []
        
        for entity_idx, entity_param in enumerate(physical_params):
            # 保存anchor points用于后续渲染
            anchor_points = entity_param[0, :, :3] + torch.tensor([0, 0, bottom_threshold])  # [N, 3]
            # 初始化N*10个offset points
            N = len(anchor_points)
            if sub_gaussian > 0:
                points = torch.randn((N * sub_gaussian, 3))  # 直接存储offset，初始化为0
            else:
                points = torch.randn((N, 3))  # 直接存储offset，初始化为0
            rgbs = torch.full((len(points), 3), 1.0)  # 初始化为白色 (1.0, 1.0, 1.0)
            
            all_anchor_points.append(anchor_points)
            all_points.append(points)
            all_rgbs.append(rgbs)
            
            if enable_move:
                # 为每个entity创建独立的变换参数
                all_translations.append(torch.zeros(3))  # 初始化平移为0
                all_rotations.append(torch.zeros(3))    # 初始化旋转为0
                all_scales.append(torch.ones(1))        # 初始化缩放为1
        
        # 记录每个entity的点数
        points_per_entity = [len(points) for points in all_points]
        
        # 合并所有entity的参数
        anchor_points = torch.cat(all_anchor_points, dim=0)
        points = torch.cat(all_points, dim=0)
        rgbs = torch.cat(all_rgbs, dim=0)
        
        # 保存anchor_points作为模型参数
        anchor_points = torch.nn.Parameter(anchor_points, requires_grad=False)  # 不需要学习
        
        if enable_move:
            # 将所有entity的变换参数转换为Parameter
            translations = torch.nn.Parameter(torch.stack(all_translations))  # [num_entities, 3]
            rotations = torch.nn.Parameter(torch.stack(all_rotations))       # [num_entities, 3]
            scales = torch.nn.Parameter(torch.stack(all_scales))             # [num_entities, 1]
            # 保存points_per_entity作为模型参数
            points_per_entity = torch.tensor(points_per_entity, device=anchor_points.device)
            points_per_entity = torch.nn.Parameter(points_per_entity, requires_grad=False)
    elif init_type == "sfm":
        points = torch.from_numpy(parser.points).float()
        rgbs = torch.full((len(points), 3), 1.0)  # 初始化为白色 (1.0, 1.0, 1.0)
    else:
        raise ValueError("Please specify a correct init_type: sfm or provide physical_params")

    N = points.shape[0]
    # 对于每个高斯点设置固定的scale
    fixed_scale = subgaussian_size if sub_gaussian > 0 else init_scale # 设置一个较小的固定scale值
    scales = torch.log(torch.ones((N, 1)) * fixed_scale * 0.8)  # [N, 3]
    # dist2_avg = (knn(points, 4)[:, 1:] ** 2).mean(dim=-1)  # [N,]
    # dist_avg = torch.sqrt(dist2_avg)
    # scales = torch.log(dist_avg * 0.01 * 2).unsqueeze(-1)  # [N, 3]
    quats = torch.rand((N, 4))  # [N, 4]
    opacities = torch.logit(torch.full((N,), init_opacity))  # [N,]
    opacities = torch.nn.Parameter(opacities)  # 转换为Parameter以便优化

    if sub_gaussian == 0:
        means_lr = 0.0
        scales_lr = 0.0
        # 不要把opacities_lr设为0，我们需要学习opacity
        print(f"Learning rates - means: {means_lr}, scales: {scales_lr}, opacities: {opacities_lr}, quats: {quats_lr}")

    params = [
        # name, value, lr
        ("anchor_points", anchor_points, 0.0),  # anchor points不学习
        ("means", torch.nn.Parameter(points), means_lr),  # offset可以学习
        ("scales", torch.nn.Parameter(scales), scales_lr),  # scale不学习
        ("quats", torch.nn.Parameter(quats), quats_lr),
        ("opacities", torch.nn.Parameter(opacities), opacities_lr),  # opacity必须学习
    ]
    
    if enable_move:
        params.extend([
            ("points_per_entity", points_per_entity, 0.0),  # 每个entity的点数，不需要学习
            ("translations", translations, 1e-3),
            ("rotations", rotations, 1e-3),
            ("scales", scales, 1e-3),
        ])

    # color is SH coefficients.
    colors = torch.zeros((N, (sh_degree + 1) ** 2, 3))  # [N, K, 3]
    colors[:, 0, :] = rgb_to_sh(rgbs)
    params.append(("sh0", torch.nn.Parameter(colors[:, :1, :]), sh0_lr))
    params.append(("shN", torch.nn.Parameter(colors[:, 1:, :]), shN_lr))

    if enable_move:
        translation = torch.nn.Parameter(torch.zeros((3)))
        rotation = torch.nn.Parameter(torch.zeros((3)))
        scale = torch.nn.Parameter(torch.ones((1)))
        params.append(("translation", translation, 1e-3))
        params.append(("rotation", rotation, 1e-3))
        params.append(("scale", scale, 1e-3))


    splats = torch.nn.ParameterDict({n: v for n, v, _ in params}).to(device)
    # Scale learning rate based on batch size
    optimizers = {
        name: (torch.optim.SparseAdam if sparse_grad else torch.optim.Adam)(
            [{"params": splats[name], "lr": lr * math.sqrt(batch_size)}],
            eps=1e-15 / math.sqrt(batch_size),
            betas=(1 - batch_size * (1 - 0.9), 1 - batch_size * (1 - 0.999)),
        )
        for name, _, lr in params
    }
    return splats, optimizers


class Runner:
    """Engine for training and testing."""

    def __init__(
        self, local_rank: int, world_rank, world_size: int, cfg: Config
    ) -> None:
        set_random_seed(42 + local_rank)

        self.cfg = cfg
        self.world_rank = world_rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = f"cuda:{local_rank}"

        # Where to dump results.
        os.makedirs(cfg.result_dir, exist_ok=True)

        # Setup output directories.
        self.ckpt_dir = f"{cfg.result_dir}/ckpts"
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.stats_dir = f"{cfg.result_dir}/stats"
        os.makedirs(self.stats_dir, exist_ok=True)
        self.render_dir = f"{cfg.result_dir}/renders"
        os.makedirs(self.render_dir, exist_ok=True)
        self.ply_dir = f"{cfg.result_dir}/ply"
        os.makedirs(self.ply_dir, exist_ok=True)

        # Tensorboard
        self.writer = SummaryWriter(log_dir=f"{cfg.result_dir}/tb")

        # Load data: Training data should contain initial points and colors.
        self.parser = Parser(
            data_dir=cfg.data_dir,
            factor=cfg.data_factor,
            normalize=cfg.normalize_world_space,
            test_every=cfg.test_every,
        )
        self.trainset = Dataset(
            self.parser,
            split="train",
            patch_size=cfg.patch_size,
            load_depths=cfg.depth_loss,
        )
        self.valset = Dataset(self.parser, split="val")
        self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
        print("Scene scale:", self.scene_scale)

        # Model
        feature_dim = 32 if cfg.app_opt else None
        # Load physical parameters if available

        work_list = cfg.result_dir.split("/")[:-1]
        work_dir = "/".join(work_list)
        physical_params = load_physical_params(work_dir, 1)

        self.splats, self.optimizers = create_splats_with_optimizers(
            self.parser,
            init_type=cfg.init_type,
            init_num_pts=cfg.init_num_pts,
            init_extent=cfg.init_extent,
            init_opacity=cfg.init_opa,
            init_scale=cfg.init_scale,
            means_lr=cfg.means_lr,
            scales_lr=cfg.scales_lr,
            opacities_lr=cfg.opacities_lr,
            quats_lr=cfg.quats_lr,
            sh0_lr=cfg.sh0_lr,
            shN_lr=cfg.shN_lr,
            scene_scale=self.scene_scale,
            sh_degree=cfg.sh_degree,
            sparse_grad=cfg.sparse_grad,
            visible_adam=cfg.visible_adam,
            batch_size=cfg.batch_size,
            feature_dim=feature_dim,
            device=self.device,
            world_rank=world_rank,
            world_size=world_size,
            bottom_threshold=cfg.bottom_threshold,
            physical_params=physical_params,
            sub_gaussian=cfg.sub_gaussian,
            enable_move=cfg.enable_move,
        )
        print("Model initialized. Number of GS:", len(self.splats["means"]))

        # Compression Strategy
        self.compression_method = None
        if cfg.compression is not None:
            if cfg.compression == "png":
                self.compression_method = PngCompression()
            else:
                raise ValueError(f"Unknown compression strategy: {cfg.compression}")

        self.pose_optimizers = []
        if cfg.pose_opt:
            self.pose_adjust = CameraOptModule(len(self.trainset)).to(self.device)
            self.pose_adjust.zero_init()
            self.pose_optimizers = [
                torch.optim.Adam(
                    self.pose_adjust.parameters(),
                    lr=cfg.pose_opt_lr * math.sqrt(cfg.batch_size),
                    weight_decay=cfg.pose_opt_reg,
                )
            ]
            if world_size > 1:
                self.pose_adjust = DDP(self.pose_adjust)

        if cfg.pose_noise > 0.0:
            self.pose_perturb = CameraOptModule(len(self.trainset)).to(self.device)
            self.pose_perturb.random_init(cfg.pose_noise)
            if world_size > 1:
                self.pose_perturb = DDP(self.pose_perturb)

        self.app_optimizers = []
        if cfg.app_opt:
            assert feature_dim is not None
            self.app_module = AppearanceOptModule(
                len(self.trainset), feature_dim, cfg.app_embed_dim, cfg.sh_degree
            ).to(self.device)
            # initialize the last layer to be zero so that the initial output is zero.
            torch.nn.init.zeros_(self.app_module.color_head[-1].weight)
            torch.nn.init.zeros_(self.app_module.color_head[-1].bias)
            self.app_optimizers = [
                torch.optim.Adam(
                    self.app_module.embeds.parameters(),
                    lr=cfg.app_opt_lr * math.sqrt(cfg.batch_size) * 10.0,
                    weight_decay=cfg.app_opt_reg,
                ),
                torch.optim.Adam(
                    self.app_module.color_head.parameters(),
                    lr=cfg.app_opt_lr * math.sqrt(cfg.batch_size),
                ),
            ]
            if world_size > 1:
                self.app_module = DDP(self.app_module)

        self.bil_grid_optimizers = []
        if cfg.use_bilateral_grid:
            self.bil_grids = BilateralGrid(
                len(self.trainset),
                grid_X=cfg.bilateral_grid_shape[0],
                grid_Y=cfg.bilateral_grid_shape[1],
                grid_W=cfg.bilateral_grid_shape[2],
            ).to(self.device)
            self.bil_grid_optimizers = [
                torch.optim.Adam(
                    self.bil_grids.parameters(),
                    lr=2e-3 * math.sqrt(cfg.batch_size),
                    eps=1e-15,
                ),
            ]

        # Losses & Metrics.
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)

        if cfg.lpips_net == "alex":
            self.lpips = LearnedPerceptualImagePatchSimilarity(
                net_type="alex", normalize=True
            ).to(self.device)
        elif cfg.lpips_net == "vgg":
            # The 3DGS official repo uses lpips vgg, which is equivalent with the following:
            self.lpips = LearnedPerceptualImagePatchSimilarity(
                net_type="vgg", normalize=False
            ).to(self.device)
        else:
            raise ValueError(f"Unknown LPIPS network: {cfg.lpips_net}")

        # Viewer
        if not self.cfg.disable_viewer:
            self.server = viser.ViserServer(port=cfg.port, verbose=False)
            self.viewer = GsplatViewer(
                server=self.server,
                render_fn=self._viewer_render_fn,
                output_dir=Path(cfg.result_dir),
                mode="training",
            )

        # load the background gs
        bg_gs_path = os.path.join(work_dir, "background/background.pt")
        self.bg_splats = torch.load(bg_gs_path)["splats"]


    def rasterize_splats(
        self,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        masks: Optional[Tensor] = None,
        rasterize_mode: Optional[Literal["classic", "antialiased"]] = None,
        camera_model: Optional[Literal["pinhole", "ortho", "fisheye"]] = None,
        sub_gaussian: int = 0,
        **kwargs,
    ) -> Tuple[Tensor, Tensor, Dict]:
        # 获取anchor points和offsets
        anchor_points = self.splats["anchor_points"]  # [N, 3]
        offsets = self.splats["means"]  # [N*10, 3]
        
        # 计算实际渲染位置
        N = len(anchor_points)
        # 每个offset对应的anchor index
        anchor_indices = torch.arange(N, device=offsets.device).repeat_interleave(sub_gaussian)
        # 获取对应的anchor points
        corresponding_anchors = anchor_points[anchor_indices]  # [N*10, 3]
        # 计算实际位置: anchor + tanh(offset) * init_scale
        if sub_gaussian > 0:
            means = corresponding_anchors + torch.tanh(offsets) * self.cfg.init_scale
        else:
            means = anchor_points

        if self.cfg.enable_move:
            # 获取每个entity的点数
            points_per_entity = self.splats["points_per_entity"]
            
            # 为每个entity应用独立的变换
            transformed_means = []
            transformed_scales = []
            transformed_quats = []
            
            # 计算每个entity的起始索引
            start_indices = torch.cat([torch.tensor([0], device=points_per_entity.device), 
                                    torch.cumsum(points_per_entity, dim=0)[:-1]])
            
            for i in range(len(self.splats["translations"])):
                start_idx = start_indices[i]
                end_idx = start_idx + points_per_entity[i]
                
                # 获取当前entity的点
                entity_means = means[start_idx:end_idx]
                entity_scales = torch.exp(self.splats["scales"][start_idx:end_idx])
                entity_quats = self.splats["quats"][start_idx:end_idx]
                
                # 应用平移变换
                translation = self.splats["translations"][i]  # [3]
                entity_means = entity_means + translation
                
                # 应用旋转变换
                rotation = self.splats["rotations"][i]  # [3] (欧拉角)
                # 将欧拉角转换为旋转矩阵
                cos_rx, sin_rx = torch.cos(rotation[0]), torch.sin(rotation[0])
                cos_ry, sin_ry = torch.cos(rotation[1]), torch.sin(rotation[1])
                cos_rz, sin_rz = torch.cos(rotation[2]), torch.sin(rotation[2])
                
                # 构建旋转矩阵
                R = torch.zeros((3, 3), device=means.device)
                R[0, 0] = cos_ry * cos_rz
                R[0, 1] = -cos_ry * sin_rz
                R[0, 2] = sin_ry
                R[1, 0] = cos_rx * sin_rz + sin_rx * sin_ry * cos_rz
                R[1, 1] = cos_rx * cos_rz - sin_rx * sin_ry * sin_rz
                R[1, 2] = -sin_rx * cos_ry
                R[2, 0] = sin_rx * sin_rz - cos_rx * sin_ry * cos_rz
                R[2, 1] = sin_rx * cos_rz + cos_rx * sin_ry * sin_rz
                R[2, 2] = cos_rx * cos_ry
                
                # 应用旋转变换
                entity_means = torch.mm(entity_means, R.T)  # [N, 3] @ [3, 3] = [N, 3]
                
                # 应用缩放变换
                scale_factor = self.splats["scales"][i]  # [1]
                entity_scales = entity_scales * scale_factor  # [N, 1]
                
                transformed_means.append(entity_means)
                transformed_scales.append(entity_scales.repeat(1, 3))  # [N, 3]
                transformed_quats.append(entity_quats)
            
            # 合并所有transformed的结果
            means = torch.cat(transformed_means, dim=0)
            scales = torch.cat(transformed_scales, dim=0)
            quats = torch.cat(transformed_quats, dim=0)
        else:
            # quats = F.normalize(self.splats["quats"], dim=-1)  # [N, 4]
            # rasterization does normalization internally
            quats = self.splats["quats"]  # [N, 4]
            scales = self.splats["scales"]  # [N, 1]
            scales = torch.exp(scales)  # [N, 1]
            # truncate the scales to be in the range of [self.cfg.subgaussian_size, self.cfg.init_scale]
            scales = scales.repeat(1, 3)  # [N, 3]
        opacities = torch.sigmoid(self.splats["opacities"])  # [N,]

        image_ids = kwargs.pop("image_ids", None)
        if self.cfg.app_opt:
            colors = self.app_module(
                features=self.splats["features"],
                embed_ids=image_ids,
                dirs=means[None, :, :] - camtoworlds[:, None, :3, 3],
                sh_degree=kwargs.pop("sh_degree", self.cfg.sh_degree),
            )
            colors = colors + self.splats["colors"]
            colors = torch.sigmoid(colors)
        else:
            colors = torch.cat([self.splats["sh0"], self.splats["shN"]], 1)  # [N, K, 3]

        # add the background gs
        if self.bg_splats is not None:
            bg_means = self.bg_splats["means"].to(means.device)
            bg_quats = self.bg_splats["quats"].to(quats.device)
            bg_scales = torch.exp(self.bg_splats["scales"]).to(scales.device)
            bg_opacities = torch.sigmoid(self.bg_splats["opacities"]).to(opacities.device)
            bg_colors = torch.cat([self.bg_splats["sh0"], self.bg_splats["shN"]], 1).to(colors.device)

            means = torch.cat([means, bg_means], 0)
            quats = torch.cat([quats, bg_quats], 0)
            scales = torch.cat([scales, bg_scales], 0)
            opacities = torch.cat([opacities, bg_opacities], 0)
            colors = torch.cat([colors, bg_colors], 0)

        if rasterize_mode is None:
            rasterize_mode = "antialiased" if self.cfg.antialiased else "classic"
        if camera_model is None:
            camera_model = self.cfg.camera_model
        render_colors, render_alphas, info = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=torch.linalg.inv(camtoworlds),  # [C, 4, 4]
            Ks=Ks,  # [C, 3, 3]
            width=width,
            height=height,
            packed=self.cfg.packed,
            absgrad=False,
            sparse_grad=self.cfg.sparse_grad,
            rasterize_mode=rasterize_mode,
            distributed=self.world_size > 1,
            camera_model=self.cfg.camera_model,
            with_ut=self.cfg.with_ut,
            with_eval3d=self.cfg.with_eval3d,
            **kwargs,
        )
        return render_colors, render_alphas, info

    def train(self):
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank
        world_size = self.world_size


        # Dump cfg.
        if world_rank == 0:
            with open(f"{cfg.result_dir}/cfg.yml", "w") as f:
                yaml.dump(vars(cfg), f)

        max_steps = cfg.max_steps
        init_step = 0

        schedulers = [
            # means has a learning rate schedule, that end at 0.01 of the initial value
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["means"], gamma=0.01 ** (1.0 / max_steps)
            ),
        ]
        if cfg.pose_opt:
            # pose optimization has a learning rate schedule
            schedulers.append(
                torch.optim.lr_scheduler.ExponentialLR(
                    self.pose_optimizers[0], gamma=0.01 ** (1.0 / max_steps)
                )
            )
        if cfg.use_bilateral_grid:
            # bilateral grid has a learning rate schedule. Linear warmup for 1000 steps.
            schedulers.append(
                torch.optim.lr_scheduler.ChainedScheduler(
                    [
                        torch.optim.lr_scheduler.LinearLR(
                            self.bil_grid_optimizers[0],
                            start_factor=0.01,
                            total_iters=1000,
                        ),
                        torch.optim.lr_scheduler.ExponentialLR(
                            self.bil_grid_optimizers[0], gamma=0.01 ** (1.0 / max_steps)
                        ),
                    ]
                )
            )

        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
        )
        trainloader_iter = iter(trainloader)
        # Training loop.
        global_tic = time.time()
        pbar = tqdm.tqdm(range(init_step, max_steps))
        for step in pbar:
            if not cfg.disable_viewer:
                while self.viewer.state == "paused":
                    time.sleep(0.01)
                self.viewer.lock.acquire()
                tic = time.time()

            try:
                data = next(trainloader_iter)
            except StopIteration:
                trainloader_iter = iter(trainloader)
                data = next(trainloader_iter)

            camtoworlds = camtoworlds_gt = data["camtoworld"].to(device)  # [1, 4, 4]
            Ks = data["K"].to(device)  # [1, 3, 3]
            pixels = data["image"].to(device) / 255.0  # [1, H, W, 3]
            num_train_rays_per_step = (
                pixels.shape[0] * pixels.shape[1] * pixels.shape[2]
            )
            image_ids = data["image_id"].to(device)
            masks = data["mask"].to(device) if "mask" in data else None  # [1, H, W]

            if cfg.depth_loss:
                points = data["points"].to(device)  # [1, M, 2]
                depths_gt = data["depths"].to(device)  # [1, M]

            height, width = pixels.shape[1:3]

            if cfg.pose_noise:
                camtoworlds = self.pose_perturb(camtoworlds, image_ids)

            if cfg.pose_opt:
                camtoworlds = self.pose_adjust(camtoworlds, image_ids)

            # sh schedule
            sh_degree_to_use = min(step // cfg.sh_degree_interval, cfg.sh_degree)

            # forward
            renders, alphas, info = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_degree_to_use,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                image_ids=image_ids,
                render_mode="RGB+ED" if cfg.depth_loss else "RGB",
                masks=masks,
                sub_gaussian=cfg.sub_gaussian,
            )
            if renders.shape[-1] == 4:
                colors, depths = renders[..., 0:3], renders[..., 3:4]
            else:
                colors, depths = renders, None

            if cfg.use_bilateral_grid:
                grid_y, grid_x = torch.meshgrid(
                    (torch.arange(height, device=self.device) + 0.5) / height,
                    (torch.arange(width, device=self.device) + 0.5) / width,
                    indexing="ij",
                )
                grid_xy = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
                colors = slice(
                    self.bil_grids,
                    grid_xy.expand(colors.shape[0], -1, -1, -1),
                    colors,
                    image_ids.unsqueeze(-1),
                )["rgb"]

            if cfg.random_bkgd:
                bkgd = torch.rand(1, 3, device=device)
                colors = colors + bkgd * (1.0 - alphas)

            # loss
            l1loss = F.l1_loss(colors, pixels)
            ssimloss = 1.0 - fused_ssim(
                colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), padding="valid"
            )
            loss = l1loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda
            
            # 计算mask外区域的alpha约束loss
            if masks is not None:
                # mask外区域的alpha约束
                outside_mask = ~masks  # [1, H, W]
                outside_alphas = alphas.squeeze(-1) * outside_mask  # [1, H, W]
                alpha_loss_outside = outside_alphas.mean()   # 强制mask外区域为透明
                
                # mask内区域的alpha约束
                inside_mask = masks  # [1, H, W]
                inside_alphas = alphas.squeeze(-1) * inside_mask  # [1, H, W]
                alpha_loss_inside = F.binary_cross_entropy(inside_alphas, inside_mask.float())  # 强制mask内区域为不透明
                
                # 总的alpha loss
                alpha_loss = alpha_loss_outside + alpha_loss_inside
                loss += alpha_loss * cfg.alpha_loss_weight
            if cfg.depth_loss:
                # query depths from depth map
                points = torch.stack(
                    [
                        points[:, :, 0] / (width - 1) * 2 - 1,
                        points[:, :, 1] / (height - 1) * 2 - 1,
                    ],
                    dim=-1,
                )  # normalize to [-1, 1]
                grid = points.unsqueeze(2)  # [1, M, 1, 2]
                depths = F.grid_sample(
                    depths.permute(0, 3, 1, 2), grid, align_corners=True
                )  # [1, 1, M, 1]
                depths = depths.squeeze(3).squeeze(1)  # [1, M]
                # calculate loss in disparity space
                disp = torch.where(depths > 0.0, 1.0 / depths, torch.zeros_like(depths))
                disp_gt = 1.0 / depths_gt  # [1, M]
                depthloss = F.l1_loss(disp, disp_gt) * self.scene_scale
                loss += depthloss * cfg.depth_lambda
            if cfg.use_bilateral_grid:
                tvloss = 10 * total_variation_loss(self.bil_grids.grids)
                loss += tvloss

            # regularizations
            if cfg.opacity_reg > 0.0:
                loss = (
                    loss
                    + cfg.opacity_reg
                    * torch.abs(torch.sigmoid(self.splats["opacities"])).mean()
                )
            if cfg.scale_reg > 0.0:
                loss = (
                    loss
                    + cfg.scale_reg * torch.abs(torch.exp(self.splats["scales"])).mean()
                )
            
            loss.backward()

            desc = f"loss={loss.item():.3f}| " f"sh degree={sh_degree_to_use}| "
            if cfg.depth_loss:
                desc += f"depth loss={depthloss.item():.6f}| "
            if masks is not None:
                desc += f"alpha loss={alpha_loss.item():.6f}| "
            if cfg.pose_opt and cfg.pose_noise:
                # monitor the pose error if we inject noise
                pose_err = F.l1_loss(camtoworlds_gt, camtoworlds)
                desc += f"pose err={pose_err.item():.6f}| "
            pbar.set_description(desc)


            if world_rank == 0 and cfg.tb_every > 0 and step % cfg.tb_every == 0:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                self.writer.add_scalar("train/loss", loss.item(), step)
                self.writer.add_scalar("train/l1loss", l1loss.item(), step)
                self.writer.add_scalar("train/ssimloss", ssimloss.item(), step)
                self.writer.add_scalar("train/num_GS", len(self.splats["means"]), step)
                self.writer.add_scalar("train/mem", mem, step)
                if cfg.depth_loss:
                    self.writer.add_scalar("train/depthloss", depthloss.item(), step)
                if masks is not None:
                    self.writer.add_scalar("train/alpha_loss", alpha_loss.item(), step)
                if cfg.use_bilateral_grid:
                    self.writer.add_scalar("train/tvloss", tvloss.item(), step)
                if cfg.tb_save_image:
                    canvas = torch.cat([pixels, colors], dim=2).detach().cpu().numpy()
                    canvas = canvas.reshape(-1, *canvas.shape[2:])
                    self.writer.add_image("train/render", canvas, step)
                self.writer.flush()

            # save checkpoint before updating the model
            if step in [i - 1 for i in cfg.save_steps] or step == max_steps - 1:
                # 重新计算实际渲染位置，与rasterize_splats保持一致
                anchor_points = self.splats["anchor_points"]  # [N, 3]
                offsets = self.splats["means"]  # [N*10, 3] - 这是offsets
                
                # 获取每个entity的点数
                points_per_entity = self.splats["points_per_entity"]
                
                # 为每个entity创建独立的splats字典
                splats_per_entity = []
                
                # 计算每个entity的起始索引
                start_indices = torch.cat([torch.tensor([0], device=points_per_entity.device), 
                                        torch.cumsum(points_per_entity, dim=0)[:-1]])
                
                for entity_idx in range(len(self.splats["translations"])):
                    start_idx = start_indices[entity_idx]
                    end_idx = start_idx + points_per_entity[entity_idx]
                    
                    # 获取当前entity的anchor points和offsets
                    entity_anchor_points = anchor_points[start_idx:end_idx]
                    entity_offsets = offsets[start_idx:end_idx]
                    
                    # 计算实际位置
                    if self.cfg.sub_gaussian > 0:
                        entity_means = entity_anchor_points + torch.tanh(entity_offsets) * self.cfg.init_scale
                    else:
                        entity_means = entity_anchor_points
                    
                    # 应用enable_move变换
                    if self.cfg.enable_move:
                        # 应用平移变换
                        translation = self.splats["translations"][entity_idx]
                        entity_means = entity_means + translation
                        
                        # 应用旋转变换
                        rotation = self.splats["rotations"][entity_idx]
                        cos_rx, sin_rx = torch.cos(rotation[0]), torch.sin(rotation[0])
                        cos_ry, sin_ry = torch.cos(rotation[1]), torch.sin(rotation[1])
                        cos_rz, sin_rz = torch.cos(rotation[2]), torch.sin(rotation[2])
                        
                        # 构建旋转矩阵
                        R = torch.zeros((3, 3), device=entity_means.device)
                        R[0, 0] = cos_ry * cos_rz
                        R[0, 1] = -cos_ry * sin_rz
                        R[0, 2] = sin_ry
                        R[1, 0] = cos_rx * sin_rz + sin_rx * sin_ry * cos_rz
                        R[1, 1] = cos_rx * cos_rz - sin_rx * sin_ry * sin_rz
                        R[1, 2] = -sin_rx * cos_ry
                        R[2, 0] = sin_rx * sin_rz - cos_rx * sin_ry * cos_rz
                        R[2, 1] = sin_rx * cos_rz + cos_rx * sin_ry * sin_rz
                        R[2, 2] = cos_rx * cos_ry
                        
                        # 应用旋转变换
                        entity_means = torch.mm(entity_means, R.T)
                        
                        # 应用缩放变换
                        scale_factor = self.splats["scales"][entity_idx]
                        base_scales = torch.exp(self.splats["scales"][start_idx:end_idx])
                        entity_scales = base_scales * scale_factor
                        entity_scales = torch.log(entity_scales).repeat(1, 3)
                    else:
                        entity_scales = self.splats["scales"][start_idx:end_idx].clone()
                    
                    # 获取其他参数
                    entity_quats = self.splats["quats"][start_idx:end_idx].clone()
                    entity_opacities = self.splats["opacities"][start_idx:end_idx].clone()
                    entity_sh0 = self.splats["sh0"][start_idx:end_idx]
                    entity_shN = self.splats["shN"][start_idx:end_idx]
                    
                    # 创建当前entity的splats字典
                    entity_splats = {
                        "anchor_points": entity_means,  # 保存变换后的位置作为新的anchor_points
                        "means": entity_means,  # 保存零偏移
                        "scales": entity_scales,
                        "quats": entity_quats,
                        "opacities": entity_opacities,
                        "sh0": entity_sh0,
                        "shN": entity_shN,
                    }
                    
                    if self.cfg.enable_move:
                        entity_splats.update({
                            "translation": self.splats["translations"][entity_idx].clone(),
                            "rotation": self.splats["rotations"][entity_idx].clone(),
                            "scale": self.splats["scales"][entity_idx].clone(),
                        })
                    
                    splats_per_entity.append(entity_splats)
                
                # 保存每个entity的splats到不同的文件
                for entity_idx, entity_splats in enumerate(splats_per_entity):
                    data = {
                        "step": step,
                        "splats": entity_splats,
                    }
                    if cfg.pose_opt:
                        if world_size > 1:
                            data["pose_adjust"] = self.pose_adjust.module.state_dict()
                        else:
                            data["pose_adjust"] = self.pose_adjust.state_dict()
                    if cfg.app_opt:
                        if world_size > 1:
                            data["app_module"] = self.app_module.module.state_dict()
                        else:
                            data["app_module"] = self.app_module.state_dict()
                    
                    torch.save(
                        data,
                        f"{self.ckpt_dir}/ckpt_{step}_rank{self.world_rank}_entity_{entity_idx}.pt"
                    )


                mem = torch.cuda.max_memory_allocated() / 1024**3
                stats = {
                    "mem": mem,
                    "ellipse_time": time.time() - global_tic,
                    "num_GS": len(self.splats["means"]),
                }
                print("Step: ", step, stats)
                with open(
                    f"{self.stats_dir}/train_step{step:04d}_rank{self.world_rank}.json",
                    "w",
                ) as f:
                    json.dump(stats, f)
                data = {"step": step, "splats": splats_to_save}
                if cfg.pose_opt:
                    if world_size > 1:
                        data["pose_adjust"] = self.pose_adjust.module.state_dict()
                    else:
                        data["pose_adjust"] = self.pose_adjust.state_dict()
                if cfg.app_opt:
                    if world_size > 1:
                        data["app_module"] = self.app_module.module.state_dict()
                    else:
                        data["app_module"] = self.app_module.state_dict()
                torch.save(
                    data, f"{self.ckpt_dir}/ckpt_{step}_rank{self.world_rank}.pt"
                )
            if (
                step in [i - 1 for i in cfg.ply_steps] or step == max_steps - 1
            ) and cfg.save_ply:

                if self.cfg.app_opt:
                    # eval at origin to bake the appeareance into the colors
                    rgb = self.app_module(
                        features=self.splats["features"],
                        embed_ids=None,
                        dirs=torch.zeros_like(self.splats["means"][None, :, :]),
                        sh_degree=sh_degree_to_use,
                    )
                    rgb = rgb + self.splats["colors"]
                    rgb = torch.sigmoid(rgb).squeeze(0).unsqueeze(1)
                    sh0 = rgb_to_sh(rgb)
                    shN = torch.empty([sh0.shape[0], 0, 3], device=sh0.device)
                else:
                    sh0 = self.splats["sh0"]
                    shN = self.splats["shN"]

                means = self.splats["means"]
                scales = self.splats["scales"]
                quats = self.splats["quats"]
                opacities = self.splats["opacities"]
                
                export_splats(
                    means=means,
                    scales=scales,
                    quats=quats,
                    opacities=opacities,
                    sh0=sh0,
                    shN=shN,
                    format="ply",
                    save_to=f"{self.ply_dir}/point_cloud_{step}.ply",
                )

            # Turn Gradients into Sparse Tensor before running optimizer
            if cfg.sparse_grad:
                assert cfg.packed, "Sparse gradients only work with packed mode."
                gaussian_ids = info["gaussian_ids"]
                for k in self.splats.keys():
                    grad = self.splats[k].grad
                    if grad is None or grad.is_sparse:
                        continue
                    self.splats[k].grad = torch.sparse_coo_tensor(
                        indices=gaussian_ids[None],  # [1, nnz]
                        values=grad[gaussian_ids],  # [nnz, ...]
                        size=self.splats[k].size(),  # [N, ...]
                        is_coalesced=len(Ks) == 1,
                    )

            if cfg.visible_adam:
                gaussian_cnt = self.splats.means.shape[0]
                if cfg.packed:
                    visibility_mask = torch.zeros_like(
                        self.splats["opacities"], dtype=bool
                    )
                    visibility_mask.scatter_(0, info["gaussian_ids"], 1)
                else:
                    visibility_mask = (info["radii"] > 0).all(-1).any(0)

            # optimize
            for optimizer in self.optimizers.values():
                if cfg.visible_adam:
                    optimizer.step(visibility_mask)
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.pose_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.app_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.bil_grid_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()

            # eval the full set
            if step in [i - 1 for i in cfg.eval_steps]:
                self.eval(step)
                self.render_traj(step)

            # run compression
            if cfg.compression is not None and step in [i - 1 for i in cfg.eval_steps]:
                self.run_compression(step=step)

            if not cfg.disable_viewer:
                self.viewer.lock.release()
                num_train_steps_per_sec = 1.0 / (max(time.time() - tic, 1e-10))
                num_train_rays_per_sec = (
                    num_train_rays_per_step * num_train_steps_per_sec
                )
                # Update the viewer state.
                self.viewer.render_tab_state.num_train_rays_per_sec = (
                    num_train_rays_per_sec
                )
                # Update the scene.
                self.viewer.update(step, num_train_rays_per_step)

    @torch.no_grad()
    def eval(self, step: int, stage: str = "val"):
        """Entry for evaluation."""
        print("Running evaluation...")
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank
        world_size = self.world_size

        valloader = torch.utils.data.DataLoader(
            self.valset, batch_size=1, shuffle=False, num_workers=1
        )
        ellipse_time = 0
        metrics = defaultdict(list)
        for i, data in enumerate(valloader):
            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            masks = data["mask"].to(device) if "mask" in data else None
            height, width = pixels.shape[1:3]

            torch.cuda.synchronize()
            tic = time.time()
            colors, alpha, _ = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                masks=masks,
                sub_gaussian=cfg.sub_gaussian,
            )  # [1, H, W, 3]
            torch.cuda.synchronize()
            ellipse_time += max(time.time() - tic, 1e-10)

            colors = torch.clamp(colors, 0.0, 1.0)
            # 创建白色背景
            white_background = torch.ones_like(colors)  # [1, H, W, 3]
            
            # 使用mask作为alpha通道进行混合
            colors_on_white = colors * alpha + white_background * (1 - alpha)
            
            # 原始图像仍然使用mask
            pixels = pixels * masks.unsqueeze(-1)
            canvas_list = [pixels, colors_on_white]

            if world_rank == 0:
                # write images
                canvas = torch.cat(canvas_list, dim=2).squeeze(0).cpu().numpy()
                canvas = (canvas * 255).astype(np.uint8)
                imageio.imwrite(
                    f"{self.render_dir}/{stage}_step{step}_{i:04d}.png",
                    canvas,
                )

                pixels_p = pixels.permute(0, 3, 1, 2)  # [1, 3, H, W]
                colors_p = colors.permute(0, 3, 1, 2)  # [1, 3, H, W]
                metrics["psnr"].append(self.psnr(colors_p, pixels_p))
                metrics["ssim"].append(self.ssim(colors_p, pixels_p))
                metrics["lpips"].append(self.lpips(colors_p, pixels_p))
                if cfg.use_bilateral_grid:
                    cc_colors = color_correct(colors, pixels)
                    cc_colors_p = cc_colors.permute(0, 3, 1, 2)  # [1, 3, H, W]
                    metrics["cc_psnr"].append(self.psnr(cc_colors_p, pixels_p))
                    metrics["cc_ssim"].append(self.ssim(cc_colors_p, pixels_p))
                    metrics["cc_lpips"].append(self.lpips(cc_colors_p, pixels_p))

        if world_rank == 0:
            ellipse_time /= len(valloader)

            stats = {k: torch.stack(v).mean().item() for k, v in metrics.items()}
            stats.update(
                {
                    "ellipse_time": ellipse_time,
                    "num_GS": len(self.splats["means"]),
                }
            )
            if cfg.use_bilateral_grid:
                print(
                    f"PSNR: {stats['psnr']:.3f}, SSIM: {stats['ssim']:.4f}, LPIPS: {stats['lpips']:.3f} "
                    f"CC_PSNR: {stats['cc_psnr']:.3f}, CC_SSIM: {stats['cc_ssim']:.4f}, CC_LPIPS: {stats['cc_lpips']:.3f} "
                    f"Time: {stats['ellipse_time']:.3f}s/image "
                    f"Number of GS: {stats['num_GS']}"
                )
            else:
                print(
                    f"PSNR: {stats['psnr']:.3f}, SSIM: {stats['ssim']:.4f}, LPIPS: {stats['lpips']:.3f} "
                    f"Time: {stats['ellipse_time']:.3f}s/image "
                    f"Number of GS: {stats['num_GS']}"
                )
            # save stats as json
            with open(f"{self.stats_dir}/{stage}_step{step:04d}.json", "w") as f:
                json.dump(stats, f)
            # save stats to tensorboard
            for k, v in stats.items():
                self.writer.add_scalar(f"{stage}/{k}", v, step)
            self.writer.flush()

    @torch.no_grad()
    def render_traj(self, step: int):
        """Entry for trajectory rendering."""
        if self.cfg.disable_video:
            return
        print("Running trajectory rendering...")
        cfg = self.cfg
        device = self.device

        camtoworlds_all = self.parser.camtoworlds[5:-5]
        if cfg.render_traj_path == "interp":
            camtoworlds_all = generate_interpolated_path(
                camtoworlds_all, 1
            )  # [N, 3, 4]
        elif cfg.render_traj_path == "ellipse":
            height = camtoworlds_all[:, 2, 3].mean()
            camtoworlds_all = generate_ellipse_path_z(
                camtoworlds_all, height=height
            )  # [N, 3, 4]
        elif cfg.render_traj_path == "spiral":
            camtoworlds_all = generate_spiral_path(
                camtoworlds_all,
                bounds=self.parser.bounds * self.scene_scale,
                spiral_scale_r=self.parser.extconf["spiral_radius_scale"],
            )
        else:
            raise ValueError(
                f"Render trajectory type not supported: {cfg.render_traj_path}"
            )

        camtoworlds_all = np.concatenate(
            [
                camtoworlds_all,
                np.repeat(
                    np.array([[[0.0, 0.0, 0.0, 1.0]]]), len(camtoworlds_all), axis=0
                ),
            ],
            axis=1,
        )  # [N, 4, 4]

        camtoworlds_all = torch.from_numpy(camtoworlds_all).float().to(device)
        K = torch.from_numpy(list(self.parser.Ks_dict.values())[0]).float().to(device)
        width, height = list(self.parser.imsize_dict.values())[0]

        # save to video
        video_dir = f"{cfg.result_dir}/videos"
        os.makedirs(video_dir, exist_ok=True)
        writer = imageio.get_writer(f"{video_dir}/traj_{step}.mp4", fps=30)
        for i in tqdm.trange(len(camtoworlds_all), desc="Rendering trajectory"):
            camtoworlds = camtoworlds_all[i : i + 1]
            Ks = K[None]

            renders, _, _ = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode="RGB+ED",
                sub_gaussian=cfg.sub_gaussian,
            )  # [1, H, W, 4]
            colors = torch.clamp(renders[..., 0:3], 0.0, 1.0)  # [1, H, W, 3]
            depths = renders[..., 3:4]  # [1, H, W, 1]
            depths = (depths - depths.min()) / (depths.max() - depths.min())
            canvas_list = [colors, depths.repeat(1, 1, 1, 3)]

            # write images
            canvas = torch.cat(canvas_list, dim=2).squeeze(0).cpu().numpy()
            canvas = (canvas * 255).astype(np.uint8)
            writer.append_data(canvas)
        writer.close()
        print(f"Video saved to {video_dir}/traj_{step}.mp4")

    @torch.no_grad()
    def run_compression(self, step: int):
        """Entry for running compression."""
        print("Running compression...")
        world_rank = self.world_rank

        compress_dir = f"{cfg.result_dir}/compression/rank{world_rank}"
        os.makedirs(compress_dir, exist_ok=True)

        self.compression_method.compress(compress_dir, self.splats)

        # evaluate compression
        splats_c = self.compression_method.decompress(compress_dir)
        for k in splats_c.keys():
            self.splats[k].data = splats_c[k].to(self.device)
        self.eval(step=step, stage="compress")

    @torch.no_grad()
    def _viewer_render_fn(
        self, camera_state: CameraState, render_tab_state: RenderTabState
    ):
        assert isinstance(render_tab_state, GsplatRenderTabState)
        if render_tab_state.preview_render:
            width = render_tab_state.render_width
            height = render_tab_state.render_height
        else:
            width = render_tab_state.viewer_width
            height = render_tab_state.viewer_height
        c2w = camera_state.c2w
        K = camera_state.get_K((width, height))
        c2w = torch.from_numpy(c2w).float().to(self.device)
        K = torch.from_numpy(K).float().to(self.device)

        RENDER_MODE_MAP = {
            "rgb": "RGB",
            "depth(accumulated)": "D",
            "depth(expected)": "ED",
            "alpha": "RGB",
        }

        render_colors, render_alphas, info = self.rasterize_splats(
            camtoworlds=c2w[None],
            Ks=K[None],
            width=width,
            height=height,
            sh_degree=min(render_tab_state.max_sh_degree, self.cfg.sh_degree),
            near_plane=render_tab_state.near_plane,
            far_plane=render_tab_state.far_plane,
            radius_clip=render_tab_state.radius_clip,
            eps2d=render_tab_state.eps2d,
            backgrounds=torch.tensor([render_tab_state.backgrounds], device=self.device)
            / 255.0,
            render_mode=RENDER_MODE_MAP[render_tab_state.render_mode],
            rasterize_mode=render_tab_state.rasterize_mode,
            camera_model=render_tab_state.camera_model,
            sub_gaussian=self.cfg.sub_gaussian,
        )  # [1, H, W, 3]
        render_tab_state.total_gs_count = len(self.splats["means"])
        render_tab_state.rendered_gs_count = (info["radii"] > 0).all(-1).sum().item()

        if render_tab_state.render_mode == "rgb":
            # colors represented with sh are not guranteed to be in [0, 1]
            render_colors = render_colors[0, ..., 0:3].clamp(0, 1)
            renders = render_colors.cpu().numpy()
        elif render_tab_state.render_mode in ["depth(accumulated)", "depth(expected)"]:
            # normalize depth to [0, 1]
            depth = render_colors[0, ..., 0:1]
            if render_tab_state.normalize_nearfar:
                near_plane = render_tab_state.near_plane
                far_plane = render_tab_state.far_plane
            else:
                near_plane = depth.min()
                far_plane = depth.max()
            depth_norm = (depth - near_plane) / (far_plane - near_plane + 1e-10)
            depth_norm = torch.clip(depth_norm, 0, 1)
            if render_tab_state.inverse:
                depth_norm = 1 - depth_norm
            renders = (
                apply_float_colormap(depth_norm, render_tab_state.colormap)
                .cpu()
                .numpy()
            )
        elif render_tab_state.render_mode == "alpha":
            alpha = render_alphas[0, ..., 0:1]
            if render_tab_state.inverse:
                alpha = 1 - alpha
            renders = (
                apply_float_colormap(alpha, render_tab_state.colormap).cpu().numpy()
            )
        return renders


def main(local_rank: int, world_rank, world_size: int, cfg: Config):
    # 添加YAML配置支持
    if hasattr(cfg, 'config') and cfg.config is not None:
        yaml_config = load_yaml_config(cfg.config)
        cfg = update_config_from_yaml(cfg, yaml_config)
    
    if world_size > 1 and not cfg.disable_viewer:
        cfg.disable_viewer = True
        if world_rank == 0:
            print("Viewer is disabled in distributed training.")

    runner = Runner(local_rank, world_rank, world_size, cfg)

    if cfg.ckpt is not None:
        # run eval only
        ckpts = [
            torch.load(file, map_location=runner.device, weights_only=True)
            for file in cfg.ckpt
        ]
        for k in runner.splats.keys():
            runner.splats[k].data = torch.cat([ckpt["splats"][k] for ckpt in ckpts])
        step = ckpts[0]["step"]
        runner.eval(step=step)
        runner.render_traj(step=step)
        if cfg.compression is not None:
            runner.run_compression(step=step)
    else:
        runner.train()

    if not cfg.disable_viewer:
        runner.viewer.complete()
        print("Viewer running... Ctrl+C to exit.")
        time.sleep(1000000)

def load_yaml_config(config_path: str) -> Dict:
    """加载YAML配置文件"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def update_config_from_yaml(cfg: Config, yaml_config: Dict) -> Config:
    """用YAML配置更新Config对象"""
    # 更新关键参数
    cfg.data_dir = yaml_config["work_dir"]+"/3d"
    cfg.result_dir = yaml_config["work_dir"]+"/3d"
    cfg.bottom_threshold = yaml_config["simulator_config"]["lift_height"]
    cfg.sub_gaussian = yaml_config["sub-gaussian"]
    cfg.init_scale = yaml_config["simulator_config"]["entities"][0]["particle_size"]
    cfg.enable_move = yaml_config["enable_move"]
    return cfg

if __name__ == "__main__":
    """
    Usage:

    ```bash
    # Single GPU training
    python simple_trainer_3dgs_dev.py --config path/to/config.yaml

    # Distributed training on 4 GPUs: Effectively 4x batch size so run 4x less steps.
    CUDA_VISIBLE_DEVICES=0,1,2,3 python simple_trainer_3dgs_dev.py --config path/to/config.yaml --steps_scaler 0.25
    ```
    """
    
    cfg = tyro.cli(Config)

    # 添加YAML配置支持
    if cfg.config is not None:
        yaml_config = load_yaml_config(cfg.config)
        cfg = update_config_from_yaml(cfg, yaml_config)

    cfg.adjust_steps(cfg.steps_scaler)

    # Import BilateralGrid and related functions based on configuration
    if cfg.use_bilateral_grid or cfg.use_fused_bilagrid:
        if cfg.use_fused_bilagrid:
            cfg.use_bilateral_grid = True
            from fused_bilagrid import (
                BilateralGrid,
                color_correct,
                slice,
                total_variation_loss,
            )
        else:
            cfg.use_bilateral_grid = True
            from lib_bilagrid import (
                BilateralGrid,
                color_correct,
                slice,
                total_variation_loss,
            )

    # try import extra dependencies
    if cfg.compression == "png":
        try:
            import plas
            import torchpq
        except:
            raise ImportError(
                "To use PNG compression, you need to install "
                "torchpq (instruction at https://github.com/DeMoriarty/TorchPQ?tab=readme-ov-file#install) "
                "and plas (via 'pip install git+https://github.com/fraunhoferhhi/PLAS.git') "
            )

    if cfg.with_ut:
        assert cfg.with_eval3d, "Training with UT requires setting `with_eval3d` flag."

    # Initialize distributed training
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    world_rank = int(os.environ.get("RANK", 0))

    if world_size > 1:
        torch.distributed.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    main(local_rank, world_rank, world_size, cfg)
