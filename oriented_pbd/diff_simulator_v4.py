import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import importlib
from tqdm import tqdm
import trimesh
import cv2
import os
import time

from oriented_pbd.sptial_hash_pt3d import build_spatial_hash
from oriented_pbd.utils import (
    # eps,
    position_update,
    rotation_update,
    axis_func,
    angle_func,
    polar_decomposition,
    slerp_quaternion,
    sphere_collide,
    compute_axis_aligned_bbox,
    compute_oriented_bbox,
    check_inside_axis_aligned_bbox,
    check_inside_oriented_bbox,
    vector_to_euler_angles,
    euler_angles_to_quaternion,
    poly6_func,
    spiky_grad,
)
from pytorch3d.transforms.rotation_conversions import (
    quaternion_to_matrix,
    matrix_to_quaternion,
)
from pytorch3d.ops import knn_points
# from torch_cluster import radius_graph, radius

import genesis as gs
import taichi as ti
import importlib

PRESET_Z_VALUE = 0.0 # 10.0


def pt3d_to_gs(xyz, no_z_offset=False):
    z_offset = 0.0 if no_z_offset else PRESET_Z_VALUE
    # xyz: [..., 3]
    # transform xyz coordinates to genesis coordinates
    # pt3d: x - left, y - up, z - forward
    # genesis: x - right, y - forward, z - up
    if isinstance(xyz, torch.Tensor):
        xyz_new = xyz.clone()
        xyz_new[..., 0] = -1 * xyz[..., 0]
        xyz_new[..., 1] = xyz[..., 2]
        xyz_new[..., 2] = xyz[..., 1]
    elif isinstance(xyz, np.ndarray):
        xyz_new = xyz.copy()
        xyz_new[..., 0] = -1 * xyz[..., 0]
        xyz_new[..., 1] = xyz[..., 2]
        xyz_new[..., 2] = xyz[..., 1]
    else:
        raise ValueError(f"Input type {type(xyz)} is not supported")

    xyz_new[..., 2] += z_offset
    return xyz_new


def gs_to_pt3d(xyz, no_z_offset=False):
    z_offset = 0.0 if no_z_offset else PRESET_Z_VALUE
    # xyz: [..., 3]
    # transform xyz coordinates to pt3d coordinates
    # pt3d: x - left, y - up, z - forward
    # genesis: x - right, y - forward, z - up
    if isinstance(xyz, torch.Tensor):
        xyz_new = xyz.clone()
        xyz_new[..., 0] = -1 * xyz[..., 0]
        xyz_new[..., 1] = xyz[..., 2]
        xyz_new[..., 2] = xyz[..., 1]
    elif isinstance(xyz, np.ndarray):
        xyz_new = xyz.copy()
        xyz_new[..., 0] = -1 * xyz[..., 0]
        xyz_new[..., 1] = xyz[..., 2]
        xyz_new[..., 2] = xyz[..., 1]
    else:
        raise ValueError(f"Input type {type(xyz)} is not supported")

    xyz_new[..., 1] -= z_offset
    return xyz_new


class DiffSimV4(nn.Module):
    def __init__(
        self,
        config,
        obj_gaussians,  # a list of object gaussians
        env_gaussians,
        device="cuda",
        delta_time=0.1,
        save_dir=None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.config = config
        self.device = device
        self.save_dir = save_dir
        self.len_obj = len(obj_gaussians)
        self.material_types = config['material_types']
        self.force_function_module = importlib.import_module('oriented_pbd.genesis_functions')
        if 'force_function_name' in config:
            self.force_function = getattr(self.force_function_module, config['force_function_name'])
        else:
            self.force_function = None

        # 初始化Genesis
        gs.init(
            seed=config["seed"],
            precision="32",
            backend=gs.gs_backend.gpu,
            logging_level="warning"
        )

        # 计算物体边界框
        obj_min = (torch.ones(3) * 1000.0).to(self.device)
        obj_max = (torch.ones(3) * (-1000.0)).to(self.device)
        self.obj_infos = dict()

        # 初始化存储列表
        self.init_meshes = []
        self.init_meshes_path = []
        self.init_translations = []
        self.objs = []
        self.obj_gaussians = obj_gaussians
        self.num_vertices = []
        self.verts_closest_indices = []
        self.random_colors = np.random.rand(self.len_obj, 3)
        self.rigid_mesh_vertices = dict()
        self.pbd_cloth_fix = dict()

        # 第一步：计算物体边界框和存储基本信息
        for idx in range(self.len_obj):
            obj_gaussian = obj_gaussians[idx]
            obj_xyz = pt3d_to_gs(obj_gaussian["xyz"])
            
            self.obj_infos.update({
                idx: [obj_xyz.min(dim=0)[0], obj_xyz.max(dim=0)[0]]
            })

            obj_min = torch.where(
                obj_min > obj_xyz.min(dim=0)[0],
                obj_xyz.min(dim=0)[0],
                obj_min,
            )
            obj_max = torch.where(
                obj_max < obj_xyz.max(dim=0)[0],
                obj_xyz.max(dim=0)[0],
                obj_max,
            )

        # 计算边界框时添加检查
        self._check_bounds(obj_min, obj_max)
        
        # 扩大物体范围用于MPM模拟
        obj_range = obj_max - obj_min
        obj_valid_min = obj_min - obj_range * 1
        obj_valid_max = obj_max + obj_range * 1
        self.obj_valid_min = obj_valid_min.cpu().numpy()
        self.obj_valid_max = obj_valid_max.cpu().numpy()

        # 第二步：加载和转换mesh
        for idx in range(self.len_obj):
            obj_gaussian = obj_gaussians[idx]
            print(obj_gaussian.keys())
            obj_mesh_path = obj_gaussian["mesh_path"]
            obj_mesh_new_path = obj_mesh_path[:-4] + "_gscoord.obj"
            
            try:
   
                tmp_mesh = trimesh.load(obj_mesh_path, process=False)
                tmp_mesh.vertices = pt3d_to_gs(np.array(tmp_mesh.vertices))
                tmp_mesh.export(obj_mesh_new_path)

                # 计算转换后的位置
                translation = obj_gaussian["translation"]
                translation = np.array(translation).reshape(1, 3)
                translation = pt3d_to_gs(translation, no_z_offset=True).reshape(3)
                translation = tuple(translation)

                self.init_meshes.append(tmp_mesh)
                self.init_meshes_path.append(obj_mesh_new_path)
                self.init_translations.append(translation)
                
            except Exception as e:
                print(f"处理mesh时出错: {e}")
                raise e

        # 第三步：创建场景
        self.scene = gs.Scene(
            sim_options = gs.options.SimOptions(
                dt=delta_time,
                gravity=(0, 0, -9.8),
                substeps=10 if 'substeps' not in self.config else self.config['substeps'],
            ),
            show_viewer=False,
            vis_options = gs.options.VisOptions(
                show_world_frame = True,
                world_frame_size = 1.0,
                show_link_frame = False,
                show_cameras = False,
                plane_reflection = True,
                ambient_light = (0.1, 0.1, 0.1),
            ),
            renderer = gs.renderers.Rasterizer(),
            mpm_options = gs.options.MPMOptions(
                lower_bound = tuple(self.obj_valid_min),
                upper_bound = tuple(self.obj_valid_max),
                grid_density = 64 if 'MPM_grid_density' not in self.config else self.config['MPM_grid_density'],
                particle_size = 0.01 if 'particle_size' not in self.config else self.config['particle_size'],
            ),
            pbd_options = gs.options.PBDOptions(
                lower_bound = tuple(self.obj_valid_min),
                upper_bound = tuple(self.obj_valid_max),
                particle_size = 0.01 if 'particle_size' not in self.config else self.config['particle_size'],
            ),
            rigid_options=gs.options.RigidOptions(
                dt=delta_time,
                enable_collision=True,
                enable_self_collision=False,
                contact_resolve_time=0.02,
            ),
            coupler_options=gs.options.CouplerOptions(
                mpm_pbd=False if self.config['example_name'] in ["demo_7"] else True,
            )
        )

        # 第四步：添加物体到场景
        for idx in range(self.len_obj):
            obj_gaussian = obj_gaussians[idx]
            num_verts = obj_gaussian["xyz"].shape[0]
            tmp_mesh = self.init_meshes[idx]
            obj_mesh_new_path = self.init_meshes_path[idx]
            translation = self.init_translations[idx]
            obj_material_type = self.material_types[idx]

            # 设置物体材质
            obj_material = self._create_material(obj_material_type, idx)
            obj_vis_mode = "visual" if obj_material_type == "rigid" else "particle"

            # 添加物体到场景
            obj = self.scene.add_entity(
                material = obj_material,
                morph = gs.morphs.Mesh(
                    file = obj_mesh_new_path,
                    scale = 1.0,
                    pos = translation,
                    euler = (0., 0., 0.),
                ),
                surface = gs.surfaces.Default(
                    color = (self.random_colors[idx][0], self.random_colors[idx][1], self.random_colors[idx][2], 1.0),
                    vis_mode = obj_vis_mode,
                )
            )

            self.objs.append(obj)
            self.num_vertices.append(num_verts)

        # 第五步：设置环境，只有一个
        self._setup_environment(env_gaussians)

        # 第六步：设置相机
        self.cam = self.scene.add_camera(
            res = (512, 512),
            pos = (0, 0, PRESET_Z_VALUE),
            lookat = (0, 5, PRESET_Z_VALUE),
            fov = 40,
            GUI = False,
        )

        # 场景构建前检查
        self._check_scene_before_build()

        print("begin to build scene")
        try:
            self.scene.build()
            print("scene construction finished")
        except Exception as e:
            print(f"场景构建失败: {e}")
            raise e

        # 第七步：特殊场景处理
        self._handle_special_scenes()

    def _create_material(self, obj_material_type, idx):
        """创建物体材质"""
        if obj_material_type == "rigid":
            return gs.materials.Rigid(
                friction = None if 'rigid_friction' not in self.config else self.config['rigid_friction'],
                coup_friction = 0.1 if 'rigid_coup_friction' not in self.config else self.config['rigid_coup_friction'],
                coup_softness = 0.002 if 'rigid_coup_softness' not in self.config else self.config['rigid_coup_softness'],
            )
        elif obj_material_type == "pbd_liquid":
            return gs.materials.PBD.Liquid(
                rho = self.config['pbd_rho'],
                density_relaxation = 0.2 if 'pbd_density_relaxation' not in self.config else self.config['pbd_density_relaxation'],
                viscosity_relaxation = 0.01 if 'pbd_viscosity_relaxation' not in self.config else self.config['pbd_viscosity_relaxation'],
            )
        elif obj_material_type == "pbd_gas":
            return gs.materials.PBD.Liquid(
                rho = self.config['pbd_rho'],
                density_relaxation = 0.2 if 'pbd_density_relaxation' not in self.config else self.config['pbd_density_relaxation'],
                viscosity_relaxation = 0.01 if 'pbd_viscosity_relaxation' not in self.config else self.config['pbd_viscosity_relaxation'],
            )
        elif obj_material_type == "pbd_cloth":
            return gs.materials.PBD.Cloth(
                static_friction=0.15 if 'pbd_static_friction' not in self.config else self.config['pbd_static_friction'],
                kinetic_friction=0.15 if 'pbd_kinetic_friction' not in self.config else self.config['pbd_kinetic_friction'],
                stretch_compliance=1e-7 if 'pbd_stretch_compliance' not in self.config else self.config['pbd_stretch_compliance'],
                bending_compliance=1e-5 if 'pbd_bending_compliance' not in self.config else self.config['pbd_bending_compliance'],
                stretch_relaxation=0.3 if 'pbd_stretch_relaxation' not in self.config else self.config['pbd_stretch_relaxation'],
                bending_relaxation=0.1 if 'pbd_bending_relaxation' not in self.config else self.config['pbd_bending_relaxation'],
                air_resistance=1e-3 if 'pbd_air_resistance' not in self.config else self.config['pbd_air_resistance'],
            )
        elif obj_material_type == "pbd_elastic":
            return gs.materials.PBD.Elastic(
                rho = self.config['pbd_rho'],
                static_friction = 0.15 if 'pbd_static_friction' not in self.config else self.config['pbd_static_friction'],
                kinetic_friction = 0.15 if 'pbd_kinetic_friction' not in self.config else self.config['pbd_kinetic_friction'],
            )
        elif obj_material_type == "pbd_particle":
            return gs.materials.PBD.Particle()
        elif obj_material_type == "mpm_elastic":
            return gs.materials.MPM.Elastic(
                E = self.config['MPM_E'],
                nu = self.config['MPM_nu'],
                rho = self.config['MPM_rho'],
                sampler = 'pbs' if 'MPM_sampler' not in self.config else self.config['MPM_sampler'],
            )
        elif obj_material_type == "mpm_elastoplastic":
            return gs.materials.MPM.ElastoPlastic(
                E = self.config['MPM_E'],
                nu = self.config['MPM_nu'],
                rho = self.config['MPM_rho'],
                yield_lower = 2.5e-2 if 'MPM_yield_lower' not in self.config else self.config['MPM_yield_lower'],
                yield_higher = 4.5e-3 if 'MPM_yield_higher' not in self.config else self.config['MPM_yield_higher'],
                von_mises_yield_stress = 10000.0 if 'MPM_von_mises_yield_stress' not in self.config else self.config['MPM_von_mises_yield_stress'],
            )
        elif obj_material_type == "mpm_sand":
            return gs.materials.MPM.Sand(
                E = self.config['MPM_E'],
                nu = self.config['MPM_nu'],
                rho = self.config['MPM_rho'],
                friction_angle = 45 if 'MPM_friction_angle' not in self.config else self.config['MPM_friction_angle'],
            )
        elif obj_material_type == "mpm_liquid":
            return gs.materials.MPM.Liquid(
                E = self.config['MPM_E'],
                nu = self.config['MPM_nu'],
                rho = self.config['MPM_rho'],
                viscous = False if 'MPM_viscous' not in self.config else self.config['MPM_viscous'],
            )
        elif obj_material_type == "mpm_snow":
            return gs.materials.MPM.Snow(
                E = self.config['MPM_E'],
                nu = self.config['MPM_nu'],
                rho = self.config['MPM_rho'],
            )
        elif obj_material_type == "fem_elastic":
            return gs.materials.FEM.Elastic(
                E = self.config['MPM_E'],
                nu = self.config['MPM_nu'],
                rho = self.config['MPM_rho'],
            )
        else:
            raise ValueError(f"Object {idx} with material type {obj_material_type} is not supported")

    def _handle_special_scenes(self):
        """处理特殊场景的设置"""
        if self.config['example_name'] == "jam":
            lowest_point = self.obj_infos[0][0].cpu().numpy().reshape(3)
            self.scene_plane = self.scene.add_entity(
                morph = gs.morphs.Plane(pos=(lowest_point[0], lowest_point[1], lowest_point[2]), normal=(0, 0, 1))
            )
        elif self.config['example_name'] == "domino":
            force_direction = np.array([1, 1.5, 0])
            force_direction = force_direction / np.linalg.norm(force_direction)
            force = 50 * force_direction
            force = force.reshape(1, 3)
            self.objs[0].solver.apply_links_external_force(
                force=force, 
                links_idx=[self.objs[0].idx]
            )
        elif self.config['example_name'] == "smoke_interaction_1":
            self.objs[0].solver.fix_all_particle(self.objs[0]._particle_start, self.objs[0]._particle_start + self.objs[0].n_particles)
        elif self.config['example_name'] == "food_wine_2":
            for obj_id in range(self.len_obj):
                self.objs[obj_id].solver.fix_all_particle(self.objs[obj_id].particle_start, self.objs[obj_id].particle_end)
        elif self.config['example_name'] == "demo_1":
            for obj_id in range(self.len_obj):
                self.objs[obj_id].solver.fix_all_particle(self.objs[obj_id].particle_start, self.objs[obj_id].particle_end)
        elif self.config['example_name'] == "demo_4" and self.len_obj == 3:
            free = self.objs[1].get_free()
            food_pts = self.objs[1].init_particles
            food_pts_min_z = np.min(food_pts[:, 2])
            food_pts_max_z = np.max(food_pts[:, 2])
            z_threshold = food_pts_min_z + (food_pts_max_z - food_pts_min_z) * 0.4
            food_pts_below_threshold = np.where(food_pts[:, 2] < z_threshold)[0]
            free[food_pts_below_threshold] = 0
            self.objs[1].set_free(free)
        elif self.config['example_name'] == "demo_6":
            for i in range(len(self.objs)):
                if self.material_types[i] == "mpm_elastic":
                    height_threshold = 0.4
                    free = self.objs[i].get_free()
                    mushroom_pts = self.objs[i].init_particles
                    mushroom_pts_min_z = np.min(mushroom_pts[:, 2])
                    mushroom_pts_max_z = np.max(mushroom_pts[:, 2])
                    z_threshold = mushroom_pts_min_z + (mushroom_pts_max_z - mushroom_pts_min_z) * height_threshold
                    mushroom_pts_below_threshold = np.where(mushroom_pts[:, 2] < z_threshold)[0]
                    free[mushroom_pts_below_threshold] = 0
                    self.objs[i].set_free(free)
        elif self.config['example_name'] == "demo_7":
            for i in range(len(self.objs)):
                if self.material_types[i] == "mpm_elastic":
                    self.hat_init_pos = np.copy(self.objs[0].init_particles)
                    self.rot_y = self.hat_init_pos[:, 1].min() + (self.hat_init_pos[:, 1].max() - self.hat_init_pos[:, 1].min()) * 0.5
                    self.rot_z = self.hat_init_pos[:, 2].min() + (self.hat_init_pos[:, 2].max() - self.hat_init_pos[:, 2].min()) * 0.2
                if self.material_types[i] == "pbd_cloth":
                    fix_ratio = 0.15 # 0.2
                    hair_particles = self.objs[i].init_particles
                    hair_particles_x = hair_particles[:, 0]
                    if i == len(self.objs) - 2:
                        threshold = hair_particles_x.min() + (hair_particles_x.max() - hair_particles_x.min()) * fix_ratio
                        for pid in range(hair_particles.shape[0]):
                            if hair_particles[pid, 0] < threshold:
                                self.objs[i].solver.fix_particle(pid + self.objs[i].particle_start)
                    elif i == len(self.objs) - 1:
                        threshold = hair_particles_x.min() + (hair_particles_x.max() - hair_particles_x.min()) * (1 - fix_ratio)
                        for pid in range(hair_particles.shape[0]):
                            if hair_particles[pid, 0] > threshold:
                                self.objs[i].solver.fix_particle(pid + self.objs[i].particle_start)
                    else:
                        continue
        elif self.config['example_name'] == "flower_wind":
            for i in range(len(self.objs)):
                particle_start = self.objs[i]._particle_start
                n_particles = self.objs[i]._n_particles
                init_pos_all = self.objs[i].solver.particles.pos.to_numpy()[-1, particle_start:particle_start+n_particles]   # [N, 3]
                all_z = init_pos_all[:, 2]
                z_threshold = np.quantile(all_z, 0.05)
                particle_indices = np.where(all_z < z_threshold)[0]
                free = self.objs[i].get_free()
                free[particle_indices] = 0
                self.objs[i].set_free(free)
        elif self.config['example_name'] == "tree_wind":
            for i in range(len(self.objs)):
                if self.material_types[i] == "mpm_elastic":
                    particle_start = self.objs[i]._particle_start
                    n_particles = self.objs[i]._n_particles
                    init_pos_all = self.objs[i].solver.particles.pos.to_numpy()[-1, particle_start:particle_start+n_particles]   # [N, 3]
                    all_z = init_pos_all[:, 2]
                    mean_x = init_pos_all[:, 0].mean()
                    mean_y = init_pos_all[:, 1].mean()
                    radius_x = (init_pos_all[:, 0].max() - init_pos_all[:, 0].min()) * 0.1
                    radius_y = (init_pos_all[:, 1].max() - init_pos_all[:, 1].min()) * 0.1
                    if radius_x > radius_y:
                        radius = radius_x
                    else:
                        radius = radius_y
                    xy_distances = np.sqrt((init_pos_all[:, 0] - mean_x)**2 + (init_pos_all[:, 1] - mean_y)**2)
                    center_indices = np.where(xy_distances <= radius)[0]
                    z_threshold = all_z.min() + (all_z.max() - all_z.min()) * 0.6
                    z_indices = np.where(all_z < z_threshold)[0]
                    particle_indices = np.intersect1d(center_indices, z_indices)
                    free = self.objs[i].get_free()
                    free[particle_indices] = 0
                    self.objs[i].set_free(free)
        elif self.config['example_name'] == "cloth_fruit":
            for i in range(len(self.objs)):
                if self.material_types[i] == "pbd_cloth":
                    largest_y_particles_indices = np.where(self.objs[i].init_particles[:, 1] == self.objs[i].init_particles[:, 1].max())[0]
                    smallest_y_particles_indices = np.where(self.objs[i].init_particles[:, 1] == self.objs[i].init_particles[:, 1].min())[0]
                    largest_x_particles_indices = np.where(self.objs[i].init_particles[:, 0] == self.objs[i].init_particles[:, 0].max())[0]
                    smallest_x_particles_indices = np.where(self.objs[i].init_particles[:, 0] == self.objs[i].init_particles[:, 0].min())[0]
                    loc_largest_y = self.objs[i].init_particles[largest_y_particles_indices, :]
                    loc_smallest_y = self.objs[i].init_particles[smallest_y_particles_indices, :]
                    loc_largest_x = self.objs[i].init_particles[largest_x_particles_indices, :]
                    loc_smallest_x = self.objs[i].init_particles[smallest_x_particles_indices, :]
                    distance = 0.00001
                    for pid in range(self.objs[i].init_particles.shape[0]):
                        point = self.objs[i].init_particles[pid, :]
                        dist_1 = np.linalg.norm(point - loc_largest_y)
                        dist_2 = np.linalg.norm(point - loc_smallest_y)
                        dist_3 = np.linalg.norm(point - loc_largest_x)
                        dist_4 = np.linalg.norm(point - loc_smallest_x)
                        if dist_1 < distance or dist_2 < distance or dist_3 < distance or dist_4 < distance:
                            self.objs[i].solver.fix_particle(pid + self.objs[i].particle_start)

    def _setup_environment(self, env_gaussians):
        """设置环境平面"""
        try:
            # 转换环境点云坐标
            env_xyz = pt3d_to_gs(env_gaussians["xyz"])
            lowest_point = env_xyz.min(dim=0)[0].cpu().numpy()
            
            # 创建环境平面
            self.env_plane = self.scene.add_entity(
                material=gs.materials.Rigid(  # 给平面添加刚体材质
                    friction=0.5,
                    coup_friction=0.1,
                    coup_softness=0.002,
                ),
                morph=gs.morphs.Plane(
                    pos=(lowest_point[0], lowest_point[1], lowest_point[2]),
                    normal=(0, 0, 1)
                ),
                surface=gs.surfaces.Default(
                    color=(0.8, 0.8, 0.8, 1.0),  # 灰色
                    vis_mode="visual"
                )
            )
            print(f"环境平面设置完成，位置: {lowest_point}")
        except Exception as e:
            print(f"设置环境平面时出错: {e}")
            raise e

    def _check_bounds(self, obj_min, obj_max):
        """检查边界框是否合理"""
        if torch.any(obj_min >= obj_max):
            raise ValueError("物体边界框计算错误：最小点大于等于最大点")
        
        # 检查边界框是否在合理范围内
        if torch.any(obj_min < -1000) or torch.any(obj_max > 1000):
            print("警告：物体边界框超出预期范围")
            print(f"obj_min: {obj_min}")
            print(f"obj_max: {obj_max}")

    def _check_scene_before_build(self):
        """检查场景构建前的状态"""
        print("\n=== 场景构建前检查 ===")
        print(f"物体数量: {len(self.objs)}")
        print(f"环境平面: {'已设置' if hasattr(self, 'env_plane') else '未设置'}")
        
        # 检查所有物体
        for idx, obj in enumerate(self.objs):
            print(f"\n物体 {idx}:")
            print(f"  材质类型: {self.material_types[idx]}")
            print(f"  网格路径: {self.init_meshes_path[idx]}")
            print(f"  位置: {self.init_translations[idx]}")
            print(f"  顶点数: {self.num_vertices[idx]}")
            
            # 检查mesh
            if self.init_meshes[idx] is not None:
                mesh = self.init_meshes[idx]
                print(f"  网格顶点数: {len(mesh.vertices)}")
                print(f"  网格面数: {len(mesh.faces)}")
                # 检查mesh是否有效
                if not mesh.is_watertight:
                    print("  警告：网格不是水密的")
                if not mesh.is_empty:
                    print("  警告：网格是空的")
            else:
                print("  警告：mesh为None")

        # 检查场景边界
        print("\n场景边界:")
        print(f"  最小点: {self.obj_valid_min}")
        print(f"  最大点: {self.obj_valid_max}")

    def env_process(self, env_xyz, obj_valid_min, obj_valid_max, obj_min, obj_max):
        # by option keep only the environment within the object range
        # x_mask = (env_xyz[:, 0] >= obj_valid_min[0]) & (env_xyz[:, 0] <= obj_valid_max[0])
        # y_mask = (env_xyz[:, 1] >= obj_valid_min[1]) & (env_xyz[:, 1] <= obj_valid_max[1])

        x_mask = (env_xyz[:, 0] >= obj_min[0]) & (env_xyz[:, 0] <= obj_max[0])
        y_mask = (env_xyz[:, 1] >= obj_min[1]) & (env_xyz[:, 1] <= obj_max[1])
        z_mask = env_xyz[:, 2] <= obj_min[2]

        # Combine masks to get points within the specified region
        region_mask = x_mask & y_mask & z_mask

        # Select points within the region
        selected_pts = env_xyz[region_mask]

        if 'hack_env' in self.config and self.config['hack_env']:
            hack = True
        else:
            hack = False

        if selected_pts.shape[0] == 0 or hack:
            print("hack setting one environment point as plane")
            # Create uniform grid points in x and y
            x_num = int((obj_valid_max[0] - obj_valid_min[0]) / 0.01)
            y_num = int((obj_valid_max[1] - obj_valid_min[1]) / 0.01)
            x = torch.linspace(obj_valid_min[0], obj_valid_max[0], x_num).to(self.device)
            y = torch.linspace(obj_valid_min[1], obj_valid_max[1], y_num).to(self.device)
            
            # Create meshgrid and reshape to [N,2]
            xx, yy = torch.meshgrid(x, y, indexing='ij')
            xy_points = torch.stack([xx.flatten(), yy.flatten()], dim=1)
            
            # Add z coordinate
            # z = torch.full((xy_points.shape[0], 1), obj_valid_min[2] - 0.2 * (obj_min[2] - obj_valid_min[2]), device=self.device)
            z = torch.full((xy_points.shape[0], 1), obj_min[2], device=self.device)
            selected_pts = torch.cat([xy_points, z], dim=1)

        return selected_pts

    
    def simulate_step(self, sid, simulation_steps, save_dir, gaussian_vis_freq):
        start_time = time.time()
        if sid == 0:
            self.cam.start_recording()
            render_out = self.cam.render()
            cv2.imwrite(os.path.join(save_dir, f"render_rgb_{sid:04d}_begin.png"), render_out[0])
            camera_render_time = time.time()
            # print(f"camera render time: {camera_render_time - start_time:.4f}s")
        
        if self.force_function is not None:
            for obj_id in range(self.len_obj):
                obj_material_type = self.material_types[obj_id]
                if obj_material_type == 'rigid':
                    _ = self.force_function(self.objs[obj_id], obj_id, sid, self.objs)
                
                else:
                    pass
            force_function_time = time.time()
            # try:
            #     print(f"force function time: {force_function_time - camera_render_time:.4f}s")
            # except:
            #     print(f"force function time: {force_function_time - start_time:.4f}s")
        
        if self.config['example_name'] == "domino":
            if sid == 0:
                self.qpos_1 = self.objs[1].get_qpos()
                self.qpos_2 = self.objs[2].get_qpos()
                self.qpos_3 = self.objs[3].get_qpos()
            
            if sid <= 350:
                qpos_1 = self.qpos_1
                qpos_2 = self.qpos_2
                qpos_3 = self.qpos_3
                self.objs[1].set_qpos(qpos_1)
                self.objs[2].set_qpos(qpos_2)
                self.objs[3].set_qpos(qpos_3)
        
        if self.config['example_name'] == "smoke_interaction_1":
            if sid == 0:
                save_pos = self.objs[0].init_particles
                save_pos = torch.tensor(save_pos).clone().numpy()
                self.smoke_interaction_1_save_pos = save_pos
            else:
                save_pos = self.smoke_interaction_1_save_pos
            
            time_start = 550
            time_end = 950
            time_length = time_end - time_start
            x_point = time_start + time_length / 2
            x_shift = 0.
            if sid > time_start and sid < time_end:
                x_shift = (sid - time_start) * (sid - time_end) / ((time_end - time_start)**2 / 4) * 0.2
            shift_pos = np.copy(save_pos)
            shift_pos[:, 0] = shift_pos[:, 0] + x_shift

            shift_pos = np.ascontiguousarray(shift_pos)
            # for idx in range(self.objs[0].n_particles):
            #     self.objs[0].solver.set_particle_position(self.objs[0].particle_start + idx, shift_pos[idx])
            self.objs[0].solver.set_particles_positions(self.objs[0].particle_start, self.objs[0].n_particles, shift_pos)
            self.objs[0].solver.fix_all_particle(self.objs[0].particle_start, self.objs[0].particle_end)

        
        if self.config['example_name'] == "demo_7":
            def rotate_point_yz(y, z, center_y, center_z, angle):
                # Translate point to origin by subtracting center
                y_shifted = y - center_y 
                z_shifted = z - center_z

                # Rotate around origin
                y_rot = y_shifted * np.cos(angle) + z_shifted * np.sin(angle)
                z_rot = - y_shifted * np.sin(angle) + z_shifted * np.cos(angle)

                # Translate back by adding center
                y_final = y_rot + center_y
                z_final = z_rot + center_z
                
                return y_final, z_final
            
            z_hat_vel = 2e-6
            # Rotation velocity around x-axis
            rot_vel = 0.1 / 400
            if sid < 400:
                rot_angle = np.deg2rad(rot_vel * sid)
                
                hat_pos = self.hat_init_pos
                hat_pos[:, 1], hat_pos[:, 2] = rotate_point_yz(self.hat_init_pos[:, 1], self.hat_init_pos[:, 2], self.rot_y, self.rot_z, rot_angle)
                hat_pos[:, 2] += z_hat_vel * sid
                self.objs[0].set_pos(0, hat_pos)
                self.objs[0].set_pos(1, hat_pos)

        if self.emitter is not None:
            if self.config['example_name'] == "food_wine_2":
                self.emitter.emit(
                    pos = np.array(self.emitter_pos),
                    direction = np.array(self.emitter_dir),
                    speed = 1.0,
                    droplet_shape = "rectangle",
                    droplet_size = [0.04, 0.04],
                    droplet_length = 0.02,
                    p_size = 0.01 if "particle_size" not in self.config else self.config["particle_size"],
                )
            
            if self.config['example_name'] == "smoke_interaction_2":
                emit_num = self.emitter_pos.shape[0]
                if sid >= 200 and sid % 5 == 0:
                    for emitter_id in range(emit_num):
                        self.emitter[emitter_id].emit(
                            pos = np.array(self.emitter_pos[emitter_id]),
                            direction = np.array(self.emitter_dir),
                            speed = 0.00,
                            droplet_shape = "rectangle",
                            droplet_size = [0.005, 0.005],
                            droplet_length = 0.005,
                            p_size = 0.01 if "particle_size" not in self.config else self.config["particle_size"],
                        )
            
            if self.config['example_name'] == "demo_1":

                if sid == 0:
                    save_pos = self.objs[1].init_particles
                    save_pos = torch.tensor(save_pos).clone().numpy()
                    self.demo_1_save_pos = save_pos
                else:
                    save_pos = self.demo_1_save_pos

                time_length = 1000            
                x_point = time_length / 2
                z_point = time_length / 2
                x_shift = (- (sid - x_point) * (sid - x_point) / (x_point * x_point) + 1) * 0.1
                z_shift = ((sid - z_point) * (sid - z_point) / (z_point * z_point) - 1) * 0.05
                shift_pos = np.copy(save_pos)
                shift_pos[:, 0] += x_shift
                shift_pos[:, 2] += z_shift

                shift_pos = np.ascontiguousarray(shift_pos)
                for idx in range(self.objs[1].n_particles):
                    self.objs[1].solver.set_particle_position(self.objs[1].particle_start + idx, shift_pos[idx])
                self.objs[1].solver.fix_all_particle(self.objs[1].particle_start, self.objs[1].particle_end)
                
                emitter_start_pos_this = self.emitter_pos + np.array([x_shift, 0.0, z_shift])
                self.emitter.emit(
                    pos = np.array(emitter_start_pos_this),
                    direction = np.array(self.emitter_dir),
                    speed = 10.0,
                    droplet_shape = "rectangle",
                    droplet_size = [0.04, 0.04],
                    droplet_length = 0.02,
                    p_size = 0.01 if "particle_size" not in self.config else self.config["particle_size"],
                )
            
            if self.config['example_name'] == "demo_8":
                self.emitter.emit(
                    pos = np.array(self.emitter_pos),
                    direction = np.array(self.emitter_dir),
                    speed = 1,
                    droplet_shape = "sphere",
                    droplet_size = self.config["particle_size"] * 5
                )
                    
        self.scene.step()
        render_out = self.cam.render()

        sim_out = dict()
        scene_step_time = time.time()
        # print(f"scene step time: {scene_step_time - force_function_time:.4f}s")
        if sid % gaussian_vis_freq == 0:
            for obj_id in range(self.len_obj):
                gaussian_start_pos = self.obj_gaussians[obj_id]["xyz"]
                num_vertices = self.num_vertices[obj_id]
                # verts_particles_indices = self.verts_closest_indices[obj_id]
                # particles_start_pos_in_gs = self.particles_pos_start_in_gs[obj_id]

                obj_material_type = self.material_types[obj_id]

                # if obj_id in self.config['rigid_id_list']:
                #     particles_now_pos_in_gs = self.objs[obj_id].get_verts()
                #     particles_now_pos_in_gs = particles_now_pos_in_gs.cpu().numpy()

                #     particles_change_pos_in_gs = torch.tensor(particles_now_pos_in_gs - particles_start_pos_in_gs).to(self.device)
                
                #     verts_change_pos_in_gs = particles_change_pos_in_gs[verts_particles_indices]
                #     verts_change_pos_in_pt3d = gs_to_pt3d(verts_change_pos_in_gs)
                #     gaussian_now_pos = gaussian_start_pos + verts_change_pos_in_pt3d
                
                if self.config['example_name'] == "food_wine_1" and obj_id == 2:
                    points_now_pos_in_gs = self.objs[obj_id].solver.particles.pos.to_numpy()  # [substeps_local+1, N, 3] in MPM liquid or [N, 3] in SPH liquid
                    if len(points_now_pos_in_gs.shape) == 3:
                        points_now_pos_in_gs = points_now_pos_in_gs[-1]
                    points_now_pos_in_pt3d = gs_to_pt3d(points_now_pos_in_gs)
                    gaussian_now_pos = torch.tensor(points_now_pos_in_pt3d).to(self.device)
                
                elif self.config['example_name'] == 'demo_4' and obj_id == (self.len_obj - 1):
                    points_now_pos_in_gs = self.objs[obj_id].solver.particles.pos.to_numpy()  # [substeps_local+1, N, 3] in MPM liquid or [N, 3] in SPH liquid
                    if len(points_now_pos_in_gs.shape) == 3:
                        points_now_pos_in_gs = points_now_pos_in_gs[-1]
                    points_now_pos_in_gs = points_now_pos_in_gs[self.objs[obj_id].particle_start:self.objs[obj_id].particle_end]
                    points_now_pos_in_pt3d = gs_to_pt3d(points_now_pos_in_gs)
                    gaussian_now_pos = torch.tensor(points_now_pos_in_pt3d).to(self.device)
                
                elif self.config['example_name'] == 'to_water_duck' and obj_id == 1:
                    points_now_pos_in_gs = self.objs[obj_id].solver.particles.pos.to_numpy()  # [substeps_local+1, N, 3] in MPM liquid or [N, 3] in SPH liquid
                    if len(points_now_pos_in_gs.shape) == 3:
                        points_now_pos_in_gs = points_now_pos_in_gs[-1]
                    points_now_pos_in_pt3d = gs_to_pt3d(points_now_pos_in_gs)
                    gaussian_now_pos = torch.tensor(points_now_pos_in_pt3d).to(self.device)
                    
                elif obj_material_type == "pbd_gas":
                    # the genesis pbd currently doesn't support remesh a gas for it in a easy way
                    # so here directly use nearest neighbor to get original mesh vertices positions updates
                    verts_particles_indices = self.verts_closest_indices[obj_id]

                    particles_now_pos_in_gs = self.objs[obj_id].solver.particles.pos.to_numpy()[self.objs[obj_id].particle_start:self.objs[obj_id].particle_end]
                    particles_start_pos_in_gs = self.objs[obj_id].init_particles

                    particles_now_pos_in_gs = torch.tensor(particles_now_pos_in_gs).to(self.device)
                    particles_start_pos_in_gs = torch.tensor(particles_start_pos_in_gs).to(self.device)

                    particles_change_pos_in_gs = particles_now_pos_in_gs - particles_start_pos_in_gs
                    verts_change_pos_in_gs = particles_change_pos_in_gs[verts_particles_indices]
                    # average the change pos of the num_closest nearest neighbors
                    verts_change_pos_in_gs = verts_change_pos_in_gs.mean(dim=1)
                    verts_change_pos_in_pt3d = gs_to_pt3d(verts_change_pos_in_gs)
                    gaussian_now_pos = gaussian_start_pos + verts_change_pos_in_pt3d
                
                elif obj_material_type.startswith("pbd") or (obj_material_type in ["mpm_elastic", "mpm_elastoplastic"]):
                    vertices_now_pos_in_gs = self.objs[obj_id].solver.vverts_render.pos.to_numpy()
                    v_start = self.objs[obj_id].vvert_start
                    n_vertices = self.objs[obj_id].n_vverts
                    vertices_now_pos_in_gs = vertices_now_pos_in_gs[v_start:v_start+n_vertices]
                    vertices_now_pos_in_gs = torch.tensor(vertices_now_pos_in_gs).to(self.device)
                    vertices_now_pos_in_pt3d = gs_to_pt3d(vertices_now_pos_in_gs)
                    gaussian_now_pos = vertices_now_pos_in_pt3d
                
                elif obj_material_type == "rigid":
                    if self.rigid_mesh_vertices[obj_id] is None:
                        vertices_mesh = self.objs[obj_id].vgeoms[0].get_trimesh()
                        vertices_numpy = np.array(vertices_mesh.vertices)
                        vertices = torch.tensor(vertices_numpy).to(self.device).float()
                        self.rigid_mesh_vertices[obj_id] = vertices
                    else:
                        vertices = self.rigid_mesh_vertices[obj_id]
                    
                    rigid_T = self.objs[obj_id].solver._vgeoms_render_T
                    rigid_idx = self.objs[obj_id].idx
                    rigid_T = torch.tensor(rigid_T[rigid_idx,0]).to(self.device).float()
                    vertices_h = torch.cat([vertices, torch.ones(vertices.shape[0], 1).to(self.device)], dim=1)
                    vertices_now_pos_in_gs = torch.matmul(rigid_T.unsqueeze(0), vertices_h.unsqueeze(-1)).squeeze(-1)[:, :3]
                    vertices_now_pos_in_pt3d = gs_to_pt3d(vertices_now_pos_in_gs)
                    gaussian_now_pos = vertices_now_pos_in_pt3d
                
                elif obj_material_type.startswith("fem"):
                    vertices_now_pos_in_gs, _ = self.objs[obj_id].solver.get_state_render(self.objs[obj_id].sim.cur_substep_local)
                    vertices_now_pos_in_gs = vertices_now_pos_in_gs.to_numpy(dtype="float")
                    v_start = self.objs[obj_id].v_start
                    n_vertices = self.objs[obj_id].n_vertices
                    vertices_now_pos_in_gs = vertices_now_pos_in_gs[v_start:v_start+n_vertices]
                    vertices_now_pos_in_gs = torch.tensor(vertices_now_pos_in_gs).to(self.device)
                    vertices_now_pos_in_pt3d = gs_to_pt3d(vertices_now_pos_in_gs)
                    gaussian_now_pos = vertices_now_pos_in_pt3d

                elif obj_material_type in [
                    "mpm_sand",
                    "mpm_liquid",
                    "mpm_snow"
                ]:
                    # granular object doesn't maintain the mesh structure in genesis
                    # changed genesis code to support skinning in granular material type
                    particles_now_pos_in_gs = self.objs[obj_id].solver.vverts_render.pos.to_numpy()
                    v_start = self.objs[obj_id].vvert_start
                    n_vertices = self.objs[obj_id].n_vverts
                    particles_now_pos_in_gs = particles_now_pos_in_gs[v_start:v_start+n_vertices]
                    particles_now_pos_in_gs = torch.tensor(particles_now_pos_in_gs).to(self.device)
                    particles_now_pos_in_pt3d = gs_to_pt3d(particles_now_pos_in_gs)
                    gaussian_now_pos = particles_now_pos_in_pt3d

                else:
                    raise ValueError(f"Object {obj_id} with material type {obj_material_type} is not supported")

                sim_out.update({
                    f"obj_{obj_id:04d}": {
                        "xyz": gaussian_now_pos.float(),
                        "rotation": self.obj_gaussians[obj_id]["rotation"],
                        "scaling": self.obj_gaussians[obj_id]["scaling"],
                        "features_dc": self.obj_gaussians[obj_id]["features_dc"],
                        "opacity": self.obj_gaussians[obj_id]["opacity"],
                        "valid_mask": torch.ones(num_vertices, 1).to(self.device),
                    }
                })
            
            # when there is emitter, everytime we get all emitted particles
            # now only assume there is one emitter
            if self.emitter is not None:
                if self.config['example_name'] == "food_wine_2":
                    emit_pos = self.emitter.solver.particles.pos.to_numpy()[-1] # [N, 3]
                    emit_pos = emit_pos[self.emitter.entity.particle_start: self.emitter.entity.particle_start + self.emitter.next_particle]
                    emit_pos = torch.tensor(emit_pos).to(self.device)
                    emit_pos = gs_to_pt3d(emit_pos)
                    emit_num = emit_pos.shape[0]
                    emit_rotation = torch.zeros(emit_num, 4).to(self.device)
                    emit_rotation[:, 0] = 1
                    emit_scaling = torch.ones(emit_num, 3).to(self.device) * (0.01 / 2) * 0.5

                    emit_features_dc = self.emitter_features_dc.repeat(emit_num, 1, 1)
                    emit_opacity = torch.ones(emit_num, 1).to(self.device) * 0.05
                    emit_valid_mask = torch.ones(emit_num, 1).to(self.device)
                    sim_out.update({
                        f"obj_{self.len_obj:04d}": {
                            "xyz": emit_pos.float(),
                            "rotation": emit_rotation.float(),
                            "scaling": emit_scaling.float(),
                            "features_dc": emit_features_dc.float(),
                            "opacity": emit_opacity.float(),
                            "valid_mask": emit_valid_mask.float(),
                        }
                    })
                
                elif self.config['example_name'] == "demo_1":
                    emit_pos = self.emitter.solver.particles.pos.to_numpy()[-1] # [N, 3]
                    emit_pos = emit_pos[self.emitter.entity.particle_start: self.emitter.entity.particle_start + self.emitter.next_particle]
                    emit_pos = torch.tensor(emit_pos).to(self.device)
                    emit_pos = gs_to_pt3d(emit_pos)
                    emit_num = emit_pos.shape[0]
                    emit_rotation = torch.zeros(emit_num, 4).to(self.device)
                    emit_rotation[:, 0] = 1
                    emit_scaling = torch.ones(emit_num, 3).to(self.device) * (0.01 / 2) * 0.5

                    # a random color in orange range
                    # r and g in [170, 250]
                    emit_features_dc_r = torch.ones(emit_num, 1, 1) * 250 / 255
                    emit_features_dc_g = torch.ones(emit_num, 1, 1) * 130 / 255
                    emit_features_dc_b = torch.ones(emit_num, 1, 1) * 10 / 255
                    emit_features_dc = torch.cat([emit_features_dc_r, emit_features_dc_g, emit_features_dc_b], dim=2)
                    emit_features_dc = torch.atanh((emit_features_dc - 0.5) / 0.51).to(self.device)
                    emit_opacity = torch.ones(emit_num, 1).to(self.device) * 0.05
                    emit_valid_mask = torch.ones(emit_num, 1).to(self.device)
                    sim_out.update({
                        f"obj_{self.len_obj:04d}": {
                            "xyz": emit_pos.float(),
                            "rotation": emit_rotation.float(),
                            "scaling": emit_scaling.float(),
                            "features_dc": emit_features_dc.float(),
                            "opacity": emit_opacity.float(),
                            "valid_mask": emit_valid_mask.float(),
                        }
                    })
                
                elif self.config['example_name'] == "demo_8":
                    emit_pos = self.emitter.solver.particles.pos.to_numpy()[-1] # [N, 3]
                    emit_pos = emit_pos[self.emitter.entity.particle_start: self.emitter.entity.particle_start + self.emitter.next_particle]
                    emit_pos = torch.tensor(emit_pos).to(self.device)
                    emit_pos = gs_to_pt3d(emit_pos)
                    emit_num = emit_pos.shape[0]
                    emit_rotation = torch.zeros(emit_num, 4).to(self.device)
                    emit_rotation[:, 0] = 1
                    emit_scaling = torch.ones(emit_num, 3).to(self.device) * 0.01 * 0.5

                    # a random color in orange range
                    # r and g in [170, 250]
                    emit_features_dc_r = torch.ones(emit_num, 1, 1) * 124 / 255
                    emit_features_dc_g = torch.ones(emit_num, 1, 1) * 2 / 255
                    emit_features_dc_b = torch.ones(emit_num, 1, 1) * 25 / 255
                    emit_features_dc = torch.cat([emit_features_dc_r, emit_features_dc_g, emit_features_dc_b], dim=2)
                    emit_features_dc = torch.atanh((emit_features_dc - 0.5) / 0.51).to(self.device)
                    emit_opacity = torch.ones(emit_num, 1).to(self.device) * 0.1
                    emit_valid_mask = torch.ones(emit_num, 1).to(self.device)
                    sim_out.update({
                        f"obj_{self.len_obj:04d}": {
                            "xyz": emit_pos.float(),
                            "rotation": emit_rotation.float(),
                            "scaling": emit_scaling.float(),
                            "features_dc": emit_features_dc.float(),
                            "opacity": emit_opacity.float(),
                            "valid_mask": emit_valid_mask.float(),
                        }
                    })
                
                elif self.config['example_name'] == "smoke_interaction_2":
                    emit_num = self.emitter_pos.shape[0]
                    all_emit_pos_gs = self.emitter[0].solver.particles.pos.to_numpy()
                    start_id = self.len_obj
                    for emitter_id in range(emit_num):
                        emit_pos = all_emit_pos_gs[self.emitter[emitter_id].entity.particle_start: self.emitter[emitter_id].entity.particle_start + self.emitter[emitter_id].next_particle]
                        emit_pos = torch.tensor(emit_pos).to(self.device)
                        emit_pos = gs_to_pt3d(emit_pos)
                        
                        emit_particle_num = emit_pos.shape[0]
                        emit_rotation = torch.zeros(emit_particle_num, 4).to(self.device)
                        emit_rotation[:, 0] = 1
                        emit_scaling = torch.ones(emit_particle_num, 3).to(self.device) * (0.01 / 2)

                        emit_features_dc = self.emitter_features_dc[emitter_id].unsqueeze(0).repeat(emit_particle_num, 1, 1)
                        emit_opacity = torch.ones(emit_particle_num, 1).to(self.device) * 0.05
                        emit_valid_mask = torch.ones(emit_particle_num, 1).to(self.device)

                        # each emitter is a new object, because in flow computation we assume per-object new points
                        sim_out.update({
                            f"obj_{start_id:04d}": {
                                "xyz": emit_pos.float(),
                                "rotation": emit_rotation.float(),
                                "scaling": emit_scaling.float(),
                                "features_dc": emit_features_dc.float(),
                                "opacity": emit_opacity.float(),
                                "valid_mask": emit_valid_mask.float(),
                            }
                        })
                        start_id += 1

            cv2.imwrite(os.path.join(save_dir, f"render_rgb_{sid:04d}.png"), render_out[0])
            render_time = time.time()
            # print(f"render time: {render_time - scene_step_time:.4f}s")
        if sid == simulation_steps - 1:
            self.cam.stop_recording(save_to_filename=os.path.join(save_dir, "render_rgb.mp4"), fps=20)
        
        end_time = time.time()
        # print(f"step time: {end_time - start_time:.4f}s")
        return sim_out
