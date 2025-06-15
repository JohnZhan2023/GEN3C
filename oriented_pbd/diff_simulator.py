import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from oriented_pbd.sptial_hash_pt3d import build_spatial_hash
from oriented_pbd.utils import (
    eps,
    position_update,
    rotation_update,
    axis_func,
    angle_func,
    polar_decomposition,
    ellipsoid_collision,
    batch_ellipsoid_collision,
    simplified_solve_ellipsoid_conllision,
    slerp_quaternion,
    sphere_collide,
)
from pytorch3d.transforms.rotation_conversions import (
    quaternion_to_matrix,
    matrix_to_quaternion,
)


"""
This file contains setting training parameters for oriented-PBD simulation
This file also should inherits **ALL** the gaussian parameters 
"""


class DiffSim(nn.Module):
    def __init__(
        self,
        config,
        obj_gaussians,  # a list of object gaussians
        env_gaussians,
        cell_size=0.01,
        friction_linear=0.1,
        friction_angular=0.01,
        device="cuda",
        delta_time=0.1,
        steps=10,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.config = config
        self.device = device

        self.len_rigid_body = len(obj_gaussians)
        self.num_particle_rigid_body = []
        collision_check_pts_num = config["collision_check_pts_num"]

        # rigid body initialization
        obj_min = (torch.ones(3) * 5.0).to(self.device)
        obj_max = (torch.ones(3) * (-5.0)).to(self.device)

        for idx in range(self.len_rigid_body):
            obj_gaussian = obj_gaussians[idx]
            num_particle = obj_gaussian["xyz"].shape[0]
            setattr(self, "obj_pos_{:04d}".format(idx), obj_gaussian["xyz"])
            setattr(self, "obj_rot_{:04d}".format(idx), obj_gaussian["rotation"])
            setattr(
                self, "obj_features_dc_{:04d}".format(idx), obj_gaussian["features_dc"]
            )
            setattr(self, "obj_scaling_{:04d}".format(idx), obj_gaussian["scaling"])
            setattr(self, "obj_opacity_{:04d}".format(idx), obj_gaussian["opacity"])
            self.num_particle_rigid_body.append(num_particle)

            setattr(self, "obj_v_{:04d}".format(idx), torch.zeros(num_particle, 3))
            setattr(self, "obj_w_{:04d}".format(idx), torch.zeros(num_particle, 3))
            
            obj_mass = torch.ones(num_particle, 1)
            # obj_pos_x = obj_gaussian["xyz"][:, 0:1] * 10.
            # if idx == 0:
            #     obj_mass = torch.exp(-obj_pos_x)
            # elif idx == 1:
            #     obj_mass = torch.exp(obj_pos_x)
            setattr(self, "obj_mass_{:04d}".format(idx), obj_mass)
            setattr(self, "obj_tmass_{:04d}".format(idx), 1 / obj_mass)

            obj_spatial_hash = build_spatial_hash(
                "pt3d", cell_size, collision_check_pts_num
            )
            obj_spatial_hash.insert(obj_gaussian["xyz"])
            setattr(self, "obj_spatial_hash_{:04d}".format(idx), obj_spatial_hash)

            obj_min = torch.where(
                obj_min > obj_gaussian["xyz"].min(dim=0)[0],
                obj_gaussian["xyz"].min(dim=0)[0],
                obj_min,
            )
            obj_max = torch.where(
                obj_max < obj_gaussian["xyz"].max(dim=0)[0],
                obj_gaussian["xyz"].max(dim=0)[0],
                obj_max,
            )

        # static environment initializaiton
        self.env_pos = env_gaussians["xyz"]
        self.env_rot = env_gaussians["rotation"]
        self.env_features_dc = env_gaussians["features_dc"]
        self.env_scaling = env_gaussians["scaling"]
        self.env_opacity = env_gaussians["opacity"]
        N = config["ghost_particles_num"]
        if N > 0:
            self.add_ghost_particles(obj_min, obj_max, 10 * N, N // 2, 10 * N)
        else:
            print("No ghost particles added")
        self.env_mass = torch.ones(self.env_pos.shape[0], 1) * -1
        self.env_tmass = torch.zeros(self.env_pos.shape[0], 3)

        self.build_boundary(obj_min, obj_max)
        # [1+obj_num] list of multiplier to multiply on radius when detecting the collision and compute moving distance
        if 'collide_radius_multipler' in config.keys():
            self.collide_radius_multipler = config['collide_radius_multipler']  
        else:
            self.collide_radius_multipler = [1.0] * (1 + self.len_rigid_body)

        self.spatial_hash = build_spatial_hash(
            "pt3d", cell_size, collision_check_pts_num
        )
        self.spatial_hash.insert(self.env_pos)

        # (optional) diffrentiable physics parameters
        self.gravity = torch.zeros(3)
        self.gravity[1] = -9.8

        # stiffness to map to (0, 1), for sigmoid function init
        self.stiffness_shape_matching = torch.ones(1) * 10.0
        self.stiffness_collision = torch.ones(1) * 10.0
        self.stiffness_deformable = torch.ones(1) * 10.0

        # self.stiffness_shape_matching = torch.zeros(1)
        # self.stiffness_collision = torch.zeros(1)

        self.friction_linear = torch.Tensor([friction_linear])
        self.friction_angular = torch.Tensor([friction_angular])

        self.factor_stiffness_boundary = config["factor_stiffness_boundary"]
        self.factor_stiffness_deformable = config["factor_stiffness_deformable"]
        self.factor_stiffness_shape_matching = config["factor_stiffness_shape_matching"]
        self.factor_stiffness_collision = config["factor_stiffness_collision"]  # 600.
        self.factor_collision_force = config["factor_collision_force"]
        self.factor_friction_linear = config["factor_friction_linear"]
        self.factor_friction_angular = config["factor_friction_angular"]

        self.collision_force_with_env = config["collision_force_with_env"]
        self.collision_force_with_obj = config["collision_force_with_obj"]
        self.collision_constraint_with_env = config["collision_constraint_with_env"]
        self.collision_constraint_with_obj = config["collision_constraint_with_obj"]

        self.deformation_id_list = config["deformation_id_list"]
        self.rigid_id_list = config["rigid_id_list"]
        if "deformation_threshold" not in config.keys():
            self.deformation_threshold = 1e6
        else:
            self.deformation_threshold = config["deformation_threshold"]
        self.granular_id_list = config["granular_id_list"]

        self.granular_topk = (
            config["granular_topk"]
            if "granular_topk" in config.keys()
            else collision_check_pts_num
        )
        self.granular_s = config["granular_s"] if "granular_s" in config.keys() else 0.01
        self.granular_k = config["granular_k"] if "granular_k" in config.keys() else 0.01

        # other parameters
        self.simulation_dt = delta_time
        self.simulation_steps = steps
        self.simulation_iterations = config[
            "simulation_iterations"
        ]  # constraint solving iterations
        self.damp = config["damp"]  # for velocity damping from friction
        self.damp_collide = config[
            "damp_collide"
        ]  # for velocity damping from collision friction

        for idx in range(self.len_rigid_body):
            num_particle = self.num_particle_rigid_body[idx]
            setattr(
                self,
                "collision_obj_particle_mask_{:04d}".format(idx),
                torch.zeros(num_particle).bool(),
            )
            setattr(
                self,
                "collision_obj_v_update_{:04d}".format(idx),
                torch.zeros((num_particle, 3)),
            )
            setattr(
                self,
                "collision_obj_w_update_{:04d}".format(idx),
                torch.zeros((num_particle, 3)),
            )

        trainable_names = [
            # 'gravity',
            # 'stiffness_shape_matching',
            # 'stiffness_collision'
            # 'obj_f_0000'
        ]

        # learning parameters
        self.learning_rate = 0.5  # 1e-4

        self.init_obj()
        self.move_device_set_grad(trainable_names)
        self.init_simulation_list()
        self.training_setup()

    def build_boundary(self, obj_min, obj_max):
        self.boundary_values = {}

        env_pts = self.env_pos
        x_mask = (env_pts[:, 0] >= obj_min[0]) & (env_pts[:, 0] <= obj_max[0])
        z_mask = (env_pts[:, 2] >= obj_min[2]) & (env_pts[:, 2] <= obj_max[2])
        region_mask = x_mask & z_mask
        selected_pts = env_pts[region_mask]

        if "boundary_rules" in self.config.keys():
            boundary_rules = self.config["boundary_rules"]
        else:
            boundary_rules = []

        for k, v in boundary_rules.items():
            if k in ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]:
                self.boundary_values.update({k: v})
            else:
                raise NotImplementedError

    def add_ghost_particles(self, obj_min, obj_max, x_num, y_num, z_num):
        # add ghost particles to environment based on object region
        env_pts = self.env_pos
        env_rot = self.env_rot
        env_scaling = self.env_scaling

        # Create masks for x and z dimensions
        x_mask = (env_pts[:, 0] >= obj_min[0]) & (env_pts[:, 0] <= obj_max[0])
        z_mask = (env_pts[:, 2] >= obj_min[2]) & (env_pts[:, 2] <= obj_max[2])

        # Combine masks to get points within the specified region
        region_mask = x_mask & z_mask

        # Select points within the region
        selected_pts = env_pts[region_mask]
        selected_scaling = env_scaling[region_mask]

        ghost_min = obj_min - 0.5 * (obj_max - obj_min)
        ghost_max = obj_max + 0.5 * (obj_max - obj_min)
        ghost_min[1] = selected_pts[:, 1].min()
        ghost_max[1] = obj_min[1]
        assert ghost_min[1] <= ghost_max[1]

        # Initialize ghost particles in the specified region
        # Create a 3D grid of points
        x = torch.linspace(ghost_min[0], ghost_max[0], x_num)
        y = torch.linspace(ghost_min[1], ghost_max[1], y_num)
        z = torch.linspace(ghost_min[2], ghost_max[2], z_num)

        # Use meshgrid to create all combinations
        xx, yy, zz = torch.meshgrid(x, y, z, indexing="ij")

        # Reshape to get N*N*N points in (N*N*N, 3) shape
        ghost_particles = torch.stack([xx.flatten(), yy.flatten(), zz.flatten()], dim=1)

        # Add ghost particles to the environment
        self.env_pos = torch.cat(
            [self.env_pos, ghost_particles.to(self.env_pos.device)], dim=0
        )

        # Initialize rotation and scaling for ghost particles
        ghost_rot = torch.zeros(ghost_particles.shape[0], 4).to(self.env_rot.device)
        ghost_rot[:, -1] = 1.0  # Initialize as identity quaternion
        self.env_rot = torch.cat([self.env_rot, ghost_rot], dim=0)

        ghost_scaling = (
            selected_scaling.max(dim=0)[0]
            .unsqueeze(0)
            .repeat(ghost_particles.shape[0], 1)
        )
        self.env_scaling = torch.cat([self.env_scaling, ghost_scaling], dim=0)
        print(f"Added {ghost_particles.shape[0]} ghost particles")

    def map_stiffness(self, raw_stiffness):
        # stiffness = 1 / torch.exp(raw_stiffness ** 2) # this function have zero gradient on zero initialization
        stiffness = torch.sigmoid(raw_stiffness)
        # k' = 1 - (1-k)^(1/ns)
        ns = self.simulation_iterations
        stiffness = 1 - torch.pow(1 - stiffness, 1 / ns)
        return stiffness

    def training_setup(self):
        l = [
            # {'params': [self.gravity], 'lr': self.learning_rate, "name": "gravity"},
            # {'params': [self.obj_f_0000], 'lr': self.learning_rate, "name": "obj_f_0000"},
            {
                "params": [self.stiffness_shape_matching],
                "lr": self.learning_rate,
                "name": "stiffness_shape_matching",
            },
        ]
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15, betas=(0.0, 0.99))

    def init_simulation_list(self):
        # self.current_obj_pos = [None for _ in range(self.len_rigid_body)]
        # self.current_obj_rot = [None for _ in range(self.len_rigid_body)]
        # self.current_obj_v = [None for _ in range(self.len_rigid_body)]
        # self.current_obj_w = [None for _ in range(self.len_rigid_body)]
        self.current_obj_pos = []
        self.current_obj_rot = []
        self.current_obj_v = []
        self.current_obj_w = []

        for obj_id in range(self.len_rigid_body):
            num_particle = self.num_particle_rigid_body[obj_id]

            obj_pos = getattr(self, "obj_pos_{:04d}".format(obj_id)).clone()
            obj_rot = getattr(self, "obj_rot_{:04d}".format(obj_id)).clone()
            obj_v = torch.zeros(num_particle, 3)
            obj_w = torch.zeros(num_particle, 3)

            self.current_obj_pos.append(obj_pos.to(self.device))
            self.current_obj_rot.append(obj_rot.to(self.device))
            self.current_obj_v.append(obj_v.to(self.device))
            self.current_obj_w.append(obj_w.to(self.device))

        self.predict_obj_pos = [None for _ in range(self.len_rigid_body)]
        self.predict_obj_rot = [None for _ in range(self.len_rigid_body)]

    def init_obj(self):
        # hack now
        for idx in range(self.len_rigid_body):
            num_particle = self.num_particle_rigid_body[idx]
            force_init = torch.zeros(num_particle, 3)
            # force_init = torch.ones(1, 3)
            setattr(self, "obj_f_{:04d}".format(idx), force_init)

            force_collision_init = torch.zeros(num_particle, 3)
            setattr(self, "obj_f_collision_{:04d}".format(idx), force_collision_init)

    def move_device_set_grad(self, trainable_names):
        for attr_name in dir(self):
            attr_value = getattr(self, attr_name)
            if isinstance(attr_value, (torch.Tensor, torch.nn.Parameter)):
                attr_value = attr_value.to(self.device)
                if attr_name not in trainable_names:
                    pass
                else:
                    if isinstance(attr_value, torch.Tensor):
                        attr_value = nn.Parameter(attr_value, requires_grad=True)
                setattr(self, attr_name, attr_value)
    
    def get_obj_scaling(self, obj_id):
        obj_scaling = getattr(self, "obj_scaling_{:04d}".format(obj_id))
        return obj_scaling * self.collide_radius_multipler[obj_id + 1]

    def get_env_scaling(self):
        return self.env_scaling * self.collide_radius_multipler[0]

    def compute_self_collision_parameters(self, obj_id, override_topk=None):
        collision_params = {}
        obj_pos = self.predict_obj_pos[obj_id]
        obj_rot = self.predict_obj_rot[obj_id]

        obj_rot_matrix = quaternion_to_matrix(obj_rot)
        obj_scaling = self.get_obj_scaling(obj_id)

        obj_i_pos = self.predict_obj_pos[obj_id].clone()
        obj_i_rot = self.predict_obj_rot[obj_id].clone()
        obj_i_scaling = self.get_obj_scaling(obj_id)
        obj_i_rot_matrix = quaternion_to_matrix(obj_i_rot)

        obj_spatial_hash = getattr(self, "obj_spatial_hash_{:04d}".format(obj_id))

        _, collision_ids_obj, _ = obj_spatial_hash.query(
            obj_pos, override_topk
        )  # [N, topk]

        # [n, topk, 3, (3)]
        valid_obj_i_pos = obj_i_pos[collision_ids_obj]
        valid_obj_i_rot_matrix = obj_i_rot_matrix[collision_ids_obj]
        valid_obj_i_scaling = obj_i_scaling[collision_ids_obj]

        collision_flag = sphere_collide(
            obj_pos,
            obj_scaling,
            obj_rot_matrix,
            valid_obj_i_pos,
            valid_obj_i_scaling,
            valid_obj_i_rot_matrix,
        )
        radius_obj = torch.max(obj_scaling, dim=-1, keepdim=True)[0].unsqueeze(
            -2
        )  # [M, 1, 1], approximate as a sphere

        diff_obj = obj_pos.unsqueeze(-2) - valid_obj_i_pos  # [M, N, 3]
        radius_obj_i = torch.max(valid_obj_i_scaling, dim=-1, keepdim=True)[
            0
        ]  # [M, N, 1]
        L_obj = torch.norm(diff_obj, dim=-1, keepdim=True)

        obj_collision_params = {
            "collision_flag": collision_flag,
            "diff": diff_obj,
            "collision_ids_obj": collision_ids_obj,
            "radius_obj": radius_obj,
            "radius_obj_i": radius_obj_i,
            "L": L_obj,
        }
        collision_params = obj_collision_params
        return collision_params

    def compute_collision_parameters(self, obj_id, predict=False):
        collision_params = {}
        if predict:
            obj_pos = self.predict_obj_pos[obj_id]
            obj_rot = self.predict_obj_rot[obj_id]
        else:
            obj_pos = self.current_obj_pos[obj_id]
            obj_rot = self.current_obj_rot[obj_id]
        
        obj_rot_matrix = quaternion_to_matrix(obj_rot)
        obj_scaling = self.get_obj_scaling(obj_id)

        '''
        1. collision between object and environment
        '''
        env_pos = self.env_pos
        env_rot_matrix = quaternion_to_matrix(self.env_rot)
        env_scaling = self.get_env_scaling()

        _, collision_ids, _ = self.spatial_hash.query(obj_pos)  # [M, N=topk]
        valid_env_pos = env_pos[collision_ids]
        valid_env_rot_matrix = env_rot_matrix[collision_ids]
        valid_env_scaling = env_scaling[collision_ids]

        # conllision_flag:   [M, N, 1], 1 means collision and 0 means no collision
        collision_flag = sphere_collide(
            obj_pos,
            obj_scaling,
            obj_rot_matrix,
            valid_env_pos,
            valid_env_scaling,
            valid_env_rot_matrix,
        )

        collision_params.update({
            "with_env": {
                "collision_ids": collision_ids,
                "collision_flag": collision_flag
            },
            "with_obj": []
        })

        '''
        2. collision between object and object
        '''
        for obj_id_i in range(self.len_rigid_body):
            if obj_id_i == obj_id:
                continue
            else:
                if self.predict_obj_pos[obj_id_i] is not None:
                    obj_i_pos = self.predict_obj_pos[obj_id_i]
                    obj_i_rot = self.predict_obj_rot[obj_id_i]
                else:
                    # in collision force predict is gonna be None
                    obj_i_pos = self.current_obj_pos[obj_id_i]
                    obj_i_rot = self.current_obj_rot[obj_id_i]
                
                obj_i_scaling = self.get_obj_scaling(obj_id_i)
                obj_i_rot_matrix = quaternion_to_matrix(obj_i_rot)

                obj_spatial_hash = getattr(
                    self, "obj_spatial_hash_{:04d}".format(obj_id_i)
                )
                _, collision_ids_obj, _ = obj_spatial_hash.query(obj_pos)  # [M, N=topk]

                # [M, N, 3, (3)]
                valid_obj_i_pos = obj_i_pos[collision_ids_obj]
                valid_obj_i_rot_matrix = obj_i_rot_matrix[collision_ids_obj]
                valid_obj_i_scaling = obj_i_scaling[collision_ids_obj]

                collision_flag_obj = sphere_collide(
                    obj_pos,
                    obj_scaling,
                    obj_rot_matrix,
                    valid_obj_i_pos,
                    valid_obj_i_scaling,
                    valid_obj_i_rot_matrix,
                )

                collision_params["with_obj"].append({
                    "collision_ids": collision_ids_obj,
                    "collision_flag": collision_flag_obj
                })
        
        return collision_params
    
    def compute_collision_parameters_old(self, obj_id, predict=False):
        collision_params = {}

        num_particle = self.num_particle_rigid_body[obj_id]
        if predict:
            obj_pos = self.predict_obj_pos[obj_id]
            obj_rot = self.predict_obj_rot[obj_id]
        else:
            obj_pos = self.current_obj_pos[obj_id]
            obj_rot = self.current_obj_rot[obj_id]

        obj_rot_matrix = quaternion_to_matrix(obj_rot)
        obj_scaling = self.get_obj_scaling(obj_id)
        obj_mass = getattr(self, f"obj_mass_{obj_id:04d}")
        obj_v = self.current_obj_v[obj_id]

        # collision between obj and env
        env_pos = self.env_pos  # [N, 3]
        env_rot_matrix = quaternion_to_matrix(self.env_rot)  # [N, 3, 3]
        env_scaling = self.get_env_scaling()

        # always have topk valid points from pt3d.knn
        _, collision_ids, _ = self.spatial_hash.query(obj_pos)  # [N, topk]

        # [n, topk, 3, (3)]
        valid_env_pos = env_pos[collision_ids]
        valid_env_rot_matrix = env_rot_matrix[collision_ids]
        valid_env_scaling = env_scaling[collision_ids]

        # conllision_flag:   [M, N, 1], 1 means collision and 0 means no collision
        collision_flag = sphere_collide(
            obj_pos,
            obj_scaling,
            obj_rot_matrix,
            valid_env_pos,
            valid_env_scaling,
            valid_env_rot_matrix,
        )

        diff = obj_pos.unsqueeze(-2) - valid_env_pos  # [M, N, 3]
        radius_obj = torch.max(obj_scaling, dim=-1, keepdim=True)[0].unsqueeze(
            -2
        )  # [M, 1, 1], approximate as a point
        radius_env = torch.max(valid_env_scaling, dim=-1, keepdim=True)[0]  # [M, N, 1]
        L = torch.norm(diff, dim=-1, keepdim=True)

        collision_params.update(
            {
                "radius_obj": radius_obj,
                "with_env": {
                    "collision_flag": collision_flag,
                    "diff": diff,
                    "radius_env": radius_env,
                    "L": L,
                },
            }
        )

        collision_params.update({"with_obj": []})

        # collision between obj and obj
        for obj_id_i in range(self.len_rigid_body):
            if obj_id_i == obj_id:
                continue
            else:
                if self.predict_obj_pos[obj_id_i] is not None:
                    obj_i_pos = self.predict_obj_pos[obj_id_i]
                    obj_i_rot = self.predict_obj_rot[obj_id_i]
                else:
                    # in collision force predict is gonna be None
                    obj_i_pos = self.current_obj_pos[obj_id_i]
                    obj_i_rot = self.current_obj_rot[obj_id_i]
                obj_i_scaling = self.get_obj_scaling(obj_id_i)
                obj_i_rot_matrix = quaternion_to_matrix(obj_i_rot)

                obj_spatial_hash = getattr(
                    self, "obj_spatial_hash_{:04d}".format(obj_id_i)
                )
                _, collision_ids_obj, _ = obj_spatial_hash.query(obj_pos)  # [N, topk]

                # [n, topk, 3, (3)]
                valid_obj_i_pos = obj_i_pos[collision_ids_obj]
                valid_obj_i_rot_matrix = obj_i_rot_matrix[collision_ids_obj]
                valid_obj_i_scaling = obj_i_scaling[collision_ids_obj]

                collision_flag = sphere_collide(
                    obj_pos,
                    obj_scaling,
                    obj_rot_matrix,
                    valid_obj_i_pos,
                    valid_obj_i_scaling,
                    valid_obj_i_rot_matrix,
                )

                diff_obj = obj_pos.unsqueeze(-2) - valid_obj_i_pos  # [M, N, 3]
                radius_obj_i = torch.max(valid_obj_i_scaling, dim=-1, keepdim=True)[
                    0
                ]  # [M, N, 1]
                L_obj = torch.norm(diff_obj, dim=-1, keepdim=True)

                obj_collision_params = {
                    "collision_flag": collision_flag,
                    "diff": diff_obj,
                    "radius_obj_i": radius_obj_i,
                    "L": L_obj,
                }
                collision_params["with_obj"].append(obj_collision_params)

        return collision_params

    def collision_force(self, dt, with_env=True, with_obj=True):
        stiffness = self.factor_collision_force * self.map_stiffness(
            self.stiffness_collision
        )
        for obj_id in range(self.len_rigid_body):
            num_particle = self.num_particle_rigid_body[obj_id]
            obj_mass = getattr(self, "obj_mass_{:04d}".format(obj_id))
            obj_v = self.current_obj_v[obj_id]

            obj_f_collision = getattr(self, "obj_f_collision_{:04d}".format(obj_id))
            if obj_f_collision.shape[0] == 1:
                obj_f_collision = obj_f_collision.repeat(num_particle, 1)
            obj_f_collision = obj_f_collision * 0.0  # clean previous collision force

            collision_params = self.compute_collision_parameters(obj_id)

            if with_env:
                # Handle environment collisions
                if collision_params["with_env"]["collision_flag"].any():
                    diff = collision_params["with_env"]["diff"]
                    L = collision_params["with_env"]["L"]
                    radius_obj = collision_params["radius_obj"]
                    radius_env = collision_params["with_env"]["radius_env"]
                    collision_flag = collision_params["with_env"]["collision_flag"]

                    force_diff_distance = diff * (radius_obj + radius_env - L) / L
                    force_diff_distance = force_diff_distance * collision_flag
                    force_diff_distance = (
                        stiffness * force_diff_distance / obj_mass.unsqueeze(-2)
                    )
                    force_diff_distance = torch.sum(
                        force_diff_distance, dim=-2
                    )  # [M, 3]

                    diff_v = -1 * obj_v  # [M, 3]
                    n = diff / L  # [M, N, 3]
                    parallel_diffv = (
                        diff_v.unsqueeze(-2)
                        - torch.sum(diff_v.unsqueeze(-2) * n, dim=-1, keepdim=True) * n
                    )
                    force_diff_velocity = parallel_diffv * (
                        stiffness / (1 / self.env_mass[0] + 1 / obj_mass[0])
                    )
                    force_diff_velocity = force_diff_velocity * collision_flag
                    force_diff_velocity = torch.sum(
                        force_diff_velocity, dim=-2
                    )  # [M, 3]

                    obj_f_collision += force_diff_distance + force_diff_velocity

            if with_obj:
                # Handle object-object collisions
                for obj_collision in collision_params["with_obj"]:
                    if obj_collision["collision_flag"].any():
                        diff = obj_collision["diff"]
                        L = obj_collision["L"]
                        radius_obj = collision_params["radius_obj"]
                        radius_obj_i = obj_collision["radius_obj_i"]
                        collision_flag = obj_collision["collision_flag"]

                        force_diff_distance = diff * (radius_obj + radius_obj_i - L) / L
                        force_diff_distance = force_diff_distance * collision_flag
                        force_diff_distance = (
                            stiffness * force_diff_distance / obj_mass.unsqueeze(-2)
                        )
                        force_diff_distance = torch.sum(
                            force_diff_distance, dim=-2
                        )  # [M, 3]

                        diff_v = -1 * obj_v  # [M, 3]
                        n = diff / L  # [M, N, 3]
                        parallel_diffv = (
                            diff_v.unsqueeze(-2)
                            - torch.sum(diff_v.unsqueeze(-2) * n, dim=-1, keepdim=True)
                            * n
                        )
                        force_diff_velocity = parallel_diffv * (
                            stiffness / (1 / obj_mass[0] + 1 / obj_mass[0])
                        )
                        force_diff_velocity = force_diff_velocity * collision_flag
                        force_diff_velocity = torch.sum(
                            force_diff_velocity, dim=-2
                        )  # [M, 3]
                        obj_f_collision += force_diff_distance + force_diff_velocity

            # Update object force
            setattr(self, "obj_f_collision_{:04d}".format(obj_id), obj_f_collision)

    def solve_boundary_collision(self, step_num):
        stiffness = self.factor_stiffness_boundary
        for obj_id in range(self.len_rigid_body):
            obj_pos = self.predict_obj_pos[obj_id]
            obj_scaling = self.get_obj_scaling(obj_id)
            obj_radius = torch.max(obj_scaling, dim=-1, keepdim=True)[0]
            for k, v in self.boundary_values.items():
                if k == "y_min":
                    mask = obj_pos[:, 1:2] - obj_radius < v
                    mask = mask.float()

                    d = v - (obj_pos[:, 1:2] - obj_radius)
                    d = d * mask * stiffness
                    obj_pos[:, 1:2] += d

                elif k == "y_max":
                    mask = obj_pos[:, 1:2] + obj_radius > v
                    mask = mask.float()

                    d = v - (obj_pos[:, 1:2] + obj_radius)
                    d = d * mask * stiffness
                    obj_pos[:, 1:2] += d

                elif k == "x_min":
                    mask = obj_pos[:, 0:1] - obj_radius < v
                    mask = mask.float()

                    d = v - (obj_pos[:, 0:1] - obj_radius)
                    d = d * mask * stiffness
                    obj_pos[:, 0:1] += d

                elif k == "x_max":
                    mask = obj_pos[:, 0:1] + obj_radius > v
                    mask = mask.float()

                    d = v - (obj_pos[:, 0:1] + obj_radius)
                    d = d * mask * stiffness
                    obj_pos[:, 0:1] += d

                elif k == "z_min":
                    mask = obj_pos[:, 2:] - obj_radius < v
                    mask = mask.float()

                    d = v - (obj_pos[:, 2:] - obj_radius)
                    d = d * mask * stiffness
                    obj_pos[:, 2:] += d

                elif k == "z_max":
                    mask = obj_pos[:, 2:] + obj_radius > v
                    mask = mask.float()

                    d = v - (obj_pos[:, 2:] + obj_radius)
                    d = d * mask * stiffness
                    obj_pos[:, 2:] += d

            self.predict_obj_pos[obj_id] = obj_pos

    def guess(self, dt, step_num):
        for obj_id in range(self.len_rigid_body):
            num_particle = self.num_particle_rigid_body[obj_id]
            curr_obj_pos = (
                self.current_obj_pos[obj_id]
                if self.current_obj_pos[obj_id] is not None
                else getattr(self, "obj_pos_{:04d}".format(obj_id))
            )
            curr_obj_rot = (
                self.current_obj_rot[obj_id]
                if self.current_obj_rot[obj_id] is not None
                else getattr(self, "obj_rot_{:04d}".format(obj_id))
            )
            curr_obj_v = (
                self.current_obj_v[obj_id]
                if self.current_obj_v[obj_id] is not None
                else getattr(self, "obj_v_{:04d}".format(obj_id))
            )
            curr_obj_w = (
                self.current_obj_w[obj_id]
                if self.current_obj_w[obj_id] is not None
                else getattr(self, "obj_w_{:04d}".format(obj_id))
            )

            obj_f = getattr(self, "obj_f_{:04d}".format(obj_id))

            obj_f_collision = getattr(self, "obj_f_collision_{:04d}".format(obj_id))
            if obj_f_collision.shape[0] == 1:
                obj_f_collision = obj_f_collision.repeat(num_particle, 1)

            gravity = self.gravity
            obj_v = (
                curr_obj_v
                + dt * gravity.unsqueeze(0).expand(num_particle, -1)
                + dt * obj_f
                + dt * obj_f_collision
            )
            obj_w = curr_obj_w

            obj_pos_e = position_update(curr_obj_pos, obj_v, dt)
            obj_rot_e = rotation_update(curr_obj_rot, obj_w, dt)
            obj_rot_e = obj_rot_e / obj_rot_e.norm(
                dim=-1, keepdim=True
            )  # normalize quaternion

            self.current_obj_pos[obj_id] = curr_obj_pos
            self.current_obj_rot[obj_id] = curr_obj_rot
            self.predict_obj_pos[obj_id] = obj_pos_e
            self.predict_obj_rot[obj_id] = obj_rot_e
            self.current_obj_v[obj_id] = obj_v
            self.current_obj_w[obj_id] = obj_w

    def solve_constraints(self, step_num, with_env=True, with_obj=True):
        self.solve_shape_constraints(step_num)
        for iid in range(self.simulation_iterations):
            self.solve_collision_constraints(
                step_num, with_env=with_env, with_obj=with_obj
            )
            self.solve_granular_constraints(step_num)
            self.solve_deformable_constraints(step_num)
            self.solve_shape_constraints(step_num)
            self.solve_boundary_collision(step_num)

    def solve_granular_constraints(self, step_num):
        for obj_id in range(self.len_rigid_body):
            if obj_id not in self.granular_id_list:
                continue
            obj_mass = getattr(self, "obj_mass_{:04d}".format(obj_id))  # [M, 1]
            obj_tmass = getattr(self, "obj_tmass_{:04d}".format(obj_id))  # [M, 1]
            obj_pos = self.predict_obj_pos[obj_id]
            # granular constraints is just collision within object itself
            collision_params = self.compute_self_collision_parameters(
                obj_id, override_topk=self.granular_topk
            )

            collision_flag = collision_params["collision_flag"]  # [M, N, 1]
            diff = collision_params["diff"]  # [M, N, 3], direction from N to M
            radius_obj = collision_params["radius_obj"]  # [M, 1, 1]
            radius_obj_i = collision_params["radius_obj_i"]  # [M, N, 1]
            collision_ids_obj = collision_params["collision_ids_obj"]  # [M, N, 1]

            M = collision_flag.shape[0]
            N = collision_flag.shape[1]

            t_mass = obj_tmass.unsqueeze(-1).repeat(1, N, 1)
            w_sum = t_mass * 2  # may change in future if object has different mass
            # implemented with FLEX
            x12 = -1 * diff
            length = torch.norm(x12, dim=-1, keepdim=True)
            distance = radius_obj.repeat(1, N, 1) + radius_obj_i - length
            normal = x12 / length

            dp = (1.0 / w_sum) * distance * normal  # [M, N, 3]
            dp1 = -t_mass * dp
            dp2 = t_mass * dp

            distance_flag = distance > eps
            valid_flag = collision_flag * distance_flag  # [M, N, 1]

            ep1 = obj_pos.unsqueeze(-2).repeat(1, N, 1) + dp1
            ep2 = obj_pos[collision_ids_obj] + dp2

            p1 = obj_pos.unsqueeze(-2).repeat(1, N, 1)
            p2 = obj_pos[collision_ids_obj]

            dpf = (ep1 - p1) - (ep2 - p2)
            dpt = dpf - torch.sum(dpf * normal, dim=-1, keepdim=True) * normal
            l_dpt = torch.norm(dpt, dim=-1, keepdim=True)
            l_dpt_valid_flag = l_dpt > eps
            valid_flag = valid_flag * l_dpt_valid_flag

            s_mask = l_dpt < self.granular_s * distance # [M, N, 1]
            k_mask = ~s_mask

            dpt1_s = -t_mass * dpt / w_sum

            tmp_variable = self.granular_k * distance / l_dpt
            delta = dpt * torch.where(tmp_variable > 1, tmp_variable, torch.ones_like(tmp_variable))
            dpt1_k = -t_mass * delta / w_sum

            dpt1 = dpt1_s * s_mask + dpt1_k * k_mask

            dp1 = dpt1 + dp1
            dp1_sum = torch.sum(dp1 * valid_flag, dim=1)
            constraints_num = torch.sum(valid_flag, dim=1)
            constraints_num = torch.where(
                constraints_num > 0, constraints_num, torch.ones_like(constraints_num)
            )
            dp1_sum = dp1_sum / constraints_num
            
            obj_pos += dp1_sum
            self.predict_obj_pos[obj_id] = obj_pos

    def solve_deformable_constraints(self, step_num):
        # current implementation similar to shape constraints
        # just set a deform threshold, if surpassed that, reset the current_obj_pos?
        stiffness = self.factor_stiffness_shape_matching * self.map_stiffness(
            self.stiffness_shape_matching
        )
        for obj_id in range(self.len_rigid_body):
            if obj_id not in self.deformation_id_list:
                continue
            num_particle = self.num_particle_rigid_body[obj_id]
            obj_pos_start = self.current_obj_pos[obj_id]
            obj_rot_start = self.current_obj_rot[obj_id]

            obj_pos_final = self.predict_obj_pos[obj_id]
            obj_rot_final = self.predict_obj_rot[obj_id]

            pos_diff = torch.norm(obj_pos_final - obj_pos_start, dim=-1)
            deform_flag = pos_diff >= self.deformation_threshold
            print(
                f"at time step {step_num}, obj {obj_id} has {100 * deform_flag.sum()/num_particle}% particles deformed"
            )
            obj_pos_start[deform_flag] = (
                stiffness * (obj_pos_final[deform_flag] - obj_pos_start[deform_flag])
                + obj_pos_start[deform_flag]
            )

            obj_mass = getattr(self, "obj_mass_{:04d}".format(obj_id))

            c_start = torch.sum(obj_pos_start * obj_mass, dim=0) / torch.sum(
                obj_mass, dim=0
            )
            c_end = torch.sum(obj_pos_final * obj_mass, dim=0) / torch.sum(
                obj_mass, dim=0
            )

            matrix = torch.einsum(
                "bi, bj -> bij", obj_pos_final - c_end, obj_pos_start - c_start
            )
            matrix = obj_mass.unsqueeze(-1) * matrix

            obj_scaling = self.get_obj_scaling(obj_id)
            obj_scaling_matrix = torch.diag_embed(obj_scaling**2)
            obj_rotation = getattr(self, "obj_rot_{:04d}".format(obj_id))
            rotation_matrix = (
                0.2
                * obj_mass.unsqueeze(-1)
                * torch.matmul(obj_scaling_matrix, quaternion_to_matrix(obj_rotation))
            )

            matrix = matrix + rotation_matrix
            matrix = torch.sum(matrix, dim=0)  # [3, 3], A in eq. 1

            R, S = polar_decomposition(matrix)

            # adapt the stiffness
            # the modified R only affects the goal_rot
            # the modified transition affects the goal_pos as in paper
            R_quat = matrix_to_quaternion(R)
            identity_quat = torch.Tensor([1, 0, 0, 0]).to(self.device)
            R_stiff = slerp_quaternion(
                identity_quat.unsqueeze(0), R_quat.unsqueeze(0), stiffness.unsqueeze(0)
            )
            R_stiff = quaternion_to_matrix(R_stiff)

            goal_pos = R.unsqueeze(0).repeat(num_particle, 1, 1) @ (
                obj_pos_start - c_start
            ).unsqueeze(-1) + c_end.unsqueeze(-1)
            goal_pos = goal_pos.squeeze(-1)
            goal_pos_stiff = obj_pos_start + stiffness * (goal_pos - obj_pos_start)

            obj_rot_3x3 = quaternion_to_matrix(obj_rot_start)
            goal_rot_3x3 = torch.matmul(R_stiff, obj_rot_3x3)
            goal_rot = matrix_to_quaternion(goal_rot_3x3)
            goal_rot = goal_rot / goal_rot.norm(dim=-1, keepdim=True)

            self.predict_obj_pos[obj_id] = goal_pos_stiff
            self.predict_obj_rot[obj_id] = goal_rot

    def solve_shape_constraints(self, step_num):
        # use current pos and predict pos to update the predict pos
        stiffness = self.factor_stiffness_shape_matching * self.map_stiffness(
            self.stiffness_shape_matching
        )
        for obj_id in range(self.len_rigid_body):
            if obj_id not in self.rigid_id_list:
                continue
            num_particle = self.num_particle_rigid_body[obj_id]
            obj_pos_start = self.current_obj_pos[obj_id]
            obj_rot_start = self.current_obj_rot[obj_id]

            obj_pos_final = self.predict_obj_pos[obj_id]
            obj_rot_final = self.predict_obj_rot[obj_id]

            obj_mass = getattr(self, "obj_mass_{:04d}".format(obj_id))

            c_start = torch.sum(obj_pos_start * obj_mass, dim=0) / torch.sum(
                obj_mass, dim=0
            )
            c_end = torch.sum(obj_pos_final * obj_mass, dim=0) / torch.sum(
                obj_mass, dim=0
            )

            matrix = torch.einsum(
                "bi, bj -> bij", obj_pos_final - c_end, obj_pos_start - c_start
            )
            matrix = obj_mass.unsqueeze(-1) * matrix

            obj_scaling = self.get_obj_scaling(obj_id)
            obj_scaling_matrix = torch.diag_embed(obj_scaling**2)
            obj_rotation = getattr(self, "obj_rot_{:04d}".format(obj_id))
            rotation_matrix = (
                0.2
                * obj_mass.unsqueeze(-1)
                * torch.matmul(obj_scaling_matrix, quaternion_to_matrix(obj_rotation))
            )

            matrix = matrix + rotation_matrix
            matrix = torch.sum(matrix, dim=0)  # [3, 3], A in eq. 1

            R, S = polar_decomposition(matrix)

            # adapt the stiffness
            # the modified R only affects the goal_rot
            # the modified transition affects the goal_pos as in paper
            R_quat = matrix_to_quaternion(R)
            identity_quat = torch.Tensor([1, 0, 0, 0]).to(self.device)
            R_stiff = slerp_quaternion(
                identity_quat.unsqueeze(0), R_quat.unsqueeze(0), stiffness.unsqueeze(0)
            )
            R_stiff = quaternion_to_matrix(R_stiff)

            goal_pos = R.unsqueeze(0).repeat(num_particle, 1, 1) @ (
                obj_pos_start - c_start
            ).unsqueeze(-1) + c_end.unsqueeze(-1)
            goal_pos = goal_pos.squeeze(-1)
            goal_pos_stiff = obj_pos_start + stiffness * (goal_pos - obj_pos_start)

            obj_rot_3x3 = quaternion_to_matrix(obj_rot_start)
            goal_rot_3x3 = torch.matmul(R_stiff, obj_rot_3x3)
            goal_rot = matrix_to_quaternion(goal_rot_3x3)
            goal_rot = goal_rot / goal_rot.norm(dim=-1, keepdim=True)

            self.predict_obj_pos[obj_id] = goal_pos_stiff
            self.predict_obj_rot[obj_id] = goal_rot

    def solve_collision_constraints(self, step_num, with_env=True, with_obj=True):
        stiffness = self.factor_stiffness_collision * self.map_stiffness(
            self.stiffness_collision
        )
        env_pos = self.env_pos
        env_scaling = self.get_env_scaling()
        env_radius = torch.max(env_scaling, dim=-1, keepdim=True)[0]
        env_mass = self.env_mass
        env_tmass = self.env_tmass

        for obj_id in range(self.len_rigid_body):
            num_particle = self.num_particle_rigid_body[obj_id]
            obj_pos = self.predict_obj_pos[obj_id]
            obj_scaling = self.get_obj_scaling(obj_id)
            obj_radius = torch.max(obj_scaling, dim=-1, keepdim=True)[0]    # [M, 1]
            obj_mass = getattr(self, "obj_mass_{:04d}".format(obj_id))
            obj_tmass = getattr(self, "obj_tmass_{:04d}".format(obj_id))

            obj_v = self.current_obj_v[obj_id]
            obj_w = self.current_obj_w[obj_id]
            obj_v_update = torch.zeros_like(obj_v)
            obj_w_update = torch.zeros_like(obj_w)

            collision_params = self.compute_collision_parameters(obj_id, predict=True)
            all_collision_sum = torch.zeros_like(
                obj_radius
            ).float()
            obj_pos_update = torch.zeros_like(obj_pos)

            if with_env:
                if collision_params["with_env"]["collision_flag"].any():
                    # [M, N, 3 or 1]
                    valid_env_pos = env_pos[collision_params["with_env"]["collision_ids"]]
                    valid_env_radius = env_radius[collision_params["with_env"]["collision_ids"]]
                    valid_env_mass = env_mass[collision_params["with_env"]["collision_ids"]]
                    valid_env_tmass = env_tmass[collision_params["with_env"]["collision_ids"]]
                    num_collision = valid_env_pos.shape[1]

                    # vector from object to environment
                    x12 = valid_env_pos - obj_pos.unsqueeze(1).repeat(1, num_collision, 1)
                    dist = torch.norm(x12, dim=-1, keepdim=True)
                    normal = x12 / dist
                    d = obj_radius.unsqueeze(1).repeat(1, num_collision, 1) + valid_env_radius - dist
                    collision_flag = d > eps    # seems we can compute the collision flag here  # [M, N, 1]
                    collision_flag = collision_flag.float()

                    w_sum = obj_tmass.unsqueeze(1).repeat(1, num_collision, 1) + valid_env_tmass
                    dp = (1 / w_sum) * d * normal
                    dp_obj = -1 * obj_tmass.unsqueeze(1).repeat(1, num_collision, 1) * dp
                    dp_obj = dp_obj * collision_flag

                    # TODO: implement the friction part

                    collision_count = torch.sum(collision_flag, dim=1)  # [M, 1]
                    dp_obj_sum = torch.sum(dp_obj, dim=1)               # [M, 3]

                    obj_pos_update = obj_pos_update + dp_obj_sum
                    all_collision_sum = all_collision_sum + collision_count

                    if self.damp_collide:
                        v_normal = (0 - obj_v).unsqueeze(1).repeat(
                            1, num_collision, 1
                        ) * normal
                        v_normal = v_normal * collision_flag
                        v_normal = torch.sum(v_normal, dim=1)
                        v_normal = (
                            v_normal
                            * self.friction_linear
                            * self.factor_friction_linear
                        )
                        obj_v_update = obj_v_update + v_normal
            
            if with_obj:
                obj_count = 0
                for obj_id_i in range(self.len_rigid_body):
                    if obj_id_i == obj_id:
                        continue
                    else:
                        obj_collision_param = collision_params["with_obj"][obj_count]
                        if obj_collision_param["collision_flag"].any():
                            obj_i_pos = self.predict_obj_pos[obj_id_i]
                            obj_i_scaling = self.get_obj_scaling(obj_id_i)
                            obj_i_radius = torch.max(obj_i_scaling, dim=-1, keepdim=True)[0]
                            obj_i_mass = getattr(self, "obj_mass_{:04d}".format(obj_id_i))
                            obj_i_tmass = getattr(self, "obj_tmass_{:04d}".format(obj_id_i))

                            valid_obj_i_pos = obj_i_pos[obj_collision_param["collision_ids"]]
                            valid_obj_i_radius = obj_i_radius[obj_collision_param["collision_ids"]]
                            valid_obj_i_mass = obj_i_mass[obj_collision_param["collision_ids"]]
                            valid_obj_i_tmass = obj_i_tmass[obj_collision_param["collision_ids"]]
                            num_collision = valid_obj_i_pos.shape[1]

                            # vector from object to object
                            x12 = valid_obj_i_pos - obj_pos.unsqueeze(1).repeat(1, num_collision, 1)
                            dist = torch.norm(x12, dim=-1, keepdim=True)
                            normal = x12 / dist
                            d = obj_radius.unsqueeze(1).repeat(1, num_collision, 1) + valid_obj_i_radius - dist
                            collision_flag = d > eps    # seems we can compute the collision flag here  # [M, N, 1]
                            collision_flag = collision_flag.float()

                            w_sum = obj_tmass.unsqueeze(1).repeat(1, num_collision, 1) + valid_obj_i_tmass
                            dp = (1 / w_sum) * d * normal
                            dp_obj = -1 * obj_tmass.unsqueeze(1).repeat(1, num_collision, 1) * dp
                            dp_obj = dp_obj * collision_flag

                            collision_count = torch.sum(collision_flag, dim=1)  # [M, 1]
                            dp_obj_sum = torch.sum(dp_obj, dim=1)               # [M, 3]

                            obj_pos_update = obj_pos_update + dp_obj_sum
                            all_collision_sum = all_collision_sum + collision_count

                            if self.damp_collide:
                                v_normal = (0 - obj_v).unsqueeze(1).repeat(
                                    1, num_collision, 1
                                ) * normal
                                v_normal = v_normal * collision_flag
                                v_normal = torch.sum(v_normal, dim=1)
                                v_normal = (
                                    v_normal
                                    * self.friction_linear
                                    * self.factor_friction_linear
                                )
                                obj_v_update = obj_v_update + v_normal

                        obj_count += 1
            
            setattr(
                self,
                "collision_obj_particle_mask_{:04d}".format(obj_id),
                all_collision_sum > 0,
            )
            
            all_collision_sum = torch.where(all_collision_sum > 0, all_collision_sum, torch.ones_like(all_collision_sum))
            obj_pos_update = obj_pos_update / all_collision_sum
            obj_pos = obj_pos + obj_pos_update * stiffness
            self.predict_obj_pos[obj_id] = obj_pos

            obj_v_update = obj_v_update / all_collision_sum
            setattr(self, "collision_obj_v_update_{:04d}".format(obj_id), obj_v_update)
    
    def solve_collision_constraints_old(self, step_num, with_env=True, with_obj=True):
        stiffness = self.factor_stiffness_collision * self.map_stiffness(
            self.stiffness_collision
        )
        for obj_id in range(self.len_rigid_body):

            num_particle = self.num_particle_rigid_body[obj_id]
            obj_pos = self.predict_obj_pos[obj_id]
            obj_rot = self.predict_obj_rot[obj_id]
            obj_v = self.current_obj_v[obj_id]
            obj_w = self.current_obj_w[obj_id]

            collision_params = self.compute_collision_parameters(obj_id, predict=True)

            obj_v_update = torch.zeros_like(obj_v)
            obj_w_update = torch.zeros_like(obj_w)
            all_collision_flag = torch.zeros_like(
                collision_params["with_env"]["collision_flag"]
            ).float()

            obj_pos_update = torch.zeros_like(obj_pos)

            if with_env:
                if collision_params["with_env"]["collision_flag"].any():
                    diff = collision_params["with_env"]["diff"]
                    L = collision_params["with_env"]["L"]
                    radius_obj = collision_params["radius_obj"]
                    radius_env = collision_params["with_env"]["radius_env"]
                    collision_flag = collision_params["with_env"]["collision_flag"]

                    diff_norm = diff / L
                    distance = diff_norm * (radius_obj + radius_env - L)
                    distance = distance * collision_flag
                    distance = stiffness * distance
                    distance = torch.sum(distance, dim=1)
                    obj_pos_update = (
                        obj_pos_update + distance
                    )  # been zero-out if collision_flag is False

                    all_collision_flag = all_collision_flag + collision_flag.float()

                    if self.damp_collide:
                        v_normal = (0 - obj_v).unsqueeze(1).repeat(
                            1, diff_norm.shape[1], 1
                        ) * diff_norm
                        v_normal = v_normal * collision_flag
                        v_normal = torch.sum(v_normal, dim=1)
                        v_normal = (
                            v_normal
                            * self.friction_linear
                            * self.factor_friction_linear
                        )
                        obj_v_update = obj_v_update + v_normal

                        radius = (
                            radius_obj.repeat(1, collision_flag.shape[1], 1) * diff_norm
                        )
                        w_normal = torch.linalg.cross(
                            radius / (torch.norm(radius, dim=-1, keepdim=True) ** 2),
                            (0 - obj_v)
                            .unsqueeze(1)
                            .repeat(1, collision_flag.shape[1], 1)
                            - torch.linalg.cross(
                                obj_w.unsqueeze(1).repeat(
                                    1, collision_flag.shape[1], 1
                                ),
                                radius,
                            ),
                        )
                        w_normal = w_normal * collision_flag
                        w_normal = torch.sum(w_normal, dim=1)
                        w_normal = (
                            w_normal
                            * self.friction_angular
                            * self.factor_friction_angular
                        )
                        obj_w_update = obj_w_update + w_normal

            if with_obj:
                for obj_collision in collision_params["with_obj"]:
                    if obj_collision["collision_flag"].any():
                        diff = obj_collision["diff"]
                        L = obj_collision["L"]
                        radius_obj = collision_params["radius_obj"]
                        radius_obj_i = obj_collision["radius_obj_i"]
                        collision_flag = obj_collision["collision_flag"]

                        diff_norm = diff / L
                        distance = diff_norm * (radius_obj + radius_obj_i - L)
                        distance = distance * collision_flag
                        distance = stiffness * distance
                        distance = torch.sum(distance, dim=1)
                        obj_pos_update = (
                            obj_pos_update + distance
                        )  # been zero-out if collision_flag is False

                        all_collision_flag = all_collision_flag + collision_flag.float()

                        if self.damp_collide:
                            v_normal = (0 - obj_v).unsqueeze(1).repeat(
                                1, diff_norm.shape[1], 1
                            ) * diff_norm
                            v_normal = v_normal * collision_flag
                            v_normal = torch.sum(v_normal, dim=1)
                            v_normal = (
                                v_normal
                                * self.friction_linear
                                * self.factor_friction_linear
                            )
                            obj_v_update = obj_v_update + v_normal

                            radius = (
                                radius_obj.repeat(1, collision_flag.shape[1], 1)
                                * diff_norm
                            )
                            w_normal = torch.linalg.cross(
                                radius
                                / (torch.norm(radius, dim=-1, keepdim=True) ** 2),
                                (0 - obj_v)
                                .unsqueeze(1)
                                .repeat(1, collision_flag.shape[1], 1)
                                - torch.linalg.cross(
                                    obj_w.unsqueeze(1).repeat(
                                        1, collision_flag.shape[1], 1
                                    ),
                                    radius,
                                ),
                            )
                            w_normal = w_normal * collision_flag
                            w_normal = torch.sum(w_normal, dim=1)
                            w_normal = (
                                w_normal
                                * self.friction_angular
                                * self.factor_friction_angular
                            )
                            obj_w_update = obj_w_update + w_normal

            all_collision_flag = torch.sum(all_collision_flag, dim=1)
            all_collision_num = torch.where(
                all_collision_flag > 0,
                all_collision_flag,
                torch.ones_like(all_collision_flag),
            )  # [N, 1]
            obj_pos_update = obj_pos_update / all_collision_num
            obj_v_update = obj_v_update / all_collision_num
            obj_w_update = obj_w_update / all_collision_num
            obj_pos = obj_pos + obj_pos_update

            all_collision_flag = all_collision_flag > 0  # [N, 1]
            setattr(
                self,
                "collision_obj_particle_mask_{:04d}".format(obj_id),
                all_collision_flag,
            )
            setattr(self, "collision_obj_v_update_{:04d}".format(obj_id), obj_v_update)
            setattr(self, "collision_obj_w_update_{:04d}".format(obj_id), obj_w_update)

            self.predict_obj_pos[obj_id] = obj_pos

    def confirm_guess(self, dt, step_num):
        # update obj_v and obj_w using current and predict obj_pos and obj_rot
        # then set current obj_pos and obj_rot as predict
        for obj_id in range(self.len_rigid_body):
            num_particle = self.num_particle_rigid_body[obj_id]

            current_obj_pos = self.current_obj_pos[obj_id]
            current_obj_rot = self.current_obj_rot[obj_id]
            predict_obj_pos = self.predict_obj_pos[obj_id]
            predict_obj_rot = self.predict_obj_rot[obj_id]

            obj_v_e = (predict_obj_pos - current_obj_pos) / dt
            distance_mask = torch.norm(predict_obj_pos - current_obj_pos, dim=-1) < eps
            obj_v_e[distance_mask] = 0

            w_axis = axis_func(predict_obj_rot, current_obj_rot)
            w_angle = angle_func(predict_obj_rot, current_obj_rot)
            angle_mask = w_angle < eps  # [N, 1]
            obj_w_e = w_axis * w_angle / dt
            obj_w_e[angle_mask.squeeze(-1), :] = 0

            self.current_obj_pos[obj_id] = predict_obj_pos
            self.current_obj_rot[obj_id] = predict_obj_rot
            self.current_obj_v[obj_id] = obj_v_e
            self.current_obj_w[obj_id] = obj_w_e

    def apply_friction(self, step_num):
        for obj_id in range(self.len_rigid_body):
            num_particle = self.num_particle_rigid_body[obj_id]
            if self.damp:
                if self.damp_collide:
                    update_mask = getattr(
                        self, "collision_obj_particle_mask_{:04d}".format(obj_id)
                    ).squeeze(-1)
                    update_mask = ~update_mask
                    # already been zero-out in v/w_update
                    collision_v_update = getattr(
                        self, "collision_obj_v_update_{:04d}".format(obj_id)
                    )
                    collision_w_update = getattr(
                        self, "collision_obj_w_update_{:04d}".format(obj_id)
                    )
                    self.current_obj_v[obj_id] = (
                        self.current_obj_v[obj_id] + collision_v_update
                    )
                    self.current_obj_w[obj_id] = (
                        self.current_obj_w[obj_id] + collision_w_update
                    )

                    setattr(
                        self,
                        "collision_obj_particle_mask_{:04d}".format(obj_id),
                        torch.zeros(num_particle).bool().to(self.device),
                    )
                    setattr(
                        self,
                        "collision_obj_v_update_{:04d}".format(obj_id),
                        torch.zeros((num_particle, 3)).to(self.device),
                    )
                    setattr(
                        self,
                        "collision_obj_w_update_{:04d}".format(obj_id),
                        torch.zeros((num_particle, 3)).to(self.device),
                    )

                else:
                    update_mask = torch.ones(num_particle).bool().to(self.device)

                self.current_obj_v[obj_id][update_mask] = (
                    1 - self.friction_linear
                ) * self.current_obj_v[obj_id][update_mask]
                self.current_obj_w[obj_id][update_mask] = (
                    1 - self.friction_angular
                ) * self.current_obj_w[obj_id][update_mask]

    def post_simulation(self, dt, step_num):
        for obj_id in range(self.len_rigid_body):
            obj_spatial_hash = getattr(self, "obj_spatial_hash_{:04d}".format(obj_id))
            obj_spatial_hash.reset(self.current_obj_pos[obj_id])
            setattr(self, "obj_spatial_hash_{:04d}".format(obj_id), obj_spatial_hash)

    def simulate(self, delta_time=None, steps=None, clean=True):
        dt = delta_time if delta_time is not None else self.simulation_dt
        st = steps if steps is not None else self.simulation_steps

        """
        at the beginning, there are initial obj_pos and initial obj_v
        for N steps, there are N obj_pos_e and N obj_v_e 
        """

        sim_out = (
            list()
        )  # a list of dicts, each dict: {'obj_0000': {'xyz': , 'rotation': , 'scaling': , 'features_dc': , 'opacity': }}

        for stid in range(st):
            self.collision_force(
                dt,
                with_env=self.collision_force_with_env,
                with_obj=self.collision_force_with_obj,
            )
            self.guess(dt, stid)
            self.solve_constraints(
                stid,
                with_env=self.collision_constraint_with_env,
                with_obj=self.collision_constraint_with_obj,
            )
            self.confirm_guess(dt, stid)
            self.apply_friction(stid)
            self.post_simulation(dt, stid)

            sim_out_step = dict()

            for obj_id in range(self.len_rigid_body):
                sim_out_step["obj_{:04d}".format(obj_id)] = {
                    "xyz": self.current_obj_pos[obj_id],
                    "rotation": self.current_obj_rot[obj_id],
                    "scaling": getattr(self, "obj_scaling_{:04d}".format(obj_id)),
                    "features_dc": getattr(
                        self, "obj_features_dc_{:04d}".format(obj_id)
                    ),
                    "opacity": getattr(self, "obj_opacity_{:04d}".format(obj_id)),
                }
            sim_out.append(sim_out_step)

        if clean:
            self.init_simulation_list()
        return sim_out
