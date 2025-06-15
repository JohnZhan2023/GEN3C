import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import importlib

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
from torch_cluster import radius_graph, radius


class FluidParams:
    def __init__(self, config):
        self.alpha = config["fluid_alpha"]   # for gravity
        self.H = config["fluid_H"]
        self.H2 = self.H ** 2
        self.H6 = self.H ** 6
        self.H9 = self.H ** 9

        self.S_SOLID = config["fluid_S_SOLID"]
        self.rho_0 = config["fluid_rho_0"]
        self.RELAXATION = config["fluid_RELAXATION"]
        self.K_P = config["fluid_K_P"]
        self.E_P = config["fluid_E_P"]
        self.DQ_P = config["fluid_DQ_P"]
        self.k = config["fluid_k"]

        self.poly6_first_term = 315. / (np.pi * self.H9 * 64)
        self.spiky_first_term = 45. / (np.pi * self.H6)
        self.lamb_corr_denom = poly6_func(
            self.DQ_P * self.DQ_P * self.H * self.H,
            self.H2,
            self.H9,
            self.poly6_first_term
        )

        self.fluid_scale_factor = config["fluid_scale_factor"]


class DiffSimV2(nn.Module):
    def __init__(
        self,
        config,
        obj_gaussians,  # a list of object gaussians
        env_gaussians,
        cell_size=0.01,
        device="cuda",
        delta_time=0.1,
        steps=10,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.config = config
        self.device = device

        if 'eps' not in config.keys():
            self.eps = 1e-8
        else:
            self.eps = config["eps"]
        if 'collision_eps' not in config.keys():
            self.collision_eps = self.eps
        else:
            self.collision_eps = config["collision_eps"]
        if 'friction_eps' not in config.keys():
            self.friction_eps = self.eps
        else:
            self.friction_eps = config["friction_eps"]
        
        print(f"Simulation with eps: {self.eps}, collision_eps: {self.collision_eps}, friction_eps: {self.friction_eps}")

        self.len_obj = len(obj_gaussians)
        self.num_particle_rigid_body = []
        collision_check_pts_num = config["collision_check_pts_num"]

        # rigid body initialization
        obj_min = (torch.ones(3) * 5.0).to(self.device)
        obj_max = (torch.ones(3) * (-5.0)).to(self.device)

        if 'tmass_zero_id_list' in config.keys():
            self.tmass_zero_id_list = config['tmass_zero_id_list']
        else:
            self.tmass_zero_id_list = []

        for idx in range(self.len_obj):
            obj_gaussian = obj_gaussians[idx]
            num_particle = obj_gaussian["xyz"].shape[0]
            setattr(self, "obj_pos_{:04d}".format(idx), obj_gaussian["xyz"])
            setattr(self, "obj_rot_{:04d}".format(idx), obj_gaussian["rotation"])
            setattr(
                self, "obj_features_dc_{:04d}".format(idx), obj_gaussian["features_dc"]
            )
            if idx in config['fluid_id_list']:
                tmp_scaling = obj_gaussian["scaling"]
                tmp_scaling = torch.max(tmp_scaling, dim=-1, keepdim=True)[0]
                tmp_scaling = tmp_scaling.repeat(1, 3)
                obj_gaussian["scaling"] = tmp_scaling
            setattr(self, "obj_scaling_{:04d}".format(idx), obj_gaussian["scaling"])
            setattr(self, "obj_opacity_{:04d}".format(idx), obj_gaussian["opacity"])
            self.num_particle_rigid_body.append(num_particle)

            setattr(self, "obj_v_{:04d}".format(idx), torch.zeros(num_particle, 3))
            setattr(self, "obj_w_{:04d}".format(idx), torch.zeros(num_particle, 3))

            obj_mass = torch.ones(num_particle, 1)
            setattr(self, "obj_mass_{:04d}".format(idx), obj_mass)
            if idx not in self.tmass_zero_id_list:
                setattr(self, "obj_tmass_{:04d}".format(idx), 1 / obj_mass)
            else:
                setattr(self, "obj_tmass_{:04d}".format(idx), torch.zeros_like(obj_mass))

            if 'tmass_init_func' in config.keys():
                tmass_init_func = config['tmass_init_func']
                tmass_init_func_module, tmass_init_func_func_name = tmass_init_func.rsplit('.', 1)
                tmass_init_func_module = importlib.import_module(tmass_init_func_module)
                tmass_init_func = getattr(tmass_init_func_module, tmass_init_func_func_name)
                tmass = tmass_init_func(self, idx)
                setattr(self, "obj_tmass_{:04d}".format(idx), tmass)

            setattr(self, "obj_valid_mask_{:04d}".format(idx), torch.ones(num_particle, dtype=torch.bool))

            # tmp_xyz = obj_gaussian["xyz"]
            # tmp_y = tmp_xyz[:, 1].quantile(0.2)
            # tmp_xyz_mask = tmp_xyz[:, 1] <= tmp_y
            # tmp_tmass = 1 / obj_mass
            # tmp_tmass[tmp_xyz_mask] = 0
            # setattr(self, "obj_tmass_{:04d}".format(idx), tmp_tmass)

            obj_spatial_hash = build_spatial_hash(
                "pt3d", cell_size, collision_check_pts_num
            )
            obj_spatial_hash.insert(obj_gaussian["xyz"])
            setattr(self, "obj_spatial_hash_{:04d}".format(idx), obj_spatial_hash)

            if idx in config['rigid_id_list']:
                obj_normals = self.compute_surface_normals(obj_gaussian["xyz"])
                setattr(self, f"obj_normals_{idx:04d}", obj_normals)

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
        self.add_ghost_particles(obj_min, obj_max, 100 * N, N // 2, 100 * N)
        # as static points
        self.env_mass = torch.ones(self.env_pos.shape[0], 1) * -1
        self.env_tmass = torch.zeros(self.env_pos.shape[0], 1)

        self.build_boundary(obj_min, obj_max)
        # [1+obj_num] list of multiplier to multiply on radius when detecting the collision and compute moving distance
        if "collide_radius_multipler" in config.keys():
            self.collide_radius_multipler = config["collide_radius_multipler"]
        else:
            self.collide_radius_multipler = [1.0] * (1 + self.len_obj)

        self.spatial_hash = build_spatial_hash(
            "pt3d", cell_size, collision_check_pts_num
        )
        self.spatial_hash.insert(self.env_pos)

        self.gravity = torch.zeros(3)
        self.gravity[1] = -9.8

        self.collision_constraint_with_env = config["collision_constraint_with_env"]
        self.collision_constraint_with_obj = config["collision_constraint_with_obj"]
        self.collision_force_with_obj = config["collision_force_with_obj"]
        self.collision_force_with_env = config["collision_force_with_env"]

        self.rigid_id_list = config["rigid_id_list"]
        self.granular_id_list = config["granular_id_list"]
        self.deformation_id_list = config["deformation_id_list"]
        self.plastic_deformation_eps = config["plastic_deformation_eps"]
        self.plastic_deformable_id_list = config["plastic_deformable_id_list"]
        self.fluid_id_list = config["fluid_id_list"]
        if 'distance_id_list' in config.keys():
            self.distance_id_list = config['distance_id_list']
        else:
            self.distance_id_list = []
        
        self.fluid_particles_num = self.create_hidden_fluid_particles()
        self.fluid_particles_num_start = self.fluid_particles_num.copy()    # record how many visible and hidden particles w.r.t the beginning
        
        for idx in range(self.len_obj):
            if idx in self.distance_id_list:
                obj_gaussian = obj_gaussians[idx]
                obj_faces = obj_gaussian["faces"]
                obj_edges, obj_edge_lengths = self.faces_to_edges(obj_faces, idx)
                setattr(self, f"obj_edges_{idx:04d}", obj_edges)
                setattr(self, f"obj_edge_lengths_{idx:04d}", obj_edge_lengths)

                obj_pos = getattr(self, f"obj_pos_{idx:04d}")
                obj_faces_u = obj_pos[obj_faces[:, 1]] - obj_pos[obj_faces[:, 0]]
                obj_faces_v = obj_pos[obj_faces[:, 2]] - obj_pos[obj_faces[:, 0]]
                obj_faces_area = 0.5 * torch.norm(torch.cross(obj_faces_u, obj_faces_v), dim=-1)
                setattr(self, f"obj_faces_{idx:04d}", obj_faces)
                setattr(self, f"obj_faces_area_{idx:04d}", obj_faces_area)

        self.fparams = FluidParams(self.config)

        self.stiffness_deform = config["stiffness_deform"]
        self.stiffness_collision = config["stiffness_collision"]
        if "stiffness_collision_friction" in config.keys():
            self.stiffness_collision_friction = config["stiffness_collision_friction"]
        else:
            self.stiffness_collision_friction = self.stiffness_collision
        self.friction_s = config["friction_s"]
        self.friction_k = config["friction_k"]
        print(
            "static friction parameters for environment and objects: ", self.friction_s
        )
        print(
            "kinematic friction parameters for environment and objects: ",
            self.friction_k,
        )

        # other parameters
        self.simulation_dt = delta_time
        self.simulation_steps = steps
        self.simulation_iterations = config[
            "simulation_iterations"
        ]  # constraint solving iterations
        self.bbox_type = "axis_aligned"
        self.collision_check_pts_num = collision_check_pts_num

        # self.knn = KNN(k=self.collision_check_pts_num, transpose_mode=True)

        self.init_obj()
        self.move_device()
        self.init_simulation_list()

        # visualization initialization
        self.visualize_frame_data = {x: dict() for x in range(self.len_obj)}

    def create_hidden_fluid_particles(self):
        # create hidden fluid particles for all fluid objects
        if len(self.fluid_id_list) == 0:
            return dict()
        
        num_visible_dict = dict()
        obj_pos = []
        obj_rot = []
        obj_scaling = []
        obj_opacity = []
        obj_features_dc = []
        obj_v = []
        obj_w = []
        obj_mass = []
        obj_tmass = []
        for obj_id in self.fluid_id_list:
            this_obj_pos = getattr(self, f"obj_pos_{obj_id:04d}")
            this_obj_rot = getattr(self, f"obj_rot_{obj_id:04d}")
            this_obj_scaling = getattr(self, f"obj_scaling_{obj_id:04d}")
            this_obj_opacity = getattr(self, f"obj_opacity_{obj_id:04d}")
            this_obj_features_dc = getattr(self, f"obj_features_dc_{obj_id:04d}")
            this_obj_v = getattr(self, f"obj_v_{obj_id:04d}")
            this_obj_w = getattr(self, f"obj_w_{obj_id:04d}")
            this_obj_mass = getattr(self, f"obj_mass_{obj_id:04d}")
            this_obj_tmass = getattr(self, f"obj_tmass_{obj_id:04d}")

            obj_pos.append(this_obj_pos)
            obj_rot.append(this_obj_rot)
            obj_scaling.append(this_obj_scaling)
            obj_opacity.append(this_obj_opacity)
            obj_features_dc.append(this_obj_features_dc)
            obj_v.append(this_obj_v)
            obj_w.append(this_obj_w)
            obj_mass.append(this_obj_mass)
            obj_tmass.append(this_obj_tmass)

            num_visible = this_obj_pos.shape[0]
            num_visible_dict.update({obj_id: num_visible})
        
        obj_pos = torch.cat(obj_pos, dim=0)
        obj_rot = torch.cat(obj_rot, dim=0)
        obj_scaling = torch.cat(obj_scaling, dim=0)
        obj_opacity = torch.cat(obj_opacity, dim=0)
        obj_features_dc = torch.cat(obj_features_dc, dim=0)
        obj_v = torch.cat(obj_v, dim=0)
        obj_w = torch.cat(obj_w, dim=0)
        obj_mass = torch.cat(obj_mass, dim=0)
        obj_tmass = torch.cat(obj_tmass, dim=0)

        # create in a uniform pillar range
        visible_range = torch.max(obj_pos, dim=0)[0] - torch.min(obj_pos, dim=0)[0]
        hidden_radius = torch.max(visible_range) * 0.5
        hidden_x_mean = torch.mean(obj_pos[:, 0])
        hidden_z_mean = torch.mean(obj_pos[:, 2])
        hidden_y_min = torch.min(obj_pos[:, 1])
        hidden_y_max = torch.max(obj_pos[:, 1])
        hidden_delta = torch.max(obj_scaling)

        # a heuristic way to define a pillar region for valid fluid particles depending on the starting position of the fluid
        self.fluid_valid_region = {
            "x_mean": hidden_x_mean,
            "z_mean": hidden_z_mean,
            "radius": hidden_radius * 2,
            "y_height": 10 * (hidden_y_max - hidden_y_min) + hidden_y_min,
            
            "emitter_x": hidden_x_mean,
            "emitter_y": hidden_y_min,
            "emitter_z": hidden_z_mean,
            "emitter_radius": hidden_radius * 0.05,
            "emitter_height": (hidden_y_max - hidden_y_min) * 0.05
        }

        # a parameter to make the hidden fluid particles more sparse
        if 'fluid_step_scale_factor' in self.config.keys():
            step_scale_factor = self.config['fluid_step_scale_factor']
        else:
            step_scale_factor = 2

        if step_scale_factor < 0:
            # for no hidden fluid particles
            num_visible_hidden = dict()
            for obj_id in self.fluid_id_list:
                num_visible = self.num_particle_rigid_body[obj_id]
                num_hidden = 0
                num_visible_hidden.update({obj_id: (num_visible, num_hidden)})
            return num_visible_hidden

        x_range = torch.linspace(hidden_x_mean - hidden_radius, hidden_x_mean + hidden_radius, int(2 * hidden_radius / (hidden_delta * step_scale_factor)))
        z_range = torch.linspace(hidden_z_mean - hidden_radius, hidden_z_mean + hidden_radius, int(2 * hidden_radius / (hidden_delta * step_scale_factor)))
        y_range = torch.linspace(hidden_y_min, hidden_y_max, int((hidden_y_max - hidden_y_min) / (hidden_delta * step_scale_factor)))

        xx, yy, zz = torch.meshgrid(x_range, y_range, z_range, indexing="ij")
        hidden_pos = torch.stack([xx.flatten(), yy.flatten(), zz.flatten()], dim=1).to(obj_pos.device)
        hidden_pos_distance = hidden_pos[:, [0, 2]] - torch.stack([
            hidden_x_mean, hidden_z_mean
        ], dim=0).reshape(1, 2)
        hidden_pos_distance = torch.norm(hidden_pos_distance, dim=1)
        hidden_pos_mask = hidden_pos_distance <= hidden_radius
        hidden_pos = hidden_pos[hidden_pos_mask]
        num_hidden_all = hidden_pos.shape[0]

        hidden_rot = torch.tensor([1.0, 0.0, 0.0, 0.0]).reshape(1, 4).repeat(hidden_pos.shape[0], 1).to(obj_rot.device)
        hidden_scaling = torch.mean(obj_scaling, dim=0).unsqueeze(0).repeat(hidden_pos.shape[0], 1).to(obj_scaling.device)
        hidden_opacity = torch.zeros_like(obj_opacity[0:1, :]).repeat(hidden_pos.shape[0], 1).to(obj_opacity.device)
        hidden_features_dc = torch.zeros_like(obj_features_dc[0:1, :]).repeat(hidden_pos.shape[0], 1, 1).to(obj_features_dc.device)
        hidden_v = torch.zeros_like(obj_v[0:1, :]).repeat(hidden_pos.shape[0], 1).to(obj_v.device)
        hidden_w = torch.zeros_like(obj_w[0:1, :]).repeat(hidden_pos.shape[0], 1).to(obj_w.device)
        hidden_mass = torch.ones_like(obj_mass[0:1, :]).repeat(hidden_pos.shape[0], 1).to(obj_mass.device)
        hidden_tmass = 1. / hidden_mass

        # Split hidden particles evenly among fluid objects
        num_fluid_objs = len(self.fluid_id_list)
        base_hidden_per_obj = num_hidden_all // num_fluid_objs
        remainder = num_hidden_all % num_fluid_objs

        start_visible = 0
        start_hidden = 0

        num_visible_hidden = dict()

        for obj_id in self.fluid_id_list:
            if obj_id == self.fluid_id_list[-1]:
                num_hidden = base_hidden_per_obj + remainder
            else:
                num_hidden = base_hidden_per_obj
            num_visible = num_visible_dict[obj_id]

            setattr(self, f"obj_pos_{obj_id:04d}", torch.cat(
                [obj_pos[start_visible:start_visible+num_visible], hidden_pos[start_hidden:start_hidden+num_hidden]], dim=0
            ))
            setattr(self, f"obj_rot_{obj_id:04d}", torch.cat(
                [obj_rot[start_visible:start_visible+num_visible], hidden_rot[start_hidden:start_hidden+num_hidden]], dim=0
            ))
            setattr(self, f"obj_scaling_{obj_id:04d}", torch.cat(
                [obj_scaling[start_visible:start_visible+num_visible], hidden_scaling[start_hidden:start_hidden+num_hidden]], dim=0
            ))
            setattr(self, f"obj_opacity_{obj_id:04d}", torch.cat(
                [obj_opacity[start_visible:start_visible+num_visible], hidden_opacity[start_hidden:start_hidden+num_hidden]], dim=0
            )) 
            setattr(self, f"obj_features_dc_{obj_id:04d}", torch.cat(
                [obj_features_dc[start_visible:start_visible+num_visible], hidden_features_dc[start_hidden:start_hidden+num_hidden]], dim=0
            ))
            setattr(self, f"obj_v_{obj_id:04d}", torch.cat(
                [obj_v[start_visible:start_visible+num_visible], hidden_v[start_hidden:start_hidden+num_hidden]], dim=0
            ))
            setattr(self, f"obj_w_{obj_id:04d}", torch.cat(
                [obj_w[start_visible:start_visible+num_visible], hidden_w[start_hidden:start_hidden+num_hidden]], dim=0
            ))
            setattr(self, f"obj_mass_{obj_id:04d}", torch.cat(
                [obj_mass[start_visible:start_visible+num_visible], hidden_mass[start_hidden:start_hidden+num_hidden]], dim=0
            ))
            setattr(self, f"obj_tmass_{obj_id:04d}", torch.cat(
                [obj_tmass[start_visible:start_visible+num_visible], hidden_tmass[start_hidden:start_hidden+num_hidden]], dim=0
            ))
            setattr(self, "obj_valid_mask_{:04d}".format(obj_id), torch.ones(num_visible + num_hidden, dtype=torch.bool))
            self.num_particle_rigid_body[obj_id] = num_visible + num_hidden

            start_visible += num_visible
            start_hidden += num_hidden

            print(f"hidden fluid particles created for obj {obj_id} with {num_visible}: {num_hidden}, now total {num_visible + num_hidden}")
            num_visible_hidden.update({obj_id: (num_visible, num_hidden)})

        return num_visible_hidden
    
    def faces_to_edges(self, faces, obj_id):
        """Convert triangle faces to unique edge connections between vertices.
        
        Args:
            faces: Tensor of shape [N, 3] containing vertex indices for each triangular face
            
        Returns:
            edges: Tensor of shape [M, 2] containing unique vertex index pairs
            edge_lengths: Tensor of shape [M] containing rest lengths of edges
        """
        # Get all edges from triangles (3 edges per triangle)
        edges = torch.cat([
            faces[:, [0, 1]],  # First edge of each triangle 
            faces[:, [1, 2]],  # Second edge of each triangle
            faces[:, [2, 0]]   # Third edge of each triangle
        ], dim=0)

        # Sort vertex indices in each edge to canonicalize the order
        edges = torch.sort(edges, dim=1)[0]
        
        # Remove duplicate edges
        unique_edges = torch.unique(edges, dim=0)
            
        # Get vertex positions for this object
        obj_pos = getattr(self, f"obj_pos_{obj_id:04d}")
        
        # Calculate rest lengths between connected vertices
        edge_lengths = torch.norm(obj_pos[unique_edges[:,0]] - obj_pos[unique_edges[:,1]], dim=1)
        
        return unique_edges, edge_lengths
    
    def compute_surface_normals(self, obj_pos):
        # Compute normal directions for each point assuming convex object
        k = 10
        _, nn_idx, _ = knn_points(obj_pos.unsqueeze(0), obj_pos.unsqueeze(0), K=(k+1), return_sorted=True)
        nn_idx = nn_idx[0]
        nn_idx = nn_idx[:, 1:]
        
        # Get neighboring points
        nn_pts = obj_pos[nn_idx]  # [N,k,3]
        
        # Center points
        center_pts = obj_pos.unsqueeze(1).repeat(1,k,1)  # [N,k,3]
        
        # Compute centered vectors
        centered = nn_pts - center_pts  # [N,k,3]
        
        # Compute covariance matrix for each point
        cov = torch.bmm(centered.transpose(1,2), centered)  # [N,3,3]
        
        # Get eigenvectors - normal is the eigenvector with smallest eigenvalue
        eigenvalues, eigenvectors = torch.linalg.eigh(cov)  # [N,3], [N,3,3]
        normals = eigenvectors[:,:,0]  # [N,3]
        
        # Orient normals to point outward from center of mass
        com = torch.mean(obj_pos, dim=0)  # [3]
        outward = obj_pos - com.unsqueeze(0)  # [N,3]
        sign = torch.sign(torch.sum(outward * normals, dim=1))  # [N]
        normals = normals * sign.unsqueeze(1)  # [N,3]
        
        # Normalize
        normals = normals / (torch.norm(normals, dim=1, keepdim=True) + 1e-10)
        return normals
    
    def move_device(self):
        for attr_name in dir(self):
            attr_value = getattr(self, attr_name)
            if isinstance(attr_value, (torch.Tensor, torch.nn.Parameter)):
                attr_value = attr_value.to(self.device)
                setattr(self, attr_name, attr_value)

    def init_obj(self):
        # hack now
        for idx in range(self.len_obj):
            num_particle = self.num_particle_rigid_body[idx]
            force_init = torch.zeros(num_particle, 3)
            setattr(self, "obj_f_{:04d}".format(idx), force_init)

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

    def get_obj_scaling(self, obj_id):
        obj_scaling = getattr(self, "obj_scaling_{:04d}".format(obj_id))
        if obj_id in self.rigid_id_list:
            obj_scaling = obj_scaling + self.config['rigid_radius_add']
        elif obj_id in self.deformation_id_list:
            obj_scaling = obj_scaling + self.config['deformation_radius_add']
        elif obj_id in self.plastic_deformable_id_list:
            obj_scaling = obj_scaling + self.config['plastic_deformation_radius_add']
        elif obj_id in self.granular_id_list:
            obj_scaling = obj_scaling + self.config['granular_radius_add']
        elif obj_id in self.fluid_id_list:
            obj_scaling = obj_scaling + self.config['fluid_radius_add']
        elif obj_id in self.distance_id_list:
            obj_scaling = obj_scaling + self.config['distance_radius_add']
        else:
            raise NotImplementedError
        
        obj_scaling = obj_scaling * self.collide_radius_multipler[obj_id + 1]
        return obj_scaling

    def get_env_scaling(self):
        return self.env_scaling * self.collide_radius_multipler[0]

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

        ghost_min = obj_min - 5.0 * (obj_max - obj_min)
        ghost_max = obj_max + 5.0 * (obj_max - obj_min)

        ghost_min[1] = min(selected_pts[:, 1].min(), obj_min[1])
        ghost_max[1] = max(selected_pts[:, 1].min(), obj_min[1])
        self.ground_height = ghost_min[1]

        if x_num <= 0:
            print("no ghost particles added")
            return

        # for debug experiment
        # macaron debug
        # ghost_max = torch.Tensor([0.6, -0.40, 4.0]).to(self.device)
        # ghost_min = torch.Tensor([-0.6, -0.42, 1.0]).to(self.device)
        # x_num = 200
        # y_num = 3
        # z_num = 200

        # sand castle debug
        # ghost_max = torch.Tensor([0.6, -0.20, 4.0]).to(self.device)
        # ghost_min = torch.Tensor([-0.6, -0.22, 1.0]).to(self.device)
        # x_num = 200
        # y_num = 3
        # z_num = 200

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
        ghost_rot[:, 0] = 1.0  # Initialize as identity quaternion
        self.env_rot = torch.cat([self.env_rot, ghost_rot], dim=0)

        ghost_scaling = (
            selected_scaling.max(dim=0)[0]
            .unsqueeze(0)
            .repeat(ghost_particles.shape[0], 1)
        )
        self.env_scaling = torch.cat([self.env_scaling, ghost_scaling], dim=0)

        # self.env_pos = ghost_particles.to(self.env_pos.device)
        # self.env_rot = ghost_rot.to(self.env_rot.device)
        # self.env_scaling = ghost_scaling.to(self.env_scaling.device)
        print(f"Added {ghost_particles.shape[0]} ghost particles")

    def init_simulation_list(self):
        self.current_obj_pos = []
        self.current_obj_rot = []
        self.current_obj_v = []
        self.current_obj_w = []

        for obj_id in range(self.len_obj):
            num_particle = self.num_particle_rigid_body[obj_id]

            obj_pos = getattr(self, "obj_pos_{:04d}".format(obj_id)).clone()
            obj_rot = getattr(self, "obj_rot_{:04d}".format(obj_id)).clone()
            obj_v = torch.zeros(num_particle, 3)
            obj_w = torch.zeros(num_particle, 3)

            if obj_id in self.fluid_id_list:
                obj_v[:, 1] = 0.1

            self.current_obj_pos.append(obj_pos.to(self.device))
            self.current_obj_rot.append(obj_rot.to(self.device))
            self.current_obj_v.append(obj_v.to(self.device))
            self.current_obj_w.append(obj_w.to(self.device))

        self.predict_obj_pos = [None for _ in range(self.len_obj)]
        self.predict_obj_rot = [None for _ in range(self.len_obj)]

    def compute_obj_bbox(self, obj_pos, obj_radius):
        if self.bbox_type == "axis_aligned":
            return compute_axis_aligned_bbox(obj_pos, obj_radius)
        elif self.bbox_type == "oriented":
            return compute_oriented_bbox(obj_pos, obj_radius)

    def check_inside_bbox(self, pos, bbox):
        if self.bbox_type == "axis_aligned":
            return check_inside_axis_aligned_bbox(pos, bbox)
        elif self.bbox_type == "oriented":
            return check_inside_oriented_bbox(pos, bbox)

    def collision_force(self, dt, with_env=True, with_obj=True):
        # print("not using collision force for now, RETURN")
        return

    def get_obj_tmass(self, obj_id):
        # in FLEX re-scale the tmass in collision computation based on height
        obj_tmass = getattr(self, "obj_tmass_{:04d}".format(obj_id))
        invalid_mask = obj_tmass == 0
        obj_tmass = torch.where(invalid_mask, torch.ones_like(obj_tmass), obj_tmass) # avoid nan
        
        obj_pos = getattr(self, "obj_pos_{:04d}".format(obj_id)).clone()
        obj_tmass = 1 / ((1 / obj_tmass) * torch.exp(self.config["tmass_exp_scale"] * (-obj_pos[:, 1:2] + self.ground_height)))
        obj_tmass = torch.where(invalid_mask, torch.zeros_like(obj_tmass), obj_tmass)
        return obj_tmass
    
    def guess(self, dt, step_num):
        for obj_id in range(self.len_obj):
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

            # obj_f_collision = getattr(self, "obj_f_collision_{:04d}".format(obj_id))
            # if obj_f_collision.shape[0] == 1:
            #     obj_f_collision = obj_f_collision.repeat(num_particle, 1)

            gravity = self.gravity
            if obj_id in self.fluid_id_list:
                gravity = self.fparams.alpha * gravity
                try:
                    obj_f_fluid = getattr(self, "obj_f_fluid_{:04d}".format(obj_id))
                except:
                    obj_f_fluid = torch.zeros(num_particle, 3).to(self.device)
                obj_f = obj_f + obj_f_fluid
                gravity = gravity.unsqueeze(0).expand(num_particle, -1)
                # higher particle, lower buoyancy
                # buoyancy_scale = 1 - (curr_obj_pos[:, 1] - curr_obj_pos[:, 1].min()) / (curr_obj_pos[:, 1].max() - curr_obj_pos[:, 1].min())
                # gravity = gravity * buoyancy_scale.unsqueeze(-1)
            
            else:
                gravity = gravity.unsqueeze(0).expand(num_particle, -1)
            
            obj_v = (
                curr_obj_v
                + dt * gravity
                + dt * obj_f
                # + dt * obj_f_collision
            )
            obj_w = curr_obj_w

            obj_pos_e = position_update(curr_obj_pos, obj_v, dt, self.eps)
            obj_rot_e = rotation_update(curr_obj_rot, obj_w, dt, self.eps)
            obj_rot_e = obj_rot_e / obj_rot_e.norm(
                dim=-1, keepdim=True
            )  # normalize quaternion
            obj_tmass = self.get_obj_tmass(obj_id)
            obj_tmass_for_pos = obj_tmass.repeat(1, 3)
            obj_tmass_for_rot = obj_tmass.repeat(1, 4)
            obj_pos_e = torch.where(obj_tmass_for_pos == 0, curr_obj_pos, obj_pos_e)
            obj_rot_e = torch.where(obj_tmass_for_rot == 0, curr_obj_rot, obj_rot_e)

            self.current_obj_pos[obj_id] = curr_obj_pos
            self.current_obj_rot[obj_id] = curr_obj_rot
            self.predict_obj_pos[obj_id] = obj_pos_e
            self.predict_obj_rot[obj_id] = obj_rot_e
            self.current_obj_v[obj_id] = obj_v
            self.current_obj_w[obj_id] = obj_w

            self.visualize_frame_data[obj_id].update({
                'pos': self.current_obj_pos[obj_id],
                'guess_updates': self.predict_obj_pos[obj_id] - self.current_obj_pos[obj_id],
            })
            if obj_id in self.rigid_id_list:
                self.visualize_frame_data[obj_id].update({
                    'normals': getattr(self, f"obj_normals_{obj_id:04d}")
                })

    def solve_constraints(self, step_num, with_env=True, with_obj=True):
        self.solve_shape_constraints(step_num)
        for iid in range(self.simulation_iterations):
            self.solve_collision_constraints(
                step_num, with_env=with_env, with_obj=with_obj
            )
            self.solve_granular_constraints(step_num)
            self.solve_deformable_constraints(step_num)
            self.solve_plastic_deformable_constraints(step_num)
            self.solve_fluid_constraints(step_num)
            self.solve_shape_constraints(step_num)
            self.solve_distance_constraints(step_num)
    
    def solve_distance_constraints(self, step_num):
        for obj_id in range(self.len_obj):
            if obj_id in self.distance_id_list:
                stiffness_distance = torch.Tensor([1]).to(self.device) * self.config['stiffness_distance']
                obj_pos = self.predict_obj_pos[obj_id]  # [N, 3]
                obj_edges = getattr(self, f"obj_edges_{obj_id:04d}")  # [M, 2]
                obj_edge_lengths = getattr(self, f"obj_edge_lengths_{obj_id:04d}") # [M]
                obj_tmass = getattr(self, f"obj_tmass_{obj_id:04d}") # [N, 1]

                obj_pos_1 = obj_pos[obj_edges[:, 0]]
                obj_pos_2 = obj_pos[obj_edges[:, 1]]
                obj_tmass_1 = obj_tmass[obj_edges[:, 0]]
                obj_tmass_2 = obj_tmass[obj_edges[:, 1]]

                diff = obj_pos_1 - obj_pos_2
                dist = torch.norm(diff, dim=-1, keepdim=True)

                mag = dist - obj_edge_lengths.unsqueeze(-1)
                w_sum = obj_tmass_1 + obj_tmass_2
                w_sum = torch.where(w_sum == 0, torch.ones_like(w_sum), w_sum) # avoid nan
                scale = mag / w_sum
                dp = (scale / dist) * diff
                dp1 = -obj_tmass_1 * dp
                dp2 = obj_tmass_2 * dp

                delta_pos = torch.zeros_like(obj_pos)
                delta_pos_count = torch.zeros_like(obj_tmass)
                valid_count_1 = torch.where(dp1.sum(dim=-1, keepdim=True) != 0, torch.ones_like(obj_tmass_1), torch.zeros_like(obj_tmass_1))
                valid_count_2 = torch.where(dp2.sum(dim=-1, keepdim=True) != 0, torch.ones_like(obj_tmass_2), torch.zeros_like(obj_tmass_2))
                delta_pos.index_add_(0, obj_edges[:, 0], dp1)
                delta_pos_count.index_add_(0, obj_edges[:, 0], valid_count_1)
                delta_pos.index_add_(0, obj_edges[:, 1], dp2)
                delta_pos_count.index_add_(0, obj_edges[:, 1], valid_count_2)
                delta_pos_count = torch.where(delta_pos_count == 0, torch.ones_like(delta_pos_count), delta_pos_count)

                delta_pos = delta_pos / (delta_pos_count)
                delta_pos = delta_pos * stiffness_distance

                self.predict_obj_pos[obj_id] += delta_pos
    
    def solve_plastic_deformable_constraints(self, step_num, obj_id=None):
        stiffness_deform = torch.Tensor([1]).to(self.device) * self.config['stiffness_plastic_deform']
        for obj_id in range(self.len_obj):
            if obj_id not in self.plastic_deformable_id_list:
                continue
            num_particle = self.num_particle_rigid_body[obj_id]
            obj_pos_rest = getattr(self, "obj_pos_{:04d}".format(obj_id))
            obj_pos_pred = self.predict_obj_pos[obj_id]
            obj_mass = getattr(self, "obj_mass_{:04d}".format(obj_id))

            obj_center_pred = torch.sum(obj_pos_pred * obj_mass, dim=0) / torch.sum(
                obj_mass, dim=0
            )
            obj_center_rest = torch.sum(obj_pos_rest * obj_mass, dim=0) / torch.sum(
                obj_mass, dim=0
            )

            r_rest = obj_pos_rest - obj_center_rest
            r_pred = obj_pos_pred - obj_center_pred

            matrix_A = torch.einsum(
                "bi, bj -> bij", r_pred, r_rest
            )
            matrix_A = obj_mass.unsqueeze(-1) * matrix_A
            matrix_A = torch.sum(matrix_A, dim=0)

            R, S = polar_decomposition(matrix_A)
            pred_rotate = R.unsqueeze(0).repeat(num_particle, 1, 1) @ r_rest.unsqueeze(-1)
            pred_rotate_translate = pred_rotate.squeeze(-1) + obj_center_rest + (obj_center_pred - obj_center_rest)
            delta_pos = pred_rotate_translate - obj_pos_pred
            delta_pos_stiff = stiffness_deform * delta_pos
            self.predict_obj_pos[obj_id] = obj_pos_pred + delta_pos_stiff

            # check if locally deformed too much
            # rotated like a rigid body
            no_deform_template_pos = obj_pos_pred + delta_pos
            no_deform_template_com = torch.sum(no_deform_template_pos * obj_mass, dim=0) / torch.sum(obj_mass, dim=0)
            no_deform_template_r = no_deform_template_pos - no_deform_template_com

            predict_pos = self.predict_obj_pos[obj_id]
            predict_com = torch.sum(predict_pos * obj_mass, dim=0) / torch.sum(obj_mass, dim=0)
            predict_r = predict_pos - predict_com
            r_deform = predict_r - no_deform_template_r
            r_deform_length = torch.norm(r_deform, dim=-1, keepdim=True)
            r_deform_mask = r_deform_length >= self.plastic_deformation_eps
            r_deform_mask = r_deform_mask.squeeze(-1)

            reset_template_pos = no_deform_template_pos.clone()
            reset_template_pos[r_deform_mask] = predict_pos[r_deform_mask]
            setattr(self, f"obj_pos_{obj_id:04d}", reset_template_pos)

            if 'plastic_deformation_updates' not in self.visualize_frame_data[obj_id].keys():
                self.visualize_frame_data[obj_id].update({
                    'plastic_deformation_updates': delta_pos_stiff
                })
            else:
                self.visualize_frame_data[obj_id]['plastic_deformation_updates'] += delta_pos_stiff
    
    def solve_deformable_constraints(self, step_num, obj_id=None):
        stiffness_deform = torch.Tensor([1]).to(self.device) * self.stiffness_deform
        for obj_id in range(self.len_obj):
            if obj_id not in self.deformation_id_list:
                continue
            num_particle = self.num_particle_rigid_body[obj_id]
            obj_pos_rest = getattr(self, "obj_pos_{:04d}".format(obj_id))
            obj_pos_pred = self.predict_obj_pos[obj_id]
            obj_mass = getattr(self, "obj_mass_{:04d}".format(obj_id))

            obj_center_pred = torch.sum(obj_pos_pred * obj_mass, dim=0) / torch.sum(
                obj_mass, dim=0
            )
            obj_center_rest = torch.sum(obj_pos_rest * obj_mass, dim=0) / torch.sum(
                obj_mass, dim=0
            )

            r_rest = obj_pos_rest - obj_center_rest
            r_pred = obj_pos_pred - obj_center_pred

            matrix_A = torch.einsum(
                "bi, bj -> bij", r_pred, r_rest
            )
            matrix_A = obj_mass.unsqueeze(-1) * matrix_A
            matrix_A = torch.sum(matrix_A, dim=0)

            R, S = polar_decomposition(matrix_A)
            pred_rotate = R.unsqueeze(0).repeat(num_particle, 1, 1) @ r_rest.unsqueeze(-1)
            pred_rotate_translate = pred_rotate.squeeze(-1) + obj_center_rest + (obj_center_pred - obj_center_rest)
            delta_pos = pred_rotate_translate - obj_pos_pred
            delta_pos_stiff = stiffness_deform * delta_pos
            self.predict_obj_pos[obj_id] = obj_pos_pred + delta_pos_stiff

            if 'deformation_updates' not in self.visualize_frame_data[obj_id].keys():
                self.visualize_frame_data[obj_id].update({
                    'deformation_updates': delta_pos_stiff
                })
            else:
                self.visualize_frame_data[obj_id]['deformation_updates'] += delta_pos_stiff
    
    def solve_shape_constraints(self, step_num):
        stiffness = torch.Tensor([1]).to(self.device)
        for obj_id in range(self.len_obj):
            if obj_id not in self.rigid_id_list:
                continue
            num_particle = self.num_particle_rigid_body[obj_id]
            # obj_pos_rest = self.current_obj_pos[obj_id]
            obj_pos_rest = getattr(self, "obj_pos_{:04d}".format(obj_id))
            obj_pos_pred = self.predict_obj_pos[obj_id]
            obj_mass = getattr(self, "obj_mass_{:04d}".format(obj_id))
            obj_tmass = getattr(self, "obj_tmass_{:04d}".format(obj_id))
            # [3]
            obj_center_pred = torch.sum(obj_pos_pred * obj_mass, dim=0) / torch.sum(
                obj_mass, dim=0
            )
            obj_center_rest = torch.sum(obj_pos_rest * obj_mass, dim=0) / torch.sum(
                obj_mass, dim=0
            )

            r_rest = obj_pos_rest - obj_center_rest
            matrix_A = torch.einsum(
                "bi, bj -> bij", obj_pos_pred - obj_center_pred, r_rest
            )
            matrix_A = obj_mass.unsqueeze(-1) * matrix_A
            matrix_A = torch.sum(matrix_A, dim=0)
            # matrix_A = matrix_A / torch.sum(obj_mass)

            R, S = polar_decomposition(matrix_A)

            pred_rotate = R.unsqueeze(0).repeat(num_particle, 1, 1) @ r_rest.unsqueeze(-1)
            pred_rotate_translate = pred_rotate.squeeze(-1) + obj_center_pred
            delta_pos = pred_rotate_translate - obj_pos_pred
            delta_pos_stiff = stiffness * delta_pos
            self.predict_obj_pos[obj_id] = obj_pos_pred + delta_pos_stiff

            obj_normals = getattr(self, f"obj_normals_{obj_id:04d}")
            obj_normals_rotate = R.unsqueeze(0).repeat(num_particle, 1, 1) @ obj_normals.unsqueeze(-1)
            obj_normals_rotate = obj_normals_rotate.squeeze(-1)
            obj_normals_rotate = obj_normals_rotate / (torch.norm(obj_normals_rotate, dim=1, keepdim=True) + 1e-10)
            setattr(self, f"obj_normals_{obj_id:04d}", obj_normals_rotate)

            if 'shape_matching_updates' not in self.visualize_frame_data[obj_id].keys():
                self.visualize_frame_data[obj_id].update({
                    'shape_matching_updates': delta_pos_stiff
                })
            else:
                self.visualize_frame_data[obj_id]['shape_matching_updates'] += delta_pos_stiff

    def collision_with_normals(
        self,
        obj_pos_1,
        obj_pos_2,
        obj_id_1,
        obj_id_2,
        obj_radius_1,
        obj_radius_2,
        collision_ids
    ):
        '''
        pos and radius are computed after knn
        with shape [M, N, 3] and [M, N, 1]
        pos_1 are the source, from M
        pos_2 are the target, from N
        if id is -1 then means env
        '''
        if True:
            #previous collision based on position connection
            x12 = obj_pos_2 - obj_pos_1
            length = torch.norm(x12, dim=-1, keepdim=True)
            normal = x12 / length
            dist = obj_radius_1 + obj_radius_2 - length

            return normal, dist
        
        else:

            M, N = collision_ids.shape[0], collision_ids.shape[1]

            if obj_id_1 not in self.rigid_id_list and obj_id_2 not in self.rigid_id_list:
                x12 = obj_pos_2 - obj_pos_1
                length = torch.norm(x12, dim=-1, keepdim=True)
                normal = x12 / length
                dist = obj_radius_1 + obj_radius_2 - length
            
            elif obj_id_1 in self.rigid_id_list and obj_id_2 in self.rigid_id_list:
                normals_1 = getattr(self, f"obj_normals_{obj_id_1:04d}")
                normals_2 = getattr(self, f"obj_normals_{obj_id_2:04d}")

                normals_1 = normals_1.unsqueeze(1).repeat(1, N, 1)
                normals_2 = normals_2[collision_ids]

                normals_combine = normals_1.clone()
                r2_larger = obj_radius_2 > obj_radius_1
                normals_combine[r2_larger.repeat(1, 1, 3)] = -1 * normals_2[r2_larger.repeat(1, 1, 3)]
                normals_combine = normals_combine / (torch.norm(normals_combine, dim=2, keepdim=True) + 1e-10)

                x12 = obj_pos_2 - obj_pos_1
                length = torch.norm(x12, dim=-1, keepdim=True)
                normal = x12 / length
                dist = obj_radius_1 + obj_radius_2 - length

                dp = torch.sum(x12 * normals_combine, dim=-1, keepdim=True)
                dp_mask = dp < 0
                normal[dp_mask.repeat(1, 1, 3)] = (normal - 2 * dp * normals_combine)[dp_mask.repeat(1, 1, 3)]
            
            elif obj_id_1 in self.rigid_id_list and obj_id_2 not in self.rigid_id_list:
                normals_1 = getattr(self, f"obj_normals_{obj_id_1:04d}")
                normals_1 = normals_1.unsqueeze(1).repeat(1, N, 1)
                normals_combine = normals_1

                x12 = obj_pos_2 - obj_pos_1
                length = torch.norm(x12, dim=-1, keepdim=True)
                normal = x12 / length
                dist = obj_radius_1 + obj_radius_2 - length

                dp = torch.sum(x12 * normals_combine, dim=-1, keepdim=True)
                dp_mask = dp < 0
                normal[dp_mask.repeat(1, 1, 3)] = (normal - 2 * dp * normals_combine)[dp_mask.repeat(1, 1, 3)]
            
            elif obj_id_1 not in self.rigid_id_list and obj_id_2 in self.rigid_id_list:
                normals_2 = getattr(self, f"obj_normals_{obj_id_2:04d}")
                normals_2 = normals_2[collision_ids]
                normals_combine = -1 * normals_2

                x12 = obj_pos_2 - obj_pos_1
                length = torch.norm(x12, dim=-1, keepdim=True)
                normal = x12 / length
                dist = obj_radius_1 + obj_radius_2 - length

                dp = torch.sum(x12 * normals_combine, dim=-1, keepdim=True)
                dp_mask = dp < 0
                normal[dp_mask.repeat(1, 1, 3)] = (normal - 2 * dp * normals_combine)[dp_mask.repeat(1, 1, 3)]

            return normal, dist
    
    def solve_granular_constraints(self, step_num):
        for obj_id in range(self.len_obj):
            if obj_id not in self.granular_id_list:
                continue

            s_fric = self.friction_s[obj_id + 1]
            k_fric = self.friction_k[obj_id + 1]

            obj_pos = self.predict_obj_pos[obj_id]
            obj_scaling = self.get_obj_scaling(obj_id)
            obj_radius = self.config["granular_radius_scale"] * torch.max(obj_scaling, dim=-1, keepdim=True)[0]
            obj_tmass = getattr(self, "obj_tmass_{:04d}".format(obj_id))
            obj_pos_start = self.current_obj_pos[obj_id]
            num_particle = obj_pos.shape[0]

            _, collision_ids, _ = knn_points(
                obj_pos.unsqueeze(0),
                obj_pos.unsqueeze(0),
                K=self.collision_check_pts_num + 1,
                return_sorted=True,
            )
            collision_ids = collision_ids[0]
            collision_ids = collision_ids[:, 1:]  # [M, N=K], remove each point itself

            # similar to collision but within one object
            M, N = collision_ids.shape[0], collision_ids.shape[1]
            obj_pos_src = obj_pos.unsqueeze(1).repeat(1, N, 1)
            obj_radius_src = obj_radius.unsqueeze(1).repeat(1, N, 1)
            obj_tmass_src = obj_tmass.unsqueeze(1).repeat(1, N, 1)
            obj_pos_start_src = obj_pos_start.unsqueeze(1).repeat(1, N, 1)

            obj_pos_trg = obj_pos[collision_ids]
            obj_radius_trg = obj_radius[collision_ids]
            obj_tmass_trg = obj_tmass[collision_ids]
            obj_pos_start_trg = obj_pos_start[collision_ids]
            r1r2 = obj_radius_src + obj_radius_trg

            x12 = obj_pos_trg - obj_pos_src
            length = torch.norm(x12, dim=-1, keepdim=True)  # [M, N, 1]
            normal = x12 / length  # [M, N, 3]
            dist = r1r2 - length  # [M, N, 1]

            collision_flag = dist > self.collision_eps
            collision_flag = collision_flag.float()  # [M, N, 1]

            w_sum = obj_tmass_src + obj_tmass_trg
            w_sum = torch.where(w_sum == 0, torch.ones_like(w_sum), w_sum)
            dp = (1.0 / w_sum) * dist * normal

            dp_obj_src = -obj_tmass_src * dp
            dp_obj_trg = obj_tmass_trg * dp
            dp_obj_src = (
                dp_obj_src * collision_flag
            )  # zero-out the updates where there is no collision
            dp_obj_src = torch.sum(dp_obj_src, dim=1)  # [M, 3]

            dp_obj_trg = dp_obj_trg * collision_flag
            dp_obj_count_from_src = collision_flag.sum(dim=1)  # [M, 1]

            dp_obj_count_from_trg = torch.zeros(num_particle, device=self.device)
            # Flatten collision_ids and flags to 1D tensors
            valid_collision_ids = collision_ids[
                collision_flag.squeeze(-1) > 0
            ]  # Only keep ids where flag is 1
            # Use scatter_add_ to count occurrences
            dp_obj_count_from_trg.scatter_add_(
                0,
                valid_collision_ids,
                torch.ones_like(valid_collision_ids, dtype=torch.float),
            )
            dp_obj_count_from_trg = dp_obj_count_from_trg.unsqueeze(-1)

            # Create a zero tensor for accumulating updates for other object's particles
            dp_obj_from_trg = torch.zeros_like(obj_pos)  # [num_other_obj_particles, 3]
            # Flatten dp_other_obj to match the flattened collision_ids
            dp_obj_trg_flat = dp_obj_trg.reshape(-1, 3)  # [(M*N), 3]
            collision_ids_flat = collision_ids.reshape(-1)  # [(M*N)]
            # Use scatter_add_ to sum updates for each particle index
            dp_obj_from_trg.scatter_add_(
                0,
                collision_ids_flat.unsqueeze(-1).repeat(1, 3),
                dp_obj_trg_flat,
            )

            dp_obj = dp_obj_src + dp_obj_from_trg
            dp_obj_count = dp_obj_count_from_src + dp_obj_count_from_trg
            valid_dp_obj_count = torch.where(
                dp_obj_count > 0, dp_obj_count, torch.ones_like(dp_obj_count)
            )
            dp_obj = dp_obj / valid_dp_obj_count

            # friction
            dpf = (obj_pos_src - obj_pos_start_src) - (obj_pos_trg - obj_pos_start_trg)
            dpt = dpf - torch.sum(dpf * normal, dim=-1, keepdim=True) * normal
            l_dpt = torch.norm(dpt, dim=-1, keepdim=True)

            friction_flag = collision_flag.bool()
            l_dpt[~friction_flag] = 1.0  # avoid division by zero

            friction_flag = friction_flag.float()
            friction_flag = friction_flag * collision_flag

            s_mask = l_dpt < s_fric * dist  # [M, N, 1]
            s_mask = s_mask.repeat(1, 1, 3)

            delta = k_fric * dist / l_dpt
            delta = torch.where(delta < 1.0, delta, torch.ones_like(delta))
            delta = dpt * delta

            obj_friction_updates_from_src = torch.zeros_like(obj_pos_src)
            obj_friction_updates_from_src_s = -dpt * obj_tmass_src / w_sum
            obj_friction_updates_from_src_k = -delta * obj_tmass_src / w_sum
            obj_friction_updates_from_src[s_mask] = obj_friction_updates_from_src_s[
                s_mask
            ]
            obj_friction_updates_from_src[~s_mask] = obj_friction_updates_from_src_k[
                ~s_mask
            ]
            obj_friction_updates_from_src = (
                obj_friction_updates_from_src * friction_flag
            )  # [M, N, 3]
            friction_obj_counts_from_src = friction_flag.sum(dim=1)
            friction_obj_updates_from_src = torch.sum(
                obj_friction_updates_from_src, dim=1
            )

            obj_friction_updates_from_trg = torch.zeros_like(obj_pos_trg)
            obj_friction_updates_from_trg_s = dpt * obj_tmass_trg / w_sum
            obj_friction_updates_from_trg_k = delta * obj_tmass_trg / w_sum
            obj_friction_updates_from_trg[s_mask] = obj_friction_updates_from_trg_s[
                s_mask
            ]
            obj_friction_updates_from_trg[~s_mask] = obj_friction_updates_from_trg_k[
                ~s_mask
            ]
            obj_friction_updates_from_trg = (
                obj_friction_updates_from_trg * friction_flag
            )  # [M, N, 3]

            # Flatten collision_ids and flags to 1D tensors
            valid_collision_ids = collision_ids[
                friction_flag.squeeze(-1) > 0
            ]  # Only keep ids where flag is 1
            # Create a zero tensor with size of other object's particles
            friction_obj_counts_from_trg = torch.zeros(num_particle, device=self.device)
            # Use scatter_add_ to count occurrences
            friction_obj_counts_from_trg.scatter_add_(
                0,
                valid_collision_ids,
                torch.ones_like(valid_collision_ids, dtype=torch.float),
            )
            friction_obj_counts_from_trg = friction_obj_counts_from_trg.unsqueeze(-1)

            # Create a zero tensor for accumulating friction updates for other object
            friction_obj_updates_from_trg = torch.zeros_like(obj_pos)

            # Flatten the updates and collision ids where friction_flag is true
            valid_updates = obj_friction_updates_from_trg[friction_flag.squeeze(-1) > 0]
            valid_ids = collision_ids[friction_flag.squeeze(-1) > 0]

            # Use scatter_add_ to accumulate updates for each particle
            friction_obj_updates_from_trg.scatter_add_(
                0, valid_ids.unsqueeze(-1).repeat(1, 3), valid_updates
            )
            friction_obj = friction_obj_updates_from_src + friction_obj_updates_from_trg
            friction_obj_count = (
                friction_obj_counts_from_src + friction_obj_counts_from_trg
            )
            valid_friction_obj_count = torch.where(
                friction_obj_count > 0,
                friction_obj_count,
                torch.ones_like(friction_obj_count),
            )
            friction_obj = friction_obj / valid_friction_obj_count

            self.predict_obj_pos[obj_id] = obj_pos + dp_obj + friction_obj

            if 'granular_updates' not in self.visualize_frame_data[obj_id].keys():
                self.visualize_frame_data[obj_id].update({
                    'granular_updates': dp_obj
                })
            else:
                self.visualize_frame_data[obj_id]['granular_updates'] += dp_obj
            
            if 'granular_friction_updates' not in self.visualize_frame_data[obj_id].keys():
                self.visualize_frame_data[obj_id].update({
                    'granular_friction_updates': friction_obj
                })
            else:
                self.visualize_frame_data[obj_id]['granular_friction_updates'] += friction_obj


    def solve_collision_constraints(self, step_num, with_env=True, with_obj=True):
        stiffness = self.stiffness_collision
        stiffness_friction = self.stiffness_collision_friction

        env_pos = self.env_pos
        env_scaling = self.get_env_scaling()
        env_radius = torch.max(env_scaling, dim=-1, keepdim=True)[0]
        env_mass = self.env_mass
        env_tmass = self.env_tmass

        obj_collision_updates = {}
        obj_collision_counts = {}
        obj_collision_infos = {}
        obj_friction_updates_dict = {}
        obj_friction_counts_dict = {}

        obj_friction_dpf = {}
        obj_friction_dpt = {}

        for obj_id in range(self.len_obj):
            num_particle = self.num_particle_rigid_body[obj_id]
            obj_collision_updates[obj_id] = torch.zeros(num_particle, 3).to(self.device)
            obj_collision_counts[obj_id] = torch.zeros(num_particle, 1).to(self.device)
            obj_friction_updates_dict[obj_id] = torch.zeros(num_particle, 3).to(
                self.device
            )
            obj_friction_counts_dict[obj_id] = torch.zeros(num_particle, 1).to(
                self.device
            )
            obj_friction_dpf[obj_id] = torch.zeros(num_particle, 3).to(self.device)
            obj_friction_dpt[obj_id] = torch.zeros(num_particle, 3).to(self.device)
            obj_collision_infos[obj_id] = {}

        for obj_id in range(self.len_obj):
            num_particle = self.num_particle_rigid_body[obj_id]
            obj_pos = self.predict_obj_pos[obj_id]
            obj_scaling = self.get_obj_scaling(obj_id)
            obj_radius = torch.max(obj_scaling, dim=-1, keepdim=True)[0]  # [M, 1]
            obj_mass = getattr(self, "obj_mass_{:04d}".format(obj_id))
            obj_tmass = self.get_obj_tmass(obj_id)

            obj_bbox = self.compute_obj_bbox(obj_pos, obj_radius)

            """
            1. first collision with the environment
            """
            env_mask = self.check_inside_bbox(env_pos, obj_bbox)
            if with_env and env_mask.sum() > 0:
                # collision_dists_square, collision_ids, _ = self.spatial_hash.query(obj_pos)  # [M, N=topk]
                if env_mask.sum() <= self.collision_check_pts_num:
                    collision_ids = torch.nonzero(env_mask, as_tuple=False).squeeze(-1)
                    collision_ids = collision_ids.unsqueeze(0).repeat(
                        num_particle, 1
                    )  # [M, N] here the index are in original env_pos

                    env_pos_valid = env_pos
                    env_radius_valid = env_radius
                    env_tmass_valid = env_tmass

                else:
                    env_pos_valid = env_pos[env_mask]
                    env_radius_valid = env_radius[env_mask]
                    env_tmass_valid = env_tmass[env_mask]
                    _, collision_ids, _ = knn_points(
                        obj_pos.unsqueeze(0),
                        env_pos_valid.unsqueeze(0),
                        K=self.collision_check_pts_num,
                    )
                    # _, collision_ids = self.knn(env_pos_valid.unsqueeze(0), obj_pos.unsqueeze(0))
                    collision_ids = collision_ids[
                        0
                    ]  # [M, N] here the index are in env_pos_valid

                M, N = collision_ids.shape[0], collision_ids.shape[1]

                # [M, N, 3 or 1]
                collision_env_pos = env_pos_valid[collision_ids]
                collision_env_radius = env_radius_valid[collision_ids]
                collision_env_tmass = env_tmass_valid[collision_ids]

                collision_obj_pos = obj_pos.unsqueeze(1).repeat(1, N, 1)
                collision_obj_radius = obj_radius.unsqueeze(1).repeat(1, N, 1)
                collision_obj_tmass = obj_tmass.unsqueeze(1).repeat(1, N, 1)

                # r1r2 = collision_obj_radius + collision_env_radius

                # # x12 from object to environment
                # x12 = collision_env_pos - collision_obj_pos
                # length = torch.norm(x12, dim=-1, keepdim=True)  # [M, N, 1]
                # normal = x12 / length  # [M, N, 3]
                # dist = r1r2 - length  # [M, N, 1]

                normal, dist = self.collision_with_normals(
                    collision_obj_pos,
                    collision_env_pos,
                    obj_id,
                    -1,
                    collision_obj_radius,
                    collision_env_radius,
                    collision_ids
                )

                collision_flag = dist > self.collision_eps
                collision_flag = collision_flag.float()  # [M, N, 1]

                w_sum = collision_obj_tmass + collision_env_tmass
                w_sum = torch.where(w_sum == 0, torch.ones_like(w_sum), w_sum)
                dp = (1.0 / w_sum) * dist * normal
                # for object and environment, we only care about the object position updates as the environment is static
                # also environment has 0 tmass so computing would be the same
                dp_obj = -collision_obj_tmass * dp
                dp_obj = (
                    dp_obj * collision_flag
                )  # zero-out the updates where there is no collision
                dp_obj_count = collision_flag.sum(dim=1)  # [M, 1]
                dp_obj = torch.sum(dp_obj, dim=1)  # [M, 3]

                obj_collision_updates[obj_id] += dp_obj
                obj_collision_counts[obj_id] += dp_obj_count

                obj_collision_infos[obj_id].update(
                    {"with_env": [collision_ids, collision_flag, normal, dist, w_sum]}
                )

            """
            2. second collision with other objects
            """
            if with_obj:
                for other_obj_id in range(self.len_obj):
                    if other_obj_id == obj_id:
                        continue

                    if obj_id not in self.fluid_id_list and other_obj_id in self.fluid_id_list:
                        # don't consider fluid to solid collision for now
                        continue

                    other_obj_pos = self.predict_obj_pos[other_obj_id]
                    other_obj_scaling = self.get_obj_scaling(other_obj_id)
                    other_obj_radius = torch.max(
                        other_obj_scaling, dim=-1, keepdim=True
                    )[0]
                    other_obj_mass = getattr(
                        self, "obj_mass_{:04d}".format(other_obj_id)
                    )
                    other_obj_tmass = self.get_obj_tmass(other_obj_id)
                    other_obj_spatial_hash = getattr(
                        self, "obj_spatial_hash_{:04d}".format(other_obj_id)
                    )

                    other_obj_mask = self.check_inside_bbox(other_obj_pos, obj_bbox)
                    if other_obj_mask.sum() == 0:
                        continue

                    elif other_obj_mask.sum() <= self.collision_check_pts_num:
                        collision_ids = torch.nonzero(
                            other_obj_mask, as_tuple=False
                        ).squeeze(-1)
                        collision_ids = collision_ids.unsqueeze(0).repeat(
                            num_particle, 1
                        )  # [M, N] here the index are in original other_obj_pos

                        other_obj_pos_valid = other_obj_pos
                        other_obj_radius_valid = other_obj_radius
                        other_obj_tmass_valid = other_obj_tmass
                        with_mask = False

                    else:
                        other_obj_pos_valid = other_obj_pos[other_obj_mask]
                        other_obj_radius_valid = other_obj_radius[other_obj_mask]
                        other_obj_tmass_valid = other_obj_tmass[other_obj_mask]

                        _, collision_ids, _ = knn_points(
                            obj_pos.unsqueeze(0),
                            other_obj_pos_valid.unsqueeze(0),
                            K=self.collision_check_pts_num,
                        )
                        # _, collision_ids = self.knn(other_obj_pos_valid.unsqueeze(0), obj_pos.unsqueeze(0))
                        collision_ids = collision_ids[
                            0
                        ]  # [M, N] here the index are in other_obj_pos_valid
                        with_mask = True

                    M, N = collision_ids.shape[0], collision_ids.shape[1]

                    # [M, N, 3 or 1]
                    collision_other_obj_pos = other_obj_pos_valid[collision_ids]
                    collision_other_obj_radius = other_obj_radius_valid[collision_ids]
                    collision_other_obj_tmass = other_obj_tmass_valid[collision_ids]

                    collision_obj_pos = obj_pos.unsqueeze(1).repeat(1, N, 1)
                    collision_obj_radius = obj_radius.unsqueeze(1).repeat(1, N, 1)
                    collision_obj_tmass = obj_tmass.unsqueeze(1).repeat(1, N, 1)

                    # r1r2 = collision_obj_radius + collision_other_obj_radius
                    # # x12 from object to the other object
                    # x12 = collision_other_obj_pos - collision_obj_pos
                    # length = torch.norm(x12, dim=-1, keepdim=True)  # [M, N, 1]
                    # normal = x12 / length  # [M, N, 3]
                    # dist = r1r2 - length  # [M, N, 1]

                    normal, dist = self.collision_with_normals(
                        collision_obj_pos,
                        collision_other_obj_pos,
                        obj_id,
                        other_obj_id,
                        collision_obj_radius,
                        collision_other_obj_radius,
                        collision_ids
                    )

                    collision_flag = dist > self.collision_eps
                    collision_flag = collision_flag.float()  # [M, N, 1]

                    w_sum = collision_obj_tmass + collision_other_obj_tmass
                    dp = (1.0 / w_sum) * dist * normal

                    dp_obj = -collision_obj_tmass * dp
                    dp_other_obj = collision_other_obj_tmass * dp
                    dp_obj = (
                        dp_obj * collision_flag
                    )  # zero-out the updates where there is no collision
                    dp_obj = torch.sum(dp_obj, dim=1)

                    dp_other_obj = dp_other_obj * collision_flag
                    dp_obj_count = collision_flag.sum(dim=1)  # [M, 1]

                    # Flatten collision_ids and flags to 1D tensors
                    valid_collision_ids = collision_ids[
                        collision_flag.squeeze(-1) > 0
                    ]  # Only keep ids where flag is 1

                    # Create a zero tensor with size of other object's particles
                    dp_other_obj_counts = torch.zeros(
                        other_obj_pos_valid.shape[0], device=self.device
                    )

                    # Use scatter_add_ to count occurrences
                    dp_other_obj_counts.scatter_add_(
                        0,
                        valid_collision_ids,
                        torch.ones_like(valid_collision_ids, dtype=torch.float),
                    )
                    dp_other_obj_counts = dp_other_obj_counts.unsqueeze(-1)

                    # Create a zero tensor for accumulating updates for other object's particles
                    dp_other_obj_sum = torch.zeros_like(
                        other_obj_pos_valid
                    )  # [num_other_obj_particles, 3]
                    # Flatten dp_other_obj to match the flattened collision_ids
                    dp_other_obj_flat = dp_other_obj.reshape(-1, 3)  # [(M*N), 3]
                    collision_ids_flat = collision_ids.reshape(-1)  # [(M*N)]
                    # Use scatter_add_ to sum updates for each particle index
                    dp_other_obj_sum.scatter_add_(
                        0,
                        collision_ids_flat.unsqueeze(-1).repeat(1, 3),
                        dp_other_obj_flat,
                    )

                    # Replace dp_other_obj with the summed updates
                    if not with_mask:
                        dp_other_obj = dp_other_obj_sum
                    else:
                        dp_other_obj = torch.zeros_like(other_obj_pos)
                        dp_other_obj[other_obj_mask] = dp_other_obj_sum
                        dp_other_obj_counts_all = torch.zeros(
                            other_obj_pos.shape[0], device=self.device
                        )
                        dp_other_obj_counts_all[other_obj_mask] = (
                            dp_other_obj_counts.squeeze(-1)
                        )
                        dp_other_obj_counts = dp_other_obj_counts_all.unsqueeze(-1)

                    obj_collision_updates[obj_id] += dp_obj
                    obj_collision_updates[other_obj_id] += dp_other_obj

                    obj_collision_counts[obj_id] += dp_obj_count
                    obj_collision_counts[other_obj_id] += dp_other_obj_counts

                    obj_collision_infos[obj_id].update(
                        {
                            f"with_obj_{other_obj_id}": [
                                collision_ids,
                                collision_flag,
                                normal,
                                dist,
                                w_sum,
                                other_obj_mask,
                                with_mask,
                            ]
                        }
                    )

        # finish loop-over all objects
        for obj_id in range(self.len_obj):
            collision_counts = obj_collision_counts[obj_id]
            valid_collision_counts = torch.where(
                collision_counts > 0,
                collision_counts,
                torch.ones_like(collision_counts),
            )
            collision_updates = obj_collision_updates[obj_id] / valid_collision_counts
            self.predict_obj_pos[obj_id] = (
                self.predict_obj_pos[obj_id] + collision_updates * stiffness
            )

            if 'collision_updates' not in self.visualize_frame_data[obj_id].keys():
                self.visualize_frame_data[obj_id].update({
                    'collision_updates': collision_updates * stiffness
                })
            else:
                self.visualize_frame_data[obj_id]['collision_updates'] += collision_updates * stiffness

        # the friction part
        # loop again, but use previously saved variables to speed up
        for obj_id in range(self.len_obj):
            obj_pos = self.predict_obj_pos[obj_id]  # updated position
            obj_pos_start = self.current_obj_pos[obj_id]
            obj_tmass = self.get_obj_tmass(obj_id)

            if with_env and "with_env" in obj_collision_infos[obj_id].keys():
                s_fric = np.sqrt(self.friction_s[obj_id + 1] * self.friction_s[0])
                k_fric = np.sqrt(self.friction_k[obj_id + 1] * self.friction_k[0])
                collision_ids, collision_flag, collision_normal, dist, w_sum = (
                    obj_collision_infos[obj_id]["with_env"]
                )
                M, N = collision_ids.shape[0], collision_ids.shape[1]
                collision_obj_pos = obj_pos.unsqueeze(1).repeat(1, N, 1)
                collision_obj_pos_start = obj_pos_start.unsqueeze(1).repeat(1, N, 1)
                collision_obj_tmass = obj_tmass.unsqueeze(1).repeat(1, N, 1)

                dpf = (
                    collision_obj_pos - collision_obj_pos_start
                )  # the environment is static
                dpt = (
                    dpf
                    - torch.sum(dpf * collision_normal, dim=-1, keepdim=True)
                    * collision_normal
                )
                l_dpt = torch.norm(dpt, dim=-1, keepdim=True)

                # friction_flag = l_dpt > self.friction_eps  # [M, N, 1]
                friction_flag = collision_flag.bool()
                l_dpt[~friction_flag] = 1.0  # avoid division by zero

                friction_flag = friction_flag.float()
                friction_flag = friction_flag * collision_flag

                s_mask = l_dpt < s_fric * dist  # [M, N, 1]
                s_mask = s_mask.repeat(1, 1, 3)
                obj_friction_updates = torch.zeros_like(collision_obj_pos)
                obj_friction_updates_s = -dpt * collision_obj_tmass / w_sum
                delta = k_fric * dist / l_dpt
                delta = torch.where(delta < 1.0, delta, torch.ones_like(delta))
                delta = dpt * delta
                obj_friction_updates_k = -delta * collision_obj_tmass / w_sum
                obj_friction_updates[s_mask] = obj_friction_updates_s[s_mask]
                obj_friction_updates[~s_mask] = obj_friction_updates_k[~s_mask]

                obj_friction_counts_dict[obj_id] += friction_flag.sum(dim=1)
                obj_friction_updates_dict[obj_id] += torch.sum(
                    obj_friction_updates * friction_flag, dim=1
                )

                obj_friction_dpf[obj_id] += torch.sum(dpf * friction_flag, dim=1)
                obj_friction_dpt[obj_id] += torch.sum(dpt * friction_flag, dim=1)

            if with_obj:
                for other_obj_id in range(self.len_obj):
                    if other_obj_id == obj_id:
                        continue

                    if obj_id not in self.fluid_id_list and other_obj_id in self.fluid_id_list:
                        # don't consider fluid to solid collision for now
                        continue

                    s_fric = np.sqrt(
                        self.friction_s[obj_id + 1] * self.friction_s[other_obj_id + 1]
                    )
                    k_fric = np.sqrt(
                        self.friction_k[obj_id + 1] * self.friction_k[other_obj_id + 1]
                    )

                    other_obj_pos = self.predict_obj_pos[other_obj_id]
                    other_obj_pos_start = self.current_obj_pos[other_obj_id]
                    other_obj_tmass = self.get_obj_tmass(other_obj_id)

                    if (
                        f"with_obj_{other_obj_id}"
                        not in obj_collision_infos[obj_id].keys()
                    ):
                        continue

                    (
                        collision_ids,
                        collision_flag,
                        collision_normal,
                        dist,
                        w_sum,
                        other_obj_mask,
                        with_mask,
                    ) = obj_collision_infos[obj_id][f"with_obj_{other_obj_id}"]
                    if not with_mask:
                        other_obj_pos_valid = other_obj_pos
                        other_obj_tmass_valid = other_obj_tmass
                        other_obj_pos_start_valid = other_obj_pos_start

                    else:
                        other_obj_pos_valid = other_obj_pos[other_obj_mask]
                        other_obj_tmass_valid = other_obj_tmass[other_obj_mask]
                        other_obj_pos_start_valid = other_obj_pos_start[other_obj_mask]

                    M, N = collision_ids.shape[0], collision_ids.shape[1]
                    collision_obj_pos = obj_pos.unsqueeze(1).repeat(1, N, 1)
                    collision_obj_pos_start = obj_pos_start.unsqueeze(1).repeat(1, N, 1)
                    collision_obj_tmass = obj_tmass.unsqueeze(1).repeat(1, N, 1)

                    collision_other_obj_pos = other_obj_pos_valid[collision_ids]
                    collision_other_obj_pos_start = other_obj_pos_start_valid[
                        collision_ids
                    ]
                    collision_other_obj_tmass = other_obj_tmass_valid[collision_ids]

                    dpf = (collision_obj_pos - collision_obj_pos_start) - (
                        collision_other_obj_pos - collision_other_obj_pos_start
                    )
                    dpt = (
                        dpf
                        - torch.sum(dpf * collision_normal, dim=-1, keepdim=True)
                        * collision_normal
                    )
                    l_dpt = torch.norm(dpt, dim=-1, keepdim=True)

                    # friction_flag = l_dpt > self.friction_eps  # [M, N, 1]
                    friction_flag = collision_flag.bool()
                    l_dpt[~friction_flag] = 1.0  # avoid division by zero

                    friction_flag = friction_flag.float()
                    friction_flag = friction_flag * collision_flag

                    s_mask = l_dpt < s_fric * dist  # [M, N, 1]
                    s_mask = s_mask.repeat(1, 1, 3)

                    obj_friction_updates = torch.zeros_like(collision_obj_pos)
                    other_obj_friction_updates = torch.zeros_like(
                        collision_other_obj_pos
                    )

                    delta = k_fric * dist / l_dpt
                    delta = torch.where(delta < 1.0, delta, torch.ones_like(delta))
                    delta = dpt * delta

                    # for obj
                    obj_friction_updates_s = -dpt * collision_obj_tmass / w_sum
                    obj_friction_updates_k = -delta * collision_obj_tmass / w_sum
                    obj_friction_updates[s_mask] = obj_friction_updates_s[s_mask]
                    obj_friction_updates[~s_mask] = obj_friction_updates_k[~s_mask]
                    obj_friction_updates = obj_friction_updates * friction_flag

                    obj_friction_updates_dict[obj_id] += torch.sum(
                        obj_friction_updates, dim=1
                    )
                    obj_friction_counts_dict[obj_id] += friction_flag.sum(dim=1)

                    obj_friction_dpf[obj_id] += torch.sum(dpf * friction_flag, dim=1)
                    obj_friction_dpt[obj_id] += torch.sum(dpt * friction_flag, dim=1)

                    # for other
                    other_obj_friction_updates_s = (
                        dpt * collision_other_obj_tmass / w_sum
                    )
                    other_obj_friction_updates_k = (
                        delta * collision_other_obj_tmass / w_sum
                    )
                    other_obj_friction_updates[s_mask] = other_obj_friction_updates_s[
                        s_mask
                    ]
                    other_obj_friction_updates[~s_mask] = other_obj_friction_updates_k[
                        ~s_mask
                    ]
                    other_obj_friction_updates = (
                        other_obj_friction_updates * friction_flag
                    )

                    # Flatten collision_ids and flags to 1D tensors
                    valid_collision_ids = collision_ids[
                        friction_flag.squeeze(-1) > 0
                    ]  # Only keep ids where flag is 1

                    # Create a zero tensor with size of other object's particles
                    dp_other_obj_counts = torch.zeros(
                        other_obj_pos_valid.shape[0], device=self.device
                    )
                    # Use scatter_add_ to count occurrences
                    dp_other_obj_counts.scatter_add_(
                        0,
                        valid_collision_ids,
                        torch.ones_like(valid_collision_ids, dtype=torch.float),
                    )
                    dp_other_obj_counts = dp_other_obj_counts.unsqueeze(-1)

                    # Create a zero tensor for accumulating friction updates for other object
                    dp_other_obj_friction = torch.zeros_like(other_obj_pos_valid)

                    # Flatten the updates and collision ids where friction_flag is true
                    valid_updates = other_obj_friction_updates[
                        friction_flag.squeeze(-1) > 0
                    ]
                    valid_ids = collision_ids[friction_flag.squeeze(-1) > 0]

                    # Use scatter_add_ to accumulate updates for each particle
                    dp_other_obj_friction.scatter_add_(
                        0, valid_ids.unsqueeze(-1).repeat(1, 3), valid_updates
                    )

                    dpf_for_other_obj = dpf * friction_flag
                    dpt_for_other_obj = dpt * friction_flag
                    
                    dpf_other_obj = torch.zeros_like(other_obj_pos_valid)
                    dpt_other_obj = torch.zeros_like(other_obj_pos_valid)
                    dpf_other_obj.scatter_add_(0, valid_ids.unsqueeze(-1).repeat(1, 3), dpf_for_other_obj[friction_flag.squeeze(-1) > 0])
                    dpt_other_obj.scatter_add_(0, valid_ids.unsqueeze(-1).repeat(1, 3), dpt_for_other_obj[friction_flag.squeeze(-1) > 0])

                    if with_mask:
                        dp_other_obj_friction_all = torch.zeros_like(other_obj_pos)
                        dp_other_obj_friction_all[other_obj_mask] = (
                            dp_other_obj_friction
                        )
                        dp_other_obj_friction = dp_other_obj_friction_all
                        dp_other_obj_counts_all = torch.zeros(
                            other_obj_pos.shape[0], device=self.device
                        )
                        dp_other_obj_counts_all[other_obj_mask] = (
                            dp_other_obj_counts.squeeze(-1)
                        )
                        dp_other_obj_counts = dp_other_obj_counts_all.unsqueeze(-1)

                        dpf_other_obj_all = torch.zeros_like(other_obj_pos)
                        dpt_other_obj_all = torch.zeros_like(other_obj_pos)
                        dpf_other_obj_all[other_obj_mask] = dpf_other_obj
                        dpt_other_obj_all[other_obj_mask] = dpt_other_obj
                        dpf_other_obj = dpf_other_obj_all
                        dpt_other_obj = dpt_other_obj_all

                    # Add to the friction updates dictionary for the other object
                    obj_friction_updates_dict[other_obj_id] += dp_other_obj_friction
                    obj_friction_counts_dict[other_obj_id] += dp_other_obj_counts

                    obj_friction_dpf[other_obj_id] += dpf_other_obj
                    obj_friction_dpt[other_obj_id] += dpt_other_obj

        # finish loop-over all objects for friction
        for obj_id in range(self.len_obj):
            friction_counts = obj_friction_counts_dict[obj_id]
            valid_friction_counts = torch.where(
                friction_counts > 0, friction_counts, torch.ones_like(friction_counts)
            )
            friction_updates = obj_friction_updates_dict[obj_id]
            friction_updates = friction_updates / valid_friction_counts
            self.predict_obj_pos[obj_id] = (
                self.predict_obj_pos[obj_id] + friction_updates * stiffness_friction
            )

            if 'friction_updates' not in self.visualize_frame_data[obj_id].keys():
                self.visualize_frame_data[obj_id].update({
                    'friction_updates': friction_updates * stiffness_friction
                })
            else:
                self.visualize_frame_data[obj_id]['friction_updates'] += friction_updates * stiffness_friction
            
            if 'friction_dpf' not in self.visualize_frame_data[obj_id].keys():
                self.visualize_frame_data[obj_id].update({
                    'friction_dpf': obj_friction_dpf[obj_id],
                    'friction_dpt': obj_friction_dpt[obj_id]
                })
            else:
                self.visualize_frame_data[obj_id]['friction_dpf'] += obj_friction_dpf[obj_id]
                self.visualize_frame_data[obj_id]['friction_dpt'] += obj_friction_dpt[obj_id]
    
    
    def solve_fluid_constraints(self, step_num):
        if len(self.fluid_id_list) == 0:
            return
        
        stiffness_fluid = torch.Tensor([1]).to(self.device) * self.config['stiffness_fluid']

        fluid_pos = []
        fluid_vel = []
        fluid_tmass = []
        fluid_radius = []
        fluid_particles_num_dict = dict()

        solid_pos = []
        solid_vel = []
        solid_tmass = []
        solid_radius = []

        for obj_id in range(self.len_obj):
            if obj_id in self.fluid_id_list:
                this_fluid_pos = self.predict_obj_pos[obj_id]
                this_fluid_vel = self.current_obj_v[obj_id]
                this_fluid_tmass = getattr(self, "obj_tmass_{:04d}".format(obj_id)).clone()
                this_fluid_scaling = self.get_obj_scaling(obj_id)
                this_fluid_radius = torch.max(this_fluid_scaling, dim=-1, keepdim=True)[0]
                num_visible, num_hidden = self.fluid_particles_num[obj_id]
                
                fluid_pos.append(this_fluid_pos)
                fluid_vel.append(this_fluid_vel)
                fluid_tmass.append(this_fluid_tmass)
                fluid_radius.append(this_fluid_radius)
                fluid_particles_num_dict.update({obj_id: (num_visible, num_hidden)})
            
            else:
                this_solid_pos = self.predict_obj_pos[obj_id]
                this_solid_vel = self.current_obj_v[obj_id]
                this_solid_tmass = getattr(self, "obj_tmass_{:04d}".format(obj_id)).clone()
                this_solid_scaling = self.get_obj_scaling(obj_id)
                this_solid_radius = torch.max(this_solid_scaling, dim=-1, keepdim=True)[0]

                solid_pos.append(this_solid_pos)
                solid_vel.append(this_solid_vel)
                solid_tmass.append(this_solid_tmass)
                solid_radius.append(this_solid_radius)
        
        fluid_pos = torch.cat(fluid_pos, dim=0)
        fluid_vel = torch.cat(fluid_vel, dim=0)
        fluid_tmass = torch.cat(fluid_tmass, dim=0)
        fluid_radius = torch.cat(fluid_radius, dim=0)

        if len(solid_pos) > 0:
            solid_pos = torch.cat(solid_pos, dim=0)
            solid_vel = torch.cat(solid_vel, dim=0)
            solid_tmass = torch.cat(solid_tmass, dim=0)
            solid_radius = torch.cat(solid_radius, dim=0)
        else:
            solid_pos = torch.zeros([0, 3], device=self.device)
            solid_vel = torch.zeros([0, 3], device=self.device)
            solid_tmass = torch.zeros([0, 1], device=self.device)
            solid_radius = torch.zeros([0, 1], device=self.device)

        fluid_bbox = self.compute_obj_bbox(fluid_pos, fluid_radius)
        valid_solid_mask = self.check_inside_bbox(solid_pos, fluid_bbox)
        if valid_solid_mask.sum() > 0:
            solid_pos = solid_pos[valid_solid_mask]
            solid_vel = solid_vel[valid_solid_mask]
            solid_tmass = solid_tmass[valid_solid_mask]
            solid_radius = solid_radius[valid_solid_mask]
        else:
            solid_pos = torch.zeros([0, 3], device=self.device)
            solid_vel = torch.zeros([0, 3], device=self.device)
            solid_tmass = torch.zeros([0, 1], device=self.device)
            solid_radius = torch.zeros([0, 1], device=self.device)
        
        num_fluid = fluid_pos.shape[0]
        num_solid = solid_pos.shape[0]

        all_pos = torch.cat([fluid_pos, solid_pos], dim=0)
        all_vel = torch.cat([fluid_vel, solid_vel], dim=0)
        all_tmass = torch.cat([fluid_tmass, solid_tmass], dim=0)
        all_radius = torch.cat([fluid_radius, solid_radius], dim=0)

        fluid_scale_factor = self.fparams.fluid_scale_factor
        fluid_pos = fluid_pos * fluid_scale_factor
        fluid_vel = fluid_vel * fluid_scale_factor
        all_pos = all_pos * fluid_scale_factor
        all_vel = all_vel * fluid_scale_factor

        edge_index = radius(
            all_pos,
            fluid_pos,
            r = self.fparams.H,
            max_num_neighbors=self.config['fluid_max_num_neighbors']
        )
        row, col = edge_index
        # row: [E] contains indices in original fluid_pos
        # col: [E] contains the indices in all_pos, corresponding to neighbors of particles in fluid_pos
        # the E is decided by the max_num_neighbors and r, can have different number of neighbors for different particles
        # works for our case as we only consider interaction within radius H

        self_loop_mask = row == col  # Mask for self-loops
        non_self_loop_mask = row != col  # Mask for non-self-loops
        with_solid_mask = col >= num_fluid

        # Compute differences and squared distances for all edges
        diff = fluid_pos[row] - all_pos[col]  # Shape: (E, 3)
        dist2 = torch.sum(diff**2, dim=1)  # Shape: (E,)
        poly6_values = poly6_func(dist2, self.fparams.H2, self.fparams.H9, self.fparams.poly6_first_term)  # Shape: (E,)
        incr = poly6_values / all_tmass.squeeze(-1)[col]
        incr[with_solid_mask] *= self.fparams.S_SOLID

        pi = torch.zeros(num_fluid, device=self.device)
        pi.index_add_(0, row, incr)
        pi = pi.unsqueeze(1)  # Shape: (N, 1)

        # according to PBF paper, better achieve 30-40 neighbors
        neighbors_len = torch.bincount(row, minlength=num_fluid).unsqueeze(1).float()  # Shape: (N, 1)

        row_ns = row[non_self_loop_mask]
        col_ns = col[non_self_loop_mask]
        diff_ns = diff[non_self_loop_mask]
        dist2_ns = dist2[non_self_loop_mask]

        rlen_ns = torch.sqrt(dist2_ns + self.eps)  # Shape: (E_ns,), each fluid with nearby fluid or solid
        spiky_grads = spiky_grad(diff_ns, rlen_ns.unsqueeze(-1), self.fparams.H, self.fparams.H6, self.fparams.spiky_first_term)  # Shape: (E_ns, 3)

        # Compute gr per node
        gr = torch.zeros(num_fluid, 3, device=self.device)
        gr.index_add_(0, row_ns, spiky_grads)
        gr = gr / self.fparams.rho_0  # Shape: (N, 3)
        gr_dot = torch.sum(gr**2, dim=1)  # Shape: (N,)

        # Compute grad_dot per node
        grad_sq = (spiky_grads / self.fparams.rho_0) ** 2  # Shape: (E_ns, 3)
        grad_sq_sum = torch.sum(grad_sq, dim=1)  # Shape: (E_ns,)
        grad_dot = torch.zeros(num_fluid, device=self.device)
        grad_dot.index_add_(0, row_ns, grad_sq_sum)

        denom = (grad_dot + gr_dot).unsqueeze(1)  # Shape: (N, 1)

        # Compute pressure ratios and force corrections
        p_ratio = pi / self.fparams.rho_0  # Shape: (N, 1)
        f_delta = fluid_vel * (1.0 - p_ratio) * (-self.fparams.k) # Shape: (N, 3)

        lambdas = -(p_ratio - 1.0) / (denom + self.fparams.RELAXATION)  # Shape: (N, 1)
        poly6_values_ns = poly6_values[non_self_loop_mask]  # Shape: (E_ns,)
        lamb_corr = -self.fparams.K_P * (poly6_values_ns / self.fparams.lamb_corr_denom) ** self.fparams.E_P  # Shape: (E_ns,)

        col_ns_with_fluid = col_ns < num_fluid
        col_ns_valid_with_fluid = col_ns
        col_ns_valid_with_fluid[~col_ns_with_fluid] = 0

        # Gather lambdas of neighboring particles
        lambdas_row = lambdas[row_ns].squeeze(1)  # Shape: (E_ns,)
        lambdas_col = lambdas[col_ns_valid_with_fluid].squeeze(1)  # Shape: (E_ns,)
        lambdas_col[~col_ns_with_fluid] = 0

        # Compute sum of lambdas
        lambdas_sum = lambdas_row + lambdas_col  # Shape: (E_ns,)

        # Compute position deltas
        deltas = ((lambdas_sum + lamb_corr).unsqueeze(-1)) * spiky_grads  # Shape: (E_ns, 3)

        # Compute deltas_sum per node
        deltas_sum = torch.zeros(num_fluid, 3, device=self.device)
        deltas_sum.index_add_(0, row_ns, deltas)
        deltas_sum = deltas_sum / self.fparams.rho_0  # Shape: (N, 3)

        vorticity_gradient = spiky_grad(diff_ns, dist2_ns.unsqueeze(-1), self.fparams.H, self.fparams.H6, self.fparams.spiky_first_term)  # Shape: (E_ns, 3)
        neighbors_vel = all_vel[col_ns]
        vorticity_w = vorticity_gradient * neighbors_vel
        cross_value = torch.cross(vorticity_w, diff_ns)
        f_vorticity_ns = cross_value * poly6_values_ns.unsqueeze(-1)
        f_vorticity = torch.zeros(num_fluid, 3, device=self.device)
        f_vorticity.index_add_(0, row_ns, f_vorticity_ns)

        # Compute fluid position delta
        valid_neighbors_len = torch.where(neighbors_len > 0, neighbors_len, torch.ones_like(neighbors_len)) 
        fluid_pos_delta = deltas_sum / valid_neighbors_len  # Shape: (N, 3)
        fluid_pos_delta = fluid_pos_delta / fluid_scale_factor
        fluid_pos_delta = stiffness_fluid * fluid_pos_delta

        fluid_force_update_delta = stiffness_fluid * f_delta / (fluid_scale_factor * fluid_scale_factor)
        fluid_force_update_vorticity = stiffness_fluid * f_vorticity / (fluid_scale_factor * fluid_scale_factor)

        start_index = 0
        for obj_id in range(self.len_obj):
            if obj_id in self.fluid_id_list:
                num_visible, num_hidden = fluid_particles_num_dict[obj_id]
                this_fluid_pos_delta = fluid_pos_delta[start_index:start_index+num_visible+num_hidden]
                this_fluid_force_update_delta = fluid_force_update_delta[start_index:start_index+num_visible+num_hidden]
                this_fluid_force_update_vorticity = fluid_force_update_vorticity[start_index:start_index+num_visible+num_hidden]
                this_fluid_force_update = this_fluid_force_update_delta + this_fluid_force_update_vorticity

                self.predict_obj_pos[obj_id] += this_fluid_pos_delta
                setattr(self, "obj_f_fluid_{:04d}".format(obj_id), this_fluid_force_update)

                start_index += (num_visible + num_hidden)

                if 'fluid_updates' not in self.visualize_frame_data[obj_id].keys():
                    self.visualize_frame_data[obj_id].update({
                        'fluid_updates': this_fluid_pos_delta,
                        'fluid_force_delta': this_fluid_force_update_delta,
                        'fluid_force_vorticity': this_fluid_force_update_vorticity,
                    })
                else:
                    self.visualize_frame_data[obj_id]['fluid_updates'] += this_fluid_pos_delta
                    self.visualize_frame_data[obj_id]['fluid_force_delta'] += this_fluid_force_update_delta
                    self.visualize_frame_data[obj_id]['fluid_force_vorticity'] += this_fluid_force_update_vorticity
    
    def confirm_guess(self, dt, step_num):
        # update obj_v and obj_w using current and predict obj_pos and obj_rot
        # then set current obj_pos and obj_rot as predict
        for obj_id in range(self.len_obj):
            num_particle = self.num_particle_rigid_body[obj_id]

            current_obj_pos = self.current_obj_pos[obj_id]
            current_obj_rot = self.current_obj_rot[obj_id]
            predict_obj_pos = self.predict_obj_pos[obj_id]
            predict_obj_rot = self.predict_obj_rot[obj_id]

            obj_tmass = self.get_obj_tmass(obj_id)
            non_move_mask = obj_tmass == 0
            predict_obj_pos[non_move_mask.squeeze(-1)] = current_obj_pos[non_move_mask.squeeze(-1)]

            obj_v_e = (predict_obj_pos - current_obj_pos) / dt
            distance_mask = torch.norm(predict_obj_pos - current_obj_pos, dim=-1) < self.eps
            obj_v_e[distance_mask] = 0

            w_axis = axis_func(predict_obj_rot, current_obj_rot)
            w_angle = angle_func(predict_obj_rot, current_obj_rot)
            angle_mask = w_angle < self.eps * 100  # [N, 1]
            obj_w_e = w_axis * w_angle / dt
            obj_w_e[angle_mask.squeeze(-1), :] = 0

            if 'stabilization_step' in self.config.keys() and step_num <= self.config['stabilization_step']:
                obj_v_e *= 0.
                obj_w_e *= 0.

            self.current_obj_pos[obj_id] = predict_obj_pos
            self.current_obj_rot[obj_id] = predict_obj_rot
            self.current_obj_v[obj_id] = obj_v_e
            self.current_obj_w[obj_id] = obj_w_e

            self.visualize_frame_data[obj_id].update({
                'final_updates': predict_obj_pos - current_obj_pos
            })

    def post_simulation(self, dt, step_num):
        # for obj_id in range(self.len_obj):
        #     obj_spatial_hash = getattr(self, "obj_spatial_hash_{:04d}".format(obj_id))
        #     obj_spatial_hash.reset(self.current_obj_pos[obj_id])
        #     setattr(self, "obj_spatial_hash_{:04d}".format(obj_id), obj_spatial_hash)

        if len(self.fluid_id_list) == 0:
            return
        
        # delete invalid fluid particles
        hidden_x_mean = self.fluid_valid_region["x_mean"]
        hidden_z_mean = self.fluid_valid_region["z_mean"]
        hidden_radius = self.fluid_valid_region["radius"]
        hidden_y_height = self.fluid_valid_region["y_height"]

        for obj_id in self.fluid_id_list:
            obj_pos = getattr(self, "obj_pos_{:04d}".format(obj_id))
            obj_rot = getattr(self, "obj_rot_{:04d}".format(obj_id))
            obj_scaling = getattr(self, "obj_scaling_{:04d}".format(obj_id))
            obj_opacity = getattr(self, "obj_opacity_{:04d}".format(obj_id))
            obj_features_dc = getattr(self, "obj_features_dc_{:04d}".format(obj_id))
            obj_mass = getattr(self, "obj_mass_{:04d}".format(obj_id))
            obj_tmass = getattr(self, "obj_tmass_{:04d}".format(obj_id))
            obj_v = getattr(self, "obj_v_{:04d}".format(obj_id))
            obj_w = getattr(self, "obj_w_{:04d}".format(obj_id))
            obj_f = getattr(self, "obj_f_{:04d}".format(obj_id))
            obj_f_fluid = getattr(self, "obj_f_fluid_{:04d}".format(obj_id))

            current_obj_pos = self.current_obj_pos[obj_id]
            current_obj_rot = self.current_obj_rot[obj_id]
            current_obj_v = self.current_obj_v[obj_id]
            current_obj_w = self.current_obj_w[obj_id]

            num_visible, num_hidden = self.fluid_particles_num[obj_id]

            obj_pos_distance = current_obj_pos[:, [0, 2]] - torch.stack([
                hidden_x_mean, hidden_z_mean
            ], dim=0).reshape(1, 2)
            obj_pos_distance = torch.norm(obj_pos_distance, dim=1)
            valid_mask_xz = obj_pos_distance <= hidden_radius
            valid_mask_y = current_obj_pos[:, 1] <= hidden_y_height
            valid_mask = torch.logical_and(valid_mask_xz, valid_mask_y)

            curr_obj_pos_scale = current_obj_pos * self.fparams.fluid_scale_factor
            edge_index = radius(curr_obj_pos_scale, curr_obj_pos_scale, self.fparams.H, max_num_neighbors=self.config['fluid_max_num_neighbors'])
            row, _ = edge_index  # We only need the source indices
            neighbor_counts = torch.bincount(row, minlength=curr_obj_pos_scale.shape[0])
            valid_mask_neighbor = neighbor_counts >= 2
            valid_mask = torch.logical_and(valid_mask, valid_mask_neighbor)

            if valid_mask.sum() == 0:
                raise ValueError(f"No valid fluid particles for obj {obj_id}")
            elif valid_mask.sum() == (num_visible + num_hidden):
                continue
            else:
                num_visible_new = valid_mask[:num_visible].sum().item()
                num_hidden_new = valid_mask[num_visible:].sum().item()
                self.fluid_particles_num[obj_id] = (num_visible_new, num_hidden_new)
                self.num_particle_rigid_body[obj_id] = num_visible_new + num_hidden_new
                # this records comparing to the very beginning, how many particles are still valid
                obj_start_valid = getattr(self, "obj_valid_mask_{:04d}".format(obj_id))
                # this is before this step's removing, how many particles are still valid
                obj_start_valid_now = obj_start_valid[obj_start_valid]
                # this is after removing, how many particles are still valid
                obj_start_valid_now_after = torch.logical_and(obj_start_valid_now, valid_mask)
                # now save the mask with original number of particles
                now_obj_start_valid = obj_start_valid.clone()
                now_obj_start_valid[obj_start_valid] = obj_start_valid_now_after
                setattr(self, "obj_valid_mask_{:04d}".format(obj_id), now_obj_start_valid)

                new_obj_pos = obj_pos[valid_mask]
                new_obj_rot = obj_rot[valid_mask]
                new_obj_scaling = obj_scaling[valid_mask]
                new_obj_opacity = obj_opacity[valid_mask]
                new_obj_features_dc = obj_features_dc[valid_mask]
                new_obj_mass = obj_mass[valid_mask]
                new_obj_tmass = obj_tmass[valid_mask]
                new_obj_v = obj_v[valid_mask]
                new_obj_w = obj_w[valid_mask]
                new_obj_f = obj_f[valid_mask]
                new_obj_f_fluid = obj_f_fluid[valid_mask]
                new_current_obj_pos = current_obj_pos[valid_mask]
                new_current_obj_rot = current_obj_rot[valid_mask]
                new_current_obj_v = current_obj_v[valid_mask]
                new_current_obj_w = current_obj_w[valid_mask]

                setattr(self, "obj_pos_{:04d}".format(obj_id), new_obj_pos)
                setattr(self, "obj_rot_{:04d}".format(obj_id), new_obj_rot)
                setattr(self, "obj_scaling_{:04d}".format(obj_id), new_obj_scaling)
                setattr(self, "obj_opacity_{:04d}".format(obj_id), new_obj_opacity)
                setattr(self, "obj_features_dc_{:04d}".format(obj_id), new_obj_features_dc)
                setattr(self, "obj_mass_{:04d}".format(obj_id), new_obj_mass)
                setattr(self, "obj_tmass_{:04d}".format(obj_id), new_obj_tmass)
                setattr(self, "obj_v_{:04d}".format(obj_id), new_obj_v)
                setattr(self, "obj_w_{:04d}".format(obj_id), new_obj_w)
                setattr(self, "obj_f_{:04d}".format(obj_id), new_obj_f)
                setattr(self, "obj_f_fluid_{:04d}".format(obj_id), new_obj_f_fluid)
                self.current_obj_pos[obj_id] = new_current_obj_pos
                self.current_obj_rot[obj_id] = new_current_obj_rot
                self.current_obj_v[obj_id] = new_current_obj_v
                self.current_obj_w[obj_id] = new_current_obj_w

        # emitter for generating new fluid particles
        emitter_x = self.fluid_valid_region["emitter_x"]
        emitter_y = self.fluid_valid_region["emitter_y"]
        emitter_z = self.fluid_valid_region["emitter_z"]
        emitter_radius = self.fluid_valid_region["emitter_radius"]
        emitter_height = self.fluid_valid_region["emitter_height"]
        
        if 'emitter_num_visible' in self.config.keys():
            emitter_num_visible = self.config['emitter_num_visible']
        else:
            emitter_num_visible = 2
        if 'emitter_num_hidden' in self.config.keys():
            emitter_num_hidden = self.config['emitter_num_hidden']
        else:
            emitter_num_hidden = 2
        if 'emitter_steps' in self.config.keys():
            emitter_steps = self.config['emitter_steps']
        else:
            emitter_steps = [0, 10]
        if 'emitter_frequency' in self.config.keys():
            emitter_frequency = self.config['emitter_frequency']
        else:
            emitter_frequency = 1
        if step_num >= emitter_steps[0] and step_num <= emitter_steps[1] and step_num % emitter_frequency == 0:
            # generate new fluid particles and pad to the last fluid object
            emitter_x_range = torch.linspace(emitter_x - emitter_radius, emitter_x + emitter_radius, emitter_num_visible+emitter_num_hidden)
            emitter_y_range = torch.linspace(emitter_y - emitter_height * 2, emitter_y - emitter_height, emitter_num_visible+emitter_num_hidden)
            emitter_z_range = torch.linspace(emitter_z - emitter_radius, emitter_z + emitter_radius, emitter_num_visible+emitter_num_hidden)

            xx, yy, zz = torch.meshgrid(emitter_x_range, emitter_y_range, emitter_z_range, indexing="ij")
            emitter_pos = torch.stack([xx.flatten(), yy.flatten(), zz.flatten()], dim=1).to(self.device)
            emitter_rot = torch.zeros((emitter_pos.shape[0], 4), device=self.device)
            emitter_rot[:, 0] = 1

            num_visible_emitter = emitter_pos.shape[0] // 2
            num_hidden_emitter = emitter_pos.shape[0] - num_visible_emitter

            fluid_id = self.fluid_id_list[-1]

            fluid_pos = getattr(self, "obj_pos_{:04d}".format(fluid_id))
            fluid_rot = getattr(self, "obj_rot_{:04d}".format(fluid_id))
            fluid_scaling = getattr(self, "obj_scaling_{:04d}".format(fluid_id))
            fluid_opacity = getattr(self, "obj_opacity_{:04d}".format(fluid_id))
            fluid_features_dc = getattr(self, "obj_features_dc_{:04d}".format(fluid_id))
            fluid_mass = getattr(self, "obj_mass_{:04d}".format(fluid_id))
            fluid_tmass = getattr(self, "obj_tmass_{:04d}".format(fluid_id))
            fluid_v = getattr(self, "obj_v_{:04d}".format(fluid_id))
            fluid_w = getattr(self, "obj_w_{:04d}".format(fluid_id))
            fluid_f = getattr(self, "obj_f_{:04d}".format(fluid_id))
            fluid_f_fluid = getattr(self, "obj_f_fluid_{:04d}".format(fluid_id))
            fluid_valid_mask = getattr(self, "obj_valid_mask_{:04d}".format(fluid_id))

            num_visible, num_hidden = self.fluid_particles_num[fluid_id]
            num_visible_start, num_hidden_start = self.fluid_particles_num_start[fluid_id]
            num_visible_start, num_hidden_start = self.fluid_particles_num_start[fluid_id]

            # emitter_scaling = torch.mean(fluid_scaling, dim=0)
            # emitter_scaling = torch.min(fluid_scaling, dim=0)[0]
            # emitter_scaling = emitter_scaling.reshape(1, 3).repeat(emitter_pos.shape[0], 1)
            emitter_scaling_random = torch.rand_like(emitter_pos[:, 0:1]).repeat(1, 3)
            emitter_scaling = emitter_scaling_random * (torch.max(fluid_scaling, dim=0)[0] - torch.min(fluid_scaling, dim=0)[0]) + torch.min(fluid_scaling, dim=0)[0]
            
            emitter_opacity_random = torch.rand_like(emitter_pos[:, 0:1])
            emitter_opacity = emitter_opacity_random * (torch.max(fluid_opacity, dim=0)[0] - torch.min(fluid_opacity, dim=0)[0]) + torch.min(fluid_opacity, dim=0)[0]
            # emitter_opacity = torch.cat([torch.ones((num_visible_emitter, 1)), torch.zeros((num_hidden_emitter, 1))], dim=0).to(self.device)
            # grey color
            # emitter_features_dc = 0.5 * torch.ones_like(fluid_features_dc[0:1]).repeat(emitter_pos.shape[0], 1, 1).to(self.device)
            emitter_features_dc_random = torch.rand_like(emitter_pos[:, 0:1]).unsqueeze(-1).repeat(1, 1, 3)
            emitter_features_dc = emitter_features_dc_random * (torch.max(fluid_features_dc, dim=0)[0] - torch.min(fluid_features_dc, dim=0)[0]) + torch.min(fluid_features_dc, dim=0)[0]

            emitter_mass = torch.ones((emitter_pos.shape[0], 1)).to(self.device)
            emitter_v = torch.zeros((emitter_pos.shape[0], 3)).to(self.device)

            emitter_pos_diff_x = (emitter_pos[:, 0] - emitter_x) / emitter_radius
            emitter_pos_diff_z = (emitter_pos[:, 2] - emitter_z) / emitter_radius
            emitter_v[:, 0] = 0.5 * emitter_pos_diff_x
            emitter_v[:, 1] = 8.0
            emitter_v[:, 2] = 0.5 * emitter_pos_diff_z

            emitter_w = torch.zeros((emitter_pos.shape[0], 3)).to(self.device)
            emitter_f = torch.zeros((emitter_pos.shape[0], 3)).to(self.device)
            emitter_f_fluid = torch.zeros((emitter_pos.shape[0], 3)).to(self.device)
            emitter_valid_mask = torch.ones((emitter_pos.shape[0])).to(self.device).bool()

            # add new fluid particles to the visible and hidden
            new_fluid_pos = torch.cat([
                fluid_pos[:num_visible],
                emitter_pos[:num_visible_emitter],
                fluid_pos[num_visible:num_visible+num_hidden],
                emitter_pos[num_visible_emitter:num_visible_emitter+num_hidden_emitter]
            ], dim=0)
            new_fluid_rot = torch.cat([
                fluid_rot[:num_visible],
                emitter_rot[:num_visible_emitter],
                fluid_rot[num_visible:num_visible+num_hidden],
                emitter_rot[num_visible_emitter:num_visible_emitter+num_hidden_emitter]
            ], dim=0)
            new_fluid_scaling = torch.cat([
                fluid_scaling[:num_visible],
                emitter_scaling[:num_visible_emitter],
                fluid_scaling[num_visible:num_visible+num_hidden],
                emitter_scaling[num_visible_emitter:num_visible_emitter+num_hidden_emitter]
            ], dim=0)
            new_fluid_opacity = torch.cat([
                fluid_opacity[:num_visible],
                emitter_opacity[:num_visible_emitter],
                fluid_opacity[num_visible:num_visible+num_hidden],
                emitter_opacity[num_visible_emitter:num_visible_emitter+num_hidden_emitter]
            ], dim=0)
            new_fluid_features_dc = torch.cat([
                fluid_features_dc[:num_visible],
                emitter_features_dc[:num_visible_emitter],
                fluid_features_dc[num_visible:num_visible+num_hidden],
                emitter_features_dc[num_visible_emitter:num_visible_emitter+num_hidden_emitter]
            ], dim=0)
            new_fluid_mass = torch.cat([
                fluid_mass[:num_visible],
                emitter_mass[:num_visible_emitter],
                fluid_mass[num_visible:num_visible+num_hidden],
                emitter_mass[num_visible_emitter:num_visible_emitter+num_hidden_emitter]
            ], dim=0)
            new_fluid_tmass = 1. / new_fluid_mass
            new_fluid_v = torch.cat([
                fluid_v[:num_visible],
                emitter_v[:num_visible_emitter],
                fluid_v[num_visible:num_visible+num_hidden],
                emitter_v[num_visible_emitter:num_visible_emitter+num_hidden_emitter]
            ], dim=0)
            new_fluid_w = torch.cat([
                fluid_w[:num_visible],
                emitter_w[:num_visible_emitter],
                fluid_w[num_visible:num_visible+num_hidden],
                emitter_w[num_visible_emitter:num_visible_emitter+num_hidden_emitter]
            ], dim=0)
            new_fluid_f = torch.cat([
                fluid_f[:num_visible],
                emitter_f[:num_visible_emitter],
                fluid_f[num_visible:num_visible+num_hidden],
                emitter_f[num_visible_emitter:num_visible_emitter+num_hidden_emitter]
            ], dim=0)
            new_fluid_f_fluid = torch.cat([
                fluid_f_fluid[:num_visible],
                emitter_f_fluid[:num_visible_emitter],
                fluid_f_fluid[num_visible:num_visible+num_hidden],
                emitter_f_fluid[num_visible_emitter:num_visible_emitter+num_hidden_emitter]
            ], dim=0)
            new_fluid_valid_mask = torch.cat([
                fluid_valid_mask[:num_visible_start],
                emitter_valid_mask[:num_visible_emitter],
                fluid_valid_mask[num_visible_start:num_visible_start+num_hidden_start],
                emitter_valid_mask[num_visible_emitter:num_visible_emitter+num_hidden_emitter]
            ], dim=0)

            new_current_fluid_pos = torch.cat([
                self.current_obj_pos[fluid_id][:num_visible],
                emitter_pos[:num_visible_emitter],
                self.current_obj_pos[fluid_id][num_visible:num_visible+num_hidden],
                emitter_pos[num_visible_emitter:num_visible_emitter+num_hidden_emitter]
            ], dim=0)
            new_current_fluid_rot = torch.cat([
                self.current_obj_rot[fluid_id][:num_visible],
                emitter_rot[:num_visible_emitter],
                self.current_obj_rot[fluid_id][num_visible:num_visible+num_hidden],
                emitter_rot[num_visible_emitter:num_visible_emitter+num_hidden_emitter]
            ], dim=0)
            new_current_fluid_v = torch.cat([
                self.current_obj_v[fluid_id][:num_visible],
                emitter_v[:num_visible_emitter],
                self.current_obj_v[fluid_id][num_visible:num_visible+num_hidden],
                emitter_v[num_visible_emitter:num_visible_emitter+num_hidden_emitter]
            ], dim=0)
            new_current_fluid_w = torch.cat([
                self.current_obj_w[fluid_id][:num_visible],
                emitter_w[:num_visible_emitter],
                self.current_obj_w[fluid_id][num_visible:num_visible+num_hidden],
                emitter_w[num_visible_emitter:num_visible_emitter+num_hidden_emitter]
            ], dim=0)

            setattr(self, "obj_pos_{:04d}".format(fluid_id), new_fluid_pos)
            setattr(self, "obj_rot_{:04d}".format(fluid_id), new_fluid_rot)
            setattr(self, "obj_scaling_{:04d}".format(fluid_id), new_fluid_scaling)
            setattr(self, "obj_opacity_{:04d}".format(fluid_id), new_fluid_opacity)
            setattr(self, "obj_features_dc_{:04d}".format(fluid_id), new_fluid_features_dc)
            setattr(self, "obj_mass_{:04d}".format(fluid_id), new_fluid_mass)
            setattr(self, "obj_tmass_{:04d}".format(fluid_id), new_fluid_tmass)
            setattr(self, "obj_v_{:04d}".format(fluid_id), new_fluid_v)
            setattr(self, "obj_w_{:04d}".format(fluid_id), new_fluid_w)
            setattr(self, "obj_f_{:04d}".format(fluid_id), new_fluid_f)
            setattr(self, "obj_f_fluid_{:04d}".format(fluid_id), new_fluid_f_fluid)
            setattr(self, "obj_valid_mask_{:04d}".format(fluid_id), new_fluid_valid_mask)
            self.current_obj_pos[fluid_id] = new_current_fluid_pos
            self.current_obj_rot[fluid_id] = new_current_fluid_rot
            self.current_obj_v[fluid_id] = new_current_fluid_v
            self.current_obj_w[fluid_id] = new_current_fluid_w

            self.fluid_particles_num[fluid_id] = (num_visible + num_visible_emitter, num_hidden + num_hidden_emitter)
            self.num_particle_rigid_body[fluid_id] = num_visible + num_visible_emitter + num_hidden + num_hidden_emitter
            self.fluid_particles_num_start[fluid_id] = (num_visible_start + num_visible_emitter, num_hidden_start + num_hidden_emitter)

    def apply_friction(self, step_num):
        # print("no friction applied")
        return
