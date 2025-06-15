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
    simplified_solve_ellipsoid_conllision
)
from pytorch3d.transforms.rotation_conversions import quaternion_to_matrix, matrix_to_quaternion


class Simulator(nn.Module):
    def __init__(self, 
                 obj_gaussians,
                 env_gaussians,
                 cell_size = 0.01,
                 friction_linear = 0.1,
                 friction_angular = 0.01,
                 device = 'cuda',
                 *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.device = device

        # rigid body
        self.obj_pos = obj_gaussians['xyz']
        self.obj_rot = obj_gaussians['rotation']
        self.obj_size = obj_gaussians['scaling']
        self.num_particles_obj = self.obj_pos.shape[0]
        self.obj_v = torch.zeros(self.num_particles_obj, 3)
        self.obj_w = torch.zeros(self.num_particles_obj, 3)

        self.obj_pos_e = torch.zeros_like(self.obj_pos)
        self.obj_rot_e = torch.zeros_like(self.obj_rot)

        # static environment
        self.env_pos = env_gaussians['xyz']
        self.env_rot = env_gaussians['rotation']
        self.env_size = env_gaussians['scaling']
        self.num_particles_env = self.env_pos.shape[0]
        
        # spatial hash for environment particles
        # self.spatial_hash = build_spatial_hash('dict', cell_size)
        self.spatial_hash = build_spatial_hash('pt3d', cell_size, 100)
        self.spatial_hash.insert(self.env_pos)

        self.gravity = torch.zeros(3)
        self.gravity[1] = -9.8
        
        self.obj_pos_e = None
        self.obj_rot_e = None
        # v_e and w_e should not be using for now
        # self.obj_v_e = None
        # self.obj_w_e = None
        # init status for rigid body
        self.init_obj()
        self.move_to_device()

        self.steps_simulation = 10
        self.friction_linear = friction_linear
        self.friction_angular = friction_angular
        self.damp = True
        self.damp_collide = False #True
        
        self.collision_obj_particle_mask = torch.zeros(self.num_particles_obj).bool()
        self.collision_v_update = None
        self.collision_w_update = None
    
    def init_obj(self):
        # hack now
        self.init_obj_v = torch.rand(3).unsqueeze(0).repeat(self.num_particles_obj, 1) * 0.
        # self.obj_f = torch.zeros(self.num_particles_obj, 3)
        # self.obj_f = torch.Tensor(
        #     [[10., 0., -2.]]
        # ).expand(self.num_particles_obj, -1)
        self.obj_f = torch.zeros(self.num_particles_obj, 3)
        # self.obj_f[1000:2000, 0] = -100.
        # self.obj_f[1000:2000, 1] = -2.
        # self.obj_f[1000:6000, 2] = -100.

        self.obj_v = self.init_obj_v
        self.obj_mass = torch.ones(self.num_particles_obj, 1)
    
    def move_to_device(self):
        for attr_name in dir(self):
            # Get the attribute by name
            attr_value = getattr(self, attr_name)
            
            # Check if the attribute is a Tensor or a Parameter
            if isinstance(attr_value, (torch.Tensor, torch.nn.Parameter)):
                # Move the tensor to self.device
                setattr(self, attr_name, attr_value.to(self.device))
    
    def guess(self, dt):
        obj_pos_e = self.obj_pos
        obj_rot_e = self.obj_rot

        gravity = self.gravity.clone()
        obj_v = self.obj_v + dt * gravity.unsqueeze(0).expand(self.num_particles_obj, -1) + dt * self.obj_f
        obj_w = self.obj_w

        obj_pos_e = position_update(obj_pos_e, obj_v, dt)
        obj_rot_e = rotation_update(obj_rot_e, obj_w, dt)
        obj_rot_e = obj_rot_e / obj_rot_e.norm(dim=-1, keepdim=True)    # normalize quaternion

        self.obj_pos_e = obj_pos_e
        self.obj_rot_e = obj_rot_e
        self.obj_v = obj_v
        self.obj_w = obj_w

    def solve_shape_constraints(self, start, final):
        obj_pos_start = start['obj_pos']
        obj_rot_start = start['obj_rot']

        obj_pos_final = final['obj_pos']
        obj_rot_final = final['obj_rot']

        c_start = torch.sum(obj_pos_start * self.obj_mass, dim=0) / torch.sum(self.obj_mass, dim=0)
        c_end = torch.sum(obj_pos_final * self.obj_mass, dim=0) / torch.sum(self.obj_mass, dim=0)

        matrix = torch.einsum('bi, bj -> bij', obj_pos_final - c_end, obj_pos_start - c_start)
        matrix = self.obj_mass.unsqueeze(-1) * matrix
        matrix = torch.sum(matrix, dim=0)  # [3, 3], A in eq. 1

        R, S = polar_decomposition(matrix)

        goal_pos = R.unsqueeze(0).repeat(self.num_particles_obj, 1, 1) @ (obj_pos_start - c_start).unsqueeze(-1) + c_end.unsqueeze(-1)
        obj_pos = goal_pos.squeeze(-1)

        obj_rot_3x3 = quaternion_to_matrix(obj_rot_start)
        obj_rot_3x3 = torch.matmul(R.unsqueeze(0), obj_rot_3x3)
        obj_rot = matrix_to_quaternion(obj_rot_3x3)
        obj_rot = obj_rot / obj_rot.norm(dim=-1, keepdim=True)

        # the output of this constraint projection are the initial input of next constraint
        return {
            'obj_pos': obj_pos,
            'obj_rot': obj_rot
        }

    def solve_collision_constraints(self, predict):
        obj_pos = predict['obj_pos']    # [N, 3]
        obj_rot = predict['obj_rot']    # [N, 4]
        obj_v = self.obj_v
        obj_w = self.obj_w
        collision_obj_particle_indices = []

        # pytorch3d handles normalization inside
        obj_rot = quaternion_to_matrix(obj_rot)                 # [N, 3, 3]
        obj_size = self.obj_size

        env_pos = self.env_pos                                  # [N, 3]
        env_rot = self.env_rot
        env_rot = quaternion_to_matrix(env_rot)                 # [N, 3, 3]
        env_size = self.env_size

        # more efficient pytorch3d implementation
        collision_dists, collision_ids, collision_nn = self.spatial_hash.query(obj_pos)        # [N, topk]
        valid_obj_particle_mask = (collision_ids != -1).any(dim=1)
        valid_obj_particle_indices = torch.nonzero(valid_obj_particle_mask, as_tuple=False).squeeze()

        if len(valid_obj_particle_indices) <= 0:
            pass
        else:
            valid_obj_pos = obj_pos[valid_obj_particle_indices]
            valid_obj_rot = obj_rot[valid_obj_particle_indices]
            valid_obj_v = obj_v[valid_obj_particle_indices]
            valid_obj_w = obj_w[valid_obj_particle_indices]
            valid_obj_size = obj_size[valid_obj_particle_indices]

            valid_collision_ids = collision_ids[valid_obj_particle_indices] # [n, topk]
            valid_env_particle_mask = (valid_collision_ids != -1)           # [n, topk]
            valid_collision_ids_safe = torch.where(valid_env_particle_mask, valid_collision_ids, torch.zeros_like(valid_collision_ids))

            # [n, topk, 3, (3)]
            valid_env_pos = env_pos[valid_collision_ids_safe]
            valid_env_rot = env_rot[valid_collision_ids_safe]
            valid_env_size = env_size[valid_collision_ids_safe]

            valid_env_pos[~valid_env_particle_mask] = 0
            valid_env_rot[~valid_env_particle_mask] = 0
            valid_env_size[~valid_env_particle_mask] = 0

            # [m, n], already been 0 if condition_flag is False
            correction_vector, penetration_vector, condition_flag = simplified_solve_ellipsoid_conllision(
                valid_obj_pos, valid_obj_size * 5, valid_obj_rot,
                valid_env_pos, valid_env_size, valid_env_rot,
                valid_env_particle_mask
            )
            
            correction_vector = torch.sum(correction_vector, dim=1)                         # [m, 3]
            obj_pos[valid_obj_particle_indices] += correction_vector

            condition_flag_obj = condition_flag.sum(dim=-1).bool()  # [m]
            self.collision_obj_particle_mask[condition_flag_obj] = True

            if self.damp_collide:
                # collision_normal = penetration_vector / torch.norm(penetration_vector)
                collision_normal = penetration_vector

                v_normal = (0 - valid_obj_v).unsqueeze(1).repeat(1, collision_normal.shape[1], 1) * collision_normal
                v_normal[condition_flag] = 0
                v_normal = torch.sum(v_normal, dim=1)
                self.collision_v_update = v_normal * self.friction_linear

                radius = valid_obj_size.unsqueeze(1).repeat(1, collision_normal.shape[1], 1) * collision_normal
                w_normal = torch.linalg.cross(
                    radius / (torch.norm(radius, dim=-1, keepdim=True) ** 2),
                    (0 - valid_obj_v).unsqueeze(1).repeat(1, collision_normal.shape[1], 1) - torch.linalg.cross(valid_obj_w.unsqueeze(1).repeat(1, collision_normal.shape[1], 1), radius)
                )
                w_normal[condition_flag] = 0
                w_normal = torch.sum(w_normal, dim=1)
                self.collision_w_update = w_normal * self.friction_angular

        self.obj_v = obj_v
        self.obj_w = obj_w

        return {
            'obj_pos': obj_pos,
            'obj_rot': matrix_to_quaternion(obj_rot)
        }
    
    def solve_constraints(self):
        # start and final positions from Euler
        start = {
            'obj_pos': self.obj_pos,
            'obj_rot': self.obj_rot,
        }
        final = {
            'obj_pos': self.obj_pos_e,
            'obj_rot': self.obj_rot_e
        }

        # for inside each simulation step
        # shape constraint get a p_ from p_start
        # collision constraint further update this p_
        # in next loop, shape constraint compute start to p_
        predict = final
        for step in range(self.steps_simulation):
            predict = self.solve_shape_constraints(start, predict)
            predict = self.solve_collision_constraints(predict)
        
        self.obj_pos_e = predict['obj_pos']
        self.obj_rot_e = predict['obj_rot']
    
    def apply_friction(self):
        if self.damp:
            if self.damp_collide:
                update_mask = ~self.collision_obj_particle_mask
                # already been zero-out in v/w_update
                self.obj_v += self.collision_v_update
                self.obj_w += self.collision_w_update

                self.collision_obj_particle_mask = torch.zeros(self.num_particles_obj).bool()
                self.collision_v_update = None
                self.collision_w_update = None
            else:
                update_mask = torch.ones(self.num_particles_obj).bool().to(self.obj_v.device)
            
            self.obj_v[update_mask] *= (1 - self.friction_linear)
            self.obj_w[update_mask] *= (1 - self.friction_angular)
    
    def confirm_guess(self, dt):
        obj_v_e = (self.obj_pos_e - self.obj_pos) / dt
        distance_mask = torch.norm(self.obj_pos_e - self.obj_pos, dim=-1) < eps
        obj_v_e[distance_mask] = 0

        w_axis = axis_func(self.obj_rot_e, self.obj_rot)
        w_angle = angle_func(self.obj_rot_e, self.obj_rot)
        angle_mask = w_angle < eps  # [N, 1]
        obj_w_e = w_axis * w_angle / dt
        obj_w_e[angle_mask.squeeze(-1), :] = 0

        self.obj_pos = self.obj_pos_e.clone()
        self.obj_rot = self.obj_rot_e.clone()

        self.obj_v = obj_v_e
        self.obj_w = obj_w_e

    def simulate(self, delta_time, steps):
        particle_pos = []
        for i in range(steps):
            # 1. guess positions based on velocity and gravity
            self.guess(delta_time)

            # 2. solve constraints
            self.solve_constraints()

            # 3. final update everything
            self.confirm_guess(delta_time)

            # 4. damp velocities based on friction
            self.apply_friction()

            particle_pos.append(self.obj_pos.clone())
        
        return particle_pos