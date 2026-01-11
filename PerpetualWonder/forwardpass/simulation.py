import taichi as ti
import torch
import pickle
import yaml
import math
from utils.Scene_3d import Scene_3d
import genesis as gs
from simulation_config import config_scene_3d
import time
import glob
import os
import numpy as np
from scipy.spatial.transform import Rotation as R

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def load_physical_params(phys_dir: str, frame_id: int) -> torch.Tensor:
    dir_list = os.listdir(phys_dir)
    dir_list.sort()
    params_list = []
    for dir in dir_list:
        params_path = os.path.join(phys_dir, dir, f"{frame_id:04d}.npy")
        params = np.load(params_path)
        params = torch.from_numpy(params).float()
        params_list.append(params)
    return params_list

def load_custom_particles(config, round_num):
    f"""
    Load custom particles from a pt file
    find the pt file starting with generative_simulation and sort
    return a list [dict,dict,dict,...]
    """
    pt_file = os.path.join(config['work_dir'], "stage3_optimization", "generative_simulation", f'round_{round_num-1}.pt')

    result = torch.load(pt_file)
    return result

def main(config_path, round_num):
    config = load_config(config_path)
    gs.init(backend=gs.cuda)
    if round_num > 1:
        generative_simulation = load_custom_particles(config, round_num)
        phys_dir = os.path.join(config['work_dir'], 'stage2_forwardpass', 'physical_params', f"round_{round_num-1}")
        particles_info = load_physical_params(phys_dir, 384)
    else:
        generative_simulation = None
    scene_3d = Scene_3d(work_dir=config['work_dir'], bottom_threshold=config['simulator_config']['bottom_threshold'], round_num=round_num, config=config)
    if 'vis_frequency' in config['simulator_config']:
        vis_frequency = config['simulator_config']['vis_frequency']
    else:
        vis_frequency = 8

    scene = config_scene_3d(config, scene_3d)
    if 'camera_pos' in config['simulator_config']:
        camera_pos = config['simulator_config']['camera_pos']
    else:
        camera_pos = (-3.0, -1.0, 0.5)
    cam = scene.add_camera(
        res    = (512, 512),
        pos    = camera_pos,
        lookat = (0, 0, 0.0),
        fov    = 60,
        GUI    = False
    )

    scene.build()
    # scene.step()


    entities = scene.entities

                
    simulation_entity_id = config['simulator_config']['simulation_entity_id']
    entities = [entities[i] for i in simulation_entity_id]

    if generative_simulation is not None and round_num > 1:
        print(f"============ loading config from round{round_num-1} ============")
        for i, generative_simulation_i in enumerate(generative_simulation):

            if not config["simulator_config"]["entities"][i]["is_rigid_body"]:
                print(f"current entity {i} is not rigid body")
                xyz = generative_simulation_i['all_frames_xyz']
                if type(xyz) == list:
                    xyz = xyz[-1]
                if config["simulator_config"]["entities"][i]["type"] == "emitter":
                    continue
                elif config["simulator_config"]["entities"][i]["type"] == "fire" or config["simulator_config"]["entities"][i]["type"] == "shirt" or config["simulator_config"]["entities"][i]["type"] == "flag":
                    entities[i].activate()
                    new_pos = xyz + torch.tensor([0, 0, -config['simulator_config']['lift_height']]).to("cuda")
                    new_pos = new_pos.cpu().numpy()
                    new_pos = np.ascontiguousarray(new_pos)
                    entities[i].solver.set_particles_positions(
                        entities[i].particle_start, 
                        entities[i].n_particles, 
                        new_pos
                    )
                    entities[i].set_velocity(particles_info[i][1])
                    
                else:
                    # import ipdb; ipdb.set_trace()
                    entities[i].activate()
                    entities[i].set_position(xyz + torch.tensor([0, 0, -config['simulator_config']['lift_height']]).to("cuda"))
                    # entities[i].set_velocity(generative_simulation_i['velocity'])
                    entities[i].set_velocity(particles_info[i][1])
            else:
                print(f"current entity {i} is rigid body")
                result = np.load(os.path.join(phys_dir, f"entity_{i}", "qpos.npy"))
                qpos_initial = result[:7]
                vel_6d = result[7:]
                p_add = generative_simulation_i['rigid_translations'][-1].cpu().detach().numpy()
                q_add_wxyz = generative_simulation_i['rigid_rotations'][-1].cpu().detach().numpy()
                q_add_xyzw = q_add_wxyz[[1, 2, 3, 0]]

                p_initial = qpos_initial[:3]
                q_initial_wxyz = qpos_initial[3:]
                q_initial_xyzw = q_initial_wxyz[[1, 2, 3, 0]]

                initial_rot = R.from_quat(q_initial_xyzw)
                add_rot = R.from_quat(q_add_xyzw)

                final_rot = add_rot * initial_rot
                final_p = p_initial + initial_rot.apply(p_add)

                qpos_final = np.zeros(7)
                qpos_final[:3] = final_p
                final_q_xyzw = final_rot.as_quat()
                qpos_final[3:] = final_q_xyzw[[3, 0, 1, 2]]

                entities[i].set_qpos(qpos_final)

                entities[i].set_dofs_velocity(vel_6d)
        scene.step()

    if config['scene_name'] == "cloth" :
        cloth = entities[0]
        close_ratio = 0.2
        cloth_1_particles = cloth.init_particles
        cloth_1_particles_z = cloth_1_particles[:, 2]
        z_threshold = cloth_1_particles_z.max() + (cloth_1_particles_z.min() - cloth_1_particles_z.max()) * (1 - close_ratio)
        for i in range(cloth_1_particles.shape[0]):
            if cloth_1_particles[i, 2] < z_threshold:
                cloth.solver.fix_particle(i+cloth.particle_start)
    elif config['scene_name'] == "shirt":
        shirt = entities[0]
        shirt_particles = shirt.init_particles
        shirt_particles_z = shirt_particles[:, 2]
        close_ratio = 0.8
        z_threshold = shirt_particles_z.max() + (shirt_particles_z.min() - shirt_particles_z.max()) * (1 - close_ratio)
        for i in range(shirt_particles.shape[0]):
            if shirt_particles[i, 2] > z_threshold:
                shirt.solver.fix_particle(i+shirt.particle_start)
        scene.step()
    elif config['scene_name'] == "doll" :
        shirt = entities[0]
        shirt_particles = shirt.init_particles
        shirt_particles_z = shirt_particles[:, 2]
        close_ratio = 0.05
        z_threshold = shirt_particles_z.max() + (shirt_particles_z.min() - shirt_particles_z.max()) * (1 - close_ratio)
        for i in range(shirt_particles.shape[0]):
            if shirt_particles[i, 2] < z_threshold:
                shirt.solver.fix_particle(i+shirt.particle_start)
    elif config['scene_name'] == "flag":
        shirt = entities[0]
        shirt_particles = shirt.init_particles
        shirt_particles_z = shirt_particles[:, 2]
        close_ratio = 0.9
        z_threshold = shirt_particles_z.max() + (shirt_particles_z.min() - shirt_particles_z.max()) * (1 - close_ratio)
        for i in range(shirt_particles.shape[0]):
            if shirt_particles[i, 2] > z_threshold:
                shirt.solver.fix_particle(i+shirt.particle_start)

        scene.step()
                
    elif config['scene_name'] == "flower":
        cloth = entities[0]
        cloth_particles = cloth.init_particles
        cloth_particles_z = cloth_particles[:, 2]
        z_threshold = np.quantile(cloth_particles_z, 0.01)
        particle_indices = np.where(cloth_particles_z < z_threshold)[0]
        free = cloth.get_free()
        free[particle_indices] = 0
        cloth.set_free(free)

    elif config['scene_name'] == "cake":
        entity = entities[0]
        close_ratio = 0.05
        smoke_particles = entity.init_particles
        smoke_particles_z = smoke_particles[:, 2]
        z_threshold = smoke_particles_z.min() + (smoke_particles_z.max() - smoke_particles_z.min()) * (1 - close_ratio)
        fixed_particles = []
        init_positions = []
        for i in range(smoke_particles.shape[0]):
            if smoke_particles[i, 2] > z_threshold:
                fixed_particles.append(i+entity.particle_start)
                init_positions.append(smoke_particles[i])

                
    cam.start_recording()
    camera_list = config['simulator_config']['camera_list']
    scene_3d.load_camera_params(camera_list)
    



    T = config['simulator_config']['T']
    if round_num >1 and (config['scene_name'] == "tap"):
        i = 0
        for i in range(382):
            scene.emitter.emit(**scene.emitter_config)
            ti.sync()
            scene.step()
        print(f"============ Particles generated for round {round_num} ============")
        # particle_num = scene.emitter.next_particle
        # # set the emitter to the initial position
        # entities[0].activate()
        # xyz = generative_simulation[0]['all_frames_xyz'][-1][:particle_num]
        # # entities[0].set_position(xyz + torch.tensor([0, 0, -config['simulator_config']['lift_height']]).to("cuda"))
        
        # entities[0].set_pos(
        #     f = 1,
        #     pos = xyz
        # )
        # ti.sync()
    if round_num == 3 and (config['scene_name'] == "tap"):
        i = 0
        for i in range(382):
            ti.sync()
            scene.step()
        
        print(f"============ Particles generated for round {round_num} ============")
    # if config['scene_name'] == "flag":
    #     for i in range(100):
    #         ti.sync()
    #         scene.step()




    for i in range(T):
        if config['scene_name'] == "venice":
            direction = np.array([-1.7, 0.2, -0.05])
            entity = entities[0]
            current_pos = entity.get_pos().cpu().numpy()
            entity.set_pos(current_pos + direction * 0.002)
        elif (config['scene_name'] == "jar" or config['scene_name'] == "tap") and hasattr(scene, 'emitter'):
            scene.emitter.emit(**scene.emitter_config)
        elif config['scene_name'] == "dumpling" and round_num == 2:
            # current dof: [ 0.1168, -0.3334, -0.0077, -0.6911, -0.2164, -0.2139]
            entity = entities[1]
            if i <= 60:
                target_dofs = np.array([ 0.1168, -3.3334, -0.0077, -0.9911, -0.2164, -0.2139])
                entity.control_dofs_position(target_dofs, None)
            elif i >= 60:
                target_dofs = np.array([ 3.1168, -0.5334, -3.0077, -1.3911, -0.2164, -0.2139])
                entity.control_dofs_position(target_dofs, None)
            # elif i >= 200:
            #     target_dofs = np.array([ -30.1168, -0.3334, -5.0077, -0.9911, -0.2164, -0.2139])
            #     entity.control_dofs_position(target_dofs, None)
        elif config['scene_name'] == "dumpling" and round_num == 3:
            entity = entities[1]
            # [ 0.5399, -0.4318, -0.0670, -0.7890, -0.5069,  0.1069]
            # if i <= 100:
            #     target_dofs = np.array([ 1.5399, -0.4318, -1.0670, -1.3890, -0.5069,  0.1069])
            # else:
            target_dofs = np.array([ -5.5399, -0.7318, -5.0670, -1.5890, -0.5069,  -0.4069])
            entity.control_dofs_position(target_dofs, None)
            # target_vel = np.array([3, -0.4, -0.5, 0, 0, 0.0])
            # entity.control_dofs_velocity(target_vel, None)
            # target_force = np.array([4, -0.2, 0.5, 0, 0, 0])
            # entity.control_dofs_force(target_force, None)

        elif config['scene_name'] == "tumbler" and round_num == 3:
            entity = entities[0]

            if i < 200:
                entity.set_COM_shift(torch.tensor([[-0.09, -0.09, -0.2]]), None)
            else:
                entity.set_COM_shift(torch.tensor([[-0.18, -0.18, -0.5]]), None)
        elif config['scene_name'] == "tumbler" and round_num == 1:
            entity = entities[0]
            if i <200:
                period = 200
                amplitude = 0.02
                phase = i / period * 2 * np.pi
                x_offset = amplitude * np.sin(phase)
                
                com_shift = torch.tensor([[-0.02-x_offset, -0.03+x_offset, -0.3]])
                entity.set_COM_shift(com_shift, None)
            else:
                entity.set_COM_shift(torch.tensor([[0, -0.06, -1.0]]), None)
        elif config['scene_name'] == "tumbler" and round_num == 2:
            entity = entities[0]
            if i< 500:
                entity.set_COM_shift(torch.tensor([[0.2, -0.1, -0.9]]), None)
            # else:
            #     entity.set_COM_shift(torch.tensor([[0,0, -1.0]]), None)
        elif config['scene_name'] == "block" and round_num == 3:
            entity = entities[0]
            if i < 300:
                entity.set_COM_shift(torch.tensor([[0, 0.4, 0.3]]), None)
            else:
                entity.set_COM_shift(torch.tensor([[0, 0, 0]]), None)
        if config['scene_name'] == "cake" and round_num != 3:
            entity = entities[0]
            current_particles = entity.get_particles()
            for idx, particle_id in enumerate(fixed_particles):
                entity.solver.set_particle_position(particle_id, init_positions[idx])
        elif config['scene_name'] == "cake" and round_num == 3:
            scene.emitter.emit(**scene.emitter_config_1)
            scene.emitter.emit(**scene.emitter_config_2)
        
        elif config['scene_name'] == "castle" and round_num == 1:
            entity = entities[1]
            target_dofs = np.array([0, 2.0, 2.0, 1.9, 0.0, 1.0])
            entity.control_dofs_position(target_dofs, None)

        elif config['scene_name'] == "castle" and round_num == 2:
            entity = entities[1]
            target_dofs = np.array([ 0.0416,  2.1365,  1.2008,  1.5731, -0.1056,  0.4238])
            entity.set_COM_shift(torch.tensor([[0, 0, -2.0]]), None)
            target_vel = np.array([2, 2.0, -5.0, 2.5731, 0.556,  0.4238])
            entity.control_dofs_position(target_vel, None)
        elif config['scene_name'] == "castle" and round_num == 3:
            entity = entities[1]

        elif config['scene_name'] == "castle" and round_num == 4:
            entity = entities[1]

        elif config['scene_name'] == "hockey" and round_num == 2:
            entity = entities[0]
            if i < 100:
                target_dofs = np.array([ 0.2980,  0.2003, -0.1393, -0.6816,  0.3460,  0.1914])
            else:
                target_dofs = np.array([ 0.2980,  -0.3903, -0.1393, -0.6816,  0.3460,  0.1914])
            entity.control_dofs_position(target_dofs, None)

        elif config['scene_name'] == "hockey" and round_num == 3:
            entity = entities[1] 
            if i < 100:
                target_dofs = np.array([-0.5, -0.2,  -0.4, 0,  0.0000e+00, 1.0])
            elif i < 150:
                target_dofs = np.array([-0.4, 0.1,  -2.0, 0,  0, 1.0])
            else:
                target_dofs = np.array([-4.9247e-04, -4.9065e-05,  2.8191e-05, -0.0000e+00,  0.0000e+00, -0.0000e+00])
            entity.control_dofs_position(target_dofs, None)
            
        ti.sync()
        if i % vis_frequency == 0:
            render_out = cam.render()
            for n,entity in enumerate(entities):
                scene_3d.update(i, entity, n)
        scene.step()


    cam.stop_recording(save_to_filename = scene_3d.simulation_dir + f'/object_{round_num}.mp4', fps = 24)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--round_num', default=1, type=int, help='Round number')
    args = parser.parse_args()
    main(args.config, args.round_num)