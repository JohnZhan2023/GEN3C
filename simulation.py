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
# 引入 scipy
from scipy.spatial.transform import Rotation as R

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def load_physical_params(phys_dir: str, frame_id: int) -> torch.Tensor:
    """加载physical_params作为前景高斯点"""
    params_path = os.path.join(phys_dir, f"{frame_id:04d}.npy")
    params = np.load(params_path)
    return torch.from_numpy(params).float()

def load_custom_particles(config, round_num):
    f"""
    Load custom particles from a pt file
    find the pt file starting with generative_simulation and sort
    return a list [dict,dict,dict,...]
    """
    pt_files = glob.glob(os.path.join(config['work_dir'], "generative_simulation", f'round_{round_num-1}.pt'))
    if len(pt_files) == 0:
        return None
    pt_files.sort()
    result = [torch.load(pt_file) for pt_file in pt_files]
    return result

def main(config_path, round_num):
    config = load_config(config_path)
    gs.init(backend=gs.cuda)
    generative_simulation = load_custom_particles(config, round_num)
    if round_num > 1:
        phys_dir = os.path.join(config['work_dir'], 'physical_params', f"round_{round_num-1}")
        particles_vel = load_physical_params(phys_dir, 384)[1]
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

    # 最后才构建场景
    scene.build()
    scene.step()


    entities = scene.entities
    if config['scene_name'] == "cloth":
        cloth = entities[0]
        close_ratio = 0.2
        cloth_1_particles = cloth.init_particles
        cloth_1_particles_z = cloth_1_particles[:, 2]
        z_threshold = cloth_1_particles_z.max() + (cloth_1_particles_z.min() - cloth_1_particles_z.max()) * (1 - close_ratio)
        for i in range(cloth_1_particles.shape[0]):
            if cloth_1_particles[i, 2] < z_threshold:
                cloth.solver.fix_particle(i+cloth.particle_start)
    simulation_entity_id = config['simulator_config']['simulation_entity_id']
    entities = [entities[i] for i in simulation_entity_id]

    # 先加载和设置粒子数据
    if generative_simulation is not None and round_num > 1:
        print(f"============ loading config from round{round_num-1} ============")
        for i, generative_simulation_i in enumerate(generative_simulation):
            if config['scene_name'] not in ["apple"]:
                entities[i].activate()  # 激活实体
                # 设置位置和速度
                entities[i].set_position(generative_simulation_i['xyz'] + torch.tensor([0, 0, -config['simulator_config']['lift_height']]).to("cuda"))
                # entities[i].set_velocity(generative_simulation_i['velocity'])
                entities[i].set_velocity(particles_vel)
            else:
                # 1. 载入初始状态
                result = np.load(os.path.join(phys_dir, "qpos.npy"))
                qpos_initial = result[:7]
                vel_6d = result[7:]

                # 2. 从你的生成模型中获取额外的变换
                p_add = generative_simulation_i['rigid_translation'].cpu().detach().numpy()
                # 假设你的四元数格式是 [w, x, y, z]，而scipy需要 [x, y, z, w]
                q_add_wxyz = generative_simulation_i['rigid_rotation'].cpu().detach().numpy()
                q_add_xyzw = q_add_wxyz[[1, 2, 3, 0]]

                # 3. 分解初始的 qpos
                p_initial = qpos_initial[:3]
                q_initial_wxyz = qpos_initial[3:]
                q_initial_xyzw = q_initial_wxyz[[1, 2, 3, 0]]

                # 4. 建立 Scipy Rotation 物件
                initial_rot = R.from_quat(q_initial_xyzw)
                add_rot = R.from_quat(q_add_xyzw)

                # 5. 计算最终的变换
                # 最终旋转 = 附加旋转 * 初始旋转
                final_rot = add_rot * initial_rot

                # 最终位置 = 初始位置 + (用初始旋转去转动附加的平移)
                final_p = p_initial + initial_rot.apply(p_add)

                # 6. 组合成新的 qpos
                qpos_final = np.zeros(7)
                qpos_final[:3] = final_p
                # 将scipy的结果转回 [w, x, y, z] 格式
                final_q_xyzw = final_rot.as_quat()
                qpos_final[3:] = final_q_xyzw[[3, 0, 1, 2]]

                # 7. 设定实体的最终状态
                entities[i].set_qpos(qpos_final)
                entities[i].set_dofs_velocity(vel_6d)
                
        scene.step()
    cam.start_recording()
    camera_list = config['simulator_config']['camera_list']
    scene_3d.load_camera_params(camera_list)
    



    T = config['simulator_config']['T']

    for i in range(T):
        # 更新实体
        if config['scene_name'] == "venice":
            direction = np.array([-1.7, 0.2, -0.05])
            entity = entities[0]
            current_pos = entity.get_pos().cpu().numpy()
            entity.set_pos(current_pos + direction * 0.002)
        elif config['scene_name'] == "jar" and hasattr(scene, 'emitter'):
            # 每帧发射液体
            scene.emitter.emit(**scene.emitter_config)
        elif config['scene_name'] == "dumpling" and round_num == 2:
            entity = entities[1]
            entity = 
        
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