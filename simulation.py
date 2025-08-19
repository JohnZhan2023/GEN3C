import taichi as ti
import torch
import pickle
import yaml
import math
from utils.Scene_3d import Scene_3d
import genesis as gs
from simulation_config import config_scene_3d
import time

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main(config_path):
    config = load_config(config_path)
    gs.init(backend=gs.cuda)

    scene_3d = Scene_3d(work_dir=config['work_dir'], bottom_threshold=config['simulator_config']['bottom_threshold'])

    vis_frequency = 8

    scene = config_scene_3d(config, scene_3d)
    entities = scene.entities
    simulation_entity_id = config['simulator_config']['simulation_entity_id']
    entities = [entities[i] for i in simulation_entity_id]

    if config['simulator_config']['camera_pos'] is not None:
        camera_pos = config['simulator_config']['camera_pos']
    else:
        camera_pos = (2.0, -1.0, 0.5)
    cam = scene.add_camera(
        res    = (512, 512),
        pos    = camera_pos,
        lookat = (0, 0, 0.0),
        fov    = 60,
        GUI    = False
    )

    scene.build()
    cam.start_recording()
    camera_list = config['simulator_config']['camera_list']
    scene_3d.load_camera_params(camera_list)



    T = config['simulator_config']['T']

    for i in range(T):
        scene.step()
        
        if i % vis_frequency == 0:
            render_out = cam.render()
            for entity in entities:
                scene_3d.update(i, entity)
    cam.stop_recording(save_to_filename = scene_3d.simulation_dir + '/object.mp4', fps = 90)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    args = parser.parse_args()
    main(args.config)