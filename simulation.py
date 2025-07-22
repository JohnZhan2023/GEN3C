import taichi as ti
import torch
import pickle
import yaml
import math
from utils.Scene_3d import Scene_3d
import genesis as gs

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main(config_path):
    config = load_config(config_path)
    gs.init(backend=gs.cuda)

    scene_3d = Scene_3d(work_dir=config['work_dir'], bottom_threshold=config['simulator_config']['bottom_threshold'])

    vis_frequency = 8

    # 从YAML加载模拟器配置
    sim_config = config['simulator_config']
    material_config = sim_config['material']

    # 确保材料参数是浮点数
    E = float(material_config['E'])
    nu = float(material_config['nu'])
    rho = float(material_config['rho'])
    mu = float(material_config['mu'])
    viscous = bool(material_config['viscous'])

    # 从YAML加载边界并转换为元组
    min_bound = tuple(float(x) for x in sim_config['min_bound'])
    max_bound = tuple(float(x) for x in sim_config['max_bound'])

    scene = gs.Scene(
        show_viewer = False,
        sim_options=gs.options.SimOptions(
            dt = float(sim_config['dt']),
            substeps = int(sim_config['substeps']),
        ),
        vis_options = gs.options.VisOptions(
            show_world_frame = True,
            world_frame_size = 1.0,
            show_link_frame  = False,
            show_cameras     = False,
            plane_reflection = True,
            ambient_light    = (0.1, 0.1, 0.1),
            visualize_mpm_boundary = True,
        ),
        renderer=gs.renderers.Rasterizer(),
        mpm_options = gs.options.MPMOptions(
            lower_bound = min_bound,
            upper_bound = max_bound,
            grid_density = int(sim_config['grid_density']),
            particle_size = float(sim_config['particle_size']),
            gravity = (0, 0, -9.8),
        )
    )
    @ti.func
    def force_func(pos, vel, t, i):
        force = ti.Vector([0.0, 0.0, 0.0], dt=gs.ti_float)
        return force

    force_field = gs.force_fields.Custom(force_func)
    force_field.activate()
    scene.add_force_field(force_field)

    jam = scene.add_entity(
        material = gs.materials.MPM.Liquid(
            E = E,
            nu = nu,
            rho = rho,
            viscous = viscous,
            mu = mu,
            sampler = "pbs",
        ),
        morph = gs.morphs.Mesh(file=scene_3d.mesh_path, pos = (0, 0, -sim_config['lift_height']), euler = (0, 0, 0))
    )

    plane = scene.add_entity(gs.morphs.Plane(
        pos = (0, 0, 0),
        euler = (0, sim_config['tilt_angle'], 0)
    ))

    cam = scene.add_camera(
        res    = (576, 576),
        pos    = (-1.5, 0.0, 1.0),
        lookat = (0, 0, 0.0),
        fov    = 60,
        GUI    = False
    )

    scene.build()
    cam.start_recording()
    camera_list = config['simulator_config']['camera_list']
    scene_3d.load_camera_params(camera_list)

    start_mesh_pos = jam.solver.vverts_render.pos.to_numpy()
    scene_3d.init_mesh_pos(start_mesh_pos)


    T = config['simulator_config']['T']

    for i in range(T):
        scene.step()
        render_out = cam.render()
        if i % vis_frequency == 0:
            scene_3d.update(i, jam)


    # scene_3d.imgs2video(fps=24)
    cam.stop_recording(save_to_filename = scene_3d.simulation_dir + '/object.mp4', fps = 90)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    args = parser.parse_args()
    main(args.config)