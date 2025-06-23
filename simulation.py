import taichi as ti
import torch
import pickle
from utils.Scene_3d import Scene_3d
import genesis as gs

gs.init(backend=gs.cuda)

scene_3d = Scene_3d(work_dir="3d_result/jam_4")

vis_frequency = 3

# 液体友好的参数 - 显著增加粘度
config = {
    'MPM_E': 5e4,         # 进一步增加刚度，从1e4提高到5e4
    'MPM_nu': 0.45,       # 进一步增加泊松比，从0.4提高到0.45
    'MPM_rho': 1000,      # 密度保持不变
    'MPM_viscous': True,  # 保持启用粘性
}

# 更大边界，更低网格密度
min_bound = (-0.600, -0.388, -0.288) 
max_bound = (0.448, 0.561, 0.294) 

# 计算中心点
center = tuple((min_bound[i] + max_bound[i])/2 for i in range(3))

# 计算每个维度的大小
size = tuple(max_bound[i] - min_bound[i] for i in range(3))

# 扩大两倍后的边界
min_bound = tuple(center[i] - size[i] for i in range(3))
max_bound = tuple(center[i] + size[i] for i in range(3))

scene = gs.Scene(
    show_viewer = False,
    sim_options=gs.options.SimOptions(
        dt = 5e-4,        # 更稳定的时间步长
        substeps = 10,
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
        grid_density = 32,      # 大幅降低
        particle_size = 0.01,   # 增大粒子
        gravity = (0, 0, -9.8), # 适中的重力
    )
)

# 添加一个简单的水平向右的力场
@ti.func
def force_func(pos, vel, t, i):
    force = ti.Vector([0.0, 0.0, 0.0], dt=gs.ti_float)
    return force

force_field = gs.force_fields.Custom(force_func)
force_field.activate()
scene.add_force_field(force_field)

# 最简单的方法：直接获取最低z坐标
vertices = scene_3d.mesh.vertices
lowest_point_z = vertices[:, 2].min()
print(f"最低点z坐标: {lowest_point_z}")

jam = scene.add_entity(
    material = gs.materials.MPM.Liquid(
        E = config['MPM_E'],
        nu = config['MPM_nu'],
        rho = config['MPM_rho'],
        viscous = config['MPM_viscous'],
        mu = 20000.0,           # 大幅增加粘性系数，从1000提高到5000
    ),
    morph = gs.morphs.Mesh(file=scene_3d.mesh_path, pos = (0, 0, -lowest_point_z))
)

plane = scene.add_entity(gs.morphs.Plane(
    pos = (0, 0, 0),
))

cam = scene.add_camera(
    res    = (576, 576),
    pos    = (0.0, -2.5, 0.0),
    lookat = (0, 0, 0.0),
    fov    = 30,
    GUI    = False
)

scene.build()
cam.start_recording()
camera_params = scene_3d.load_camera_params(0)
camtoworld = torch.from_numpy(camera_params[1]).to(scene_3d.device)
K = torch.from_numpy(camera_params[0]).to(scene_3d.device)

start_mesh_pos = jam.solver.vverts_render.pos.to_numpy()
scene_3d.init_mesh_pos(start_mesh_pos)
for i in range(300):
    scene.step()
    render_out = cam.render()
    if i % vis_frequency == 0:
        current_mesh_pos = jam.solver.vverts_render.pos.to_numpy()
        # make it a tensor
        current_mesh_pos = torch.from_numpy(current_mesh_pos).to(scene_3d.device)
        scene_3d.update_gs_pos(current_mesh_pos)


        render_results = scene_3d.render_combined_scene(torch.linalg.inv(camtoworld), K, 576, 576)
        scene_3d.save_renders(render_results, f"render_{i:04d}")

scene_3d.save_4dgs(f"4dgs")
scene_3d.imgs2video(fps=30)
cam.stop_recording(save_to_filename = scene_3d.simulation_dir + '/object.mp4', fps = 90)