
import genesis as gs
import taichi as ti
import numpy as np
import math

# 风力函数定义 - 参考Genesis/test_clothes_two.py


@ti.func
def force_func_tap_wind(pos, vel, t, i):
    # 初始化返回值为零向量（t小的时候全是0）
    acceleration = ti.Vector.zero(gs.ti_float, 3)
    # 只有当 t > 2*383 时才计算风力
    if t > 2*383*11e-4:
        # 风力参数设置
        wind_center = ti.Vector([0.0, 0, -0.4], dt=gs.ti_float)  # 风力中心位置
        wind_radius = 10.0   # 风力影响半径
        
        # 计算距离
        dist = (pos - wind_center).norm()
        
        # 如果在风力影响范围内
        if dist < wind_radius:
            # 计算距离衰减因子
            falloff = 1.0 - (dist / wind_radius)
            falloff = falloff * falloff  # 二次衰减
            
            wind_x_strength = 15  # 恒定风力强度
            wind_x = ti.Vector([0, -1, 0.0], dt=gs.ti_float)
            force_x = wind_x * wind_x_strength * falloff

            # 组合所有风力
            acceleration = force_x 
    
    return acceleration
@ti.func
def force_func_clothes_two(pos, vel, t, i):
    # 风力参数设置
    wind_center = ti.Vector([-2.0, -2, 0.0], dt=gs.ti_float)  # 风力中心位置
    wind_radius = 4.0   # 风力影响半径
    
    # 计算距离
    dist = (pos - wind_center).norm()
    
    # 创建风力加速度
    acceleration = ti.Vector.zero(gs.ti_float, 3)
    
    # 如果在风力影响范围内
    if dist < wind_radius:
        # 计算距离衰减因子
        falloff = 1.0 - (dist / wind_radius)
        falloff = falloff * falloff  # 二次衰减
        
        # 1. 主要水平风力 - 每200个时间单位切换方向
        wind_x_strength = 0.05  # 恒定风力强度
        # 计算风向切换：每200个时间单位切换一次
        direction_switch = ti.floor(t / 10.0)  # 每200个时间单位增加1
        # 根据切换次数决定风向：偶数次向右，奇数次向左
        wind_direction = 1.0 if (direction_switch % 2) == 0 else -1.0
        wind_x = ti.Vector([wind_direction, 0.0, 0.5], dt=gs.ti_float)
        force_x = wind_x * wind_x_strength * falloff

        # 组合所有风力
        acceleration = force_x 
    
    return acceleration

@ti.func
def flower_wind(pos, vel, t, i):
    # 风力参数设置
    wind_center = ti.Vector([0.0, 0, 1.0], dt=gs.ti_float)  # 风力中心位置
    wind_radius = 0.6   # 风力影响半径
    
    # 计算距离
    dist = (pos - wind_center).norm()
    
    # 创建风力加速度
    acceleration = ti.Vector.zero(gs.ti_float, 3)
    
    # 如果在风力影响范围内
    if dist < wind_radius:
        # 计算距离衰减因子
        falloff = 1.0 - (dist / wind_radius)
        falloff = falloff * falloff  # 二次衰减
        
        # 1. 主要水平风力 - 每200个时间单位切换方向
        wind_x_strength = 700.0  # 恒定风力强度
        # 计算风向切换：每200个时间单位切换一次
        direction_switch = ti.floor((t+200) / 300.0)  # 每200个时间单位增加1
        # 根据切换次数决定风向：偶数次向右，奇数次向左
        wind_direction = 1.0 if (direction_switch % 2) == 0 else -1.0
        wind_x = ti.Vector([wind_direction, 0.5, 0.0], dt=gs.ti_float)
        force_x = wind_x * wind_x_strength * falloff

        # 组合所有风力
        acceleration = force_x 
    
    return acceleration

@ti.func
def flower_wind_2(pos, vel, t, i):
    # 风力参数设置
    wind_center = ti.Vector([1.0, 0, 1.0], dt=gs.ti_float)  # 风力中心位置
    wind_radius = 1.2   # 风力影响半径
    
    # 计算距离
    dist = (pos - wind_center).norm()
    
    # 创建风力加速度
    acceleration = ti.Vector.zero(gs.ti_float, 3)
    
    # 如果在风力影响范围内
    if dist < wind_radius:
        # 计算距离衰减因子
        falloff = 1.0 - (dist / wind_radius)
        falloff = falloff * falloff  # 二次衰减
        
        # 1. 主要水平风力 - 每200个时间单位切换方向
        wind_x_strength = 900.0  # 恒定风力强度
        # 计算风向切换：每200个时间单位切换一次
        direction_switch = ti.floor((t) / 600.0)  # 每200个时间单位增加1
        # 根据切换次数决定风向：偶数次向右，奇数次向左
        wind_direction = 1.0 if (direction_switch % 2) == 0 else -1.0
        wind_x = ti.Vector([-1.0, -wind_direction, 1.0], dt=gs.ti_float)
        force_x = wind_x * wind_x_strength * falloff

        # 组合所有风力
        acceleration = force_x 
    
    return acceleration

@ti.func
def flower_wind_3(pos, vel, t, i):
    # 风力参数设置
    wind_center = ti.Vector([0.0, 0.0, 1.0], dt=gs.ti_float)  # 风力中心位置
    wind_radius = 0.9   # 风力影响半径
    
    # 计算距离
    dist = (pos - wind_center).norm()
    
    # 创建风力加速度
    acceleration = ti.Vector.zero(gs.ti_float, 3)
    
    # 如果在风力影响范围内
    if dist < wind_radius:
        # 计算距离衰减因子
        falloff = 1.0 - (dist / wind_radius)
        falloff = falloff * falloff  # 二次衰减
        
        # 1. 主要水平风力 - 每200个时间单位切换方向
        wind_x_strength = 800.0  # 恒定风力强度
        # 计算风向切换：每200个时间单位切换一次
        direction_switch = ti.floor((t) / 600.0)  # 每200个时间单位增加1
        # 根据切换次数决定风向：偶数次向右，奇数次向左
        wind_direction = 1.0 if (direction_switch % 2) == 0 else -1.0
        wind_x = ti.Vector([0.0, 0, -1.0], dt=gs.ti_float)
        force_x = wind_x * wind_x_strength * falloff

        # 组合所有风力
        acceleration = force_x 
    
    return acceleration

@ti.func
def anti_gravity(pos, vel, t, i):

    # 创建风力加速度
    acceleration = ti.Vector.zero(gs.ti_float, 3)
    
        
    # 1. 主要水平风力 - 每200个时间单位切换方向
    wind_x_strength = 9.8  # 恒定风力强度

    wind_x = ti.Vector([0.0, 0.0, 1.0], dt=gs.ti_float)
    force_x = wind_x  * wind_x_strength * t / 0.21

    # 组合所有风力
    acceleration = force_x 
    
    return acceleration

@ti.func
def tilt_tumbler(pos, vel, t, i):
    # 创建风力加速度
    acceleration = ti.Vector.zero(gs.ti_float, 3)
    
    # 1. 主要水平风力
    wind_x_strength = 9.8  # 风力强度
    
    # 创建一个向左的力 (-x方向)
    wind_x = ti.Vector([-1.0, 0.0, 0.0], dt=gs.ti_float)  # 修改为向左的方向
    
    # 只在物体上半部分施加力
    height_threshold = 1.0  # 这个值需要根据您的tumbler大小调整
    if pos[2] > height_threshold:  # 如果在上半部分
        force_x = wind_x * wind_x_strength
    else:
        force_x = ti.Vector([0.0, 0.0, 0.0], dt=gs.ti_float)
    
    # 组合所有风力
    acceleration = force_x
    
    return acceleration

@ti.func
def clay_wind_1(pos, vel, t, i):
    # 风力参数设置
    wind_center = ti.Vector([0.0, 0, 1.0], dt=gs.ti_float)  # 风力中心位置
    wind_radius = 2.0   # 风力影响半径
    
    # 计算距离
    dist = (pos - wind_center).norm()
    acceleration = ti.Vector.zero(gs.ti_float, 3)
    if dist < wind_radius:
        falloff = 1.0 - (dist / wind_radius)
        falloff = falloff * falloff  # 二次衰减
        wind_x_strength = 100.0  # 恒定风力强度
        wind_x = ti.Vector([0.0, 0.0, -1.0], dt=gs.ti_float)
        force_x = wind_x * wind_x_strength * falloff
        acceleration = force_x
    return acceleration

@ti.func
def clay_wind_2(pos, vel, t, i):
    # 风力参数设置
    wind_center = ti.Vector([0.0, 0, 1.0], dt=gs.ti_float)  # 风力中心位置
    wind_radius = 2.0   # 风力影响半径
    
    # 计算距离
    dist = (pos - wind_center).norm()
    acceleration = ti.Vector.zero(gs.ti_float, 3)
    if dist < wind_radius:
        falloff = 1.0 - (dist / wind_radius)
        falloff = falloff * falloff  # 二次衰减
        wind_x_strength = 50.0  # 恒定风力强度
        wind_x = ti.Vector([1.0, 1.0, 0.0], dt=gs.ti_float)
        force_x = wind_x * wind_x_strength * falloff
        acceleration = force_x
    return acceleration

@ti.func
def clay_wind_3(pos, vel, t, i):
    # 风力参数设置
    wind_center = ti.Vector([0.0, 0, 1.0], dt=gs.ti_float)  # 风力中心位置
    wind_radius = 2.0   # 风力影响半径
    
    # 计算距离
    dist = (pos - wind_center).norm()
    acceleration = ti.Vector.zero(gs.ti_float, 3)
    if dist < wind_radius:
        falloff = 1.0 - (dist / wind_radius)
        falloff = falloff * falloff  # 二次衰减
        wind_x_strength = 150.0  # 恒定风力强度
        wind_x = ti.Vector([-1.0, -1.0, -1.0], dt=gs.ti_float)
        force_x = wind_x * wind_x_strength * falloff
        acceleration = force_x
    return acceleration


def config_scene_3d(config, scene_3d):
    if config["scene_name"] == "jam_2":
        sim_config = config['simulator_config']
        
        # 从entities列表中获取第一个实体配置
        entity_config = sim_config['entities'][0]
        material_config = entity_config['material']
        transform_config = entity_config['transform']
        
        # 确保材料参数是浮点数
        E = float(material_config['E'])
        nu = float(material_config['nu'])
        rho = float(material_config['rho'])
        mu = float(material_config['mu'])
        viscous = bool(material_config.get('viscous', True))

        # 从YAML加载边界并转换为元组
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        if scene_3d.round_num == 1:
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
                    particle_size = float(entity_config['particle_size']),
                    gravity = (0, 0, -9.8),
                )
            )
            force_field = gs.force_fields.Custom(anti_gravity)
            force_field.activate()
            scene.add_force_field(force_field = force_field)
        elif scene_3d.round_num == 2:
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
                    particle_size = float(entity_config['particle_size']),
                    gravity = (0, 0, 0),
                )
            )
        
            force_field = gs.force_fields.Wind(
                direction = (0, 1, 0),
                strength = 3.0,
                radius = 0.8,
                center = (0, 0, 1),
            )
            force_field.activate()
            scene.add_force_field(force_field = force_field)
        elif scene_3d.round_num == 3:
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
                    particle_size = float(entity_config['particle_size']),
                    gravity = (0, 0, 0),
                )
            )
        
            force_field = gs.force_fields.Wind(
                direction = (0, -1, 0),
                strength = 7.0,
                radius = 0.9,
                center = (0, 0, 1),
            )
            force_field.activate()
            scene.add_force_field(force_field = force_field)

        jam = scene.add_entity(
            material = gs.materials.MPM.Liquid(
                E = E,
                nu = nu,
                rho = rho,
                viscous = viscous,
                mu = mu,
                sampler = "pbs",
            ),
            morph = gs.morphs.Mesh(file=scene_3d.mesh_path, pos = (0, 0, -transform_config['lift_height']), euler = (0, 0, 0))
        )

        plane = scene.add_entity(gs.morphs.Plane(
            pos = (0, 0, 0),
            euler = (0, sim_config['tilt_angle'], 0)
        ))
        return scene
        
    if config["scene_name"] == "smoke":
        sim_config = config['simulator_config']
        material_config = sim_config['material']
        
        # 从YAML加载边界并转换为元组
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt = float(sim_config['dt']),
                substeps = int(sim_config['substeps']),
                gravity = (0, 0, 0),
            ),
            vis_options = gs.options.VisOptions(
                show_world_frame = True,
                world_frame_size = 1.0,
                show_link_frame  = False,
                show_cameras     = False,
                plane_reflection = True,
                ambient_light    = (0.1, 0.1, 0.1),
            ),
            renderer=gs.renderers.Rasterizer(),
            pbd_options=gs.options.PBDOptions(
                lower_bound = min_bound,
                upper_bound = max_bound,
                gravity = (0, 0, -9.8),  # 向上的重力使烟雾上升
                particle_size = float(sim_config['particle_size']),
            ),
        )
        
        # 使用PBD.Liquid材料模拟烟雾效果
        smoke = scene.add_entity(
            material = gs.materials.PBD.Liquid(
                rho = float(material_config['rho']),  # 密度
                density_relaxation = float(material_config['density_relaxation']),  # 密度松弛参数
                viscosity_relaxation = float(material_config['viscosity_relaxation']),  # 粘度松弛参数
            ),
            morph = gs.morphs.Mesh(file=scene_3d.mesh_path, pos = (0, 0, -sim_config['lift_height']), euler = (0, 0, 0)),
            surface = gs.surfaces.Default(
                color = (0.7, 0.7, 0.7, 0.5),  # 烟雾的颜色和透明度
                vis_mode = 'particle',  # 使用粒子模式可视化
            )
        )
        
        return scene
    if config["scene_name"] == "smoke_3":
        sim_config = config['simulator_config']
        
        # 从YAML加载边界并转换为元组
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt = float(sim_config['dt']),
                substeps = int(sim_config['substeps']),
                gravity = (0, 0, -9.8),  # 使用标准重力
            ),
            vis_options = gs.options.VisOptions(
                show_world_frame = True,
                world_frame_size = 1.0,
                show_link_frame  = False,
                show_cameras     = False,
                plane_reflection = True,
                ambient_light    = (0.1, 0.1, 0.1),
            ),
            renderer=gs.renderers.Rasterizer(),
             pbd_options = gs.options.PBDOptions(
                lower_bound = min_bound,
                upper_bound = max_bound,
                particle_size = float(sim_config["entities"][0]['particle_size']),
                gravity = (0, 0, 9.8),
            )
        )
        
        # 创建实体列表
        entities = []
        for entity_config in sim_config['entities']:
            material_config = entity_config['material']
            transform_config = entity_config['transform']
            visual_config = entity_config['visual']
            
            entity = scene.add_entity(
                material = gs.materials.PBD.Liquid(
                    rho = float(material_config['rho']),
                    density_relaxation = float(material_config['density_relaxation']),
                    viscosity_relaxation = float(material_config['viscosity_relaxation']),
                ),
                morph = gs.morphs.Mesh(
                    file=scene_3d.mesh_path,  # mesh_path将在运行时设置
                    pos = (
                        transform_config['position'][0],
                        transform_config['position'][1],
                        transform_config['position'][2]
                    ),
                    euler = tuple(transform_config['rotation'])
                ),
                surface = gs.surfaces.Default(
                    color = tuple(visual_config['color']),  # 颜色和透明度
                    vis_mode = 'particle',  # 使用粒子模式可视化
                )
            )
            entities.append(entity)

        # force_field_vortex = gs.force_fields.Custom(force_smoke)
        # force_field_vortex.activate()
        # scene.add_force_field(force_field = force_field_vortex)
        wind_force_center = (
            min_bound[0],
            (list(max_bound)[1] + list(min_bound)[1]) / 2,
            max_bound[2],
        )
        wind_force_radius = (list(max_bound)[0] - list(min_bound)[0]) * 10.
        wind_force_direction = (
            1,
            0,
            -1
        )
        force_field = gs.force_fields.Wind(
            direction = wind_force_direction,
            strength = 6.0,
            radius = wind_force_radius,
            center = wind_force_center,
        )
        force_field.activate()
        scene.add_force_field(
            force_field = force_field
        )

        return scene

    if config["scene_name"] == "smoke_2":
        sim_config = config['simulator_config']
        
        # 从YAML加载边界并转换为元组
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt = float(sim_config['dt']),
                substeps = int(sim_config['substeps']),
                gravity = (0, 0, -9.8),  # 使用标准重力
            ),
            vis_options = gs.options.VisOptions(
                show_world_frame = True,
                world_frame_size = 1.0,
                show_link_frame  = False,
                show_cameras     = False,
                plane_reflection = True,
                ambient_light    = (0.1, 0.1, 0.1),
            ),
            renderer=gs.renderers.Rasterizer(),
            pbd_options=gs.options.PBDOptions(
                lower_bound = min_bound,
                upper_bound = max_bound,
                particle_size = float(sim_config['entities'][0]['particle_size']),
                gravity = (0, 0, 10),  # 向上的重力使烟雾上升
            ),
        )
        
        # 创建实体列表
        entities = []
        for entity_config in sim_config['entities']:
            material_config = entity_config['material']
            transform_config = entity_config['transform']
            visual_config = entity_config['visual']
            
            # 创建实体
            entity = scene.add_entity(
                material = gs.materials.PBD.Liquid(
                    rho = float(material_config['rho']),
                    density_relaxation = float(material_config.get('density_relaxation', 0.01)),
                    viscosity_relaxation = float(material_config.get('viscosity_relaxation', 0.4)),
                ),
                morph = gs.morphs.Mesh(
                    file=scene_3d.mesh_path,  # mesh_path将在运行时设置
                    pos = (
                        transform_config['position'][0],
                        transform_config['position'][1],
                        transform_config['position'][2] - transform_config['lift_height']
                    ),
                    euler = tuple(transform_config['rotation'])
                ),
                surface = gs.surfaces.Default(
                    color = tuple(visual_config['color']),  # 颜色和透明度
                    vis_mode = 'particle',  # 使用粒子模式可视化
                )
            )
            entities.append(entity)
        
        return scene
    if config["scene_name"] == "apple":
        sim_config = config['simulator_config']
        
        # 从YAML加载边界并转换为元组
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        if scene_3d.round_num == 1:
            
            scene = gs.Scene(
                show_viewer = False,
                sim_options=gs.options.SimOptions(
                    dt = float(sim_config['dt']),
                    substeps = int(sim_config['substeps']),
                    gravity = (-1.9, -1.9, 6),
                ),
                vis_options = gs.options.VisOptions(
                    show_world_frame = True,
                    world_frame_size = 1.0,
                    show_link_frame  = False,
                    show_cameras     = False,
                    plane_reflection = True,
                    ambient_light    = (0.1, 0.1, 0.1),
                ),
                renderer=gs.renderers.Rasterizer(),
                rigid_options=gs.options.RigidOptions(
                    enable_collision = True,
                    enable_self_collision = False,
                    contact_resolve_time = 0.02,  # 避免刚体接触求解器过于刚性
                    gravity = (-1.9, -1.9, 6),
                )
            )
        elif scene_3d.round_num == 2:
            scene = gs.Scene(
                show_viewer = False,
                sim_options=gs.options.SimOptions(
                    dt = float(sim_config['dt']),
                    substeps = int(sim_config['substeps']),
                    gravity = (6, 6, 6),
                ),
                vis_options = gs.options.VisOptions(
                    show_world_frame = True,
                    world_frame_size = 1.0,
                    show_link_frame  = False,
                    show_cameras     = False,
                    plane_reflection = True,
                    ambient_light    = (0.1, 0.1, 0.1),
                ),
                renderer=gs.renderers.Rasterizer(),
                rigid_options=gs.options.RigidOptions(
                    enable_collision = True,
                    enable_self_collision = False,
                    contact_resolve_time = 0.02,  # 避免刚体接触求解器过于刚性
                    gravity = (8, 4, 6),
                )
            )
            # force_field = gs.force_fields.Wind(
            #     direction = (0, -1, 0),
            #     strength = 100.0,
            #     radius = 10.0,
            #     center = (0, 0, 0),
            # )
            # force_field.activate()
            # scene.add_force_field(force_field = force_field)
        elif scene_3d.round_num == 3:
            scene = gs.Scene(
                show_viewer = False,
                sim_options=gs.options.SimOptions(
                    dt = float(sim_config['dt']),
                    substeps = int(sim_config['substeps']),
                    gravity = (-30, -8, 20),
                ),
                vis_options = gs.options.VisOptions(
                    show_world_frame = True,
                    world_frame_size = 1.0,
                    show_link_frame  = False,
                    show_cameras     = False,
                    plane_reflection = True,
                    ambient_light    = (0.1, 0.1, 0.1),
                ),
                renderer=gs.renderers.Rasterizer(),
                rigid_options=gs.options.RigidOptions(
                    enable_collision = True,
                    enable_self_collision = False,
                    contact_resolve_time = 0.02,  # 避免刚体接触求解器过于刚性
                    gravity = (-30, -8, 20),
                )
            )
        # 添加苹果实体（刚体）
        apple = scene.add_entity(
            material = gs.materials.Rigid(
                coup_friction = 0.1,
                coup_softness = 0.002,
                friction = 0.9
            ),
            morph = gs.morphs.Mesh(
                file="3d_result/apple/segment.obj", 
                euler = (90, -30, 0),
                scale = (0.231, 0.231, 0.231),
                pos = (0, 0, -sim_config['lift_height']),
            ),
            surface = gs.surfaces.Default(
                color = (0.2, 0.4, 0.8, 1.0),
                vis_mode = "visual",
            )
        )

        # 添加地面平面（刚体）
        plane = scene.add_entity(
            material = gs.materials.Rigid(
                friction = 0.6,  # 地面摩擦系数
                coup_friction = 0.1,
                coup_softness = 0.6,
            ),
            morph = gs.morphs.Plane(
                pos = (0, 0, 0.6),
                euler = (180, sim_config['tilt_angle'], 0)
            )
        )
        
        return scene
    if config["scene_name"] == "cloth":
        sim_config = config['simulator_config']
        lower_bound = tuple(float(x) for x in sim_config['min_bound'])
        upper_bound = tuple(float(x) for x in sim_config['max_bound'])
        
        # 创建场景对象
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt       = config['simulator_config']['dt'],
                substeps = config['simulator_config']['substeps'],
            ),
            pbd_options=gs.options.PBDOptions(
                lower_bound = lower_bound,
                upper_bound = upper_bound,
                particle_size = float(sim_config['entities'][0]['particle_size']),
                gravity = (0.0, 0.0, 0.0),  
            ),
        )
        
        # 添加布料实体
        cloth = scene.add_entity(
            material = gs.materials.PBD.Cloth(
                    rho = 5,                           # 极限密度，使布料非常重和硬
                    bending_compliance=1e-5,           # 极限弯曲柔顺性，几乎不允许弯曲变形

            ),
            morph = gs.morphs.Mesh(
                # file = scene_3d.mesh_path,
                file = "3d_result/cloth/mesh.obj",
                scale = (0.428, 0.428, 0.428),
                euler = (-90, 0, -30),
                pos = (0.4, 0.4, 0),
            )
        )     

        # # 添加风力场到场景
        force_field_vortex = gs.force_fields.Custom(force_func_clothes_two)
        force_field_vortex.activate()
        scene.add_force_field(force_field = force_field_vortex)


        return scene
    if config["scene_name"] == "venice":
        sim_config = config['simulator_config']
        
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt = float(sim_config['dt']),
                substeps = int(sim_config['substeps']),
            ),
        )
        scene.add_entity(
            material = gs.materials.Rigid(
                friction = 0.5,  # 摩擦系数
                coup_friction = 0.1,  # 耦合摩擦系数
                coup_softness = 0.002,  # 耦合柔软度
            ),
            morph = gs.morphs.Mesh(
                file = scene_3d.mesh_path,
            )
        )
        return scene

    if config["scene_name"] == "snow_man":
        sim_config = config['simulator_config']
        
        # 从YAML加载边界并转换为元组
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])

        # 构建场景：使用MPM让雪颗粒在重力作用下下落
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
                visualize_mpm_boundary = True,  # 显示MPM边界
            ),
            renderer=gs.renderers.Rasterizer(),
            mpm_options=gs.options.MPMOptions(
                lower_bound = min_bound,
                upper_bound = max_bound,
                particle_size = float(sim_config['entities'][0]['particle_size']),
                gravity = (0, 0, -9.8),  # 重力向下
            ),
        )

        # 创建雪实体（使用MPM.Snow材料），参考test_snow_man.py的实现
        entities = []
        for entity_config in sim_config['entities']:
            material_config = entity_config['material']
            transform_config = entity_config['transform']
            visual_config = entity_config['visual']

            # 使用MPM.Snow材料，提供更真实的雪物理特性
            entity = scene.add_entity(
                material = gs.materials.MPM.Snow(
                    E = float(material_config.get('E', 8e5)),          # 弹性模量
                    nu = float(material_config.get('nu', 0.2)),        # 泊松比
                    rho = float(material_config.get('rho', 2000.0)),   # 密度
                    yield_lower = float(material_config.get('yield_lower', 0.025)),  # 屈服下限
                    yield_higher = float(material_config.get('yield_higher', 0.0045)), # 屈服上限
                ),
                morph = gs.morphs.Mesh(
                    file=scene_3d.mesh_path,
                    euler = tuple(transform_config['rotation']),
                    pos = (
                        transform_config['position'][0],
                        transform_config['position'][1],
                        transform_config['position'][2] - sim_config.get('lift_height', 0.0)
                    )
                ),
                surface = gs.surfaces.Default(
                    color = tuple(visual_config.get('color', (0.2, 0.4, 0.8, 1.0))),  # 蓝色，参考test_snow_man.py
                    vis_mode = 'particle',
                )
            )
            entities.append(entity)

        # 地面平面，承接落下的雪
        scene.add_entity(gs.morphs.Plane(
            pos = (0, 0, 0),
            euler = (0, float(sim_config.get('tilt_angle', 0.0)), 0)
        ))
        wind_force_center = (
            min_bound[0],
            (list(max_bound)[1] + list(min_bound)[1]) / 2,
            max_bound[2],
        )
        wind_force_radius = (list(max_bound)[0] - list(min_bound)[0]) * 10.
        wind_force_direction = (
            0,
            1,
            -1
        )
        force_field = gs.force_fields.Wind(
            direction = wind_force_direction,
            strength = 2.0,
            radius = wind_force_radius,
            center = wind_force_center,
        )
        force_field.activate()
        scene.add_force_field(
            force_field = force_field
        )
        return scene
    if config["scene_name"] == "jar":
        sim_config = config['simulator_config']
        
        # 从YAML加载边界并转换为元组
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt = float(sim_config['dt']),
                substeps = int(sim_config['substeps']),
                gravity = (0, 0, 0),
            ),
            vis_options = gs.options.VisOptions(
                show_world_frame = True,
                world_frame_size = 1.0,
                show_link_frame  = False,
                show_cameras     = False,
                plane_reflection = True,
                ambient_light    = (0.1, 0.1, 0.1),
            ),
            renderer=gs.renderers.Rasterizer(),
            mpm_options=gs.options.MPMOptions(
                lower_bound = min_bound,
                upper_bound = max_bound,
                particle_size = float(sim_config['entities'][0]['particle_size']),
                grid_density = sim_config['grid_density'],  # 降低网格密度
                gravity = (0, 0, -9.8),
            ),
            # rigid_options=gs.options.RigidOptions(
            #     enable_collision=True,
            #     enable_self_collision=False,
            #     contact_resolve_time=0.1,  # 增加接触解决时间，让碰撞更柔和
            # ),
        )

        # emit_pos = np.array([-0.19, 0.204, 0.66])  # 获取发射点坐标
        emit_pos = config["simulator_config"]["entities"][0]["emit_source"]
        emit_pos = np.array(emit_pos)
        
        # 添加液体发射器
        emitter = scene.add_emitter(
            material=gs.materials.MPM.Liquid(
                E = 3e6,           # 降低弹性模量，让材料更软更粘稠
                nu = 0.3,          # 增大泊松比，增强粘性效果
                rho = 2500.0,      # 增大密度，让液体更重更稠
                viscous = True,
                mu = 1200.0,       # 大幅增加粘度 - 超粘稠果酱/蜂蜜级别
            ),
            max_particles=100000,  # 减少最大粒子数
            surface=gs.surfaces.Rough(
                color=(0.8, 0.1, 0.1, 1.0),  # 果酱红色
            ),
        )
        
        # 设置发射器参数
        emitter_config = {
            'pos': emit_pos,  # 使用罐子的最低点
            'direction': np.array([-0.5, -0.5, -1.0]),  # 向下发射
            'speed':0.5,
            'droplet_shape':"rectangle",
            'droplet_size': [0.05, 0.05],
            'droplet_length': 0.03,
            'p_size': float(sim_config['entities'][0]['particle_size'])
        }
        
        # 将发射器配置添加到scene对象中，供外部使用
        scene.emitter = emitter
        scene.emitter_config = emitter_config
     
        # 创建平面实体
        plane = scene.add_entity(
            morph = gs.morphs.Plane(
                euler = (-5, -5, 0),
                pos = (0, 0, 0.21),
            ),
            material = gs.materials.Rigid(
                friction = 1.2,            # 高摩擦系数
                coup_friction = 0.3,       # 适中的耦合摩擦系数  
                coup_softness = 0.005,     # 很小的柔软度，保持平面薄度
            ),
        )
   
        return scene
    if config["scene_name"] == "toast":
        sim_config = config['simulator_config']
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt = float(sim_config['dt']),
                substeps = int(sim_config['substeps']),
            ),
            mpm_options=gs.options.MPMOptions(
                lower_bound = min_bound,
                upper_bound = max_bound,
                particle_size = float(sim_config['entities'][0]['particle_size']),
                grid_density = sim_config['grid_density'],  # 降低网格密度
                gravity = (0, 0, -9.8),
            ),
        )
        toast = scene.add_entity(
            material = gs.materials.Rigid(
                rho = 8000.0,
                friction = 0.5,
                coup_friction = 0.1,
                coup_softness = 0.002,
                gravity_compensation = 1
            ),
            morph = gs.morphs.Mesh(
                file = "3d_result/toast/toast.obj",
                scale = (0.841, 0.841, 0.841),
                euler = (90, 0, 0),
                pos = (0.3, 0, 0.1),
            )
        )
        jam = scene.add_entity(
            material = gs.materials.MPM.Liquid(
                E = 1e5,
                nu = 0.49,
                rho = 1000.0,
                viscous = True,
                mu = 100000.0,
            ),
            morph = gs.morphs.Mesh(
                file = "3d_result/toast/fluid.obj",
                # file = scene_3d.mesh_path,
                scale = (0.853, 0.853, 0.853),
                euler = (90, 0, 0),
                pos = (0.3, -0.15, 0.2),
            )
        )
        plane = scene.add_entity(
            material = gs.materials.Rigid(),
            morph = gs.morphs.Plane(
                pos = (0, 0, 0.02),
                euler = (0, 0, 0),
            )
        )
    if config["scene_name"] == "dumpling":
        sim_config = config['simulator_config']
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        if scene_3d.round_num == 1:
            scene = gs.Scene(
                show_viewer = False,
                sim_options=gs.options.SimOptions(
                    dt = float(sim_config['dt']),
                    substeps = int(sim_config['substeps']),
                    gravity = (0, 0, -19.8),  # 使用标准重力
                ),
                mpm_options=gs.options.MPMOptions(
                    lower_bound = min_bound,
                    upper_bound = max_bound,
                    particle_size = float(sim_config['particle_size']),
                    grid_density = sim_config['grid_density'],  # 降低网格密度
                    gravity = (0, 0, 0),
                ),            
            )
        elif scene_3d.round_num == 2 or scene_3d.round_num == 3:
            scene = gs.Scene(
                show_viewer = False,
                sim_options=gs.options.SimOptions(
                    dt = float(sim_config['dt']),
                    substeps = int(sim_config['substeps']),
                    gravity = (0, 0, 0),  # 使用标准重力
                ),
                mpm_options=gs.options.MPMOptions(
                    lower_bound = min_bound,
                    upper_bound = max_bound,
                    particle_size = float(sim_config['particle_size']),
                    grid_density = sim_config['grid_density'],  # 降低网格密度
                    gravity = (0, 0, 0),
                ),            
            )



        dough = scene.add_entity(
            material = gs.materials.MPM.Elastic(
                E = 8e3,      # 弹性模量：比默认值3e5小，让面团更软，容易被擀面杖压扁
                # E = 3e4,
                nu = 0.45,      # 泊松比：接近不可压缩（面团几乎不可压缩），但保持一定可变形性
                rho = 1000.0,   # 密度：接近水的密度（面团密度约为水的密度）
                model = "corotation",  # 使用corotation模型，适合软体变形
            ),
            morph = gs.morphs.Mesh(
                file = "3d_result/dumpling/dough.obj",
            )
        )
        
        rolling_pin = scene.add_entity(
            material = gs.materials.Rigid(),
            morph = gs.morphs.Mesh(
                file = "3d_result/dumpling/sparse_rolling_transformed.obj",
                # scale = (0.267, 0.267, 0.267),
                # pos = (-0.1, 0.1, 0.7),
                # euler = (90, -20, 90),
                # file = "3d_result/dumpling/Untitled_transformed.obj"
            )
        )
        plane = scene.add_entity(
            material = gs.materials.Rigid(),
            morph = gs.morphs.Plane(
                pos = (0, 0, 0.0),
                euler = (0, 0, 0),
            )
        )

        wind_force_center = (
            -1, 0, 0,
        )
        wind_force_radius = 1.0
        wind_force_direction = (
            0,
            0,
            -1
        )
        force_field = gs.force_fields.Wind(
            direction = wind_force_direction,
            strength = 10.0,
            radius = wind_force_radius,
            center = wind_force_center,
        )
        force_field.activate()
        scene.add_force_field(
            force_field = force_field
        )
        return scene

    elif config["scene_name"] == "rag":
        sim_config = config['simulator_config']
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])

        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt = float(sim_config['dt']),
                substeps = int(sim_config['substeps']),
                gravity = (0, 0, 0),
            ),
            pbd_options=gs.options.PBDOptions(
                lower_bound = min_bound,
                upper_bound = max_bound,
                particle_size = float(sim_config['particle_size']),
                gravity = (0, 0, 0),
            ),
        )
        rag = scene.add_entity(
            material = gs.materials.PBD.Cloth(
                rho = 4.0,                             # 布料密度（kg/m^2，因为是2D材料）
                static_friction = 0.15,                # 静摩擦系数
                kinetic_friction = 0.15,               # 动摩擦系数
                stretch_compliance = 1e-7,             # 拉伸柔顺性，越小越硬
                bending_compliance = 1e-5,             # 弯曲柔顺性，越小越难弯曲
                stretch_relaxation = 0.3,              # 拉伸松弛，较小的值会弱化拉伸约束
                bending_relaxation = 0.1,              # 弯曲松弛，较小的值会弱化弯曲约束
                air_resistance = 1e-2,                 # 空气阻力
            ),
            morph = gs.morphs.Mesh(
                file = "3d_result/rag/rag_transformed.obj",
            )
        )
        return scene
    elif config["scene_name"] == "tumbler":
        sim_config = config['simulator_config']
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt = float(sim_config['dt']),
                substeps = int(sim_config['substeps']),
                gravity = (0, 0, -9.8),  # 使用标准重力
            ),
        )

        tumbler = scene.add_entity(
            material = gs.materials.Rigid(),
            morph = gs.morphs.Mesh(
                file = "3d_result/tumbler/tumbler_transformed.obj",
            )

        )
        plane = scene.add_entity(
            material = gs.materials.Rigid(),
            morph = gs.morphs.Plane(
                pos = (0, 0, 0.18),
            )
        )
    


        return scene
    elif config["scene_name"] == "block":
        sim_config = config['simulator_config']
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        if scene_3d.round_num == 2:
            gravity = (0, -0.04, 0)
        elif scene_3d.round_num == 3:
            gravity = (0, 0, -2)
        else:
            gravity = (0, 0, -9.8)
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt = float(sim_config['dt']),
                substeps = int(sim_config['substeps']),
                gravity = gravity,
            ),
        )
        block = scene.add_entity(
            material = gs.materials.Rigid(),
            morph = gs.morphs.Mesh(
                file = "3d_result/block/block_transformed.obj",
            )
        )

        plane = scene.add_entity(
            material = gs.materials.Rigid(),
            morph = gs.morphs.Plane(
                euler = (0, 5, 0),
                pos = (0, 0, 0.23),
            )
        )



        return scene
    elif config["scene_name"] == "tea_pot":
        sim_config = config['simulator_config']
        material_config = sim_config['entities'][0]['material']
        
        # 从YAML加载边界并转换为元组
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        if scene_3d.round_num == 3:
            scene = gs.Scene(
                show_viewer = False,
                sim_options=gs.options.SimOptions(
                    dt = float(sim_config['dt']),
                    substeps = int(sim_config['substeps']),
                    gravity = (0, 0, 9.8),
                ),
                vis_options = gs.options.VisOptions(
                    show_world_frame = True,
                    world_frame_size = 1.0,
                    show_link_frame  = False,
                    show_cameras     = False,
                    plane_reflection = True,
                    ambient_light    = (0.1, 0.1, 0.1),
                ),
                renderer=gs.renderers.Rasterizer(),
                pbd_options=gs.options.PBDOptions(
                    lower_bound = min_bound,
                    upper_bound = max_bound,
                    # gravity = (0, 0.375, 1),  # 向上的重力使烟雾上升
                    gravity = (-6, 2, 9.8),
                    particle_size = float(sim_config['particle_size']),
                ),
            )
        else:
            scene = gs.Scene(
                show_viewer = False,
                sim_options=gs.options.SimOptions(
                    dt = float(sim_config['dt']),
                    substeps = int(sim_config['substeps']),
                    gravity = (0, 0, 0),
                ),
                vis_options = gs.options.VisOptions(
                    show_world_frame = True,
                    world_frame_size = 1.0,
                    show_link_frame  = False,
                    show_cameras     = False,
                    plane_reflection = True,
                    ambient_light    = (0.1, 0.1, 0.1),
                ),
                renderer=gs.renderers.Rasterizer(),
                pbd_options=gs.options.PBDOptions(
                    lower_bound = min_bound,
                    upper_bound = max_bound,
                    # gravity = (0, 0.375, 1),  # 向上的重力使烟雾上升
                    gravity = (0, 2, 6),
                    particle_size = float(sim_config['particle_size']),
                ),
            )
        
        # 使用PBD.Liquid材料模拟烟雾效果
        smoke = scene.add_entity(
            material = gs.materials.PBD.Liquid(
                rho = float(material_config['rho']),  # 密度
                density_relaxation = float(material_config['density_relaxation']),  # 密度松弛参数
                viscosity_relaxation = float(material_config['viscosity_relaxation']),  # 粘度松弛参数
            ),
            morph = gs.morphs.Mesh(file=scene_3d.mesh_path, pos = (0, 0, -sim_config['lift_height']), euler = (0, 0, 0)),
            surface = gs.surfaces.Default(
                color = (0.7, 0.7, 0.7, 0.5),  # 烟雾的颜色和透明度
                vis_mode = 'particle',  # 使用粒子模式可视化
            )
        )
        if scene_3d.round_num == 2:
            wind_force_center = (
                -1, -1, 3.0,
            )
            wind_force_radius = 2.7
            wind_force_direction = (
                1,
                1,
                0
            )
            force_field = gs.force_fields.Wind(
                direction = wind_force_direction,
                strength = 40.0,
                radius = wind_force_radius,
                center = wind_force_center,
            )
            force_field.activate()
            scene.add_force_field(
                force_field = force_field
            )
        return scene
    if config["scene_name"]  == "cake":
        sim_config = config['simulator_config']
        material_config = sim_config['entities'][0]['material']
        
        # 从YAML加载边界并转换为元组
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        if scene_3d.round_num == 3:
            gravity = (0, 0, -0.3)
        elif scene_3d.round_num == 2:
            gravity = (0, 40, 0)
        else:
            gravity = (0, 0.3, 0)
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt = float(sim_config['dt']),
                substeps = int(sim_config['substeps']),
                gravity = gravity,
            ),
            vis_options = gs.options.VisOptions(
                show_world_frame = True,
                world_frame_size = 1.0,
                show_link_frame  = False,
                show_cameras     = False,
                plane_reflection = True,
                ambient_light    = (0.1, 0.1, 0.1),
            ),
            renderer=gs.renderers.Rasterizer(),
            pbd_options=gs.options.PBDOptions(
                lower_bound = min_bound,
                upper_bound = max_bound,
                gravity = gravity,
                particle_size = float(sim_config['particle_size']),
            ),
        )

        fire = scene.add_entity(
            material = gs.materials.PBD.Cloth(
                rho = float(material_config['rho']),                           # 极限密度，使布料非常重和硬
                bending_compliance=float(material_config['bending_compliance']),           # 极限弯曲柔顺性，几乎不允许弯曲变形
            ),
            morph = gs.morphs.Mesh(file="3d_result/cake/fire_transformed.obj", pos = (0, 0, -sim_config['lift_height'])),
        )


        
        # 添加液体发射器
        emitter = scene.add_emitter(
            material=gs.materials.PBD.Liquid(
                rho = 2000.,
                density_relaxation = 0.01,
                viscosity_relaxation = 0.4,
            ),
            max_particles=2000,  # 减少最大粒子数
            surface=gs.surfaces.Rough(
                color=(0.8, 0.1, 0.1, 1.0),  # 果酱红色
            ),
        )
        scene.emitter = emitter

        emit_pos_1 = config["simulator_config"]["entities"][1]["emit_source_1"]
        emit_pos_1 = np.array(emit_pos_1)
        # 设置发射器参数
        emitter_config_1 = {
            'pos': emit_pos_1,  
            'direction': np.array([0.1, 0.2, -1.0]),  # 稍微偏离中心
            'speed': 0.15,  # 增加速度
            'droplet_shape': "sphere",
            'droplet_size': 0.06,  # 增大粒子初始大小
            'p_size': 0.015,  # 增大物理粒子大小
        }
        
        # 将发射器配置添加到scene对象中，供外部使用
        scene.emitter_config_1 = emitter_config_1


        emit_pos_2 = config["simulator_config"]["entities"][1]["emit_source_2"]
        emit_pos_2 = np.array(emit_pos_2)
        
        # 设置发射器参数
        emitter_config_2 = {
            'pos': emit_pos_2,  
            'direction': np.array([-0.1, 0.1, -1.0]),  # 向另一个方向偏离
            'speed': 0.15,  # 增加速度
            'droplet_shape': "sphere",
            'droplet_size': 0.06,  # 增大粒子初始大小
            'p_size': 0.015,  # 增大物理粒子大小
        }
        
        scene.emitter_config_2 = emitter_config_2

        if scene_3d.round_num == 2:
            wind_force_center = (
                -1, -1, 3.0,
            )
            wind_force_radius = 4
            wind_force_direction = (
                1,
                1,
                0
            )
            force_field = gs.force_fields.Wind(
                direction = wind_force_direction,
                strength = 1000.0,
                radius = wind_force_radius,
                center = wind_force_center,
            )
            force_field.activate()
            scene.add_force_field(
                force_field = force_field
            )
        elif scene_3d.round_num == 3:
            # 添加一个旋转力场
            vortex_field = gs.force_fields.Vortex(
                direction=(0.0, 0.0, 1.0),  # 围绕z轴旋转
                center=(0.0, 0.0, -3),     # 中心点
                strength_perpendicular=0.4,  # 减小旋转力
                strength_radial=-0.2,         # 负值使粒子向外扩散
                falloff_pow=1.0,             # 减小衰减指数使力场更均匀
                falloff_min=0.05,            # 减小最小影响距离
                falloff_max=4.0,             # 增大最大影响距离
                damping=0.05                 # 减小阻尼让运动更自由
            )
            vortex_field.activate()
            scene.add_force_field(force_field=vortex_field)

        return scene
    if config["scene_name"] == "castle":
        sim_config = config['simulator_config']
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt = float(sim_config['dt']),
                substeps = int(sim_config['substeps']),
                gravity = (0.0, 0, -10.0),
            ),
            vis_options = gs.options.VisOptions(
                show_world_frame = True,
                world_frame_size = 1.0,
                show_link_frame  = False,
                show_cameras     = False,
                plane_reflection = True,
                ambient_light    = (0.1, 0.1, 0.1),
            ),
            renderer=gs.renderers.Rasterizer(),
            mpm_options = gs.options.MPMOptions(
                lower_bound = min_bound,
                upper_bound = max_bound,
                grid_density = int(sim_config['grid_density']),
                particle_size = float(sim_config['particle_size']),
                gravity = (0.0, 0, -10.0),
            )
        )
        castle = scene.add_entity(
            material = gs.materials.MPM.Sand(
                sampler = "pbs-32",
            ),
            morph = gs.morphs.Mesh(file="3d_result/castle/castle_transformed.obj"),
        )
        shovel = scene.add_entity(
            material = gs.materials.Rigid(
            ),
            morph = gs.morphs.Mesh(file="3d_result/castle/Shovel_transformed.obj"),
        )


        plane = scene.add_entity(
            material = gs.materials.Rigid(),
            morph = gs.morphs.Plane(
                pos = (0, 0, 0.0),
            ),
        )
        if scene_3d.round_num == 3:
            # add wind 
            force_field = gs.force_fields.Wind(
                direction = (1, 0, 0),
                strength = 1.0,
                radius = 1.0,
                center = (1, 0, 0),
            )
            force_field.activate()
            scene.add_force_field(force_field = force_field)
        # if scene_3d.round_num == 4:
        #     # add wind 
        #     force_field = gs.force_fields.Wind(
        #         direction = (-0.4, -1, 0),
        #         strength = 1.0,
        #         radius = 0.8,
        #         center = (0, 0, 1),
        #     )
        #     force_field.activate()
        #     scene.add_force_field(force_field = force_field)

            # force_field_ = gs.force_fields.Wind(
            #     direction = (0, -1, -1),
            #     strength = 10.0,
            #     radius = 0.5,
            #     center = (0, 0, 1),
            # )
            # force_field_.activate()
            # scene.add_force_field(force_field = force_field_)
        
        
        return scene
    elif config["scene_name"] == "flower":
        sim_config = config['simulator_config']
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt = float(sim_config['dt']),
                substeps = int(sim_config['substeps']),
                gravity = (0.8, 0, -0.8),
            ),
            vis_options = gs.options.VisOptions(
                show_world_frame = True,
                world_frame_size = 1.0,
                show_link_frame  = False,
                show_cameras     = False,
                plane_reflection = True,
                ambient_light    = (0.1, 0.1, 0.1),
            ),
            renderer=gs.renderers.Rasterizer(),
            mpm_options = gs.options.MPMOptions(
                lower_bound = min_bound,
                upper_bound = max_bound,
                grid_density = int(sim_config['grid_density']),
                particle_size = float(sim_config['particle_size']),
                gravity = (0.8, 0, -0.8),
            )
        )

        flower = scene.add_entity(
            material = gs.materials.MPM.Elastic(
                E = 8e7,
                nu = 0.001,
                rho = 2000.0
            ),
            morph = gs.morphs.Mesh(file="3d_result/flower/flower_transformed.obj"),
        )
        if scene_3d.round_num == 1:
            # add wind 
            force_field = gs.force_fields.Custom(flower_wind)
            force_field.activate()
            scene.add_force_field(force_field=force_field)
        elif scene_3d.round_num == 2:
            # add wind 
            force_field = gs.force_fields.Custom(flower_wind_2)
            force_field.activate()
            scene.add_force_field(force_field=force_field)
        elif scene_3d.round_num == 3:
            # add wind 
            force_field = gs.force_fields.Custom(flower_wind_3)
            force_field.activate()
            scene.add_force_field(force_field=force_field)
        return scene

    elif config["scene_name"] == "hockey":
        sim_config = config['simulator_config']
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt = float(sim_config['dt']),
                substeps = int(sim_config['substeps']),
                gravity = (0, 1, -9.8),
            ),
            vis_options = gs.options.VisOptions(
                show_world_frame = True,
                world_frame_size = 1.0,
                show_link_frame  = False,
                show_cameras     = False,
                plane_reflection = True,
                ambient_light    = (0.1, 0.1, 0.1),
            ),
            renderer=gs.renderers.Rasterizer(),
            mpm_options = gs.options.MPMOptions(
                lower_bound = min_bound,
                upper_bound = max_bound,
                grid_density = int(sim_config['grid_density']),
                particle_size = float(sim_config['particle_size']),
                gravity = (0, 1, -9.8),
            )
        )
        hockey = scene.add_entity(
            material = gs.materials.Rigid(
                rho = 500.0,
                friction = 0.1,
                # gravity_compensation=1.0,
            ),
            morph = gs.morphs.Mesh(file="3d_result/hockey/ball_4_transformed.obj"),
        )
        bar = scene.add_entity(
            material = gs.materials.Rigid(
                gravity_compensation=1.0,
                friction = 1e-2,
            ),
            morph = gs.morphs.Mesh(file="3d_result/hockey/bar_4_transformed.obj"),
        )
        plane = scene.add_entity(
            material = gs.materials.Rigid(
                # zeor friction
                friction = 1e-2,
            ),
            morph = gs.morphs.Plane(
                euler = (5, 0, 0),
                pos = (0, 0, -0.45),
            ),
        )


        return scene
    elif config["scene_name"] == "clay":
        sim_config = config['simulator_config']
        min_bound = tuple(float(x) for x in sim_config['min_bound'])
        max_bound = tuple(float(x) for x in sim_config['max_bound'])
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt = float(sim_config['dt']),
                substeps = int(sim_config['substeps']),
                gravity = (0, 0, -9.8),
            ),
            mpm_options = gs.options.MPMOptions(
                lower_bound = min_bound,
                upper_bound = max_bound,
                grid_density = sim_config['grid_density'],
                particle_size = float(sim_config['particle_size']),
                gravity = (0, 0, -9.8),
            ),
        )

        clay = scene.add_entity(
            material = gs.materials.MPM.Snow(

            ),
            morph = gs.morphs.Mesh(file=scene_3d.mesh_path),
        )
        plane = scene.add_entity(
            material = gs.materials.Rigid(
            ),
            morph = gs.morphs.Plane(
                pos = (0, 0, -0.25),
                euler = (0, 10, 0),
            ),
        )
        if scene_3d.round_num == 1:
            # add wind 
            force_field = gs.force_fields.Custom(clay_wind_1)
            force_field.activate()
            scene.add_force_field(force_field=force_field)
        elif scene_3d.round_num == 2:
            # add wind 
            force_field = gs.force_fields.Custom(clay_wind_2)
            force_field.activate()
            scene.add_force_field(force_field=force_field)
        elif scene_3d.round_num == 3:
            # add wind 
            force_field = gs.force_fields.Custom(clay_wind_3)
            force_field.activate()
            scene.add_force_field(force_field=force_field)
        return scene

    elif config["scene_name"] == "shirt":
        sim_config = config['simulator_config']
        lower_bound = tuple(float(x) for x in sim_config['min_bound'])
        upper_bound = tuple(float(x) for x in sim_config['max_bound'])
        
        # 创建场景对象
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt       = config['simulator_config']['dt'],
                substeps = config['simulator_config']['substeps'],
                gravity = (0.0, 0.0, -9.8),
            ),
            pbd_options=gs.options.PBDOptions(
                lower_bound = lower_bound,
                upper_bound = upper_bound,
                particle_size = float(sim_config['particle_size']),
                gravity = (0.0, 0.0, -9.8),  
            ),
        )
        shirt = scene.add_entity(
            material = gs.materials.PBD.Cloth(
                # rho = 5.0,
                # bending_compliance = 1e-5,
            ),
            morph = gs.morphs.Mesh(file="3d_result/shirt/stage1_reconstruction/shirt_transformed.obj"),
        )

        if scene_3d.round_num == 1:
            # force_func_clothes_two
            force_field = gs.force_fields.Wind(
                direction = (1, 1, 1),
                strength = 5.0,
                radius = 5.0,
                center = (-2, -2, 0),
            )
            force_field.activate()
            scene.add_force_field(
                force_field = force_field
            )
        elif scene_3d.round_num ==2:
            force_field = gs.force_fields.Wind(
                direction = (1, 0, 1),
                strength = 5.0,
                radius = 5.0,
                center = (-2, -2, 0),
            )
            force_field.activate()
            scene.add_force_field(
                force_field = force_field
            )
        elif scene_3d.round_num ==3:
            force_field = gs.force_fields.Wind(
                direction = (-1, -1, 1),
                strength = 10.0,
                radius = 5.0,
                center = (-2, -2, 0),
            )
            force_field.activate()
            scene.add_force_field(
                force_field = force_field
            )
        return scene

    elif config["scene_name"] == "doll":
        sim_config = config['simulator_config']
        lower_bound = tuple(float(x) for x in sim_config['min_bound'])
        upper_bound = tuple(float(x) for x in sim_config['max_bound'])
        
        # 创建场景对象
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt       = config['simulator_config']['dt'],
                substeps = config['simulator_config']['substeps'],
                gravity = (0.0, 0.0, 0),
            ),
            pbd_options=gs.options.PBDOptions(
                lower_bound = lower_bound,
                upper_bound = upper_bound,
                particle_size = float(sim_config['particle_size']),
                gravity = (0.0, 0.0, 0),  
            ),
        )
        doll = scene.add_entity(
            material = gs.materials.PBD.Cloth(
                # rho = 5.0,
                # bending_compliance = 1e-5,
            ),
            morph = gs.morphs.Mesh(file="3d_result/doll/stage1_reconstruction/doll_transformed.obj"),
        )
        if scene_3d.round_num == 1:
            # force_func_clothes_two
            force_field = gs.force_fields.Wind(
                direction = (1, 1, 1),
                strength = 5.0,
                radius = 5.0,
                center = (0, 0, 0),
            )
            force_field.activate()
            scene.add_force_field(
                force_field = force_field
            )
        elif scene_3d.round_num == 2:
            # force_func_clothes_two
            force_field = gs.force_fields.Wind(
                direction = (-1, -1, -1),
                strength = 10.0,
                radius = 0.5,
                center = (0, 0, 1),
            )
            force_field.activate()
            scene.add_force_field(
                force_field = force_field
            )
        elif scene_3d.round_num == 3:
            # force_func_clothes_two
            force_field = gs.force_fields.Wind(
                direction = (1, 0, 0),
                strength = 20.0,
                radius = 0.5,
                center = (0, 0, 1),
            )
            force_field.activate()
            scene.add_force_field(
                force_field = force_field
            )
        return scene
    elif config["scene_name"] == "tap":
        sim_config = config['simulator_config']
        lower_bound = tuple(float(x) for x in sim_config['min_bound'])
        upper_bound = tuple(float(x) for x in sim_config['max_bound'])
        
        # 创建场景对象
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt       = config['simulator_config']['dt'],
                substeps = config['simulator_config']['substeps'],
                gravity = (0.0, 0.0, -9.8),
            ),
            pbd_options=gs.options.PBDOptions(
                lower_bound = lower_bound,
                upper_bound = upper_bound,
                particle_size = float(sim_config['particle_size']),
                gravity = (0.0, 0.0, -9.8),  
            ),
            mpm_options=gs.options.MPMOptions(
                lower_bound = lower_bound,
                upper_bound = upper_bound,
                particle_size = float(sim_config['particle_size']),
                gravity = (0.0, 0.0, -9.8),  
            ),
        )
      
        emit_pos = [0.37769413, 0.195, 0.725]
        emit_pos = np.array(emit_pos)  # 转换为 numpy 数组
        
        # 添加液体发射器 - 超粘稠配置
        emitter = scene.add_emitter(
            material=gs.materials.MPM.Liquid(
                E = 1e6,           # 进一步降低弹性模量，让材料更软更粘稠（从 3e6 降到 1e6）
                nu = 0.45,         # 大幅增大泊松比，接近不可压缩，增强粘性效果（从 0.3 增到 0.45）
                rho = 5000.0,      # 进一步增大密度，让液体更重更稠（从 4500.0 增到 5000.0）
                viscous = True,    # 启用粘性项
                mu = 8000.0,       # 大幅增加粘度 - 超粘稠液体级别（从 3200.0 增到 8000.0）
            ),
            max_particles=100000,
            surface=gs.surfaces.Rough(
                color=(0.8, 0.1, 0.1, 1.0),
            ),
        )
        
        # 设置发射器参数
        emitter_config = {
            'pos': emit_pos,
            'direction': np.array([0.0, -0.2, -1.0]),  # 向下发射
            'speed': 1.0,
            'droplet_shape': "rectangle",
            'droplet_size': [0.06, 0.06],
            'droplet_length': 0.03,
            'p_size': float(sim_config['particle_size'])
        }
        
        # 将发射器配置添加到scene对象中，供外部使用
        scene.emitter = emitter
        scene.emitter_config = emitter_config

        # 高粘性平面 - 增强与液体的粘滞效果
        plane = scene.add_entity(
            morph = gs.morphs.Plane(
                pos = (0, 0, -0.34),
                euler = (0, 0, 0),
            ),
            material = gs.materials.Rigid(
                friction = 5.0,            # 摩擦系数设为允许的最大值（范围 [1e-2, 5.0]）
                coup_friction = 1.5,        # 大幅增加耦合摩擦系数，这是与 MPM 液体交互的关键参数（从 0.3 增到 1.5）
                coup_softness = 0.005,    # 进一步减小柔软度，让接触更硬，增加粘滞感（从 0.005 减到 0.0001）
                gravity_compensation = 1.0,
            ),
        )
        if scene_3d.round_num == 3:
            # add wind
            force_field = gs.force_fields.Custom(force_func_tap_wind)
            force_field.activate()
            scene.add_force_field(force_field = force_field)
        
        return scene
    elif config["scene_name"] == "flag":
        sim_config = config['simulator_config']
        lower_bound = tuple(float(x) for x in sim_config['min_bound'])
        upper_bound = tuple(float(x) for x in sim_config['max_bound'])
        
        # 创建场景对象
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt       = config['simulator_config']['dt'],
                substeps = config['simulator_config']['substeps'],
                gravity = (0.0, 0.0, -9.8),
            ),
            pbd_options=gs.options.PBDOptions(
                lower_bound = lower_bound,
                upper_bound = upper_bound,
                particle_size = float(sim_config['particle_size']),
                gravity = (0.0, 0.0, -9.8),  
            ),
        )
        flag = scene.add_entity(
            material = gs.materials.PBD.Cloth(
                # rho = 5.0,
                # bending_compliance = 1e-5,
            ),
            morph = gs.morphs.Mesh(file="3d_result/flag/stage1_reconstruction/flag_transformed.obj"),
        )

        if scene_3d.round_num == 1:
            # add wind
            force_field = gs.force_fields.Wind(
                direction = (1, 0, 0),
                strength = 55.0,
                radius = 15.0,
                center = (3.0, -2.0, -1.0),
            )
            force_field.activate()
            scene.add_force_field(force_field = force_field)

        elif scene_3d.round_num == 2:
            # add wind
            force_field = gs.force_fields.Wind(
                direction = (-1, 0, 0),
                strength = 55.0,
                radius = 15.0,
                center = (3.0, -2.0, -1.0),
            )
            force_field.activate()
            scene.add_force_field(force_field = force_field)
        elif scene_3d.round_num == 3:
            # add wind
            force_field = gs.force_fields.Wind(
                direction = (1, 0, -1),
                strength = 105.0,
                radius = 20.0,
                center = (3.0, -2.0, -1.0),
            )
            force_field.activate()
            scene.add_force_field(force_field = force_field)
        return scene
    elif config["scene_name"] == "play_doh":
        sim_config = config['simulator_config']
        lower_bound = tuple(float(x) for x in sim_config['min_bound'])
        upper_bound = tuple(float(x) for x in sim_config['max_bound'])
        
        # 创建场景对象
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt       = config['simulator_config']['dt'],
                substeps = config['simulator_config']['substeps'],
                gravity = (0.0, 0.0, 9.8),
            ),
            pbd_options=gs.options.PBDOptions(
                lower_bound = lower_bound,
                upper_bound = upper_bound,
                particle_size = float(sim_config['particle_size']),
                gravity = (0.0, 0.0, 9.8),  
            ),
            mpm_options = gs.options.MPMOptions(
                lower_bound = lower_bound,
                upper_bound = upper_bound,
                grid_density = int(sim_config['grid_density']),
                particle_size = float(sim_config['particle_size']),
                gravity = (0, 0, 9.8),
            )
        )
        #use the MPM Elastic material
        play_doh = scene.add_entity(
            material = gs.materials.MPM.Snow(

            ),
            morph = gs.morphs.Mesh(file=scene_3d.mesh_path),
        )
        plane = scene.add_entity(
            morph = gs.morphs.Plane(
                pos = (0, 0, -1.1),
                euler = (0, 180, 0),
            ),
            material = gs.materials.Rigid(
                friction = 5.0,
                coup_friction = 1.5,
                coup_softness = 0.005,
                gravity_compensation = 1.0,
            ),
        )
        if scene_3d.round_num == 1:
            # add wind
            force_field = gs.force_fields.Wind(
                direction = (0, 0, 1),
                strength = 20.0,
                radius = 15.0,
                center = (9.0, 1.0, -1.0),
            )
            force_field.activate()
            scene.add_force_field(force_field = force_field)
        elif scene_3d.round_num == 2:
            # add wind
            force_field = gs.force_fields.Wind(
                direction = (0, 1, 1),
                strength = 20.0,
                radius = 4.0,
                center = (9.0, 4.0, -2.0),
            )
            force_field.activate()
            scene.add_force_field(force_field = force_field)
        elif scene_3d.round_num == 3:
            # add wind
            force_field = gs.force_fields.Wind(
                direction = (0, -1, 0.5),
                strength =27.0,
                radius = 100.0,
                center = (9.0, 4.0, -2.0),
            )
            force_field.activate()
            scene.add_force_field(force_field = force_field)            
            


        return scene