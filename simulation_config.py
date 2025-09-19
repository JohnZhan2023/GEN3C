
import genesis as gs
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
                gravity = (0, 0, -4.8),
            )
        )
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
             mpm_options = gs.options.MPMOptions(
                lower_bound = min_bound,
                upper_bound = max_bound,
                grid_density = int(sim_config['grid_density']),
                particle_size = float(sim_config["entities"][0]['particle_size']),
                gravity = (-9, 0, 9.8),
            )
        )
        
        # 创建实体列表
        entities = []
        for entity_config in sim_config['entities']:
            material_config = entity_config['material']
            transform_config = entity_config['transform']
            visual_config = entity_config['visual']
            
            entity = scene.add_entity(
                material = gs.materials.MPM.Liquid(
                    E = float(material_config['E']),
                    nu = float(material_config['nu']),
                    rho = float(material_config['rho']),
                    viscous = True,
                    mu = float(material_config['mu'])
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
        
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt = float(sim_config['dt']),
                substeps = int(sim_config['substeps']),
                gravity = (0, 0, -9.8),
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
                gravity = (0, 0, -9.8),
            )
        )

        # 添加苹果实体（刚体）
        apple = scene.add_entity(
            material = gs.materials.Rigid(
                friction = 0.5,  # 摩擦系数
                coup_friction = 0.1,  # 耦合摩擦系数
                coup_softness = 0.002,  # 耦合柔软度
            ),
            morph = gs.morphs.Mesh(
                file=scene_3d.mesh_path, 
                pos = (0, 0, -sim_config['lift_height']), 
                euler = (180, 0, 0)
            ),
            surface = gs.surfaces.Default(
                color = (0.2, 0.4, 0.8, 1.0),
                vis_mode = "visual",
            )
        )

        # 添加地面平面（刚体）
        plane = scene.add_entity(
            morph = gs.morphs.Plane(
                pos = (0, 0, 0),
                euler = (0, sim_config['tilt_angle'], 0)
            )
        )
        
        return scene
    if config["scene_name"] == "cloth":
        sim_config = config['simulator_config']
        
        # 创建场景对象
        scene = gs.Scene(
            show_viewer = False,
            sim_options=gs.options.SimOptions(
                dt       = 1e-1,
                substeps = 10,
            ),
            pbd_options=gs.options.PBDOptions(
                particle_size = float(sim_config['entities'][0]['particle_size']),
                gravity = (0, 0, 0),  # 向上的重力使烟雾上升
            ),
        )
        
        # 添加布料实体
        cloth = scene.add_entity(
            material = gs.materials.PBD.Cloth(
                static_friction=0.15 ,
                kinetic_friction=0.15,
                stretch_compliance=1e-7,
                bending_compliance=1e-5,
                stretch_relaxation=0.3,
                bending_relaxation=0.1,
                air_resistance=1e-3 
            ),
            morph = gs.morphs.Mesh(
                # file = scene_3d.mesh_path,
                file = "3d_result/cloth/mesh.obj",
                scale = 0.5,
                euler = (90, 180, 0),
                pos = (1.9, 1.2, 0),
            )
        )     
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

        return scene
