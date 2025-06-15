import numpy as np
import genesis as gs


def force_boat_river_1(obj_entity, obj_id, sid, all_entities):
    # in genesis space
    # time_lapse = 500
    # force_magnitude = 10

    # if sid <= time_lapse and obj_id == 1:
    #     pos_other = all_entities[0].get_pos().cpu().numpy()
    #     pos_self = obj_entity.get_pos().cpu().numpy()
    #     force_direction = pos_other - pos_self
    #     force_direction = force_direction / np.linalg.norm(force_direction)
    #     force = force_magnitude * force_direction
    #     force = force.reshape(1, 3)
    #     obj_idx = obj_entity.idx
    #     obj_entity.solver.apply_links_external_force(
    #         force = force,
    #         links_idx = [obj_idx]
    #     )

    pos_0 = all_entities[0].get_pos().cpu().numpy()
    pos_1 = all_entities[1].get_pos().cpu().numpy()
    force_direction = pos_1 - pos_0
    force_direction = force_direction / np.linalg.norm(force_direction)
    force_direction = force_direction.reshape(1, 3)
    if obj_id == 0:
        obj_entity.solver.set_geoms_friction_ratio(friction_ratio=[0.1], geoms_idx=[obj_entity.geoms[0].idx])
        obj_entity.solver.apply_links_external_force(force=force_direction * 15, links_idx=[obj_entity.idx])

        if sid <= 200:
            obj_entity.solver.apply_links_external_torque(torque=np.array([[0, 0, -0.2]]), links_idx=[obj_entity.idx])

    return None


def force_boat_river_2(obj_entity, obj_id, sid, all_entities):
    # in genesis space
    magnitude_0 = 150
    magnitude_1 = 10
    frame_lapse = 1000
    if obj_id == 0:
        if sid <= frame_lapse:
            force_direction = np.array([1, 0, 0])
            force = magnitude_0 * force_direction / np.linalg.norm(force_direction)
        else:
            force = np.array([0, 0, 0])
    elif obj_id == 1:
        if sid <= frame_lapse:
            force_direction = np.array([-10, -1, 0])
            force = magnitude_1 * force_direction / np.linalg.norm(force_direction)
        else:
            force = np.array([0, 0, 0])
    else:
        raise NotImplementedError(f"obj_id {obj_id} is not supported")

    force = force.reshape(1, 3)
    obj_idx = obj_entity.idx
    obj_entity.solver.apply_links_external_force(
        force = force,
        links_idx = [obj_idx]
    )

    return None


def force_boat_river_3(obj_entity, obj_id, sid, all_entities):
    if obj_id == 0:
        if (sid >= 200) and (sid <= 1000):
            pos_0 = obj_entity.get_pos().cpu().numpy()
            pos_1 = all_entities[1].get_pos().cpu().numpy()
            force_direction = pos_1 - pos_0
            force_direction = force_direction / np.linalg.norm(force_direction)
            force_direction = force_direction.reshape(1, 3)
            obj_entity.solver.apply_links_external_force(
                force = force_direction * 70,
                links_idx = [obj_entity.idx]
            )
    return None


def force_boat_river_4(obj_entity, obj_id, sid, all_entities):
    move_time = 600
    rotate_time = 200
    magnitude = 12
    pos_0 = all_entities[0].get_pos().cpu().numpy()
    pos_1 = all_entities[1].get_pos().cpu().numpy()

    if sid <= move_time and sid > rotate_time:
        if obj_id == 1:
            force_direction = pos_0 - pos_1
            force_direction = force_direction / np.linalg.norm(force_direction)
            force_direction = force_direction.reshape(1, 3)
            obj_entity.solver.apply_links_external_force(
                force = force_direction * magnitude,
                links_idx = [obj_entity.idx]
            )
    
    if sid <= rotate_time * 0.8:
        if obj_id == 0:
            obj_entity.solver.apply_links_external_torque(
                torque = np.array([0, 0, -0.25]).reshape(1, 3),
                links_idx = [obj_entity.idx]
            )

    return None


def force_three_persimmon(obj_entity, obj_id, sid, all_entities):
    time_lapse = 10
    magnitude_0 = 200
    magnitude_1 = 300
    force = np.array([0, 0, 0])

    if obj_id == 1:
        if sid <= time_lapse:
            force_direction = np.array([-1, 0, 0])
            force = magnitude_1 * force_direction / np.linalg.norm(force_direction)
        else:
            force = np.array([0, 0, 0])
    
    if obj_id == 0:
        if sid <= time_lapse:
            force_direction = np.array([1, 0, 0])
            force = magnitude_0 * force_direction / np.linalg.norm(force_direction)
        else:
            force = np.array([0, 0, 0])

    force = force.reshape(1, 3)
    obj_idx = obj_entity.idx
    obj_entity.solver.apply_links_external_force(
        force = force,
        links_idx = [obj_idx]
    )

    return None


def force_venice_1(obj_entity, obj_id, sid, all_entities):
    time_lapse = 1000
    magnitude_0 = 65
    force = np.array([0, 0, 0])

    if obj_id == 0:
        if sid <= time_lapse:
            force_direction = np.array([1, -0.1, 0])
            force = magnitude_0 * force_direction / np.linalg.norm(force_direction)
        else:
            force = np.array([0, 0, 0])
    
    force = force.reshape(1, 3)
    obj_idx = obj_entity.idx
    obj_entity.solver.apply_links_external_force(
        force = force,
        links_idx = [obj_idx]
    )

    return None


def force_food_wine_1(obj_entity, obj_id, sid, all_entities):
    # move_time = 80
    # if obj_id == 0:
    #     if sid <= move_time:
    #         obj_entity.solver.apply_links_external_force(
    #             force = np.asarray([150, -100, 600]).reshape(1, 3),
    #             links_idx = [obj_entity.idx],
    #         )
    #     if sid > move_time / 2 and sid < move_time * 3 / 4:
    #         obj_entity.solver.apply_links_external_torque(
    #             torque = np.asarray([0, 150, 0]).reshape(1, 3),
    #             links_idx = [obj_entity.idx],
    #         )
        
    #     if sid > move_time:
    #         obj_entity.solver.apply_links_external_force(
    #             force = np.asarray([0, 0, 0]).reshape(1, 3),
    #             links_idx = [obj_entity.idx],
    #         )
    #         obj_entity.solver.apply_links_external_torque(
    #             torque = np.asarray([0, 0, 0]).reshape(1, 3),
    #             links_idx = [obj_entity.idx],
    #         )
    #         current_pos = obj_entity.get_pos()
    #         obj_entity.set_pos(current_pos)

    move_time = 200
    if obj_id == 0:
        if sid <= move_time:
            obj_entity.solver.apply_links_external_force(
                force = np.asarray([20, -5, 450]).reshape(1, 3),
                links_idx = [obj_entity.idx],
            )
        if sid > move_time / 2 and sid < move_time:
            obj_entity.solver.apply_links_external_torque(
                torque = np.asarray([0, 20, 0]).reshape(1, 3),
                links_idx = [obj_entity.idx],
            )
        
        if sid > move_time:
            obj_entity.solver.apply_links_external_force(
                force = np.asarray([0, 0, 0]).reshape(1, 3),
                links_idx = [obj_entity.idx],
            )
            obj_entity.solver.apply_links_external_torque(
                torque = np.asarray([0, 0, 0]).reshape(1, 3),
                links_idx = [obj_entity.idx],
            )
            current_pos = obj_entity.get_pos()
            obj_entity.set_pos(current_pos)

    return None


def force_demo_4(obj_entity, obj_id, sid, all_entities):
    force_dir = np.array([-1, -0.7, -0.5])
    force_dir = force_dir / np.linalg.norm(force_dir)
    force_magnitude = 100

    push_time = [10, 50]

    if obj_id == 0:
        if sid > push_time[0] and sid < push_time[1]:
            push_force = force_dir * force_magnitude
            push_force = push_force.reshape(1, 3)
            obj_entity.solver.apply_links_external_force(
                force = push_force,
                links_idx = [obj_entity.idx]
            )
    
    return None


def force_demo_4_liquid(obj_entity, obj_id, sid, all_entities):
    force_dir = np.array([-1, -1, -0.5])
    force_dir = force_dir / np.linalg.norm(force_dir)
    force_magnitude = 100

    push_time = [10, 80]

    if obj_id == 0:
        if sid > push_time[0] and sid < push_time[1]:
            push_force = force_dir * force_magnitude
            push_force = push_force.reshape(1, 3)
            obj_entity.solver.apply_links_external_force(
                force = push_force,
                links_idx = [obj_entity.idx]
            )
    
    return None


def force_demo_4_liquid_simple(obj_entity, obj_id, sid, all_entities):
    force_dir = np.array([-1, -1.8, -0.5])
    force_dir = force_dir / np.linalg.norm(force_dir)
    force_magnitude = 300 # 100

    push_time = [10, 80]

    if obj_id == 0:
        if sid > push_time[0] and sid < push_time[1]:
            push_force = force_dir * force_magnitude
            push_force = push_force.reshape(1, 3)
            obj_entity.solver.apply_links_external_force(
                force = push_force,
                links_idx = [obj_entity.idx]
            )
    
    return None


def force_smoke_interaction_1(obj_entity, obj_id, sid, all_entities):
    
    return None


def force_smoke_interaction_2(obj_entity, obj_id, sid, all_entities):
    return None


def force_food_wine_2(obj_entity, obj_id, sid, all_entities):
    return None