import torch


def force_vase(force, obj_id, sid, simulation_steps, obj_pos, simulator=None):
    obj_init_pos = getattr(simulator, f"obj_pos_{obj_id:04d}")
    obj_init_pos_y = obj_init_pos[:, 1]
    obj_init_pos_y_quantile = obj_init_pos_y.quantile(0.95)
    obj_pos_y_mask = obj_init_pos[:, 1] >= obj_init_pos_y_quantile

    if sid < 500 and obj_id == 0:
        force[obj_pos_y_mask, 0] = 100.0 * ((500 - sid) / 500) ** 2
    else:
        force[obj_pos_y_mask, 0] = 0.0
    return force


def force_cloth_hang(force, obj_id, sid, simulation_steps, obj_pos, simulator=None):
    obj_init_pos = getattr(simulator, f"obj_pos_{obj_id:04d}")
    obj_init_pos_y = obj_init_pos[:, 1]
    obj_init_pos_y_quantile = obj_init_pos_y.quantile(0.1)
    obj_pos_y_mask = obj_init_pos[:, 1] <= obj_init_pos_y_quantile

    obj_init_pos_x = obj_init_pos[:, 0]
    obj_pos_x_mask_left = obj_init_pos[:, 0] >= obj_init_pos_x.quantile(0.95)
    obj_pos_x_mask_right = obj_init_pos[:, 0] <= obj_init_pos_x.quantile(0.05)

    obj_pos_mask_left = torch.logical_and(obj_pos_y_mask, obj_pos_x_mask_left)
    obj_pos_mask_right = torch.logical_and(obj_pos_y_mask, obj_pos_x_mask_right)

    if sid < 50 and obj_id == 0:
        force[obj_pos_mask_left, 0] = 10.0
        force[obj_pos_mask_left, 1] = -50.0
        force[obj_pos_mask_right, 0] = -10.0
        force[obj_pos_mask_right, 1] = -50.0
    
    else:
        force = force * 0.0

    return force


def force_three_macaron(force, obj_id, sid, simulation_steps, obj_pos, simulator=None):
    if obj_id == 0:
        if sid < 5:
            force[:, 0] = 0.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0
        else:
            force[:, 0] = 0.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0

    elif obj_id == 1:
        if sid < 60:
            force[:, 0] = 40.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0
        else:
            force[:, 0] = 0.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0

    elif obj_id == 2:
        if sid < 5:
            force[:, 0] = 0.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0
        else:
            force[:, 0] = 0.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0

    return force


def force_macaron_fleft_1500to2000(force, obj_id, sid, simulation_steps, obj_pos, simulator=None):
    if obj_id == 0:
        if sid < 1500:
            force[:, 0] = 0.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0
        elif sid >= 1500 and sid < 2000:
            force[:, 0] = 10.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0
        else:
            force[:, 0] = 0.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0

    return force


def force_macaron_multi(force, obj_id, sid, simulation_steps, obj_pos, simulator=None):
    if obj_id == 0:
        # if sid > 800 and sid < 1200:
        # if sid > 700 and sid < 1700:
        if sid > 700 and sid < 1500:
            force[:, 0] = 3.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0
        else:
            force[:, 0] = 0.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0
    
    elif obj_id == 1:
        # if sid > 1000 and sid < 2000:
        # if sid > 1000 and sid < 2700:
        if sid > 1000 and sid < 2200:
            force[:, 0] = -4.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0
        else:
            force[:, 0] = 0.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0

    return force


def zero_force(force, obj_id, sid, simulation_steps, obj_pos, simulator=None):
    force = force * 0.0
    return force


def pull_left_force(force, obj_id, sid, simulation_steps, obj_pos, simulator=None):
    obj_pos_x_mask = obj_pos[:,0]>obj_pos[:,0].quantile(0.7)
    obj_pos_y_mask = obj_pos[:,1]>obj_pos[:,1].quantile(0.5)
    obj_pos_mask = torch.logical_and(obj_pos_x_mask, obj_pos_y_mask)

    force = force * 0.0
    if sid < 200:
        force[obj_pos_mask, 1] = 200
        force[obj_pos_mask, 0] = 200
    return force


def force_two_orange(force, obj_id, sid, simulation_steps, obj_pos, simulator=None):
    if obj_id == 0:
        if sid < 100:
            force[:, 0] = 0.0
            force[:, 1] = 50.0
            force[:, 2] = 0.0
        else:
            force[:, 0] = 0.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0

    elif obj_id == 1:
        if sid < 100:
            force[:, 0] = 5.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0
        else:
            force[:, 0] = 0.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0

    return force


def force_three_persimmon(force, obj_id, sid, simulation_steps, obj_pos, simulator=None):
    if obj_id == 0:
        if sid < 100:
            force[:, 0] = 0.0
            force[:, 1] = -10.0
            force[:, 2] = 50.0
        else:
            force[:, 0] = 0.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0
    
    elif obj_id == 1:
        if sid < 100:
            force[:, 0] = 30.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0
        else:
            force[:, 0] = 0.0
            force[:, 1] = 0.0
            force[:, 2] = 0.0

    return force