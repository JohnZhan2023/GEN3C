import torch


def tmass_init_foxhead(simulator, idx):
    obj_pos = getattr(simulator, f"obj_pos_{idx:04d}")
    obj_mass = getattr(simulator, f"obj_mass_{idx:04d}")
    obj_pos_y = obj_pos[:, 1]
    obj_pos_y_quantile = obj_pos_y.quantile(0.2)
    obj_pos_y_mask = obj_pos_y <= obj_pos_y_quantile
    obj_tmass = 1. / obj_mass
    obj_tmass[obj_pos_y_mask] = 0
    return obj_tmass


def tmass_init_vase(simulator, idx):
    obj_pos = getattr(simulator, f"obj_pos_{idx:04d}")
    obj_mass = getattr(simulator, f"obj_mass_{idx:04d}")
    obj_tmass = 1. / obj_mass
    if idx == 0:
        obj_pos_y = obj_pos[:, 1]
        obj_pos_y_quantile = obj_pos_y.quantile(0.1)
        obj_pos_y_mask = obj_pos_y <= obj_pos_y_quantile
        obj_tmass[obj_pos_y_mask] = 0
    
    elif idx == 1:
        obj_tmass = 0 * obj_tmass
    return obj_tmass


def tmass_init_cloth_hang(simulator, idx):
    obj_pos = getattr(simulator, f"obj_pos_{idx:04d}")
    obj_mass = getattr(simulator, f"obj_mass_{idx:04d}")
    obj_tmass = 1. / obj_mass
    if idx == 0:
        obj_pos_y = obj_pos[:, 1]
        obj_pos_y_quantile = obj_pos_y.quantile(0.9)
        obj_pos_y_mask = obj_pos_y >= obj_pos_y_quantile
        obj_tmass[obj_pos_y_mask] = 0
    
    return obj_tmass