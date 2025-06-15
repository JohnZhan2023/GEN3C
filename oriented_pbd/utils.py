import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

eps = 1e-8 #1e-4

PRESET_Z_VALUE = 0.0

def pt3d_to_gs(xyz, no_z_offset=False):
    z_offset = 0.0 if no_z_offset else PRESET_Z_VALUE
    # xyz: [..., 3]
    # transform xyz coordinates to genesis coordinates
    # pt3d: x - left, y - up, z - forward
    # genesis: x - right, y - forward, z - up
    if isinstance(xyz, torch.Tensor):
        xyz_new = xyz.clone()
        xyz_new[..., 0] = -1 * xyz[..., 0]
        xyz_new[..., 1] = xyz[..., 2]
        xyz_new[..., 2] = xyz[..., 1]
    elif isinstance(xyz, np.ndarray):
        xyz_new = xyz.copy()
        xyz_new[..., 0] = -1 * xyz[..., 0]
        xyz_new[..., 1] = xyz[..., 2]
        xyz_new[..., 2] = xyz[..., 1]
    else:
        raise ValueError(f"Input type {type(xyz)} is not supported")

    xyz_new[..., 2] += z_offset
    return xyz_new


def gs_to_pt3d(xyz, no_z_offset=False):
    z_offset = 0.0 if no_z_offset else PRESET_Z_VALUE
    # xyz: [..., 3]
    # transform xyz coordinates to pt3d coordinates
    # pt3d: x - left, y - up, z - forward
    # genesis: x - right, y - forward, z - up
    if isinstance(xyz, torch.Tensor):
        xyz_new = xyz.clone()
        xyz_new[..., 0] = -1 * xyz[..., 0]
        xyz_new[..., 1] = xyz[..., 2]
        xyz_new[..., 2] = xyz[..., 1]
    elif isinstance(xyz, np.ndarray):
        xyz_new = xyz.copy()
        xyz_new[..., 0] = -1 * xyz[..., 0]
        xyz_new[..., 1] = xyz[..., 2]
        xyz_new[..., 2] = xyz[..., 1]
    else:
        raise ValueError(f"Input type {type(xyz)} is not supported")

    xyz_new[..., 1] -= z_offset
    return xyz_new

def vector_to_euler_angles(u, v):
    # u, v: [N, 3]
    axis = torch.cross(u, v)
    axis_norm = torch.norm(axis, dim=-1, keepdim=True)
    axis_norm = torch.where(axis_norm != 0, axis_norm, torch.ones_like(axis_norm))
    axis = axis / axis_norm

    angle = torch.acos(torch.clamp(torch.sum(u * v, dim=-1, keepdim=True) / (torch.norm(u, dim=-1, keepdim=True) * torch.norm(v, dim=-1, keepdim=True)), min=-1, max=1))

    euler = torch.cat([
        torch.atan2(axis[:, 1:2], axis[:, 2:]),
        torch.atan2(axis[:, 0:1], axis[:, 2:]),
        angle
    ], dim=-1)
    return euler    # [N, 3], in radians


def euler_angles_to_quaternion(euler):
    # euler: [N, 3], in radians
    # return the quaternion in [N, 4]
    roll = euler[:, 0]
    pitch = euler[:, 1]
    yaw = euler[:, 2]

    # [N, 4]
    qx = torch.stack([
        torch.cos(roll / 2), torch.sin(roll / 2), torch.zeros_like(roll), torch.zeros_like(roll)
    ], dim=-1)
    qy = torch.stack([
        torch.cos(pitch / 2), torch.zeros_like(pitch), torch.sin(pitch / 2), torch.zeros_like(pitch)
    ], dim=-1)
    qz = torch.stack([
        torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)
    ], dim=-1)

    quaternion = quaternion_multiply(quaternion_multiply(qz, qy), qx)
    return quaternion


def quaternion_multiply(q1, q2):
    # q1, q2: [N, 4]
    # return the product of q1 and q2
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2
    z = w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2

    return torch.stack([w, x, y, z], dim=-1)


def slerp_quaternion(q1, q2, t):
    # return (q2-q1) * t + q1
    # q: [N, 4]
    # t: [1]
    angle = angle_func(q1, q2)  # [N, 1]
    angle_mask = (angle > eps).reshape(-1)

    denom = torch.ones_like(angle)
    denom[angle_mask] = torch.sin(angle[angle_mask])

    numer = torch.sin((1 - t) * angle) * q1 + torch.sin(t * angle) * q2
    numer[~angle_mask] = q2[~angle_mask]

    ret = numer / denom
    ret = ret / torch.norm(ret, dim=-1)
    return ret

def position_update(pos, v, dt, eps_set):
    ds = v * dt
    ds_norm = torch.norm(ds, dim=-1)
    invalid_mask = ds_norm < eps_set
    ds[invalid_mask] = 0. * ds[invalid_mask]
    newpos = pos + ds
    return newpos

def rotation_update(rot, w, dt, eps_set):
    # the eq.11 in oriented PBD paper
    w_norm = torch.norm(w, dim=-1).unsqueeze(-1)
    invalid_mask = w_norm < eps_set
    w_norm[invalid_mask] = 1.

    updates = torch.cat([w * torch.sin(w_norm * dt / 2) / w_norm, torch.cos(w_norm * dt / 2)], dim=-1)
    updates[invalid_mask.squeeze(-1), :] = 1.
    newrot = updates * rot
    return newrot

def axis_func(rot1, rot2):
    # quaternion rot1, rot2, in [N, 4]
    rot = rot2_to_rot1(rot1, rot2)
    axis = quaternion_to_axis_angle(rot)
    return axis

def angle_func(rot1, rot2):
    # quaternion rot1, rot2, in [N, 4]
    rot = rot2_to_rot1(rot1, rot2)
    norms = torch.norm(rot[..., 1:], p=2, dim=-1, keepdim=True)
    half_angles = torch.atan2(norms, rot[..., :1])
    angles = 2 * half_angles
    return angles

def inverse_quaternion(q):
    inverse_mul = torch.ones_like(q)
    inverse_mul[:, 1:] *= -1
    inv_q = inverse_mul * q
    return inv_q

def rot2_to_rot1(rot1, rot2):
    inv_rot2 = inverse_quaternion(rot2)
    rot = quaternion_multiply(rot1, inv_rot2)
    # if real part is negative, multiply by -1 to get the shorter rotation
    # since q and -q represent the same rotation, but we want the one with smaller angle
    mask = rot[:, 0] < 0  # real part is first component
    rot[mask, :] = rot[mask, :] * -1
    return rot

def polar_decomposition(A):
    # A: input matrix (2D or batched 3D tensor)
    U, S, Vh = torch.linalg.svd(A)
    
    # Orthogonal matrix R
    R_out = U @ Vh
    
    # Symmetric positive semi-definite matrix S
    S_out = Vh.t().conj() @ S.diag().to(dtype=A.dtype) @ Vh
    
    return R_out, S_out

def ellipsoid_collision(
        center_A,
        radii_A,
        orientation_A,
        centers_B,
        radii_B,
        orientations_B
):
    # Step 1: Compute relative position from A to each B
    relative_positions = centers_B - center_A  # [N, 3]

    # Step 2: Transform relative positions to the local coordinate system of ellipsoid A
    # relative_positions_A = torch.matmul(torch.linalg.inv(orientation_A), relative_positions.T).T  # [N, 3]
    relative_positions_A = torch.matmul(orientation_A.T, relative_positions.T).T  # [N, 3]
    
    # Step 3: Scale by A's radii to normalize ellipsoid A into a unit sphere
    relative_positions_A_scaled = relative_positions_A / radii_A  # [N, 3]
    
    # Step 4: Transform these positions to each B's local space
    relative_positions_B = torch.matmul(orientations_B, relative_positions_A_scaled.unsqueeze(-1)).squeeze(-1)  # [N, 3]

    # Step 5: Scale by each B's radii
    relative_positions_B_scaled = relative_positions_B / radii_B  # [N, 3]

    # Step 6: Compute squared distances in B's local space
    distances_squared = torch.sum(relative_positions_B_scaled ** 2, dim=-1)  # [N]

    # Step 7: Check if the distance squared is less than 1 (indicating collision)
    collision_flags = distances_squared < 1  # [N]

    return collision_flags, torch.sqrt(distances_squared)

# TODO: implement B particles with [M, N, 3] already, and [M, 3] gaussians only compute within its corresponding N gaussians
def batch_ellipsoid_collision(
    centers_A,     # [M, 3]
    radii_A,       # [M, 3]
    orientations_A, # [M, 3, 3]
    centers_B,     # [M, N, 3]
    radii_B,       # [M, N, 3]
    orientations_B,# [M, N, 3, 3]
    valid_mask     # [M, N]
):
    M = centers_A.shape[0]
    N = centers_B.shape[1]

    relative_positions = centers_B - centers_A.unsqueeze(1).repeat(1, N, 1)     # [M, N, 3]
    relative_positions_A = torch.matmul(
        orientations_A.unsqueeze(1).repeat(1, N, 1, 1).transpose(2, 3), 
        relative_positions.unsqueeze(-1)
    ).squeeze(-1)                                                               # [M, N, 3]
    relative_positions_A_scaled = relative_positions_A / radii_A.unsqueeze(1)   # [M, N, 3]

    relative_positions_B = torch.matmul(orientations_B, relative_positions_A_scaled.unsqueeze(-1)).squeeze(-1)  # [M, N, 3]
    relative_positions_B_scaled = relative_positions_B / radii_B
    distances_squared = torch.sum(relative_positions_B_scaled ** 2, dim=-1)     # [M, N]
    distances_squared[~valid_mask] = 1e4

    collision_flags = distances_squared < 1
    return collision_flags, torch.sqrt(distances_squared)


def simplified_solve_ellipsoid_conllision(
    centers_A,     # [M, 3]
    radii_A,       # [M, 3]
    orientations_A, # [M, 3, 3]
    centers_B,     # [M, N, 3]
    radii_B,       # [M, N, 3]
    orientations_B,# [M, N, 3, 3]
    valid_mask     # [M, N]
):
    M = centers_A.shape[0]
    N = centers_B.shape[1]

    duplicate_dim_func = lambda x: x.unsqueeze(1).repeat(1, N, 1) if len(x.shape) == 2 else x.unsqueeze(1).repeat(1, N, 1, 1)
    centers_A = duplicate_dim_func(centers_A)
    radii_A = duplicate_dim_func(radii_A)
    orientations_A = duplicate_dim_func(orientations_A)

    # first compute for the N nearest points, how many are actually collided
    # use an approximate version, we first compute normal from B to A, then compute the intersection of that line on B's surface
    distance_BtoA = centers_A - centers_B   # [M, N, 3]
    dist_BtoA = torch.norm(distance_BtoA, dim=-1, keepdim=True) # [M, N, 1]
    norm_BtoA = distance_BtoA / dist_BtoA                       # [M, N, 3]

    # then (t*n + c_B - c_B) fulfills the ellipsoid surface constraint
    # [M*N, 3, 3]
    matrix_B = torch.matmul(
        torch.matmul(orientations_B.reshape(M*N, 3, 3), torch.diag_embed(1 / (radii_B.reshape(M*N, 3) ** 2))),
        orientations_B.reshape(M*N, 3, 3).transpose(-2, -1)
    )
    matrix_A = torch.matmul(
        torch.matmul(orientations_A.reshape(M*N, 3, 3), torch.diag_embed(1 / (radii_A.reshape(M*N, 3) ** 2))),
        orientations_A.reshape(M*N, 3, 3).transpose(-2, -1)
    )

    t_BtoA = torch.sqrt(1 / (norm_BtoA.reshape(M*N, 1, -1) @ matrix_B @ norm_BtoA.reshape(M*N, -1, 1)))
    t_BtoA = t_BtoA.reshape(M, N, 1)    # should be positive as norm is from B to A
    
    B_surf = centers_B + t_BtoA * norm_BtoA # [M, N, 3] the surface intersection points on B
    flag = (B_surf - centers_A).reshape(M*N, 1, -1) @ matrix_A @ (B_surf - centers_A).reshape(M*N, -1, 1)
    flag = flag.reshape(M, N)
    flag = flag < 1 # [M, N], true means there are collisions

    # then we need the positive d value along norm_BtoA, so that (t-d) * norm_BtoA is on A surface
    # and this d is the distance we need to move A along the direction of norm_BtoA
    # considering B -> A is s*n, so its actually (s-(t-d)) * (-n) on A surface
    flag_flat = flag.reshape(-1)
    if flag_flat.sum() > 0:
        # [K, 3]
        cA = centers_A.reshape(M*N, -1)[flag_flat]
        cB = centers_B.reshape(M*N, -1)[flag_flat]
        norm = norm_BtoA.reshape(M*N, -1)[flag_flat]
        norm = -1 * norm

        t = t_BtoA.reshape(-1)[flag_flat]   # [K]
        s = dist_BtoA.reshape(-1)[flag_flat]
        matA = matrix_A[flag_flat]          # [K, 3, 3]
        ret = torch.sqrt(1 / (norm.unsqueeze(-2) @ matA @ norm.unsqueeze(-1)))
        d = ret.reshape(-1) + t - s     # [K]

        correction_vector = torch.zeros(M, N, 1).to(centers_A.device).reshape(-1, 1)
        correction_vector[flag_flat] = d.unsqueeze(-1)
        correction_vector = correction_vector.reshape(M, N, 1)
        correction_vector = correction_vector * norm_BtoA
        # correction_vector = torch.zeros(M, N, 1).to(centers_A.device).reshape(-1, 1)
        # rA = radii_A.reshape(M*N, -1)[flag_flat]
        # rB = radii_B.reshape(M*N, -1)[flag_flat]
        # dist = torch.sqrt(torch.sum(rA ** 2, dim=-1, keepdim=True)) + torch.sqrt(torch.sum(rB ** 2, dim=-1, keepdim=True))
        # correction_vector[flag_flat] = dist / 2
        # correction_vector = correction_vector.reshape(M, N, 1)
        # correction_vector = correction_vector * norm_BtoA
    else:
        correction_vector = torch.zeros(M, N, 3).to(centers_A.device)
    
    valid_norm = norm_BtoA
    flag_mask = torch.zeros_like(valid_norm)
    flag_mask[flag] = 1
    valid_norm = valid_norm * flag_mask

    return correction_vector, valid_norm, flag



def sphere_collide(
    centers_A,     # [M, 3]
    radii_A,       # [M, 3]
    orientations_A, # [M, 3, 3]
    centers_B,     # [M, N, 3]
    radii_B,       # [M, N, 3]
    orientations_B,# [M, N, 3, 3]
    average=False
):
    '''
    A simplified version of handling ellipsoid as two spheres
    if with average, then average all the displacement
    '''
    rA = torch.max(radii_A, dim=-1, keepdim=True)[0]
    rB = torch.max(radii_B, dim=-1, keepdim=True)[0]

    dist_BtoA = centers_A.unsqueeze(-2) - centers_B
    distance = torch.norm(dist_BtoA, dim=-1, keepdim=True)      # [M, N, 1]

    collision_flag = distance <= (rA.unsqueeze(-2) + rB)        # [M, N, 1]

    # penetration_value = (rA.unsqueeze(-1) + rB) - distance
    # penetration_value = penetration_value * collision_flag.int()

    # norm = dist_BtoA / distance                                 # [M, N, 3]
    # displacement = penetration_value * norm                     # [M, N, 3]

    # displacement = torch.sum(displacement, dim=-2)              # [M, 3]

    # if average:
    #     denominator = collision_flag.int()
    #     denominator = torch.sum(denominator, dim=-2)            # [M, 1]
    #     denominator = torch.where(denominator != 0, denominator, torch.ones_like(denominator))
    #     displacement = displacement / denominator
    
    return collision_flag

def compute_axis_aligned_bbox(pos, radius):
    min_xyz = torch.min(pos, dim=0)[0]
    max_xyz = torch.max(pos, dim=0)[0]
    radius_max = torch.max(radius, dim=0)[0]
    bbox = torch.stack([min_xyz - radius_max, max_xyz + radius_max], dim=0)
    return bbox

def check_inside_axis_aligned_bbox(pos, bbox):
    assert bbox.shape == (2, 3), "axis aligned bbox should be of shape (2, 3)"
    # pos: [N, 3], bbox[0]: [3]
    mask_1 = (pos >= bbox[0].unsqueeze(0)).all(dim=-1)
    mask_2 = (pos <= bbox[1].unsqueeze(0)).all(dim=-1)
    return mask_1 & mask_2

def compute_oriented_bbox(pos, radius):
    device = pos.device
    radius = torch.max(radius, dim=0)[0]
    
    # Compute PCA to find principal directions
    center = torch.mean(pos, dim=0)
    centered = pos - center

    # Compute covariance matrix
    cov = torch.mm(centered.T, centered) / (pos.shape[0] - 1)
    
    # Compute eigenvalues and eigenvectors
    eigenvals, eigenvecs = torch.linalg.eigh(cov)
    
    # Sort eigenvectors by eigenvalues in descending order
    order = torch.argsort(eigenvals, descending=True)
    eigenvals = eigenvals[order]
    eigenvecs = eigenvecs[:, order]
    
    # Rotate points to align with principal axes
    R = eigenvecs
    rotated_points = torch.mm(centered, R)
    
    # Compute min and max along each axis
    min_coords = torch.min(rotated_points, dim=0)[0]
    max_coords = torch.max(rotated_points, dim=0)[0]
    
    # Compute extents
    extents = (max_coords - min_coords) / 2
    
    return (center, R, extents, radius)

def check_inside_oriented_bbox(pos, bbox):
    center, R, extents, radius = bbox
    centered = pos - center
    rotated = torch.mm(centered, R)
    mask = torch.all(torch.abs(rotated) <= (extents + radius), dim=1)
    return mask


def poly6_func(r_len2, H2, H9, poly6_first_term):
    if isinstance(r_len2, torch.Tensor):
        valid_mask = r_len2 < H2
        term2 = H2 - r_len2
        ret = poly6_first_term * (term2 * term2 * term2)
        ret = torch.where(valid_mask, ret, torch.zeros_like(ret))
    else:
        if r_len2 < H2:
            term2 = H2 - r_len2
            ret = poly6_first_term * (term2 * term2 * term2)
        else:
            ret = 0.
    return ret


def spiky_grad(r, rlen, H, H6, spiky_first_term):
    # r: [..., 3], rlen: [..., 1]
    ret = torch.zeros_like(r)
    valid_mask = (rlen > 0) & (rlen < H)

    r_norm = r / rlen
    result = -1 * r_norm * spiky_first_term
    result = result * (H - rlen) * (H - rlen)
    ret[valid_mask.squeeze(-1)] = result[valid_mask.squeeze(-1)]
    return ret

# 添加自己的四元数转旋转矩阵函数
def quaternion_to_matrix(quaternions):
    """
    将四元数转换为旋转矩阵
    输入: quaternions (..., 4) 格式为 (w, x, y, z)
    输出: rotation_matrix (..., 3, 3)
    """
    if not isinstance(quaternions, torch.Tensor):
        quaternions = torch.tensor(quaternions)
    
    # 确保输入是 (..., 4) 形状
    if quaternions.shape[-1] != 4:
        raise ValueError("输入四元数必须是 (..., 4) 形状")
    
    # 归一化四元数
    quaternions = F.normalize(quaternions, dim=-1)
    
    # 提取四元数分量
    w, x, y, z = quaternions[..., 0], quaternions[..., 1], quaternions[..., 2], quaternions[..., 3]
    
    # 计算旋转矩阵
    R = torch.stack([
        torch.stack([1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y], dim=-1),
        torch.stack([2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x], dim=-1),
        torch.stack([2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y], dim=-1)
    ], dim=-2)
    
    return R

# 在 DiffSimulator_v4 类中的 build_covariance 方法保持不变
def build_covariance(self, scale, rot_quat):
    R = quaternion_to_matrix(rot_quat)
    S = torch.diag(scale)
    cov = R @ S @ S.T @ R.T
    return cov
