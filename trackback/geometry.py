"""G1 control-grid geometry. Matrices act on column vectors in a Z-up world."""

import math

import torch
from torch.nn.functional import normalize


CONTROL_HZ = 50
EDIT_BOUND = math.radians(10.0)


def quat_to_matrix(quat):
    """Local-to-world rotation from a quaternion in (w, x, y, z) order."""
    w, x, y, z = normalize(quat, dim=-1).unbind(-1)
    rows = (1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y),
            2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x),
            2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y))
    return torch.stack(rows, -1).unflatten(-1, (3, 3))


def matrix_to_quat(matrix):
    """Recover wxyz using the largest component, including at a half turn."""
    xx, yy, zz = matrix.diagonal(dim1=-2, dim2=-1).unbind(-1)
    xy, xz, yz = matrix[..., 0, 1], matrix[..., 0, 2], matrix[..., 1, 2]
    yx, zx, zy = matrix[..., 1, 0], matrix[..., 2, 0], matrix[..., 2, 1]
    diagonal = torch.stack((1+xx+yy+zz, 1+xx-yy-zz, 1-xx+yy-zz, 1-xx-yy+zz), -1)
    magnitudes = diagonal.clamp_min(1e-10).sqrt() / 2
    w, x, y, z = magnitudes.unbind(-1)
    rows = ((w, (zy-yz)/(4*w), (xz-zx)/(4*w), (yx-xy)/(4*w)),
            ((zy-yz)/(4*x), x, (xy+yx)/(4*x), (xz+zx)/(4*x)),
            ((xz-zx)/(4*y), (xy+yx)/(4*y), y, (yz+zy)/(4*y)),
            ((yx-xy)/(4*z), (xz+zx)/(4*z), (yz+zy)/(4*z), z))
    candidates = torch.stack([torch.stack(row, -1) for row in rows], -2)
    index = magnitudes.argmax(-1)[..., None, None].expand(*diagonal.shape[:-1], 1, 4)
    quat = normalize(candidates.gather(-2, index).squeeze(-2), dim=-1)
    return torch.where(quat[..., :1] < 0, -quat, quat)


def so3_log(matrix):
    quat = matrix_to_quat(matrix)
    vector = quat[..., 1:]
    sine = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    half = torch.atan2(sine, quat[..., :1])
    scale = torch.where(sine < 1e-6, 2 / quat[..., :1].clamp_min(1e-6),
                        2 * half / (sine + 1e-12))
    return vector * scale


def so3_exp(vector):
    angle_sq = vector.square().sum(-1, keepdim=True)
    angle = (angle_sq + 1e-12).sqrt()
    a = torch.where(angle_sq < 1e-8, 1 - angle_sq / 6, angle.sin() / angle)
    b = torch.where(angle_sq < 1e-8, .5 - angle_sq / 24,
                    (1 - angle.cos()) / (angle_sq + 1e-12))
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
    eye = torch.eye(3, dtype=vector.dtype, device=vector.device)
    return eye + a[..., None] * skew + b[..., None] * (skew @ skew)


def resample_50hz(joints, position, quat, fps):
    """Linear joint/position and SO(3) rotation interpolation, on physical time."""
    if fps == CONTROL_HZ or len(joints) == 1:
        return joints, position, quat
    dt = 1.0 / CONTROL_HZ
    count = math.floor(((len(joints) - 1) / fps + 1e-9) / dt) + 1
    time = torch.arange(count, dtype=joints.dtype, device=joints.device) * (dt * fps)
    left = time.floor().long().clamp(max=len(joints) - 2)
    alpha = (time - left).clamp(0, 1)[:, None]

    def linear(values):
        return values[left] + alpha * (values[left + 1] - values[left])

    rotations = quat_to_matrix(quat)
    start, end = rotations[left], rotations[left + 1]
    relative = start.transpose(-1, -2) @ end
    interp = matrix_to_quat(start @ so3_exp(alpha * so3_log(relative)))
    # Keep the input representation at shared timestamps (q and -q are equivalent).
    interp = torch.where(alpha == 0, quat[left], interp)
    interp = torch.where(alpha == 1, quat[left + 1], interp)
    return linear(joints), linear(position), interp


def masked_velocity(values, mask):
    """Centered at interior frames and one-sided at each clip's real endpoints."""
    previous = torch.cat((values[:, :1], values[:, :-1]), dim=1)
    following = torch.cat((values[:, 1:], values[:, -1:]), dim=1)
    edge = torch.zeros_like(mask[:, :1])
    before = torch.cat((edge, mask[:, :-1]), 1)[..., None]
    after = torch.cat((mask[:, 1:], edge), 1)[..., None]
    dt = 1.0 / CONTROL_HZ
    velocity = torch.where(before & after, (following - previous) / (2 * dt),
                           torch.where(after, (following - values) / dt, (values - previous) / dt))
    return velocity * ((before | after) & mask[..., None])


def canonical_features(joints, position, rotation, mask):
    """[B,T,70]. Remove initial XY and heading, preserving absolute height."""
    angle = -torch.atan2(rotation[:, 0, 1, 0], rotation[:, 0, 0, 0])
    c, s = angle.cos(), angle.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    align = torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(-1, 1, 3, 3)
    origin = torch.cat((position[:, :1, :2], torch.zeros_like(position[:, :1, 2:])), -1)
    local = (align @ (position - origin).unsqueeze(-1)).squeeze(-1)
    # Slice both columns first, then flatten row-wise (R00,R01,R10,R11,R20,R21).
    rot6 = (align @ rotation)[..., :, :2].flatten(-2)
    features = (joints, local, rot6, masked_velocity(local, mask), 0.1 * masked_velocity(joints, mask))
    return torch.cat(features, dim=-1) * mask[..., None]


def bounded_edit(logits, joints, lower, upper):
    """Eq. (9). Scale signed edits by the available margin in each direction."""
    positive = (upper - joints).clamp(0, EDIT_BOUND)
    negative = (joints - lower).clamp(0, EDIT_BOUND)
    u = logits.tanh()
    return 0.5 * (positive + negative) * u + 0.5 * (positive - negative) * u.abs()


def apply_edit(joints, edits, lower, upper):
    """Keep hard bounds after rounding the sum to the output dtype."""
    candidate = (joints + edits).clamp(torch.minimum(joints, lower), torch.maximum(joints, upper))
    original = joints.double()
    delta = candidate.double() - original
    endpoint = (original + delta.sign() * EDIT_BOUND).to(joints.dtype)
    endpoint = torch.where((endpoint.double() - original).abs() > EDIT_BOUND,
                           torch.nextafter(endpoint, joints), endpoint)
    return torch.where(delta.abs() > EDIT_BOUND, endpoint, candidate)
