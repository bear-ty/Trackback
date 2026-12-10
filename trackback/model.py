"""Single-pass temporal residual adapter for 50 Hz Unitree G1 commands."""

import torch
from torch import nn

from .geometry import bounded_edit, canonical_features


class ResidualAdapter(nn.Module):
    """Return edits [B,T,29] for motion in SDK joint order, with a valid-prefix mask."""

    def __init__(self, lower, upper):
        super().__init__()
        self.register_buffer("q_lo", torch.as_tensor(lower, dtype=torch.float32))
        self.register_buffer("q_hi", torch.as_tensor(upper, dtype=torch.float32))
        self.reset_context = nn.Sequential(nn.LayerNorm(70), nn.Linear(70, 32), nn.GELU())
        blocks = []
        channels = 102
        for dilation in (1, 2, 4, 8, 16):
            blocks += [nn.Conv1d(channels, 128, 3, dilation=dilation, padding=dilation), nn.GELU()]
            channels = 128
        self.trunk = nn.Sequential(*blocks)
        self.joint = nn.Conv1d(128, 29, 1)
        nn.init.zeros_(self.joint.weight)
        nn.init.zeros_(self.joint.bias)

    def forward(self, joints, position, rotation, mask=None):
        """Inputs are [B,T,29], [B,T,3], [B,T,3,3] and optional bool [B,T]."""
        if joints.ndim != 3 or joints.shape[-1] != 29 or joints.shape[1] == 0:
            raise ValueError("Expected joints [B,T,29] with at least one frame")
        shape = joints.shape[:2]
        if position.shape != (*shape, 3) or rotation.shape != (*shape, 3, 3):
            raise ValueError("Root position and rotation must match the joint timeline")
        if mask is None:
            mask = torch.ones(shape, device=joints.device, dtype=torch.bool)
        elif mask.dtype != torch.bool or mask.shape != shape:
            raise ValueError("Expected a boolean mask [B,T]")
        elif not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any():
            raise ValueError("Each valid prefix must start at frame zero")
        x = canonical_features(joints, position, rotation, mask)
        context = self.reset_context(x[:, :1]).expand(-1, shape[1], -1) * mask[..., None]
        h = torch.cat((x, context), -1).transpose(1, 2)
        for index in range(0, len(self.trunk), 2):
            h = self.trunk[index](h) * mask[:, None]
            h = self.trunk[index + 1](h)
        logits = self.joint(h).transpose(1, 2)
        edits = bounded_edit(logits, joints, self.q_lo, self.q_hi) * mask[..., None]
        return torch.cat((torch.zeros_like(edits[:, :1]), edits[:, 1:]), dim=1)


def load_adapter(checkpoint, device="cpu"):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expected = {"robot": "unitree_g1", "num_joints": 29, "control_hz": 50, "edit_bound_deg": 10.0}
    if payload.get("metadata") != expected:
        raise ValueError("Expected a 50 Hz Unitree G1 residual adapter with a 10 degree edit bound")
    state = payload["state_dict"]
    lower, upper = state["q_lo"], state["q_hi"]
    if lower.shape != (29,) or upper.shape != (29,) or not (lower < upper).all():
        raise ValueError("Invalid G1 joint limits in checkpoint")
    model = ResidualAdapter(lower, upper)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)
