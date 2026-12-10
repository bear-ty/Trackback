"""Public NPZ format for one continuous Unitree G1 command in a Z-up world."""

import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .geometry import CONTROL_HZ, resample_50hz


@dataclass(frozen=True)
class Motion:
    dof_pos: torch.Tensor   # [T,29], SDK order, radians
    root_pos: torch.Tensor  # [T,3], pelvis position in world metres
    root_rot: torch.Tensor  # [T,4], unit wxyz quaternion, pelvis-local to world
    fps: float

    def control_grid(self):
        arrays = resample_50hz(self.dof_pos, self.root_pos, self.root_rot, self.fps)
        return Motion(*arrays, CONTROL_HZ)


def load_motion(path, fps=None):
    with np.load(path, allow_pickle=False) as data:
        if fps is None:
            if "fps" not in data or data["fps"].shape != () or data["fps"].dtype.kind not in "fiu":
                raise ValueError("Provide a numeric fps scalar in the NPZ or pass --fps")
            fps = float(data["fps"])
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be finite and positive")
        arrays = []
        for name, width in (("dof_pos", 29), ("root_pos", 3), ("root_rot", 4)):
            if name not in data:
                raise ValueError(f"Missing NPZ field {name}")
            x = data[name]
            if x.dtype.kind != "f" or x.dtype.itemsize not in (4, 8):
                raise ValueError(f"{name} must contain float32 or float64 values")
            if x.ndim != 2 or x.shape[1] != width or not len(x) or not np.isfinite(x).all():
                raise ValueError(f"Expected finite {name} [T,{width}] with T >= 1")
            arrays.append(torch.from_numpy(np.ascontiguousarray(x, dtype=x.dtype.newbyteorder("="))))
    joints, position, rotation = arrays
    if not len(joints) == len(position) == len(rotation):
        raise ValueError("All fields must have the same frame count")
    if (torch.linalg.vector_norm(rotation.double(), dim=-1) - 1).abs().max() > 1e-3:
        raise ValueError("Expected unit wxyz quaternions in root_rot")
    return Motion(joints, position, rotation, fps)


def save_motion(path, motion):
    """Atomically export only the four public fields, preserving root precision."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, dof_pos=motion.dof_pos.cpu().numpy(),
                                root_pos=motion.root_pos.cpu().numpy(),
                                root_rot=motion.root_rot.cpu().numpy(), fps=np.float64(motion.fps))
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
