"""Refine one G1 command or a directory of NPZ commands on the 50 Hz control grid."""

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import torch

from trackback.geometry import CONTROL_HZ, EDIT_BOUND, apply_edit, quat_to_matrix
from trackback.io_utils import load_motion, save_motion
from trackback.model import load_adapter

ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "trackback_residual_g1.pt"


@torch.inference_mode()
def refine(reference, model, device):
    """Refine joints on the control grid. Keep the reference's root arrays."""
    if reference.fps != CONTROL_HZ:
        raise ValueError("Resample the reference to 50 Hz before refinement")
    joints = reference.dof_pos.to(device)
    position = reference.root_pos.to(device, torch.float32)
    rotation = quat_to_matrix(reference.root_rot.to(device, torch.float32))
    edits = model(joints.float()[None], position[None], rotation[None])[0]
    corrected = apply_edit(joints, edits, model.q_lo, model.q_hi)
    return replace(reference, dof_pos=corrected.cpu())


def constraint_report(reference, result, lower, upper):
    """Measure the actual exported commands, including any input limit violation."""
    raw, out = reference.dof_pos.double(), result.dof_pos.double()
    edit = (out - raw).abs()

    def violation(joints):
        return torch.maximum(lower - joints, joints - upper).clamp_min(0)

    stats = {
        "max_edit_deg": math.degrees(edit.max().item()),
        "mean_edit_deg": math.degrees(edit.mean().item()),
        "first_frame_rad": edit[0].max().item(),
        "root_pos_m": (result.root_pos - reference.root_pos).abs().max().item(),
        "root_quat": (result.root_rot - reference.root_rot).abs().max().item(),
        "added_violation_rad": (violation(out) - violation(raw)).clamp_min(0).max().item(),
    }
    if (not all(math.isfinite(v) for v in stats.values()) or edit.max().item() > EDIT_BOUND
            or any(stats[k] != 0 for k in ("first_frame_rad", "root_pos_m", "root_quat", "added_violation_rad"))):
        raise ValueError(f"Output failed a motion constraint: {stats}")
    return stats


def file_pairs(source, destination):
    """Mirror directory structure and keep batch outputs separate from inputs."""
    source, destination = source.resolve(), destination.resolve()
    if source == destination:
        raise ValueError("Choose a separate output path")
    if source.is_file():
        if source.suffix.lower() != ".npz" or destination.suffix.lower() != ".npz":
            raise ValueError("Single-file input and output must both end in .npz")
        return [(source, destination)]
    if not source.is_dir():
        raise ValueError(f"Input does not exist: {source}")
    if destination.is_file() or destination.suffix.lower() == ".npz":
        raise ValueError("Directory input requires an output directory")
    nested = source in destination.parents
    inputs = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() == ".npz"
                    and not (nested and destination in p.parents))
    if not inputs:
        raise ValueError(f"No NPZ files found under {source}")
    pairs = [(path, destination / path.relative_to(source)) for path in inputs]
    if {a.resolve() for a, _ in pairs} & {b.resolve() for _, b in pairs}:
        raise ValueError("Output paths overlap the source files")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="NPZ file or directory")
    parser.add_argument("--output", required=True, type=Path, help="Output file or directory")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--fps", type=float, help="Override the source frame rate for all inputs")
    args = parser.parse_args()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable. Running on CPU.", file=sys.stderr)
        device = "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    else:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    pairs = file_pairs(args.input, args.output)
    model = load_adapter(args.checkpoint, device)
    lower, upper = model.q_lo.cpu(), model.q_hi.cpu()
    for source, destination in pairs:
        try:
            motion = load_motion(source, args.fps)
            start = perf_counter()
            reference = motion.control_grid()
            result = refine(reference, model, device)
            elapsed_ms = (perf_counter() - start) * 1000
            stats = constraint_report(reference, result, lower, upper)
            save_motion(destination, result)
        except (OSError, ValueError, BadZipFile) as exc:
            raise ValueError(f"{source}: {exc}") from exc
        print(f"{source.name} -> {destination} | {len(motion.dof_pos)} frames @ {motion.fps:g} Hz"
              f" -> {len(result.dof_pos)} frames @ 50 Hz | {device} {elapsed_ms:.2f} ms")
        print("  |edit| max {max_edit_deg:.6f}°, mean {mean_edit_deg:.6f}°"
              " | first frame {first_frame_rad:.1f} rad | root {root_pos_m:.1f} m,"
              " {root_quat:.1f} quaternion component | added limit violation {added_violation_rad:.1f} rad"
              .format(**stats))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, BadZipFile) as error:
        sys.exit(str(error))
