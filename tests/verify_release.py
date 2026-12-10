"""Verify the public checkpoint, CLI, numerical reference and per-frame constraints."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infer import DEFAULT_CHECKPOINT, constraint_report
from trackback.geometry import EDIT_BOUND, apply_edit, bounded_edit, quat_to_matrix
from trackback.io_utils import load_motion, save_motion
from trackback.model import ResidualAdapter, load_adapter

DEMO = ROOT / "assets/demo_motion.npz"


def run_cli(source, output, *args, hide_cuda=False):
    env = os.environ.copy()
    if hide_cuda:
        env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [sys.executable, str(ROOT / "infer.py"), "--input", str(source), "--output", str(output), *args]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)


def verify_checkpoint(model):
    limits = json.loads((ROOT / "assets/g1_joint_limits.json").read_text())["joints"]
    assert len({j["name"] for j in limits}) == 29
    torch.testing.assert_close(model.q_lo, torch.tensor([j["lower"] for j in limits]), atol=0, rtol=0)
    torch.testing.assert_close(model.q_hi, torch.tensor([j["upper"] for j in limits]), atol=0, rtol=0)
    assert sum(p.numel() for p in model.parameters()) == 242_569
    payload = torch.load(DEFAULT_CHECKPOINT, weights_only=True, map_location="cpu")
    assert set(payload) == {"state_dict", "metadata"}
    assert set(payload["state_dict"]) == set(model.state_dict())
    assert all(x.dtype == torch.float32 and x.isfinite().all() for x in payload["state_dict"].values())


def verify_demo(directory, model):
    output = directory / "demo_refined.npz"
    run_cli(DEMO, output)
    original, result = load_motion(DEMO), load_motion(output)
    with np.load(output, allow_pickle=False) as archive:
        assert set(archive.files) == {"dof_pos", "root_pos", "root_rot", "fps"}
    assert result.fps == 50 and result.dof_pos.shape == (101, 29)
    stats = constraint_report(original, result, model.q_lo, model.q_hi)
    # Independent FP32 reference on this procedural clip, from the original inference code.
    # Rows are frames; columns span hip, knee, ankle, waist, elbow and wrist.
    expected = torch.tensor([
        [-.0083882455, -.0040194318, -.0594233461, -.0026717945, -.0160442740, -.0252122134],
        [-.0111105228, -.0018976890, -.1503594518, -.0021419623, -.0102474298, -.0382119641],
        [-.0122181382,  .0009464021, -.1459176987,  .0004074828, -.0086038988, -.0313396901],
        [-.0123754935,  .0035319484, -.1574400067,  .0028059967, -.0080034696, -.0305306632],
        [-.0145290392,  .0018946189, -.1624413729,  .0022047388, -.0125805438, -.0426635444],
    ])
    actual = (result.dof_pos - original.dof_pos)[[1, 25, 50, 75, 100]][:, [0, 3, 5, 12, 18, 28]]
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
    print(f"Demo: max edit {stats['max_edit_deg']:.6f}°, mean {stats['mean_edit_deg']:.6f}°, "
          f"reference error {(actual - expected).abs().max():.2e} rad")
    return original


def verify_masks_and_limits(model, motion):
    q, p = motion.dof_pos, motion.root_pos
    rotation = quat_to_matrix(motion.root_rot)
    length = 37
    mask = torch.arange(len(q))[None] < length
    padded = model(q[None], p[None], rotation[None], mask)
    alone = model(q[None, :length], p[None, :length], rotation[None, :length])
    torch.testing.assert_close(padded[:, :length], alone, rtol=0, atol=1e-6)
    assert padded[:, length:].count_nonzero() == 0 and padded[:, 0].count_nonzero() == 0
    identity = ResidualAdapter(model.q_lo, model.q_hi)
    assert identity(q[None], p[None], rotation[None]).count_nonzero() == 0
    # Probe both boundaries, both signs, saturation, zero logits and pre-existing violations.
    lo, hi = model.q_lo, model.q_hi
    angles = torch.stack((lo - .2, lo, lo + .01, (lo + hi) / 2, hi - .01, hi, hi + .2))
    for value in (-80., -1., 0., 1., 80.):
        edits = bounded_edit(torch.full_like(angles, value), angles, lo, hi)
        corrected = apply_edit(angles, edits, lo, hi)
        delta = corrected.double() - angles.double()
        assert delta.abs().max() <= EDIT_BOUND
        assert (corrected >= torch.minimum(lo, angles)).all()
        assert (corrected <= torch.maximum(hi, angles)).all()
        if value == 0:
            assert torch.equal(corrected, angles)
        else:
            assert (delta * value >= 0).all() and delta.count_nonzero() > 0


def verify_batch(directory, model, motion):
    source = directory / "motions"
    nested = source / "subdir" / "turn.npz"
    # Use a nonidentity rotation, alternating quaternion signs and float64 roots.
    t = torch.arange(4, dtype=torch.float64)
    half_yaw = .9 + .25 * t
    quat = torch.stack((half_yaw.cos(), t * 0, t * 0, half_yaw.sin()), dim=-1)
    position = torch.stack((t * .1, t * -.3, 1 + t * .05), dim=-1)
    turn = replace(motion, dof_pos=motion.dof_pos[:4], root_pos=position, root_rot=quat, fps=30)
    turn.root_rot[1::2].neg_()
    save_motion(nested, turn)
    single = replace(turn, dof_pos=turn.dof_pos[:1], root_pos=position[:1], root_rot=quat[:1])
    save_motion(source / "still.npz", single)
    dest = directory / "batch"
    invocation = run_cli(source, dest, "--fps", "30", "--device", "cuda", hide_cuda=True)
    assert "Running on CPU" in invocation.stderr
    assert {p.relative_to(dest).as_posix() for p in dest.rglob("*.npz")} == {"still.npz", "subdir/turn.npz"}
    result = load_motion(dest / "subdir/turn.npz")
    assert result.fps == 50 and len(result.dof_pos) == 6
    source_time = torch.arange(6, dtype=torch.float64) * .6
    expected_position = torch.stack((source_time * .1, source_time * -.3, 1 + source_time * .05), dim=-1)
    torch.testing.assert_close(result.root_pos, expected_position, atol=1e-7, rtol=0)
    yaw = 2 * (.9 + .25 * source_time)
    rotation = quat_to_matrix(result.root_rot)
    actual_yaw = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
    torch.testing.assert_close(actual_yaw, torch.atan2(yaw.sin(), yaw.cos()), atol=2e-7, rtol=0)
    constraint_report(turn.control_grid(), result, model.q_lo, model.q_hi)
    assert torch.equal(load_motion(dest / "still.npz").dof_pos, single.dof_pos)
    # At native rate the full-precision roots, including signs, survive the disk round trip.
    save_motion(nested, replace(turn, fps=50))
    run_cli(nested, dest / "native.npz")
    exact = load_motion(dest / "native.npz")
    assert exact.root_rot.dtype == exact.root_pos.dtype == torch.float64
    assert torch.equal(exact.root_rot, quat) and torch.equal(exact.root_pos, position)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode(), TemporaryDirectory() as tmp:
        model = load_adapter(DEFAULT_CHECKPOINT)
        verify_checkpoint(model)
        motion = verify_demo(Path(tmp), model)
        verify_masks_and_limits(model, motion)
        verify_batch(Path(tmp), model, motion)
    print("PASS: checkpoint, numerical reference, root lock, first-frame identity, "
          "padding, joint bounds, rate conversion, batch CLI and CUDA fallback.")
