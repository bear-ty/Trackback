<h1 align="center">TrackBack: Improving Humanoid Motion Executability via Closed-Loop Execution Feedback</h1>

<div align="center">
  <a href="https://bear-ty.github.io/bear_ty/">Tianyu Xiong</a><sup>1</sup>&emsp;
  <a href="https://yeelou.github.io/">Yi Lu</a><sup>1</sup>&emsp;
  Qingrui Zhao<sup>1</sup>&emsp;
  <a href="https://shenqiu.njucite.cn/">Qiu Shen</a><sup>1</sup>&emsp;
  <a href="https://cite.nju.edu.cn/People/Faculty/20190621/i5054.html">Xun Cao</a><sup>1</sup>
</div>
<p align="center"><sup>1</sup>School of Electronic Science and Engineering, Nanjing University, Nanjing, China</p>

<p align="center">
  <a href="#citation"><img src="https://img.shields.io/badge/arXiv-pending-lightgrey" alt="arXiv identifier pending"></a>
  <a href="https://bear-ty.github.io/Trackback_web/"><img src="https://img.shields.io/badge/Project-Page-1B7A6E" alt="Project page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC_BY--NC_4.0-blue" alt="Creative Commons Attribution-NonCommercial 4.0"></a>
</p>

TrackBack's plug-in residual adapter refines a Unitree G1 reference in a single millisecond-scale pass. Small, bounded joint edits preserve the commanded root trajectory while improving the root path and global accuracy of the simulated execution.

## Release scope & roadmap

- [x] Pretrained lightweight temporal residual adapter for Unitree G1 (Residual-Only, 242,569 parameters).
- [x] Standalone single-pass inference and safety-bounded joint editing, with a procedural example and release verification.
- [ ] Closed-loop execution-feedback training code (planned for a future release).

This release contains the independently trained **Residual-Only** checkpoint from seed 42, update 20,340. The jointly tuned estimator head, world model, tracking policy and evaluation datasets are outside the release.

| Evaluation in the paper | Raw | Residual-Only |
| --- | ---: | ---: |
| EMDB, executed G-MPJPE against registered human motion (Table 2B) | 344.75 mm | **315.48 mm** |
| LaFAN1 Subject 5, executed G-MPBPE against the G1 command (Table 3) | 177.58 mm | **167.56 mm** |

Table 2B averages paired execution errors over recordings. Table 3 uses 2,232 short windows with a fresh controller reset. Table S4 evaluates the same checkpoint on the frames reached by all three methods.

## Recommended end-to-end pipeline

**Frontend motion estimation.** We recommend BeyondRetarget to estimate the robot reference directly from monocular video. In the reported comparisons with two-stage human reconstruction and retargeting, it achieved the lowest execution error and exhibited fewer instances of motion collapse. Predicting explicit robot motion from visual observations also makes the estimation path differentiable end to end. During training, execution gradients can reach the visual estimator without passing through an offline retargeting optimizer. The base release supports real-time monocular teleoperation. [BeyondRetarget code](https://github.com/bear-ty/BeyondRetarget) · [Project page](https://bear-ty.github.io/Beyondretarget_page/)

For offline video with a moving camera or a long global trajectory, BeyondRetarget Plus estimates world motion and also accepts SMPL sequences. For either frontend, export the G1 joints in SDK order using the joint-name metadata, and provide the pelvis trajectory in the Z-up world frame described below. [BeyondRetarget Plus code](https://github.com/bear-ty/BeyondRetarget_plus) · [Plus project page](https://bear-ty.github.io/BR_plus_web/)

**Backend world model and tracking policy.** We recommend SuperMimic for its differentiable world model and whole-body tracking policy. At inference, TrackBack takes joint angles and a root trajectory and exports these same quantities. The refined reference can also drive an independent tracker such as SONIC through its motion loader, with joint order and quaternion conventions matched to that controller. [SuperMimic](https://github.com/HybridRobotics/supermimic)

## Installation & quickstart

Use Python 3.10+ with PyTorch and NumPy. From the repository root, run

```sh
pip install -r requirements.txt
python infer.py --input assets/demo_motion.npz --output outputs/demo_refined.npz
```

The demo is a two-second procedural knee bend with a torso turn. The CLI prints frame counts, elapsed time for resampling and refinement, mean and maximum absolute joint edits, first-frame error, root error and any increase in joint-limit violation.

To select a checkpoint and device, run

```sh
python infer.py --input assets/demo_motion.npz --output outputs/demo_refined.npz --checkpoint checkpoints/trackback_residual_g1.pt --device cuda
```

CPU is the default. Requesting CUDA on a CPU-only machine automatically selects CPU. For batch processing, give input and output directories. Subdirectories are mirrored. The following command interprets every source clip as 30 Hz and writes 50 Hz outputs.

```sh
python infer.py --input motions/ --output refined/ --fps 30
python tests/verify_release.py
```

## Motion format

Each NPZ contains one continuous clip with at least one frame. Motion arrays accept float32 or float64. Supply arrays in the order listed in the G1 joint specification. [G1 names and limits](assets/g1_joint_limits.json)

| Field | Shape | Convention |
| --- | --- | --- |
| `dof_pos` | `[T, 29]` | Unitree SDK joint order, angles in radians |
| `root_pos` | `[T, 3]` | Pelvis position in a right-handed, Z-up world, in metres |
| `root_rot` | `[T, 4]` | Unit quaternion **wxyz**, mapping pelvis-local axes into world axes |
| `fps` | scalar | Positive source rate in Hz. Optional on input when supplying `--fps`. Output is 50 Hz. |

The CLI uses the file's frame rate unless overridden by `--fps`. It samples timestamps starting at zero and ending at the last 50 Hz tick within the source interval. Joint angles and root positions use piecewise-linear interpolation. Root orientation follows the SO(3) geodesic between consecutive rotations using the logarithm and exponential maps.

## Model and edit constraints

The 70 per-frame features are 29 joint angles, 3 root coordinates, 6 root rotation entries, 3 root velocities and 29 joint velocities scaled by 0.1. Position and orientation are expressed relative to the first frame's horizontal origin and heading, retaining pelvis height. The rotation entries are the first two matrix columns flattened in row-major order.

A 32-dimensional embedding of the first frame is broadcast across time. Five masked temporal convolutions with 128 channels and dilations 1, 2, 4, 8 and 16 use a bidirectional 63-frame receptive field. A zero-initialized pointwise head learned the 29 residual logits. The model runs once per clip and uses future frames.

Equation (9) scales the signed output by the available joint margin in the direction of the edit. Each joint can move by at most 10° per frame. A zero logit gives an exact identity edit. Existing violations can shrink and each joint's violation can never increase. The first frame and padded frames receive zero edits. Both root arrays are copied from the 50 Hz input grid, including quaternion signs for native 50 Hz clips.

## Citation

```bibtex
@misc{xiong2026trackback,
  title  = {{TrackBack}: Improving Humanoid Motion Executability via Closed-Loop Execution Feedback},
  author = {Xiong, Tianyu and Lu, Yi and Zhao, Qingrui and Shen, Qiu and Cao, Xun},
  year   = {2026}
}
```

## Acknowledgments and license

We thank the authors of BeyondRetarget for video-to-robot estimation, SuperMimic for the differentiable execution stack, SONIC for cross-controller evaluation, and MuJoCo for simulation. TrackBack code and weights are distributed under CC BY-NC 4.0. The MIT notice for the adapted rotation routines is included in the license file. [License](LICENSE)
