<h1 align="center">TrackBack: Improving Humanoid Motion Executability via Closed-Loop Execution Feedback</h1>

<div align="center">
  <a href="https://bear-ty.github.io/bear_ty/">Tianyu Xiong</a><sup>1,*</sup>&emsp;
  <a href="https://yeelou.github.io/">Yi Lu</a><sup>1,*</sup>&emsp;
  Qingrui Zhao<sup>1</sup>&emsp;
  Xiao-xiao Long<sup>2</sup>&emsp;
  <a href="https://shenqiu.njucite.cn/">Qiu Shen</a><sup>1,†</sup>&emsp;
  <a href="https://cite.nju.edu.cn/People/Faculty/20190621/i5054.html">Xun Cao</a><sup>1</sup>
</div>
<p align="center"><sup>1</sup>School of Electronic Science and Engineering, Nanjing University, Nanjing, China</p>
<p align="center"><sup>2</sup>School of Intelligence Science and Technology, Nanjing University, Suzhou, China</p>
<p align="center"><sup>*</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding author</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.16392"><img src="https://img.shields.io/badge/arXiv-2612.16392-b31b1b" alt="arXiv:2612.16392"></a>
  <a href="https://bear-ty.github.io/Trackback_web/"><img src="https://img.shields.io/badge/Project-Page-1B7A6E" alt="Project page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC_BY--NC_4.0-blue" alt="Creative Commons Attribution-NonCommercial 4.0"></a>
</p>

![TrackBack teaser comparing raw and refined executions of the same walking motion. At 1.6 seconds, horizontal pelvis error drops from 411 mm to 96 mm.](assets/fig1_teaser.png)

TrackBack's plug-in residual adapter refines a robot's reference motion in a single millisecond-scale pass, substantially improving the global accuracy of the executed motion.

## 📦 Release scope & roadmap

- [x] Pretrained lightweight temporal residual adapter for Unitree G1 (Residual-Only, 242,569 parameters).
- [x] Standalone single-pass inference and safety-bounded joint editing, with a G1 sitting example and release verification.
- [ ] Closed-loop execution-feedback training code (planned for a future release).

This release includes the independently trained **Residual-Only** checkpoint. The adapter takes a robot's reference motion as direct input and refines its joint angles. The jointly tuned estimator head, world model, tracking policy and evaluation datasets are outside the release.

## Recommended end-to-end pipeline

**Frontend motion estimation.** We recommend BeyondRetarget to estimate the robot reference directly from monocular video. In the reported comparisons with two-stage human reconstruction and retargeting, it achieved the lowest execution error and exhibited fewer instances of motion collapse. Predicting explicit robot motion from visual observations also makes the estimation path differentiable end to end. During training, execution gradients can reach the visual estimator without passing through an offline retargeting optimizer. [BeyondRetarget code](https://github.com/bear-ty/BeyondRetarget) · [Project page](https://bear-ty.github.io/Beyondretarget_page/)

For offline video with a moving camera or a long global trajectory, BeyondRetarget Plus estimates world motion and also accepts SMPL sequences. For either frontend, export the G1 joints in SDK order using the joint-name metadata, and provide the pelvis trajectory in the Z-up world frame described below. [BeyondRetarget Plus code](https://github.com/bear-ty/BeyondRetarget_plus) · [Plus project page](https://bear-ty.github.io/BR_plus_web/)

**Backend world model and tracking policy.** We recommend SuperMimic for its differentiable world model and whole-body tracking policy. At inference, TrackBack takes joint angles and a root trajectory and exports these same quantities. The refined reference can also drive an independent tracker such as SONIC through its motion loader, with joint order and quaternion conventions matched to that controller. [SuperMimic](https://github.com/HybridRobotics/supermimic)

## 🚀 Installation & quickstart

Use Python 3.10+ with PyTorch and NumPy. From the repository root, run

```sh
pip install -r requirements.txt
python infer.py --input assets/demo_motion.npz --output outputs/demo_refined.npz
```

The demo contains the raw G1 reference from *Sitting without the bench*. As the person sits on a bench, the robot bends into a crouch. The file contains 128 frames at 50 Hz of estimated robot joint angles and pelvis motion from an EMDB recording. The quickstart refines this input with Residual-Only. The project page shows the jointly trained model tracking the same input. [Watch the case](https://bear-ty.github.io/Trackback_web/?case=sitting#gallery) · [EMDB (Kaufmann et al., ICCV 2023)](https://eth-ait.github.io/emdb/)

The CLI prints frame counts, elapsed time for resampling and refinement, mean and maximum absolute joint edits, first-frame error, root error and any increase in joint-limit violation.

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


## Citation

```bibtex
@misc{xiong2026trackbackimprovinghumanoidmotion,
  title={TrackBack: Improving Humanoid Motion Executability via Closed-Loop Execution Feedback},
  author={Tianyu Xiong and Yi Lu and Qingrui Zhao and Xiao-Xiao Long and Qiu Shen and Xun Cao},
  year={2026},
  eprint={2612.16392},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.16392},
}
```

```bibtex
@misc{xiong2026beyondretarget,
  title={BeyondRetarget: Learning Executable Humanoid Motions Directly from Monocular Video},
  author={Tianyu Xiong and Yi Lu and Jinrui Wang and Ziqi Liang and Dandan Lei and Xiaoyang Zhou and Xiao-xiao Long and Qiu Shen and Xun Cao},
  year={2026},
  eprint={2609.29850},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2609.29850},
}
```

## Acknowledgments and license

We thank the authors of SuperMimic for the differentiable execution stack, SONIC for cross-controller evaluation, and MuJoCo for simulation. TrackBack code and weights are distributed under CC BY-NC 4.0. The MIT notice for the adapted rotation routines is included in the license file. [License](LICENSE)
