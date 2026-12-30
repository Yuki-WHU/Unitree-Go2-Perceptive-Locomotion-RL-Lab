<div align="center">

# Unitree Go2 Perceptive Locomotion RL Lab

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg?style=flat-square" alt="License" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Isaac%20Lab-RSL--RL-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="Isaac Lab" />
  <img src="https://img.shields.io/badge/MuJoCo-3.x%20Interactive-0EA5E9?style=flat-square" alt="MuJoCo 3.x" />
  <img src="https://img.shields.io/badge/ONNX-975%20KB%20GRU-10B981?style=flat-square&logo=onnx&logoColor=white" alt="ONNX 975 KB" />
  <img src="https://img.shields.io/badge/Robot-Unitree%20Go2%20Edu-F59E0B?style=flat-square" alt="Unitree Go2 Edu" />
</p>

<p>
  <a href="README.md">简体中文</a> &nbsp;|&nbsp; <b>English</b>
</p>

</div>

Perceptive quadruped locomotion training and deployment framework for **Unitree Go2 Edu (`+2 kg` onboard compute & sensor payload)**, implemented in IsaacLab and MuJoCo based on *Learning Robust Perceptive Locomotion for Quadrupedal Robots in the Wild* (Miki et al., *Science Robotics* 2022).

<p align="center">
  <img src="docs/assets/demo_high_stairs.gif" width="49%" />
  <img src="docs/assets/demo_boxes_turn.gif" width="49%" />
  <img src="docs/assets/demo_stairs14_updn.gif" width="49%" />
  <img src="docs/assets/demo_corridor_curb.gif" width="49%" />
</p>

---

## Modifications

Compared to the original ANYmal setup, this repository introduces the following Go2-specific adaptations and engineering refinements:

- **Go2 Kinematic & Physical Scaling**: Scaled the `4 × 52` concentric foot height scan radii (`{0.06, 0.12, 0.20, 0.30, 0.42} m`), terrain dimensions (`24 cm / 30 cm` treads, up to `19 cm` risers and `22 cm` discrete boxes), analytical Go2 IK, PD gains (`Kp = 30.0, Kd = 1.0`), `0–25 ms` actuator delay, and `-0.5 to +4.5 kg` base payload / CoM randomization.
- **Fixed-Frequency Bounded Phase Offset (Replacing Per-Leg Frequency Modulation)**: Replaced per-leg frequency modulation with a fixed `1.6 Hz` base clock plus bounded phase offsets (`0.30 × a[0:4]`) to prevent inter-leg phase drift and speed up convergence, paired with a low standing ratio (`rel_standing_envs = 0.08`) for jerk-free start/stop via gentle in-place stepping.
- **Sagittal Left-Right Mirror Symmetry**: Exact XZ-plane reflection over the `370`-dim Teacher observation (including `sin(θ)` reflection inside each `52`-point foot scan ring) and `16`-dim action, trained with both data augmentation and mirror loss to eliminate asymmetric leg whipping on steep stairs.
- **Additional Reward Shaping**:
  - `hip_deviation_l2` (`-0.35`, hip abduction joints only) to prevent inward knee collapse without restricting stair flexion.
  - `foot_slip` (`0.075`) and `feet_stumble` (`-0.25`) to reduce stair-riser impacts and slipping.
  - Raised nominal swing lift (`lift_height = 0.16 m`), relaxed pitch penalty (`flat_orientation_l2 = -0.35`), and focused high-stair sampling (`difficulty_range = (0.50, 1.0)`).
- **Abnormal Elevation Filtering**: For narrow corridors and vertical walls, height scan points exceeding `rel_h > 0.40 m` above the foot are replaced by the nearest valid point within the `52`-point ring (shared identically across MuJoCo and C++ deployment).

---

## Quick Start 1: Simulation

Run the pre-trained Student ONNX policy (`checkpoints/go2_perceptive_student.onnx`) in MuJoCo without any training:

```bash
pip install mujoco onnxruntime numpy pillow scipy

# Interactive 3D simulation (default: 26 m x 26 m realistic comprehensive arena + dark control panel)
python sim_eval/play_go2_gui.py

# Other built-in scenes: miki_wild | playground | real_up | real_dn | stairs14 | boxes18 | flat
python sim_eval/play_go2_gui.py --scene real_up

# Headless smoke test
python sim_eval/play_go2_gui.py --scene realistic_park --smoke-test
```

The interactive control panel supports `WASD/QE` & virtual joystick velocity control, a 3rd-person chase camera, `T1–T7` one-click zone teleport (center `4–18 cm` boxes, `19.5+16 cm` high stairs, 2F balcony & `13°` ramp, `14 cm` standard stairs, urban curb & `0.80 m` narrow corridor, hills/footbridge/rubble, `μ=0.08` ice), and live Sim2Real debug toggles (wall filter, height-colored `4 × 52` foot scan overlay, perception noise, and `0 / 2 / 4 kg` payload).

---

## Quick Start 2: Training

Install the package in editable mode inside your IsaacLab Python environment:

```bash
pip install -e source/unitree_rl_lab
```

### Stage 1: Privileged Teacher (PPO + Mirror Symmetry)

```bash
torchrun --nproc_per_node=4 scripts/rsl_rl/train.py \
    --task Go2-Perceptive-Teacher \
    --num_envs 4096 \
    --headless \
    --distributed
```

### Stage 2: Belief Student Distillation (GRU + ONNX Export)

```bash
python scripts/rsl_rl/train_student.py \
    --task Go2-Perceptive-Student \
    --teacher_checkpoint /path/to/teacher/model.pt \
    --num_envs 2048 \
    --max_iterations 400 \
    --headless
```

The exported ONNX model (`obs: [1, 317]`, `h_in: [2, 1, 64]` → `act: [1, 16]`, `h_out: [2, 1, 64]`) embeds the frozen input normalizer so deployment code passes raw observations directly.

---

## Sim2Sim & Sim2Real

### Sim2Sim (MuJoCo)

The MuJoCo evaluator (`sim_eval/play_go2_gui.py`) matches IsaacLab's `50 Hz` control rate, `Kp = 30.0 / Kd = 1.0`, `+2.0 kg` torso payload, analytical FTG+IK, and `4 × 52` wall-filtered foot height scans. Heightfield quantization sets `Z_MAX = H.max()` for exact physical-to-query height parity.

### Sim2Real (`deploy/`)

Partial C++ deployment code is provided in [`deploy/`](deploy/README.md) (`ONNXRuntime` + `Eigen3` + optional `ROS / unitree_sdk2`), covering:
- `50 Hz` Belief-GRU ONNX inference and `500 Hz` PD joint control (`deploy/config/policy.yaml`).
- `grid_map_msgs/GridMap` unpacking, `4 × 52` foot-ring elevation sampling, and `rel_h > 0.40 m` nearest-valid-point filtering.

Basic hardware deployment tests have been verified using a single forward-facing **Intel RealSense D435i** depth camera. Based on our hardware experience, **the most critical bottleneck for Sim2Real transfer is polishing the elevation map quality**; once the elevation map is clean and accurate, the policy transfers directly to hardware.

> **Note**: This repository only provides the locomotion inference/control side that consumes an elevation map. For real-time onboard elevation mapping (`grid_map_msgs/GridMap`), please set up your own perception pipeline such as [`elevation_mapping_cupy` (EMC)](https://github.com/leggedrobotics/elevation_mapping_cupy).
>
> **Hardware Safety Warning**: The deployment code directly commands low-level joint motors. For first-time hardware tests, always suspend the robot on a gantry/harness, keep an emergency stop (E-stop) within reach, and verify joint directions and PD gains before ground contact. Users assume full responsibility for hardware safety.

---

## References

- Miki, T., Lee, J., Hwangbo, J., Wellhausen, L., Koltun, V., & Hutter, M. (2022). *Learning robust perceptive locomotion for quadrupedal robots in the wild*. Science Robotics, 7(62), eabk2822.
- [IsaacLab](https://github.com/isaac-sim/IsaacLab) & [rsl_rl](https://github.com/leggedrobotics/rsl_rl)
- [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) & [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2)
- [mujoco_menagerie (`unitree_go2`)](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2)
- [elevation_mapping_cupy (EMC)](https://github.com/leggedrobotics/elevation_mapping_cupy)
