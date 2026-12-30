# C++ Sim2Real Deployment Skeleton (`deploy/`)

This directory provides the C++ inference and low-level control stack used on **Unitree Go2 Edu** (`ONNXRuntime` + `Eigen3`, with an optional `ROS + unitree_sdk2` real-robot controller):

- `include/wild_core.hpp`, `src/wild_core.cpp`: 50 Hz Belief-GRU ONNX inference, `4 × 52` concentric foot-ring elevation sampling, abnormal height nearest-neighbor filtering (`rel_h > 0.40 m`), and analytical FTG + IK.
- `src/test_wild_core.cpp`: Standalone C++ equivalence & latency test (no ROS or robot SDK required).
- `src/wild_real_cpp.cpp`: Real-robot `500 Hz` PD / `50 Hz` policy ROS node subscribing to a `grid_map_msgs/GridMap` elevation map and driving `unitree_sdk2`.
- `config/policy.yaml`, `config/robot.yaml`, `config/controller.yaml`: Go2 joint mapping, PD gains (`Kp=30.0, Kd=1.0`), velocity limits, DDS transport, and safety thresholds.

> **Elevation Map Input**: This repository only provides the locomotion inference/control side. You need to supply the real-time robot-centric elevation map (`grid_map_msgs/GridMap`) externally—we recommend [`elevation_mapping_cupy` (EMC)](https://github.com/leggedrobotics/elevation_mapping_cupy).
>
> **Hardware Safety Warning**: `wild_real_cpp` directly drives low-level joint motors. Always run first-time tests with the robot suspended on a gantry/harness, keep an emergency stop (E-stop) ready, and verify joint directions and PD gains (`Kp=30.0, Kd=1.0`) before letting the robot touch the ground. Users assume full responsibility for hardware safety.

## Build

```bash
cd deploy
cmake -B build -DORT_ROOT=/path/to/onnxruntime
cmake --build build -j
```

- Always builds `test_wild_core` (standalone).
- Automatically builds `wild_real_cpp` when `unitree_sdk2`, `yaml-cpp`, and ROS are detected.

## Run

Point `--policy` to `../checkpoints/go2_perceptive_student.onnx` and `--config-dir` to `config`:

```bash
./build/wild_real_cpp \
  --policy ../checkpoints/go2_perceptive_student.onnx \
  --config-dir config \
  --interface eth0
```
