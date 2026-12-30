<div align="center">

# Unitree Go2 感知式运动控制强化学习框架

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg?style=flat-square" alt="License" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Isaac%20Lab-RSL--RL-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="Isaac Lab" />
  <img src="https://img.shields.io/badge/MuJoCo-3.x%20交互仿真-0EA5E9?style=flat-square" alt="MuJoCo 3.x" />
  <img src="https://img.shields.io/badge/ONNX-975%20KB%20GRU-10B981?style=flat-square&logo=onnx&logoColor=white" alt="ONNX 975 KB" />
  <img src="https://img.shields.io/badge/Robot-Unitree%20Go2%20Edu-F59E0B?style=flat-square" alt="Unitree Go2 Edu" />
</p>

<p>
  <b>简体中文</b> &nbsp;|&nbsp; <a href="README_EN.md">English</a>
</p>

</div>

基于 *Learning Robust Perceptive Locomotion for Quadrupedal Robots in the Wild*（Miki et al., *Science Robotics* 2022）在 **Unitree Go2 Edu（`+2 kg` 机载计算与感知负载）** 上实现的感知式四足运动控制训练与部署框架，包含 IsaacLab 两阶段训练、MuJoCo 仿真评测及部分 C++ 实机部署代码。

<p align="center">
  <img src="docs/assets/demo_high_stairs.gif" width="49%" />
  <img src="docs/assets/demo_boxes_turn.gif" width="49%" />
  <img src="docs/assets/demo_stairs14_updn.gif" width="49%" />
  <img src="docs/assets/demo_corridor_curb.gif" width="49%" />
</p>

---

## 微调

在论文基础框架上，结合 Unitree Go2 机身尺寸与实机测试反馈做了以下定制修改：

- **Go2 尺寸与物理参数适配**：按 Go2 腿长重新缩放 `4 × 52` 足端同心圆高程扫描半径（`{0.06, 0.12, 0.20, 0.30, 0.42} m`）与地形尺寸（`24 / 30 cm` 踏面、最高 `19 cm` 楼梯与 `22 cm` 离散箱子），接入 Go2 解析 IK、`Kp = 30.0 / Kd = 1.0`、`0–25 ms` 执行器延迟及 `-0.5 ~ +4.5 kg` 机身负载/质心随机化。
- **固定基频 + 有界相位偏移（替代单腿调频）**：将原版单腿频率调制改为固定 `1.6 Hz` 基频叠加有界相位偏移（`0.30 × a[0:4]`），防止四腿相位积分漂移散架并加快收敛；同时压低零速站立比例（`rel_standing_envs = 0.08`），在零速指令下以轻柔原地踏步换取实机零顿挫启停。
- **矢状面左右镜像对称**：对 `370` 维 Teacher 观测（含 `52` 点足端扫描环内的 `sin(θ)` 角度反射）与 `16` 维动作做精确左右镜像，结合数据增强与镜像损失，解决高楼梯上的单侧腿甩腿不对称问题。
- **奖励与高台阶微调**：
  - 增加 `hip_deviation_l2`（`-0.35`，仅约束髋关节外展）防止内八字塌腿且不限制爬梯屈膝；
  - 强化 `foot_slip`（`0.075`）并增加 `feet_stumble`（`-0.25`）减少打滑与踢台阶立面；
  - 抬高标称摆动抬脚高度（`lift_height = 0.16 m`）、放宽俯仰惩罚（`flat_orientation_l2 = -0.35`），并将地形聚焦至高台阶区间（`difficulty_range = (0.50, 1.0)`）。
- **异常高程点临近替换**：针对窄走廊与竖直墙面，将高于足端 `rel_h > 0.40 m` 的异常高程点替换为 `52` 点圆环内距离最近的合法采样点（MuJoCo 仿真与 C++ 实机推理保持完全一致）。

---

## 快速开始一：仿真

无需训练，直接使用仓库内预训练权重（`checkpoints/go2_perceptive_student.onnx`）在 MuJoCo 中交互运行：

```bash
pip install mujoco onnxruntime numpy pillow scipy

# 启动交互式 3D 仿真（默认加载 26 m × 26 m 真实综合园区 + 暗色控制面板）
python sim_eval/play_go2_gui.py

# 切换其他内置评测场景：miki_wild | playground | real_up | real_dn | stairs14 | boxes18 | flat
python sim_eval/play_go2_gui.py --scene real_up

# 无界面冒烟测试
python sim_eval/play_go2_gui.py --scene realistic_park --smoke-test
```

控制面板内置虚拟摇杆与 `WASD/QE` 速度控制、第三人称追尾相机、`T1–T7` 一键传送（中心广场 `4–18 cm` 乱箱子、`19.5+16 cm` 高台阶楼梯、二楼平台与 `13°` 无障碍缓坡、`14 cm` 标准楼梯、城市 `13 cm` 路缘石与 `0.80 m` 窄走廊、山坡/木桥/碎石、`μ=0.08` 冰面），以及实时 Sim2Real 调试开关（墙面异常点过滤、`4 × 52` 高度着色足端扫描点、感知噪声与 `0 / 2 / 4 kg` 负载切换）。

---

## 快速开始二：训练

在 IsaacLab Python 环境中以可编辑模式安装本框架：

```bash
pip install -e source/unitree_rl_lab
```

### 第一阶段：Teacher 策略训练（PPO + 左右镜像对称）

```bash
torchrun --nproc_per_node=4 scripts/rsl_rl/train.py \
    --task Go2-Perceptive-Teacher \
    --num_envs 4096 \
    --headless \
    --distributed
```

### 第二阶段：Student 策略蒸馏（Belief GRU + ONNX 导出）

```bash
python scripts/rsl_rl/train_student.py \
    --task Go2-Perceptive-Student \
    --teacher_checkpoint /path/to/teacher/model.pt \
    --num_envs 2048 \
    --max_iterations 400 \
    --headless
```

导出的 ONNX 模型（输入 `obs: [1, 317]`、`h_in: [2, 1, 64]` → 输出 `act: [1, 16]`、`h_out: [2, 1, 64]`）已内嵌冻结输入归一化层，部署端直接喂入原始观测即可。

---

## Sim2Sim 与 Sim2Real

### Sim2Sim（MuJoCo）

`sim_eval/play_go2_gui.py` 与 IsaacLab 保持 `50 Hz` 控制频率、`Kp = 30.0 / Kd = 1.0`、`+2.0 kg` 机身负载、解析 FTG+IK 及 `4 × 52` 异常点过滤采样一致，并对齐 `<hfield>` 量化上限以保证物理与查询零误差。

### Sim2Real（`deploy/`）

[`deploy/`](deploy/README.md) 目录提供精简版 C++ 实机推理与底层控制代码（`ONNXRuntime` + `Eigen3` + 可选 `ROS / unitree_sdk2`），包含：
- `50 Hz` Belief-GRU ONNX 推理与 `500 Hz` PD 关节控制（配置文件见 `deploy/config/policy.yaml`）；
- `grid_map_msgs/GridMap` 解包、`4 × 52` 足端圆环高程采样与 `rel_h > 0.40 m` 异常点临近替换。

已使用单台前向 **Intel RealSenseD435i** 深度相机完成基础实机部署测试。从实机调试经验来看，**Sim2Real 最核心的瓶颈在于打磨高程图的质量**；高程图足够干净准确时，策略可较为直接地迁移至真机。

> **注意**：本仓库仅提供接收高程图的运动控制部署代码，不包含建图端；实机高程图输入需自行搭建并发布 `grid_map_msgs/GridMap`，可参考 [`elevation_mapping_cupy` (EMC)](https://github.com/leggedrobotics/elevation_mapping_cupy)。
>
> **实机安全提示**：本仓库部署代码直接下发底层电机关节指令。首次上机测试请务必在吊装/保护绳下进行，先确认关节方向、PD 增益与急停开关工作正常再落地行走；使用者需自行承担实机测试的安全责任。

---

## 参考

- Miki, T., Lee, J., Hwangbo, J., Wellhausen, L., Koltun, V., & Hutter, M. (2022). *Learning robust perceptive locomotion for quadrupedal robots in the wild*. Science Robotics, 7(62), eabk2822.
- [IsaacLab](https://github.com/isaac-sim/IsaacLab) & [rsl_rl](https://github.com/leggedrobotics/rsl_rl)
- [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) & [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2)
- [mujoco_menagerie (`unitree_go2`)](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2)
- [elevation_mapping_cupy (EMC)](https://github.com/leggedrobotics/elevation_mapping_cupy)
