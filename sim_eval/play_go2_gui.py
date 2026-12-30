#!/usr/bin/env python3
"""Interactive MuJoCo GUI Teleop Simulator for Unitree Go2 Go2 Perceptive Student ONNX.

Controls (click inside the MuJoCo 3D window first):
  W / S (or Up / Down)   : Forward / Backward speed (vx +/- 0.10 m/s)
  A / D                  : Strafe Left / Right (vy +/- 0.10 m/s)
  Q / E (or Left / Right): Turn Left / Right (wz +/- 0.20 rad/s)
  X (or Backspace)       : Stop (vx = vy = wz = 0, test always_step quiet stand!)
  R                      : Reset Go2 to start pose & zero GRU hidden state
  V                      : Toggle 4x52 foot height-scan point visualization
  N                      : Toggle height-scan noise (clean <-> nominal)
  Mouse drag / scroll    : Rotate / pan / zoom camera (auto-tracks Go2!)
"""

from __future__ import annotations

import argparse
import math
import os
import time
from collections import deque

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "go2_assets")
DEFAULT_ONNX = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "checkpoints",
        "go2_perceptive_student.onnx",
    )
)

# Exact Go2 joint & kinematics constants (bit-for-bit parity with training & C++ deploy)
SDK_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]
# IsaacLab BFS order -> Unitree SDK order
POLICY_TO_SDK = np.array([3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8], dtype=np.int32)
# Policy leg order [FL, FR, RL, RR] -> SDK start index
LEG_TO_SDK = [3, 0, 9, 6]
DEFAULT_POLICY = np.array(
    [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5], dtype=np.float64
)
HIP_Y = 0.0955
HIP_SIDES = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
L1 = 0.213
L2 = 0.213
FOOT_BODY_NAMES = ["FL_calf", "FR_calf", "RL_calf", "RR_calf"]

RING_OFFSETS = np.array(
    [
        (r * math.cos(2.0 * math.pi * k / n), r * math.sin(2.0 * math.pi * k / n))
        for n, r in ((6, 0.06), (8, 0.12), (10, 0.20), (12, 0.30), (16, 0.42))
        for k in range(n)
    ],
    dtype=np.float64,
)  # (52, 2)
# Precomputed pairwise squared distances among the 52 ring points for fast wall-filter replacement
RING_DIST2 = np.sum((RING_OFFSETS[:, None, :] - RING_OFFSETS[None, :, :]) ** 2, axis=-1)


def rot_body_to_world(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_wxyz
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def yaw_from_quat(quat_wxyz: np.ndarray) -> float:
    w, x, y, z = quat_wxyz
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def go2_ik_np(foot_pos_hip: np.ndarray) -> np.ndarray:
    """Exact Go2 analytical IK: (4, 3) [FL, FR, RL, RR] -> (12,) SDK joint targets."""
    q_sdk = np.zeros(12, dtype=np.float64)
    for li in range(4):
        x, y, z = foot_pos_hip[li]
        side = HIP_SIDES[li]
        yz2 = max(y * y + z * z, HIP_Y * HIP_Y + 1e-6)
        l_yz = math.sqrt(yz2 - HIP_Y * HIP_Y)
        q_hip = math.atan2(y, -z) - math.atan2(side * HIP_Y, l_yz)
        r2 = x * x + l_yz * l_yz
        cos_k = np.clip((r2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2), -1.0, 1.0)
        q_calf = -math.acos(cos_k)
        q_thigh = math.atan2(-x, l_yz) - math.atan2(L2 * math.sin(q_calf), L1 + L2 * math.cos(q_calf))
        si = LEG_TO_SDK[li]
        q_sdk[si : si + 3] = [q_hip, q_thigh, q_calf]
    return q_sdk


class FastWorldHeightMap:
    """Exact vectorized height query over all static world boxes + optional <hfield> in any MuJoCo scene."""

    def __init__(
        self,
        m: mujoco.MjModel,
        d: mujoco.MjData,
        hfield_grid: np.ndarray | None = None,
        hfield_half_extent: float = 12.0,
    ):
        self.hf_grid = hfield_grid
        self.hf_R = float(hfield_half_extent)
        self.hf_N = int(hfield_grid.shape[0]) if hfield_grid is not None else 0

        boxes = []
        for gi in range(m.ngeom):
            if m.geom_bodyid[gi] != 0:
                continue
            if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_BOX:
                pos = d.geom_xpos[gi]
                sx, sy, sz = m.geom_size[gi]
                boxes.append((pos[0] - sx, pos[0] + sx, pos[1] - sy, pos[1] + sy, pos[2] + sz))
        if boxes:
            arr = np.array(boxes, dtype=np.float64)
            self.xmin = arr[:, 0]
            self.xmax = arr[:, 1]
            self.ymin = arr[:, 2]
            self.ymax = arr[:, 3]
            self.ztop = arr[:, 4]
        else:
            self.xmin = np.zeros(0)
            self.xmax = np.zeros(0)
            self.ymin = np.zeros(0)
            self.ymax = np.zeros(0)
            self.ztop = np.zeros(0)

    def _query_hfield(self, wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        N = self.hf_N
        R = self.hf_R
        fx = np.clip((wx + R) / (2.0 * R) * (N - 1), 0.0, N - 1.00001)
        fy = np.clip((wy + R) / (2.0 * R) * (N - 1), 0.0, N - 1.00001)
        ix = fx.astype(np.int32)
        iy = fy.astype(np.int32)
        dx = fx - ix
        dy = fy - iy
        H = self.hf_grid
        return (
            (1.0 - dx) * (1.0 - dy) * H[iy, ix]
            + dx * (1.0 - dy) * H[iy, ix + 1]
            + (1.0 - dx) * dy * H[iy + 1, ix]
            + dx * dy * H[iy + 1, ix + 1]
        )

    def query_batch(self, wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        """Vectorized height query for arrays wx, wy of shape (M,) -> (M,)."""
        h = self._query_hfield(wx, wy) if self.hf_grid is not None else np.zeros_like(wx, dtype=np.float64)
        if len(self.xmin) == 0:
            return h
        # (M, B)
        inside = (
            (wx[:, None] >= self.xmin[None, :])
            & (wx[:, None] <= self.xmax[None, :])
            & (wy[:, None] >= self.ymin[None, :])
            & (wy[:, None] <= self.ymax[None, :])
        )
        z_cand = np.where(inside, self.ztop[None, :], -1e6)
        return np.maximum(h, np.max(z_cand, axis=1))


def make_playground_xml(out_xml: str) -> str:
    """Generate a combined interactive playground with flat center, 14cm stairs, 19.5+16cm stairs, and 0-15cm boxes."""
    geoms = []
    # 1. +X direction: 14cm x 30cm up & down stairs (starting at x=1.6, y in [-1.5, 1.5])
    for k in range(8):
        h = (k + 1) * 0.14
        xc = 1.6 + (k + 0.5) * 0.30
        rgba = "0.84 0.86 0.90 1" if k % 2 == 0 else "0.34 0.46 0.60 1"
        geoms.append(f'    <geom name="s14_u{k}" type="box" pos="{xc:.3f} 0 {h/2:.4f}" size="0.15 1.4 {h/2:.4f}" rgba="{rgba}" friction="1.0 0.005 0.0001"/>')
    h_top14 = 8 * 0.14
    geoms.append(f'    <geom name="s14_top" type="box" pos="{1.6 + 8*0.30 + 0.75:.3f} 0 {h_top14/2:.4f}" size="0.75 1.4 {h_top14/2:.4f}" rgba="0.58 0.64 0.56 1" friction="1.0 0.005 0.0001"/>')
    for k in range(8):
        h = (7 - k) * 0.14
        if h <= 0.001:
            continue
        xc = 1.6 + 8 * 0.30 + 1.50 + (k + 0.5) * 0.30
        rgba = "0.84 0.86 0.90 1" if k % 2 == 0 else "0.34 0.46 0.60 1"
        geoms.append(f'    <geom name="s14_d{k}" type="box" pos="{xc:.3f} 0 {h/2:.4f}" size="0.15 1.4 {h/2:.4f}" rgba="{rgba}" friction="1.0 0.005 0.0001"/>')

    # 2. +Y direction: Real building stairs (19.5cm + 8x16cm, 32.2cm tread, rotated along +Y starting at y=2.2)
    for k in range(9):
        h = 0.195 + 0.16 * k
        yc = 2.2 + (k + 0.5) * 0.322
        rgba = "0.90 0.82 0.74 1" if k % 2 == 0 else "0.62 0.46 0.34 1"
        geoms.append(f'    <geom name="sr_{k}" type="box" pos="0 {yc:.3f} {h/2:.4f}" size="1.4 0.161 {h/2:.4f}" rgba="{rgba}" friction="1.0 0.005 0.0001"/>')
    h_topr = 0.195 + 0.16 * 8
    geoms.append(f'    <geom name="sr_top" type="box" pos="0 {2.2 + 9*0.322 + 0.9:.3f} {h_topr/2:.4f}" size="1.4 0.9 {h_topr/2:.4f}" rgba="0.58 0.64 0.56 1" friction="1.0 0.005 0.0001"/>')

    # 3. -Y direction: Cluttered random boxes (0-15 cm, starting at y=-2.0)
    rng = np.random.default_rng(42)
    grid = 0.38
    for ix in range(9):
        for iy in range(8):
            h = float(rng.uniform(0.02, 0.15))
            xc = (ix - 4) * grid
            yc = -2.0 - (iy + 0.5) * grid
            sh = 0.42 + 0.35 * (h / 0.15)
            geoms.append(f'    <geom name="bx_{ix}_{iy}" type="box" pos="{xc:.3f} {yc:.3f} {h/2:.4f}" size="{grid/2:.3f} {grid/2:.3f} {h/2:.4f}" rgba="{sh:.2f} {sh:.2f} {sh+0.05:.2f} 1" friction="1.0 0.005 0.0001"/>')

    # 4. -X direction: Single 12 cm & 16 cm test boxes on flat floor
    geoms.append('    <geom name="box12" type="box" pos="-2.0 0.6 0.06" size="0.45 0.45 0.06" rgba="0.35 0.65 0.45 1" friction="1.0 0.005 0.0001"/>')
    geoms.append('    <geom name="box16" type="box" pos="-2.0 -0.6 0.08" size="0.45 0.45 0.08" rgba="0.75 0.45 0.35 1" friction="1.0 0.005 0.0001"/>')

    xml = f"""<mujoco model="go2_playground">
  <include file="go2.xml"/>
  <statistic center="0 0 0.3" extent="2.5"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="130" elevation="-22"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.22 0.30 0.38" rgb2="0.14 0.20 0.28" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.15"/>
  </asset>
  <worldbody>
    <light pos="0 0 5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" friction="1.0 0.005 0.0001"/>
{chr(10).join(geoms)}
  </worldbody>
</mujoco>
"""
    with open(out_xml, "w") as f:
        f.write(xml)
    return out_xml


def find_foot_positions(m: mujoco.MjModel, d: mujoco.MjData, foot_geom_ids: list[int], calf_body_ids: list[int]) -> np.ndarray:
    pts = np.zeros((4, 3), dtype=np.float64)
    for i in range(4):
        gid = foot_geom_ids[i]
        if gid >= 0:
            pts[i] = d.geom_xpos[gid]
        else:
            bid = calf_body_ids[i]
            pts[i] = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ np.array([0.0, 0.0, -0.213])
    return pts


def main():
    parser = argparse.ArgumentParser(description="Interactive MuJoCo GUI Teleop for Go2 Perceptive Student")
    parser.add_argument(
        "--scene",
        default="realistic_park",
        choices=["realistic_park", "miki_wild", "playground", "real_up", "real_dn", "stairs14", "boxes18", "flat"],
        help="Terrain scene to load (default: realistic_park)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for procedural terrain (default: 42)")
    parser.add_argument("--model", default=DEFAULT_ONNX, help="Path to Student ONNX model")
    parser.add_argument("--payload", type=float, default=2.0, help="Extra torso payload in kg (default: 2.0)")
    parser.add_argument("--lift-height", type=float, default=0.16, help="FTG lift height in meters (default: 0.16)")
    parser.add_argument("--smoke-test", action="store_true", help="Run 50 headless steps to verify and exit")
    args = parser.parse_args()

    hf_grid = None
    hf_R = 12.0
    teleports = [("T1 Origin (0, 0)", 0.0, 0.0, 0.0, 0.0)]
    if args.scene == "realistic_park":
        from realistic_arena_gen import TELEPORT_PRESETS, build_realistic_park_scene
        xml_path, hf_grid, hf_R, _ = build_realistic_park_scene(ASSETS_DIR, seed=args.seed)
        teleports = TELEPORT_PRESETS
    elif args.scene == "miki_wild":
        from miki_terrain_gen import build_miki_wild_scene
        xml_path, hf_grid, hf_R, _ = build_miki_wild_scene(ASSETS_DIR, seed=args.seed)
    else:
        scene_map = {
            "playground": make_playground_xml(os.path.join(ASSETS_DIR, "scene_playground.xml")),
            "real_up": os.path.join(ASSETS_DIR, "scene_hs_real_19.5cm_10x16cm.xml"),
            "real_dn": os.path.join(ASSETS_DIR, "scene_hs_down_real.xml"),
            "stairs14": os.path.join(ASSETS_DIR, "scene_sym_14x30.xml"),
            "boxes18": os.path.join(ASSETS_DIR, "scene_sym_boxes18.xml"),
            "flat": os.path.join(ASSETS_DIR, "scene_eval_flat.xml"),
        }
        xml_path = scene_map[args.scene]
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    m.opt.timestep = 0.005

    # Track base body mass for live payload switching (0 / 2 / 4 kg)
    base_bid = -1
    base_mass_nom = 0.0
    for bname in ("base_link", "base", "trunk"):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0:
            base_bid = bid
            base_mass_nom = float(m.body_mass[bid])
            m.body_mass[bid] = base_mass_nom + args.payload
            break

    qadr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in SDK_NAMES])
    dadr = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in SDK_NAMES])
    sdk_def = np.zeros(12, dtype=np.float64)
    sdk_def[POLICY_TO_SDK] = DEFAULT_POLICY

    foot_geom_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("FL", "FR", "RL", "RR")]
    calf_body_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in FOOT_BODY_NAMES]

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]

    # Shared teleop & debug state
    init_gz = 1.795 if args.scene == "real_dn" else 0.0
    state = {
        "vx": 0.0,
        "vy": 0.0,
        "wz": 0.0,
        "max_vx": 0.60,
        "max_vy": 0.35,
        "max_wz": 0.90,
        "reset": False,
        "teleport": None,  # (x, y, gz, yaw_deg)
        "cur_spawn": (0.0, 0.0, init_gz, 0.0),
        "show_scan": True,
        "wall_filter": True,
        "noise_level": 0,  # 0=Clean, 1=Nominal(1.5cm), 2=Heavy(3.0cm)
        "payload_kg": float(args.payload),
        "cam_mode": 0,  # 0=Chase(3rd-person), 1=Follow(pos-only), 2=Free
    }
    trot_offsets = np.array([0.0, math.pi, math.pi, 0.0], dtype=np.float64)

    def reset_sim(spawn_pose: tuple[float, float, float, float] | None = None):
        sx, sy, sgz, syaw_deg = spawn_pose if spawn_pose is not None else state["cur_spawn"]
        syaw = math.radians(syaw_deg)
        mujoco.mj_resetData(m, d)
        d.qpos[0:3] = [sx, sy, sgz + 0.34]
        d.qpos[3:7] = [math.cos(0.5 * syaw), 0.0, 0.0, math.sin(0.5 * syaw)]
        d.qpos[qadr] = sdk_def
        mujoco.mj_forward(m, d)

    reset_sim()
    hmap = FastWorldHeightMap(m, d, hfield_grid=hf_grid, hfield_half_extent=hf_R)

    h_state = np.zeros((2, 1, 64), dtype=np.float32)
    last_a = np.zeros(16, dtype=np.float64)
    q_hist = deque([np.zeros(12)] * 3, maxlen=3)
    dq_hist = deque([np.zeros(12)] * 2, maxlen=2)
    a_hist = deque([np.zeros(16)] * 2, maxlen=2)
    base_phase = 0.0
    ftg_phi = trot_offsets.copy()
    rng = np.random.default_rng(0)

    def reset_policy():
        nonlocal h_state, last_a, base_phase, ftg_phi
        h_state = np.zeros((2, 1, 64), dtype=np.float32)
        last_a = np.zeros(16, dtype=np.float64)
        q_hist.clear(); dq_hist.clear(); a_hist.clear()
        for _ in range(3): q_hist.append(np.zeros(12))
        for _ in range(2): dq_hist.append(np.zeros(12)); a_hist.append(np.zeros(16))
        base_phase = 0.0
        ftg_phi = trot_offsets.copy()

    def step_once(step_idx: int):
        nonlocal h_state, last_a, base_phase, ftg_phi
        quat = d.qpos[3:7].copy()
        R = rot_body_to_world(quat)
        g_b = R.T @ np.array([0.0, 0.0, -1.0])
        gyro = d.qvel[3:6].copy()

        q_pol = d.qpos[qadr][POLICY_TO_SDK]
        dq_pol = d.qvel[dadr][POLICY_TO_SDK]
        q_rel = q_pol - DEFAULT_POLICY
        dq_s = dq_pol * 0.05
        if step_idx == 0:
            q_hist.clear(); dq_hist.clear(); a_hist.clear()
            for _ in range(3): q_hist.append(q_rel.copy())
            for _ in range(2): dq_hist.append(dq_s.copy()); a_hist.append(np.zeros(16))
        else:
            q_hist.append(q_rel.copy())
            dq_hist.append(dq_s.copy())
            a_hist.append(last_a.copy())

        foot_pos = find_foot_positions(m, d, foot_geom_ids, calf_body_ids)
        yaw = yaw_from_quat(quat)
        cy, sy = math.cos(yaw), math.sin(yaw)
        rot_ox = cy * RING_OFFSETS[:, 0] - sy * RING_OFFSETS[:, 1]
        rot_oy = sy * RING_OFFSETS[:, 0] + cy * RING_OFFSETS[:, 1]

        scans = np.zeros((4, 52), dtype=np.float64)
        scan_pts_w = np.zeros((4, 52, 3), dtype=np.float64)
        scan_cls = np.zeros((4, 52), dtype=np.int8)  # 0=flat(green), 1=step(amber), 2=wall-filtered(red)
        noise_stds = (0.0, 0.015, 0.030)
        n_std = noise_stds[state["noise_level"]]
        for fi in range(4):
            fx, fy, fz = foot_pos[fi]
            wx = fx + rot_ox
            wy = fy + rot_oy
            hz = hmap.query_batch(wx, wy)
            rel_h = hz - fz
            wall_mask = rel_h > 0.40
            if state["wall_filter"] and np.any(wall_mask) and not np.all(wall_mask):
                valid_idx = np.where(~wall_mask)[0]
                for wi in np.where(wall_mask)[0]:
                    nearest = valid_idx[int(np.argmin(RING_DIST2[wi, valid_idx]))]
                    rel_h[wi] = rel_h[nearest]
                    hz[wi] = hz[nearest]
            cls = np.where(wall_mask, 2, np.where(np.abs(rel_h) >= 0.04, 1, 0)).astype(np.int8)
            if n_std > 0.0:
                rel_h = rel_h + rng.normal(0.0, n_std, size=52)
            scans[fi] = np.clip(rel_h, -0.5, 0.5)
            scan_pts_w[fi, :, 0] = wx
            scan_pts_w[fi, :, 1] = wy
            scan_pts_w[fi, :, 2] = hz + 0.008
            scan_cls[fi] = cls

        obs = np.concatenate([
            [state["vx"], state["vy"], state["wz"]],
            g_b,
            gyro * 0.2,
            np.concatenate(q_hist),
            np.concatenate(dq_hist),
            np.concatenate(a_hist),
            np.sin(ftg_phi),
            np.cos(ftg_phi),
            scans.reshape(-1),
        ]).astype(np.float32)

        raw_a, h_state = sess.run(out_names, {in_names[0]: obs[None, :], in_names[1]: h_state})
        last_a = np.clip(raw_a[0].astype(np.float64), -4.0, 4.0)

        base_phase = (base_phase + 2.0 * math.pi * 0.02 * 1.6) % (2.0 * math.pi)
        ftg_phi = (base_phase + trot_offsets + 0.30 * last_a[0:4]) % (2.0 * math.pi)
        in_sw = (ftg_phi < math.pi).astype(np.float64)
        t_sw = np.clip(ftg_phi / math.pi, 0.0, 1.0)
        lift = args.lift_height * (16.0 * (t_sw ** 2) * ((1.0 - t_sw) ** 2)) * in_sw
        q_ftg = go2_ik_np(np.stack([np.zeros(4), HIP_SIDES * HIP_Y, np.full(4, -0.31) + lift], axis=-1))

        dq_leg = 0.25 * last_a[4:16].reshape(4, 3)
        dq_sdk = np.zeros(12, dtype=np.float64)
        for li, si in enumerate(LEG_TO_SDK):
            dq_sdk[si : si + 3] = dq_leg[li]
        q_des = q_ftg + dq_sdk

        max_tau = 0.0
        for _ in range(4):
            tau = np.clip(30.0 * (q_des - d.qpos[qadr]) - 1.0 * d.qvel[dadr], -35.0, 35.0)
            max_tau = max(max_tau, float(np.max(np.abs(tau))))
            d.ctrl[:] = tau
            mujoco.mj_step(m, d)

        return scan_pts_w, scan_cls, max_tau

    if args.smoke_test:
        state["vx"] = 0.50
        for s in range(50):
            _, _, tau = step_once(s)
        print(f"SMOKE TEST PASS! scene={args.scene} x={d.qpos[0]:.2f}m z={d.qpos[2]:.2f}m tau={tau:.1f}Nm")
        return

    # Modern Dark-Theme Tkinter Telemetry & Teleop Dashboard (zero MuJoCo key conflicts!)
    import threading
    import tkinter as tk

    teleop_info = {
        "pos": (0.0, 0.0, 0.34),
        "v_act": (0.0, 0.0, 0.0),
        "rp_deg": (0.0, 0.0),
        "tau": 0.0,
        "running": True,
    }
    pressed_keys: set[str] = set()
    hold_mode = [True]
    joy_active = [False]

    def run_teleop_pad():
        BG = "#0f172a"
        CARD = "#1e293b"
        BORDER = "#334155"
        FG = "#f8fafc"
        MUTED = "#94a3b8"
        ACCENT = "#38bdf8"

        F_HDR = ("Helvetica", 14, "bold")
        F_SEC = ("Helvetica", 12, "bold")
        F_TXT = ("Helvetica", 11)
        F_BTN = ("Helvetica", 11, "bold")
        F_MONO = ("Courier", 11, "bold")
        F_HINT = ("Helvetica", 10)

        root = tk.Tk()
        root.title("Unitree Go2 Perceptive Locomotion Control")
        root.configure(bg=BG)
        root.attributes("-topmost", True)
        root.geometry("580x940+20+20")
        root.resizable(False, False)

        # Header
        hdr = tk.Frame(root, bg=CARD, highlightbackground="#0ea5e9", highlightthickness=2, padx=14, pady=10)
        hdr.pack(fill="x", padx=12, pady=(12, 8))
        tk.Label(hdr, text="Go2 Perceptive Locomotion", bg=CARD, fg=FG, font=F_HDR).pack(side="left")
        tk.Label(hdr, text="[LIVE] 50 Hz ONNX", bg="#064e3b", fg="#34d399", font=F_BTN, padx=10, pady=3).pack(side="right")

        # Card 1: Telemetry HUD with colored progress bars
        c_tel = tk.Frame(root, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=10)
        c_tel.pack(fill="x", padx=12, pady=6)
        tk.Label(c_tel, text="TELEMETRY", bg=CARD, fg=ACCENT, font=F_SEC, anchor="w").pack(fill="x")

        tel_canvas = tk.Canvas(c_tel, width=528, height=118, bg=CARD, highlightthickness=0)
        tel_canvas.pack(pady=(6, 0))
        tel_rows = [
            ("Vel vx / vy", "#10b981"),
            ("Yaw rate wz", "#38bdf8"),
            ("R / P / z", "#a78bfa"),
            ("Peak Torque", "#f59e0b"),
        ]
        tel_val_ids = []
        tel_bar_ids = []
        for idx, (label, col) in enumerate(tel_rows):
            yy = 16 + idx * 28
            tel_canvas.create_text(2, yy, text=label, anchor="w", fill=MUTED, font=F_TXT)
            vid = tel_canvas.create_text(118, yy, text="--", anchor="w", fill=FG, font=F_MONO)
            tel_canvas.create_rectangle(398, yy - 7, 524, yy + 7, fill=BG, outline=BORDER)
            bid = tel_canvas.create_rectangle(398, yy - 7, 404, yy + 7, fill=col, outline=col)
            tel_val_ids.append(vid)
            tel_bar_ids.append(bid)

        # Card 2: Virtual Joystick + Speed Sliders
        c_drv = tk.Frame(root, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=10)
        c_drv.pack(fill="x", padx=12, pady=6)
        tk.Label(c_drv, text="DRIVE CONTROL  (WASD/QE or Drag Joystick)", bg=CARD, fg=ACCENT, font=F_SEC, anchor="w").pack(fill="x")

        drv_body = tk.Frame(c_drv, bg=CARD)
        drv_body.pack(fill="x", pady=(8, 2))

        # Left: 2D Virtual Joystick Canvas (176x176)
        JS = 176
        JR = 68
        JC = JS // 2
        jcan = tk.Canvas(drv_body, width=JS, height=JS, bg=BG, highlightbackground="#475569", highlightthickness=2)
        jcan.pack(side="left", padx=(0, 14))
        jcan.create_line(JC, 12, JC, JS - 12, fill=BORDER)
        jcan.create_line(12, JC, JS - 12, JC, fill=BORDER)
        jcan.create_oval(JC - JR, JC - JR, JC + JR, JC + JR, outline=BORDER, width=2)
        jcan.create_text(JC, 12, text="+vx", fill="#94a3b8", font=F_HINT)
        jcan.create_text(JC, JS - 12, text="-vx", fill="#94a3b8", font=F_HINT)
        jcan.create_text(18, JC - 12, text="+vy", fill="#94a3b8", font=F_HINT)
        jcan.create_text(JS - 18, JC - 12, text="-vy", fill="#94a3b8", font=F_HINT)
        j_line = jcan.create_line(JC, JC, JC, JC, fill="#10b981", width=4)
        j_knob = jcan.create_oval(JC - 15, JC - 15, JC + 15, JC + 15, fill="#10b981", outline="#d1fae5", width=2)

        def set_joy_visual(vx: float, vy: float):
            nx = np.clip(vx / max(state["max_vx"], 0.1), -1.0, 1.0)
            ny = np.clip(vy / max(state["max_vy"], 0.1), -1.0, 1.0)
            kx = JC - ny * JR
            ky = JC - nx * JR
            jcan.coords(j_line, JC, JC, kx, ky)
            jcan.coords(j_knob, kx - 15, ky - 15, kx + 15, ky + 15)

        def on_joy_drag(ev):
            joy_active[0] = True
            dx = ev.x - JC
            dy = ev.y - JC
            dist = math.hypot(dx, dy)
            if dist > JR:
                dx *= JR / dist
                dy *= JR / dist
            vx = round((-dy / JR) * state["max_vx"], 2)
            vy = round((-dx / JR) * state["max_vy"], 2)
            state["vx"], state["vy"] = vx, vy
            set_joy_visual(vx, vy)

        def on_joy_release(_ev):
            joy_active[0] = False
            if hold_mode[0]:
                state["vx"] = 0.0
                state["vy"] = 0.0
                set_joy_visual(0.0, 0.0)

        jcan.bind("<Button-1>", on_joy_drag)
        jcan.bind("<B1-Motion>", on_joy_drag)
        jcan.bind("<ButtonRelease-1>", on_joy_release)

        # Right: vx / vy / wz limit sliders + Hold/Cruise + Stop
        r_col = tk.Frame(drv_body, bg=CARD)
        r_col.pack(side="left", fill="both", expand=True)

        def add_slider(parent, title, lo, hi, init, key, color):
            row = tk.Frame(parent, bg=CARD)
            row.pack(fill="x", pady=3)
            lbl = tk.Label(row, text=f"{title}: {init:.2f}", bg=CARD, fg=FG, font=F_TXT, width=13, anchor="w")
            lbl.pack(side="left")
            var = tk.DoubleVar(value=init)
            def _cb(val):
                v = float(val)
                state[key] = v
                lbl.config(text=f"{title}: {v:.2f}")
            sc = tk.Scale(
                row, from_=lo, to=hi, resolution=0.05, orient="horizontal",
                variable=var, command=_cb, showvalue=False, length=160, width=18,
                bg=CARD, fg=FG, troughcolor=BG, activebackground=color, highlightthickness=0, bd=0,
            )
            sc.pack(side="right", fill="x", expand=True)

        add_slider(r_col, "Max vx", 0.20, 0.85, 0.60, "max_vx", "#10b981")
        add_slider(r_col, "Max vy", 0.15, 0.40, 0.35, "max_vy", "#38bdf8")
        add_slider(r_col, "Max wz", 0.30, 1.10, 0.90, "max_wz", "#a78bfa")

        def do_stop():
            pressed_keys.clear()
            state["vx"] = state["vy"] = state["wz"] = 0.0
            set_joy_visual(0.0, 0.0)

        def toggle_mode():
            hold_mode[0] = not hold_mode[0]
            do_stop()
            btn_mode.config(
                text="Mode: HOLD" if hold_mode[0] else "Mode: CRUISE",
                bg="#065f46" if hold_mode[0] else "#1d4ed8",
            )

        btn_row = tk.Frame(r_col, bg=CARD)
        btn_row.pack(fill="x", pady=(12, 0))
        btn_mode = tk.Button(btn_row, text="Mode: HOLD", command=toggle_mode, bg="#065f46", fg=FG,
                             activebackground="#047857", activeforeground=FG, font=F_BTN, relief="flat", padx=8, pady=6)
        btn_mode.pack(side="left", fill="x", expand=True, padx=(0, 6))
        tk.Button(btn_row, text="STOP [Space]", command=do_stop, bg="#991b1b", fg=FG,
                  activebackground="#b91c1c", activeforeground=FG, font=F_BTN, relief="flat", padx=10, pady=6).pack(side="right")

        # Card 3: One-Click Teleport (T1-T7 + Reset)
        c_tp = tk.Frame(root, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=10)
        c_tp.pack(fill="x", padx=12, pady=6)
        tk.Label(c_tp, text="TELEPORT ZONES", bg=CARD, fg=ACCENT, font=F_SEC, anchor="w").pack(fill="x")
        tp_grid = tk.Frame(c_tp, bg=CARD)
        tp_grid.pack(fill="x", pady=(6, 0))

        tp_btns = []
        def do_teleport(idx: int, pose: tuple[float, float, float, float]):
            do_stop()
            state["cur_spawn"] = pose
            state["teleport"] = pose
            for bi, b in enumerate(tp_btns):
                b.config(bg="#0369a1" if bi == idx else BG)

        def do_reset():
            do_stop()
            state["reset"] = True

        for idx, (label, tx, ty, tgz, tyaw) in enumerate(teleports):
            pose = (tx, ty, tgz, tyaw)
            b = tk.Button(
                tp_grid, text=label, font=F_TXT,
                bg="#0369a1" if idx == 0 else BG, fg=FG,
                activebackground="#0284c7", activeforeground=FG, relief="flat", pady=5,
                command=lambda i=idx, p=pose: do_teleport(i, p),
            )
            b.grid(row=idx // 2, column=idx % 2, padx=4, pady=3, sticky="ew")
            tp_btns.append(b)
        b_rst = tk.Button(
            tp_grid, text="Reset Here [R]", font=F_BTN,
            bg="#334155", fg=FG, activebackground="#475569", activeforeground=FG, relief="flat", pady=5,
            command=do_reset,
        )
        r_idx = len(teleports)
        b_rst.grid(row=r_idx // 2, column=r_idx % 2, padx=4, pady=3, sticky="ew")
        tp_grid.columnconfigure(0, weight=1)
        tp_grid.columnconfigure(1, weight=1)

        # Card 4: Sim2Real Ablation & Debug Toggles
        c_dbg = tk.Frame(root, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=10)
        c_dbg.pack(fill="x", padx=12, pady=6)
        tk.Label(c_dbg, text="SIM2REAL DEBUG & CAMERA", bg=CARD, fg=ACCENT, font=F_SEC, anchor="w").pack(fill="x")

        def make_toggle_row(parent, label_text, init_text, init_bg, cmd):
            row = tk.Frame(parent, bg=CARD)
            row.pack(fill="x", pady=3)
            tk.Label(row, text=label_text, bg=CARD, fg="#cbd5e1", font=F_TXT, anchor="w").pack(side="left")
            btn = tk.Button(row, text=init_text, command=cmd, bg=init_bg, fg=FG,
                            activebackground=init_bg, activeforeground=FG, font=F_BTN,
                            relief="flat", width=22, pady=4)
            btn.pack(side="right")
            return btn

        def toggle_wall():
            state["wall_filter"] = not state["wall_filter"]
            btn_wall.config(
                text="ON (Corridor Safe)" if state["wall_filter"] else "OFF (Raw Scan)",
                bg="#065f46" if state["wall_filter"] else "#7f1d1d",
            )

        def toggle_scan():
            state["show_scan"] = not state["show_scan"]
            btn_scan.config(
                text="ON (Height Color)" if state["show_scan"] else "OFF (Hidden)",
                bg="#065f46" if state["show_scan"] else "#334155",
            )

        noise_labels = ["Clean (0.0 cm)", "Nominal (1.5 cm)", "Heavy (3.0 cm)"]
        def cycle_noise():
            state["noise_level"] = (state["noise_level"] + 1) % 3
            btn_noise.config(text=noise_labels[state["noise_level"]])

        payload_opts = [0.0, 2.0, 4.0]
        def cycle_payload():
            cur = state["payload_kg"]
            nxt = payload_opts[(payload_opts.index(min(payload_opts, key=lambda v: abs(v - cur))) + 1) % 3]
            state["payload_kg"] = nxt
            if base_bid >= 0:
                m.body_mass[base_bid] = base_mass_nom + nxt
            btn_pay.config(text=f"+{nxt:.1f} kg")

        cam_labels = ["Chase (3rd-Person)", "Follow (Pos Only)", "Free Camera"]
        cam_colors = ["#0369a1", "#334155", "#475569"]
        def cycle_cam():
            state["cam_mode"] = (state["cam_mode"] + 1) % 3
            cm = state["cam_mode"]
            btn_cam.config(text=cam_labels[cm], bg=cam_colors[cm])

        btn_wall = make_toggle_row(c_dbg, "Wall Filter (>0.40m)", "ON (Corridor Safe)", "#065f46", toggle_wall)
        btn_scan = make_toggle_row(c_dbg, "4x52 Foot Scan Pts", "ON (Height Color)", "#065f46", toggle_scan)
        btn_noise = make_toggle_row(c_dbg, "Heightmap Noise", noise_labels[0], "#1e3a8a", cycle_noise)
        btn_pay = make_toggle_row(c_dbg, "Torso Payload", f"+{state['payload_kg']:.1f} kg", "#581c87", cycle_payload)
        btn_cam = make_toggle_row(c_dbg, "Camera Mode", cam_labels[0], cam_colors[0], cycle_cam)

        tk.Label(
            root,
            text="Keys: W/S or Up/Down | A/D Strafe | Q/E or Left/Right Turn | Space Stop | R Reset",
            bg=BG, fg=MUTED, font=F_HINT,
        ).pack(pady=(4, 6))

        def recompute_hold_cmd():
            if not hold_mode[0] or joy_active[0]:
                return
            vx = 0.0
            if "w" in pressed_keys or "up" in pressed_keys:
                vx += state["max_vx"]
            if "s" in pressed_keys or "down" in pressed_keys:
                vx -= min(0.55, state["max_vx"])
            vy = 0.0
            if "a" in pressed_keys:
                vy += state["max_vy"]
            if "d" in pressed_keys:
                vy -= state["max_vy"]
            wz = 0.0
            if "q" in pressed_keys or "left" in pressed_keys:
                wz += state["max_wz"]
            if "e" in pressed_keys or "right" in pressed_keys:
                wz -= state["max_wz"]
            state["vx"], state["vy"], state["wz"] = round(vx, 2), round(vy, 2), round(wz, 2)
            set_joy_visual(vx, vy)

        def on_key_press(ev):
            k = ev.keysym.lower()
            if k == "space":
                do_stop(); return
            if k == "r":
                do_reset(); return
            if hold_mode[0]:
                pressed_keys.add(k)
                recompute_hold_cmd()
            else:
                if k in ("w", "up"): state["vx"] = round(min(state["max_vx"], state["vx"] + 0.10), 2)
                elif k in ("s", "down"): state["vx"] = round(max(-0.55, state["vx"] - 0.10), 2)
                elif k == "a": state["vy"] = round(min(state["max_vy"], state["vy"] + 0.10), 2)
                elif k == "d": state["vy"] = round(max(-state["max_vy"], state["vy"] - 0.10), 2)
                elif k in ("q", "left"): state["wz"] = round(min(state["max_wz"], state["wz"] + 0.20), 2)
                elif k in ("e", "right"): state["wz"] = round(max(-state["max_wz"], state["wz"] - 0.20), 2)
                set_joy_visual(state["vx"], state["vy"])

        def on_key_release(ev):
            k = ev.keysym.lower()
            if hold_mode[0]:
                pressed_keys.discard(k)
                recompute_hold_cmd()

        def on_focus_out(_ev):
            if hold_mode[0]:
                pressed_keys.clear()
                recompute_hold_cmd()

        root.bind("<KeyPress>", on_key_press)
        root.bind("<KeyRelease>", on_key_release)
        root.bind("<FocusOut>", on_focus_out)

        def refresh_hud():
            if not teleop_info["running"]:
                root.destroy()
                return
            _, _, pz = teleop_info["pos"]
            va_x, va_y, va_z = teleop_info["v_act"]
            r_deg, p_deg = teleop_info["rp_deg"]
            tau = teleop_info["tau"]

            vals = [
                f"{va_x:+.2f}/{va_y:+.2f} (c:{state['vx']:+.2f})",
                f"{va_z:+.2f} (c:{state['wz']:+.2f})",
                f"{r_deg:+.1f}/{p_deg:+.1f}d z={pz:.2f}m",
                f"{tau:4.1f} / 35.0 Nm",
            ]
            fracs = [
                min(1.0, math.hypot(va_x, va_y) / 0.85),
                min(1.0, abs(va_z) / 1.10),
                min(1.0, max(abs(r_deg), abs(p_deg)) / 35.0),
                min(1.0, tau / 35.0),
            ]
            tau_col = "#ef4444" if tau >= 30.0 else ("#f59e0b" if tau >= 24.0 else "#10b981")
            cols = ["#10b981", "#38bdf8", "#a78bfa", tau_col]
            for i in range(4):
                yy = 16 + i * 28
                tel_canvas.itemconfig(tel_val_ids[i], text=vals[i])
                bw = max(4, int(126 * fracs[i]))
                tel_canvas.coords(tel_bar_ids[i], 398, yy - 7, 398 + bw, yy + 7)
                tel_canvas.itemconfig(tel_bar_ids[i], fill=cols[i], outline=cols[i])

            root.after(100, refresh_hud)

        root.after(100, refresh_hud)
        root.mainloop()

    t_pad = threading.Thread(target=run_teleop_pad, daemon=True)
    t_pad.start()

    print("=" * 72)
    print(f"  Go2 Perceptive Locomotion MuJoCo GUI  |  scene={args.scene}  |  payload={args.payload:.1f} kg")
    print(f"  ONNX: {os.path.basename(args.model)}")
    print("=" * 72)

    rgba_palette = (
        np.array([0.12, 0.92, 0.42, 0.85], dtype=np.float32),  # 0: flat (green)
        np.array([0.98, 0.78, 0.14, 0.92], dtype=np.float32),  # 1: step/curb (amber)
        np.array([0.96, 0.24, 0.24, 0.95], dtype=np.float32),  # 2: wall-filtered (red)
    )
    eye = np.eye(3).flatten()

    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.distance = 2.6
        viewer.cam.azimuth = math.degrees(yaw_from_quat(d.qpos[3:7]))
        viewer.cam.elevation = -20.0
        step_idx = 0
        while viewer.is_running():
            t0 = time.perf_counter()
            snap_cam = False
            if state["teleport"] is not None:
                pose = state["teleport"]
                state["teleport"] = None
                reset_sim(pose)
                reset_policy()
                state["vx"] = state["vy"] = state["wz"] = 0.0
                step_idx = 0
                snap_cam = True
            elif state["reset"]:
                reset_sim()
                reset_policy()
                state["vx"] = state["vy"] = state["wz"] = 0.0
                state["reset"] = False
                step_idx = 0
                snap_cam = True

            scan_pts_w, scan_cls, max_tau = step_once(step_idx)
            step_idx += 1

            cm = state["cam_mode"]
            if cm in (0, 1):
                viewer.cam.lookat[0] = d.qpos[0]
                viewer.cam.lookat[1] = d.qpos[1]
                viewer.cam.lookat[2] = d.qpos[2] + 0.12
                if cm == 0:
                    target_az = math.degrees(yaw_from_quat(d.qpos[3:7]))
                    if snap_cam:
                        viewer.cam.azimuth = target_az
                        viewer.cam.elevation = -20.0
                    else:
                        diff = ((target_az - viewer.cam.azimuth + 180.0) % 360.0) - 180.0
                        viewer.cam.azimuth += 0.10 * diff

            viewer.user_scn.ngeom = 0
            if state["show_scan"]:
                flat_pts = scan_pts_w.reshape(-1, 3)
                flat_cls = scan_cls.reshape(-1)
                for pi in range(len(flat_pts)):
                    if viewer.user_scn.ngeom >= viewer.user_scn.maxgeom:
                        break
                    mujoco.mjv_initGeom(
                        viewer.user_scn.geoms[viewer.user_scn.ngeom],
                        mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.009, 0.0, 0.0]),
                        flat_pts[pi],
                        eye,
                        rgba_palette[int(flat_cls[pi])],
                    )
                    viewer.user_scn.ngeom += 1

            viewer.sync()

            if step_idx % 5 == 0:
                R = rot_body_to_world(d.qpos[3:7])
                v_b = R.T @ d.qvel[0:3]
                roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
                pitch = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))
                teleop_info["pos"] = (float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2]))
                teleop_info["v_act"] = (float(v_b[0]), float(v_b[1]), float(d.qvel[5]))
                teleop_info["rp_deg"] = (roll, pitch)
                teleop_info["tau"] = max_tau

            dt_sleep = 0.02 - (time.perf_counter() - t0)
            if dt_sleep > 0:
                time.sleep(dt_sleep)
        teleop_info["running"] = False
    t_pad.join(timeout=1.0)


if __name__ == "__main__":
    main()
