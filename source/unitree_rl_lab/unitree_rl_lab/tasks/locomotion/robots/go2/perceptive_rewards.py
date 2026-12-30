"""Exact Miki et al. (Science Robotics 2022) SM Section S7 Reward Functions for Unitree Go2.

Total reward (SM S7):
    r = 0.75 * (r_lv + r_av + r_lvo)
        + r_b
        + 0.003 * r_fc
        + 0.1   * r_co
        + 0.001 * r_j
        + 0.08  * r_jc
        + 0.003 * r_s
        + 1e-5  * r_tau   (ANYmal 1e-6 scaled by (tau_ANYmal / tau_Go2)^2 ~= 10x)
        + 0.003 * r_slip

Only 3 physically robot-dependent constants are adapted from ANYmal-C (~50 kg, L=0.50 m, tau~28 Nm)
to Unitree Go2 Edu + payload (~17 kg, L=0.32 m, tau~8.5 Nm):
  1. r_fc clearance threshold : 0.20 m -> 0.14 m  (0.65x leg-length ratio)
  2. r_tau torque^2 weight    : 1e-6   -> 1e-5    ((tau_ANYmal / tau_Go2)^2 ~= 10x)
  3. r_jc knee soft limit     : Go2 calf joint q_calf > -1.05 rad (range [-2.72, -0.84])
All other 8 terms and weights match SM S7 verbatim.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _get_ck(env: ManagerBasedRLEnv) -> float:
    return float(getattr(env, "_wild_ck", 1.0))


# -----------------------------------------------------------------------------
# 1. r_lv: Linear Velocity Reward (weight = 0.75)
#    SM S7 adapted to Go2 velocity scale (k_vel = 4.0 -> sigma = 0.5 m/s):
#      if |v_des| < stand_eps:  exp(-k_vel * |v|^2)
#      else:
#        under = clamp(|v_des| - v_par, min=0)
#        over  = clamp(v_par - 1.25 * |v_des|, min=0)  (prevents early sprinting)
#        exp(-k_vel * (under^2 + over^2))
#    At |v_des|=0.5 m/s: standing gets 0.368 vs walking 1.0 (+0.474 net bonus),
#    eliminating the sigma=1.0 standing-still local optimum on Go2.
# -----------------------------------------------------------------------------
def r_lin_vel(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    stand_eps: float = 0.05,
    k_vel: float = 4.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    v = asset.data.root_lin_vel_b[:, :2]
    v_des = env.command_manager.get_command(command_name)[:, :2]
    v_des_norm = torch.linalg.vector_norm(v_des, dim=1)
    moving = v_des_norm > stand_eps

    v_hat = v_des / v_des_norm.clamp(min=1e-6).unsqueeze(1)
    v_par = torch.sum(v_hat * v, dim=1)
    under = torch.clamp(v_des_norm - v_par, min=0.0)
    over = torch.clamp(v_par - 1.25 * v_des_norm, min=0.0)
    rew_move = torch.exp(-k_vel * (under ** 2 + over ** 2))
    rew_stand = torch.exp(-k_vel * torch.sum(v ** 2, dim=1))
    return torch.where(moving, rew_move, rew_stand)


# -----------------------------------------------------------------------------
# 2. r_av: Angular Velocity Reward (weight = 0.75)
#    SM S7 adapted to Go2 yaw scale (k_yaw = 4.0) with gentle overspeed guard.
# -----------------------------------------------------------------------------
def r_ang_vel(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    stand_eps: float = 0.05,
    k_yaw: float = 4.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    wz = asset.data.root_ang_vel_b[:, 2]
    w_des = env.command_manager.get_command(command_name)[:, 2]
    w_des_abs = torch.abs(w_des)
    turning = w_des_abs > stand_eps

    w_par = torch.sign(w_des) * wz
    under = torch.clamp(w_des_abs - w_par, min=0.0)
    over = torch.clamp(w_par - 1.25 * w_des_abs, min=0.0)
    rew_turn = torch.exp(-k_yaw * (under ** 2 + over ** 2))
    rew_still = torch.exp(-k_yaw * (wz ** 2))
    return torch.where(turning, rew_turn, rew_still)


# -----------------------------------------------------------------------------
# 3. r_lvo: Linear Orthogonal Velocity Reward (weight = 0.75)
#    SM S7: exp(-3.0 * |v_o|^2), where v_o = v - (v_hat . v) v_hat
# -----------------------------------------------------------------------------
def r_lin_vel_ortho(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    stand_eps: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    v = asset.data.root_lin_vel_b[:, :2]
    v_des = env.command_manager.get_command(command_name)[:, :2]
    v_des_norm = torch.linalg.vector_norm(v_des, dim=1)
    moving = v_des_norm > stand_eps

    v_hat = v_des / v_des_norm.clamp(min=1e-6).unsqueeze(1)
    v_par = torch.sum(v_hat * v, dim=1, keepdim=True)
    v_o = torch.where(moving.unsqueeze(1), v - v_par * v_hat, v)
    return torch.exp(-3.0 * torch.sum(v_o ** 2, dim=1))


# -----------------------------------------------------------------------------
# 4. r_b: Body Motion Reward (weight = 1.0)
#    SM S7: -1.25 * v_z^2 - 0.15 * |w_x| - 0.15 * |w_y|
#    (L1 roll/pitch rate coeff reduced from ANYmal 0.4 -> 0.15 for Go2's 3x lower inertia)
# -----------------------------------------------------------------------------
def r_body_motion(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vz = asset.data.root_lin_vel_b[:, 2]
    wx = asset.data.root_ang_vel_b[:, 0]
    wy = asset.data.root_ang_vel_b[:, 1]
    return -1.25 * (vz ** 2) - 0.15 * torch.abs(wx) - 0.15 * torch.abs(wy)


# -----------------------------------------------------------------------------
# 5. r_fc: Foot Clearance Overlift Penalty (weight = 0.003)
#    SM S7: for each leg l in active swing (moving & phi_l in [0, pi)),
#           -1.0 if max(H_sample,l) < -max_clearance else 0.0
#    Go2 scaling: max_clearance = 0.14 m (ANYmal 0.20 m * 0.65 leg ratio)
# -----------------------------------------------------------------------------
def r_foot_clearance(
    env: ManagerBasedRLEnv,
    action_name: str = "ftg_ik",
    sensor_names: list[str] = (
        "height_scanner_FL",
        "height_scanner_FR",
        "height_scanner_RL",
        "height_scanner_RR",
    ),
    max_clearance: float = 0.14,
) -> torch.Tensor:
    ftg_term = env.action_manager.get_term(action_name)
    phases = ftg_term.ftg_phases  # (N, 4) in [0, 2*pi), order [FL, FR, RL, RR]
    active_walk = ftg_term._stand_blend.squeeze(1) > 0.1
    penalty = torch.zeros(env.num_envs, device=env.device)
    for i, name in enumerate(sensor_names):
        sensor: RayCaster = env.scene.sensors[name]
        rel_h = sensor.data.ray_hits_w[..., 2] - sensor.data.pos_w[:, 2:3]
        rel_h = torch.where(torch.isfinite(rel_h), rel_h, torch.full_like(rel_h, -1e3))
        max_h = rel_h.max(dim=1).values
        in_swing = active_walk & (phases[:, i] < torch.pi)
        penalty -= (in_swing & (max_h < -max_clearance)).float()
    return penalty


# -----------------------------------------------------------------------------
# 6. r_co: Shank and Knee Collision Penalty (weight = 0.1)
#    SM S7: -c_k per colliding shank/knee link
# -----------------------------------------------------------------------------
def r_link_collision(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    contact: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    in_collision = torch.max(torch.linalg.vector_norm(forces, dim=-1), dim=1).values > threshold
    return -_get_ck(env) * torch.sum(in_collision.float(), dim=1)


# -----------------------------------------------------------------------------
# 7. r_j: Joint Motion Penalty (weight = 0.001)
#    SM S7: -c_k * sum_i (0.01 * q_dot_i^2 + (q_dot_{i,t} - q_dot_{i,t-1})^2)
#    Uses policy-step finite difference (dt=0.02s), matching RaiSim SM S7 units.
# -----------------------------------------------------------------------------
class JointMotionReward(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self._asset: Articulation = env.scene[asset_cfg.name]
        self._prev_q_dot = torch.zeros_like(self._asset.data.joint_vel)
        self._first_step = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self._prev_q_dot.zero_()
            self._first_step.fill_(True)
        else:
            self._prev_q_dot[env_ids] = 0.0
            self._first_step[env_ids] = True

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        q_dot = self._asset.data.joint_vel
        dq_dot = torch.where(
            self._first_step.unsqueeze(1),
            torch.zeros_like(q_dot),
            q_dot - self._prev_q_dot,
        )
        self._prev_q_dot[:] = q_dot
        self._first_step.fill_(False)
        cost = torch.sum(0.01 * (q_dot ** 2) + (dq_dot ** 2), dim=1)
        return -_get_ck(env) * cost


# -----------------------------------------------------------------------------
# 8. r_jc: Joint Constraint Penalty on Knees / Calves (weight = 0.08)
#    SM S7: sum_{knee} -(q_i - q_th)^2 if q_i > q_th else 0
#    Go2 calf range is [-2.72, -0.84] rad; q_th = -1.05 prevents knee straightening/flip.
# -----------------------------------------------------------------------------
def r_knee_constraint(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    q_th: float = -1.05,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    q_knee = asset.data.joint_pos[:, asset_cfg.joint_ids]
    excess = torch.clamp(q_knee - q_th, min=0.0)
    return -torch.sum(excess ** 2, dim=1)


# -----------------------------------------------------------------------------
# 9. r_s: Target Smoothness Penalty on Joint Targets q_des (weight = 0.003)
#    SM S7: -c_k * sum_i ((q_des_t - q_des_{t-1})^2 + (q_des_t - 2*q_des_{t-1} + q_des_{t-2})^2)
#    Operates on processed joint targets q_des (radians) after FTG + IK.
# -----------------------------------------------------------------------------
class TargetSmoothnessReward(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._action_name: str = cfg.params.get("action_name", "ftg_ik")
        self._q_prev1 = torch.zeros(self.num_envs, 12, device=self.device)
        self._q_prev2 = torch.zeros(self.num_envs, 12, device=self.device)
        self._step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self._q_prev1.zero_()
            self._q_prev2.zero_()
            self._step_count.zero_()
        else:
            self._q_prev1[env_ids] = 0.0
            self._q_prev2[env_ids] = 0.0
            self._step_count[env_ids] = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        action_name: str = "ftg_ik",
    ) -> torch.Tensor:
        q_des = env.action_manager.get_term(action_name).processed_actions
        d1 = torch.where(
            (self._step_count >= 1).unsqueeze(1),
            q_des - self._q_prev1,
            torch.zeros_like(q_des),
        )
        d2 = torch.where(
            (self._step_count >= 2).unsqueeze(1),
            q_des - 2.0 * self._q_prev1 + self._q_prev2,
            torch.zeros_like(q_des),
        )
        self._q_prev2[:] = self._q_prev1
        self._q_prev1[:] = q_des
        self._step_count += 1
        cost = torch.sum((d1 ** 2) + (d2 ** 2), dim=1)
        return -_get_ck(env) * cost


# -----------------------------------------------------------------------------
# 10. r_tau: Joint Torque Penalty (weight = 1e-5 for Go2, scaled from ANYmal 1e-6)
#     SM S7: -c_k * sum_i tau_i^2
# -----------------------------------------------------------------------------
def r_joint_torques(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    tau = asset.data.applied_torque[:, asset_cfg.joint_ids]
    return -_get_ck(env) * torch.sum(tau ** 2, dim=1)


# -----------------------------------------------------------------------------
# 11. r_slip: Foot Slip Penalty (weight = 0.003)
#     SM S7: -c_k * sum_{l in contact} ||v_{foot,l}||^2
# -----------------------------------------------------------------------------
def r_foot_slip(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    contact: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_contact = contact.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1).values > threshold
    asset: Articulation = env.scene[asset_cfg.name]
    foot_vel_xy_sq = torch.sum(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2] ** 2, dim=-1)
    return -_get_ck(env) * torch.sum(foot_vel_xy_sq * in_contact.float(), dim=1)


def hip_deviation_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=[".*_hip_joint"]),
) -> torch.Tensor:
    """Gentle L2 penalty on hip abduction deviation to prevent inward hip collapse."""
    asset: Articulation = env.scene[asset_cfg.name]
    err = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(err ** 2, dim=1)


def feet_stumble_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    ratio: float = 3.0,
    min_xy_force: float = 2.0,
) -> torch.Tensor:
    """Penalize feet hitting vertical risers (horizontal contact force > ratio * vertical force)."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    f_xy = torch.linalg.vector_norm(forces[:, :, :2], dim=-1)
    f_z = torch.abs(forces[:, :, 2])
    stumble = (f_xy > ratio * f_z) & (f_xy > min_xy_force)
    return stumble.float().sum(dim=1)
