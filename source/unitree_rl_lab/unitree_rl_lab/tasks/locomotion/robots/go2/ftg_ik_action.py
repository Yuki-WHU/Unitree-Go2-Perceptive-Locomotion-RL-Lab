"""16-dim Linear FTG + Analytical Go2 IK ActionTerm.

Action layout (16 dims, clipped to [-4.0, 4.0]):
  - actions[:, 0:4]  : per-leg non-cumulative FTG phase offsets (scale=0.30 rad -> +/-1.2 rad)
  - actions[:, 4:16] : per-leg linear joint-space position residuals (scale=0.25 rad) added on top of q_ftg.
"""

from __future__ import annotations

import math
import torch

from isaaclab.assets.articulation import Articulation
from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

# Exact Unitree Go2 link dimensions
HIP_Y = 0.0955
L1 = 0.213
L2 = 0.213
LEG_NAMES = ("FL", "FR", "RL", "RR")
HIP_SIDES = (1.0, -1.0, 1.0, -1.0)
JOINT_ORDER = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]


def go2_analytical_ik_torch(foot_pos_hip: torch.Tensor, hip_sides: torch.Tensor) -> torch.Tensor:
    """Vectorized exact Go2 analytical IK in each leg's hip-centered frame [FL, FR, RL, RR]."""
    x = foot_pos_hip[..., 0]
    y = foot_pos_hip[..., 1]
    z = foot_pos_hip[..., 2]

    r_yz2 = torch.clamp(y * y + z * z, min=HIP_Y * HIP_Y + 1e-4)
    d_leg = torch.sqrt(r_yz2 - HIP_Y * HIP_Y)
    y0 = hip_sides * HIP_Y
    c1 = (y * y0 - z * d_leg) / r_yz2
    s1 = (y * d_leg + z * y0) / r_yz2
    q1 = torch.atan2(s1, c1)

    r = torch.clamp(torch.sqrt(x * x + d_leg * d_leg), min=0.12, max=0.98 * (L1 + L2))
    cos_q3 = torch.clamp((r * r - L1 * L1 - L2 * L2) / (2.0 * L1 * L2), min=-1.0, max=1.0)
    q3 = -torch.acos(cos_q3)
    q2 = torch.atan2(-x, d_leg) - torch.atan2(L2 * torch.sin(q3), L1 + L2 * torch.cos(q3))

    q1 = torch.clamp(q1, -0.80, 0.80)
    q2 = torch.clamp(q2, -0.50, 2.20)
    q3 = torch.clamp(q3, -2.55, -0.85)
    return torch.stack([q1, q2, q3], dim=-1)


def ftg_phase_obs(env, action_name: str = "ftg_ik") -> torch.Tensor:
    """Return 8-dim [sin(phi_4), cos(phi_4)] observation from the FTGIKAction term."""
    term: FTGIKAction = env.action_manager.get_term(action_name)
    return torch.cat([torch.sin(term.ftg_phases), torch.cos(term.ftg_phases)], dim=1)


class FTGIKAction(ActionTerm):
    """16-dim FTG (shared trot clock + per-leg phase offset + analytical IK) + linear joint residuals."""

    cfg: FTGIKActionCfg
    _asset: Articulation

    def __init__(self, cfg: FTGIKActionCfg, env):
        super().__init__(cfg, env)
        self._joint_ids, self._joint_names = self._asset.find_joints(JOINT_ORDER, preserve_order=True)
        if len(self._joint_ids) != 12:
            raise ValueError(f"FTGIKAction expected 12 Go2 joints, found {len(self._joint_ids)}")

        self._raw_actions = torch.zeros(self.num_envs, 16, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, 12, device=self.device)
        self._hip_sides = torch.tensor(HIP_SIDES, device=self.device, dtype=torch.float32).unsqueeze(0)

        self._trot_offsets = torch.tensor([0.0, math.pi, math.pi, 0.0], device=self.device)
        self._base_phase = torch.zeros(self.num_envs, 1, device=self.device)
        self.ftg_phases = self._trot_offsets.unsqueeze(0).repeat(self.num_envs, 1)
        self._stand_blend = torch.zeros(self.num_envs, 1, device=self.device)

    @property
    def action_dim(self) -> int:
        return 16

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
            n = self.num_envs
        else:
            n = len(env_ids)
        self._raw_actions[env_ids] = 0.0
        rand_off = torch.rand(n, 1, device=self.device) * (2.0 * math.pi)
        self._base_phase[env_ids] = rand_off
        self.ftg_phases[env_ids] = (rand_off + self._trot_offsets.unsqueeze(0)) % (2.0 * math.pi)
        self._stand_blend[env_ids] = 1.0 if self.cfg.always_step else 0.0

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions

        if self.cfg.always_step:
            moving = torch.ones((self.num_envs, 1), device=self.device, dtype=torch.float32)
            self._stand_blend.fill_(1.0)
        else:
            cmd = self._env.command_manager.get_command(self.cfg.command_name)
            moving = (
                (torch.linalg.vector_norm(cmd[:, :2], dim=1) > 0.06)
                | (torch.abs(cmd[:, 2]) > 0.08)
            ).float().unsqueeze(1)
            self._stand_blend = 0.75 * self._stand_blend + 0.25 * moving

        dt = self._env.step_dt
        self._base_phase = (self._base_phase + 2.0 * math.pi * dt * self.cfg.base_freq_hz * moving) % (2.0 * math.pi)
        phase_offsets = self.cfg.phase_offset_scale * actions[:, 0:4] * self._stand_blend
        self.ftg_phases = (self._base_phase + self._trot_offsets.unsqueeze(0) + phase_offsets) % (2.0 * math.pi)

        in_swing = (self.ftg_phases < math.pi).float()
        t_sw = torch.clamp(self.ftg_phases / math.pi, 0.0, 1.0)
        lift = self.cfg.lift_height * (16.0 * (t_sw ** 2) * ((1.0 - t_sw) ** 2)) * in_swing * self._stand_blend

        x_ftg = torch.full((self.num_envs, 4), self.cfg.nominal_x, device=self.device)
        y_ftg = self._hip_sides.expand(self.num_envs, 4) * HIP_Y
        z_ftg = torch.full((self.num_envs, 4), self.cfg.nominal_z, device=self.device) + lift
        p_ftg = torch.stack([x_ftg, y_ftg, z_ftg], dim=-1)

        q_ftg = go2_analytical_ik_torch(p_ftg, self._hip_sides).reshape(self.num_envs, 12)
        self._processed_actions[:] = q_ftg + self.cfg.joint_residual_scale * actions[:, 4:16]

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target(self._processed_actions, joint_ids=self._joint_ids)


@configclass
class FTGIKActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = FTGIKAction
    asset_name: str = "robot"
    command_name: str = "base_velocity"
    scale: float = 1.0
    clip: dict | None = None
    preserve_order: bool = True
    use_default_offset: bool = False
    base_freq_hz: float = 1.6
    phase_offset_scale: float = 0.30
    lift_height: float = 0.16
    nominal_x: float = 0.0
    nominal_z: float = -0.31
    joint_residual_scale: float = 0.25
    always_step: bool = True
