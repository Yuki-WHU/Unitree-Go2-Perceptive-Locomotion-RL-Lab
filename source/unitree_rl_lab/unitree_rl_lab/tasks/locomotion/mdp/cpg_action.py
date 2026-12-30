"""CPG-residual joint position action, following Miki et al. 2022 (SM S4/S5).

Action = (dphi_1..4, dq_1..12). Each leg keeps a phase variable; a nominal foot
trajectory p(phi) lifts the foot during swing; the joint target is
    q_target = IK(p(phi_l + dphi_l)) + dq * residual_scale
with analytic IK for the Go2 (hip axis x, knee axis y, thigh=calf=0.213 m).
"""

from __future__ import annotations

import math
from dataclasses import MISSING

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

LEG_ORDER = ["FL", "FR", "RL", "RR"]
SIDE = {"FL": 1.0, "FR": -1.0, "RL": 1.0, "RR": -1.0}
L1 = 0.213  # thigh
L2 = 0.213  # calf
HIP_Y = 0.0955


def ik_leg(x, y, z, side):
    """Foot position in the hip frame -> (q1, q2, q3). Validated against simulator FK."""
    d = HIP_Y * side
    R = torch.sqrt(y * y + z * z).clamp(min=1e-6)
    phi = torch.atan2(z, y)
    q1 = phi + torch.acos((d / R).clamp(-1.0, 1.0))
    z_in = -torch.sin(q1) * y + torch.cos(q1) * z
    u = -x
    w = -z_in
    c3 = ((u * u + w * w - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)).clamp(-1.0, 1.0)
    q3 = -torch.acos(c3)
    q2 = torch.atan2(u, w) - torch.atan2(L2 * torch.sin(q3), L1 + L2 * torch.cos(q3))
    return q1, q2, q3


def fk_leg(q1, q2, q3, side):
    """(q1, q2, q3) -> foot position in the hip frame."""
    x = -L1 * torch.sin(q2) - L2 * torch.sin(q2 + q3)
    y0 = torch.full_like(q2, HIP_Y * side)
    z0 = -L1 * torch.cos(q2) - L2 * torch.cos(q2 + q3)
    c, s = torch.cos(q1), torch.sin(q1)
    return x, c * y0 - s * z0, s * y0 + c * z0


def _swing_bump(phi):
    """Hermite spline: 0 -> 1 over [0, pi/2], 1 -> 0 over (pi/2, pi], 0 in stance."""
    t1 = (2.0 / math.pi) * phi
    t2 = (2.0 / math.pi) * phi - 1.0
    up = -2.0 * t1**3 + 3.0 * t1**2
    down = 2.0 * t2**3 - 3.0 * t2**2 + 1.0
    h = torch.where(phi <= math.pi / 2.0, up, down)
    return torch.where(phi <= math.pi, h, torch.zeros_like(h))


class CpgResidualJointPositionAction(ActionTerm):
    cfg: CpgResidualJointPositionActionCfg
    _asset: Articulation

    def __init__(self, cfg: CpgResidualJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._asset = env.scene[cfg.asset_name]
        self._joint_ids, self._joint_names = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        self._num_joints = len(self._joint_ids)
        self._raw_actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, self._num_joints, device=self.device)

        # nominal foot position per leg at the default stance
        dq = self._asset.data.default_joint_pos[:, self._joint_ids]
        self._nominal = torch.zeros(self.num_envs, 4, 3, device=self.device)
        for i, leg in enumerate(LEG_ORDER):
            q1, q2, q3 = dq[:, 3 * i], dq[:, 3 * i + 1], dq[:, 3 * i + 2]
            x, y, z = fk_leg(q1, q2, q3, SIDE[leg])
            self._nominal[:, i, 0] = x
            self._nominal[:, i, 1] = y
            self._nominal[:, i, 2] = z

        self._env = env
        self._vel_ff = bool(getattr(cfg, "vel_feedforward", False))
        self._mult_phase = bool(getattr(cfg, "multiplicative_phase", False))
        self._offset = torch.tensor(cfg.leg_phase_offsets, device=self.device)
        self.phase = torch.zeros(self.num_envs, 4, device=self.device)
        self._phase_rate = 2.0 * math.pi * cfg.phase_rate_hz * env.step_dt
        self._limit_lo = self._asset.data.soft_joint_pos_limits[:, self._joint_ids, 0]
        self._limit_hi = self._asset.data.soft_joint_pos_limits[:, self._joint_ids, 1]

    @property
    def action_dim(self) -> int:
        return 4 + self._num_joints

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    @property
    def phase_obs(self) -> torch.Tensor:
        """13 dims: per leg (dphi, cos, sin) + base phase rate."""
        dphi = self._raw_actions[:, :4] * self.cfg.phase_gain
        if self._mult_phase:
            dphi = torch.clamp(dphi, -0.8, 0.8)
        phi = (self.phase + self._offset)
        rate = torch.full((self.num_envs, 1), self._phase_rate, device=self.device)
        return torch.cat([dphi, torch.cos(phi), torch.sin(phi), rate], dim=1)

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        dphi = self._raw_actions[:, :4] * self.cfg.phase_gain
        if self._mult_phase:
            dphi = torch.clamp(dphi, -0.8, 0.8)
            self.phase = (self.phase + self._phase_rate * (1.0 + dphi)) % (2.0 * math.pi)
            phi = self.phase + self._offset
        else:
            self.phase = (self.phase + self._phase_rate) % (2.0 * math.pi)
            phi = self.phase + self._offset + dphi

        # half step amplitude: A = v * T_stance / 2, T_stance = 0.5 / f
        if self._vel_ff:
            cmd = self._env.command_manager.get_command(self.cfg.command_name)[:, :2]
            amp = torch.clamp(cmd, -1.5, 1.5) * (0.25 / self.cfg.phase_rate_hz)
        else:
            amp = None

        target = torch.zeros(self.num_envs, self._num_joints, device=self.device)
        for i, leg in enumerate(LEG_ORDER):
            p = phi[:, i] % (2.0 * math.pi)
            bump = _swing_bump(p)
            x = self._nominal[:, i, 0]
            y = self._nominal[:, i, 1]
            z = self._nominal[:, i, 2] + self.cfg.lift_height * bump
            if amp is not None:
                swing = p < math.pi
                t_sw = p / math.pi
                t_st = (p - math.pi) / math.pi
                saw = torch.where(swing, -1.0 + 2.0 * t_sw, 1.0 - 2.0 * t_st)
                x = x + amp[:, 0] * saw
                y = y + amp[:, 1] * saw
            q1, q2, q3 = ik_leg(x, y, z, SIDE[leg])
            target[:, 3 * i] = q1
            target[:, 3 * i + 1] = q2
            target[:, 3 * i + 2] = q3

        residual = self._raw_actions[:, 4:] * self.cfg.residual_scale
        q = torch.clamp(target + residual, self._limit_lo, self._limit_hi)
        self._processed_actions[:] = q

    def apply_actions(self):
        self._asset.set_joint_position_target(self._processed_actions, joint_ids=self._joint_ids)

    def reset(self, env_ids=None):
        if env_ids is None:
            self.phase[:] = 0.0
            self._raw_actions[:] = 0.0
        else:
            self.phase[env_ids] = 0.0
            self._raw_actions[env_ids] = 0.0

@configclass
class CpgResidualJointPositionActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = CpgResidualJointPositionAction
    joint_names: list[str] = MISSING
    phase_rate_hz: float = 2.0
    lift_height: float = 0.10
    # Miki SM S4/S5: nominal gait carries the commanded velocity (stance foot
    # moves backward at -v_cmd, swing lands ahead) and the policy modulates phase
    # frequency multiplicatively: dphi = 2*pi*f*(1 + a)
    vel_feedforward: bool = False
    multiplicative_phase: bool = False
    command_name: str = "base_velocity"
    residual_scale: float = 0.25
    scale: float = 1.0  # read by export_deploy_cfg; the CPG term maps actions itself
    use_default_offset: bool = False
    preserve_order: bool = True
    phase_gain: float = 0.5
    leg_phase_offsets: tuple = (0.0, math.pi, math.pi, 0.0)
    action_name: str = "JointPositionAction"
