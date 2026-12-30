"""Exact left-right sagittal (XZ-plane, y -> -y) mirror symmetry for Go2 perceptive locomotion.

Used by rsl_rl PPO `symmetry_cfg` (`use_data_augmentation=True`, `use_mirror_loss=True`).
Zero inference/deployment overhead — only active during Stage 1 Teacher RL training.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

# 12-dim IsaacLab BFS joint order:
# [FL_h, FR_h, RL_h, RR_h, FL_t, FR_t, RL_t, RR_t, FL_c, FR_c, RL_c, RR_c]
_BFS_JOINT_PERM = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]
_BFS_JOINT_SIGN = [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

# 16-dim FTG+IK action order:
# [phi_FL, phi_FR, phi_RL, phi_RR, FL_h, FL_t, FL_c, FR_h, FR_t, FR_c, RL_h, RL_t, RL_c, RR_h, RR_t, RR_c]
_ACT_PERM = [1, 0, 3, 2, 7, 8, 9, 4, 5, 6, 13, 14, 15, 10, 11, 12]
_ACT_SIGN = [
    1.0, 1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0,
]


def _build_ring_mirror_perm(ring_counts=(6, 8, 10, 12, 16)) -> list[int]:
    """Within each ring of count N at angles 2*pi*k/N, y -> -y maps k -> (-k) % N."""
    perm: list[int] = []
    offset = 0
    for n in ring_counts:
        for k in range(n):
            perm.append(offset + ((-k) % n))
        offset += n
    return perm


_RING_52_PERM = _build_ring_mirror_perm()


def _build_obs370_mirror() -> tuple[list[int], list[float]]:
    perm: list[int] = []
    sign: list[float] = []

    def add_block(p: list[int], s: list[float]):
        base = len(perm)
        perm.extend([base + i for i in p])
        sign.extend(s)

    add_block([0, 1, 2], [1.0, -1.0, -1.0])   # velocity_commands
    add_block([0, 1, 2], [1.0, -1.0, 1.0])    # projected_gravity
    add_block([0, 1, 2], [-1.0, 1.0, -1.0])   # base_ang_vel
    for _ in range(3):
        add_block(_BFS_JOINT_PERM, _BFS_JOINT_SIGN)  # joint_pos_rel x3
    for _ in range(2):
        add_block(_BFS_JOINT_PERM, _BFS_JOINT_SIGN)  # joint_vel_rel x2
    for _ in range(2):
        add_block(_ACT_PERM, _ACT_SIGN)              # last_action x2
    add_block([1, 0, 3, 2, 5, 4, 7, 6], [1.0] * 8)   # ftg_phase

    scan_base = len(perm)
    for src_foot in (1, 0, 3, 2):
        f_off = scan_base + src_foot * 52
        perm.extend([f_off + i for i in _RING_52_PERM])
        sign.extend([1.0] * 52)

    add_block([0, 1, 2], [1.0, -1.0, 1.0])                              # base_lin_vel
    add_block([1, 0, 3, 2], [1.0, 1.0, 1.0, 1.0])                       # contact_state
    add_block([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8], [1.0, -1.0, 1.0] * 4)  # contact_forces_b
    add_block([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8], [1.0, -1.0, 1.0] * 4)  # contact_normals_b
    add_block([1, 0, 3, 2], [1.0, 1.0, 1.0, 1.0])                       # foot_friction
    add_block([1, 0, 3, 2, 5, 4, 7, 6], [1.0] * 8)                      # thigh_calf_contact
    add_block([0, 1, 2, 3, 4, 5], [1.0, -1.0, 1.0, -1.0, 1.0, -1.0])    # external_wrench_b
    add_block([1, 0, 3, 2], [1.0, 1.0, 1.0, 1.0])                       # air_time

    assert len(perm) == 370 and len(sign) == 370
    return perm, sign


_OBS370_PERM, _OBS370_SIGN = _build_obs370_mirror()
_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_tensors(device: torch.device):
    if device not in _CACHE:
        _CACHE[device] = (
            torch.tensor(_OBS370_PERM, dtype=torch.long, device=device),
            torch.tensor(_OBS370_SIGN, dtype=torch.float32, device=device),
            torch.tensor(_ACT_PERM, dtype=torch.long, device=device),
            torch.tensor(_ACT_SIGN, dtype=torch.float32, device=device),
        )
    return _CACHE[device]


def _mirror_obs_tensor(x: torch.Tensor) -> torch.Tensor:
    obs_perm, obs_sign, _, _ = _get_tensors(x.device)
    return x.index_select(-1, obs_perm) * obs_sign


def _mirror_act_tensor(a: torch.Tensor) -> torch.Tensor:
    _, _, act_perm, act_sign = _get_tensors(a.device)
    return a.index_select(-1, act_perm) * act_sign


def mirror_go2_perceptive(
    env=None,
    obs: TensorDict | torch.Tensor | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | torch.Tensor | None, torch.Tensor | None]:
    """rsl_rl PPO data_augmentation_func for Go2-Perceptive-Teacher (370-dim obs, 16-dim act)."""
    if obs is not None:
        if isinstance(obs, TensorDict):
            obs_aug = obs.repeat(2)
            b = obs.batch_size[0]
            for key in obs.keys():
                if obs[key].shape[-1] == 370:
                    obs_aug[key][b:] = _mirror_obs_tensor(obs[key])
        else:
            obs_aug = torch.cat([obs, _mirror_obs_tensor(obs)], dim=0)
    else:
        obs_aug = None

    if actions is not None:
        act_aug = torch.cat([actions, _mirror_act_tensor(actions)], dim=0)
    else:
        act_aug = None

    return obs_aug, act_aug
