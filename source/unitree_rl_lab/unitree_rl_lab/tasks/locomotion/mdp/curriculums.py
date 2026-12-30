from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.lin_vel_x = torch.clamp(
                torch.tensor(ranges.lin_vel_x, device=env.device) + delta_command,
                limit_ranges.lin_vel_x[0],
                limit_ranges.lin_vel_x[1],
            ).tolist()
            ranges.lin_vel_y = torch.clamp(
                torch.tensor(ranges.lin_vel_y, device=env.device) + delta_command,
                limit_ranges.lin_vel_y[0],
                limit_ranges.lin_vel_y[1],
            ).tolist()

    return torch.tensor(ranges.lin_vel_x[1], device=env.device)


def ang_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_ang_vel_z",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.ang_vel_z = torch.clamp(
                torch.tensor(ranges.ang_vel_z, device=env.device) + delta_command,
                limit_ranges.ang_vel_z[0],
                limit_ranges.ang_vel_z[1],
            ).tolist()

    return torch.tensor(ranges.ang_vel_z[1], device=env.device)


def terrain_levels_tracking(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
    up_frac: float = 0.7,
    down_frac: float = 0.45,
) -> torch.Tensor:
    """Promote terrain difficulty by velocity-tracking quality.

    The stock terrain_levels_vel only promotes past terrain_size / 2 (4 m)
    and demotes below half the commanded distance, so a policy that turns and
    walks slower than commanded never leaves level 0. This compares the track
    reward against its weight instead, which follows locomotion quality directly.
    """
    terrain = env.scene.terrain
    reward_cfg = env.reward_manager.get_term_cfg(reward_term_name)
    per_env = env.reward_manager._episode_sums[reward_term_name][env_ids]
    per_env = per_env / env.max_episode_length_s / max(float(reward_cfg.weight), 1e-6)
    move_up = per_env > up_frac
    move_down = per_env < down_frac
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def curriculum_factor(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    init: float = 1.0e-3,
    decay: float = 0.98,
    steps_per_update: int = 250,
) -> float:
    """S7 curriculum factor c_k: c_{k+1} = c_k ** decay, from ~0 up to 1.

    The term is called once per sim step, but S7 updates c_k once per episode;
    without the step gate it saturates within a single rollout.
    """
    if not hasattr(env, "_ck"):
        env._ck = init
        env._ck_counter = 0
    env._ck_counter += 1
    if env._ck_counter >= steps_per_update:
        env._ck_counter = 0
        env._ck = float(env._ck) ** decay
    return float(env._ck)


def terrain_levels_track(
    env,
    env_ids,
    reward_term_name: str = "track_lin_vel_xy",
    up: float = 0.70,
    down: float = 0.45,
):
    """Terrain curriculum on per-step tracking quality (0..1), not distance.

    The stock criterion compares travelled distance, so omnidirectional commands
    (the robot turns and circles) keep every env demoted to level 0. This uses the
    tracking reward instead. Reward sums are dt-scaled (`value * weight * dt`), so
    dividing by ``max_episode_length_s * weight`` recovers the mean kernel value
    per step, which is the tracking score in [0, 1]. Episodes that end early
    (falls) score low and are demoted.
    """
    terrain = env.scene.terrain
    cfg = env.reward_manager.get_term_cfg(reward_term_name)
    sums = env.reward_manager._episode_sums[reward_term_name][env_ids]
    score = sums / max(float(env.max_episode_length_s), 1e-6) / max(float(cfg.weight), 1e-6)
    valid = env.episode_length_buf[env_ids] > 1
    move_up = (score > up) & valid
    move_down = (score < down) & valid
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())
