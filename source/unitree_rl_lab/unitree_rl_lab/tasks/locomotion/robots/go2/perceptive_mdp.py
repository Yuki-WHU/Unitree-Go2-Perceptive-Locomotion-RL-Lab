"""Observations, events, rewards, and curriculums for Go2 Perceptive Locomotion.

Key design invariants for clean sim-to-real transfer on Unitree Go2:
1. Height samples follow Miki 2022 S7 sign convention: h = z_terrain - z_foot
   (negative => terrain below foot; positive => obstacle/riser above foot).
2. All vector privileged observations (contact forces, contact normals, external wrench)
   are expressed in the robot base frame (yaw-invariant).
3. Body order for all 4-foot terms is explicitly preserved as [FL, FR, RL, RR].
4. Penalty curriculum factor c_k = init ** (decay ** (step // steps_per_update))
   matches Miki 2022 c_{k+1} = c_k^d deterministically.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

try:
    from isaaclab.utils.math import quat_apply_inverse
except ImportError:
    from isaaclab.utils.math import quat_rotate_inverse as quat_apply_inverse

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# =============================================================================
# Helper utilities
# =============================================================================


def _get_ck(env: ManagerBasedRLEnv) -> float:
    return float(getattr(env, "_wild_ck", 1.0))


def _rotate_world_to_base(asset: Articulation, vec_w: torch.Tensor) -> torch.Tensor:
    """Rotate (N, K, 3) world-frame vectors into robot base frame."""
    n, k, _ = vec_w.shape
    quat_w = asset.data.root_quat_w.unsqueeze(1).expand(n, k, 4).reshape(-1, 4)
    return quat_apply_inverse(quat_w, vec_w.reshape(-1, 3)).reshape(n, k, 3)


# =============================================================================
# Exteroceptive & Privileged Observations
# =============================================================================


def foot_height_scan(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """(N, 52) terrain height relative to foot: z_terrain - z_foot (Miki 2022 convention).

    Missed rays (inf/nan) are replaced with 0.0 before clipping.
    """
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    rel_h = sensor.data.ray_hits_w[..., 2] - sensor.data.pos_w[:, 2:3]
    return torch.where(torch.isfinite(rel_h), rel_h, torch.zeros_like(rel_h))


def foot_contact_state(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """(N, 4) binary foot contact indicators."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    return (torch.linalg.vector_norm(forces, dim=-1) > threshold).float()


def foot_contact_forces_b(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """(N, 12) net foot contact forces rotated into robot base frame."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    forces_w = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    forces_b = _rotate_world_to_base(asset, forces_w)
    return forces_b.reshape(env.num_envs, -1)


def foot_contact_normals_b(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 1.0,
) -> torch.Tensor:
    """(N, 12) unit contact force directions in robot base frame (0 when not in contact)."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    forces_w = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    forces_b = _rotate_world_to_base(asset, forces_w)
    norms = torch.linalg.vector_norm(forces_b, dim=-1, keepdim=True)
    in_contact = (norms > threshold).float()
    normals_b = in_contact * (forces_b / norms.clamp(min=1e-6))
    return normals_b.reshape(env.num_envs, -1)


def foot_friction(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """(N, 4) actual per-env randomized static friction for each foot body.

    Reads PhysX material properties after startup randomization and caches on GPU
    once stepping begins (zero per-step CPU-GPU sync overhead).
    """
    cached = getattr(env, "_wild_foot_friction_cache", None)
    if cached is not None and env.common_step_counter > 0:
        return cached

    asset: Articulation = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    if isinstance(body_ids, slice):
        body_ids = list(range(asset.num_bodies))

    # Build link -> first shape index map once
    shape_offsets = getattr(env, "_wild_body_shape_offsets", None)
    if shape_offsets is None:
        offsets = []
        cursor = 0
        for link_path in asset.root_physx_view.link_paths[0]:
            link_view = asset._physics_sim_view.create_rigid_body_view(link_path)
            offsets.append(cursor)
            cursor += int(link_view.max_shapes)
        shape_offsets = offsets
        env._wild_body_shape_offsets = shape_offsets

    # materials shape: (num_envs, max_shapes, 3) on CPU; [:, :, 0] is static friction
    materials = asset.root_physx_view.get_material_properties()
    foot_shape_ids = [shape_offsets[int(bid)] for bid in body_ids]
    friction = materials[:, foot_shape_ids, 0].to(device=env.device, dtype=torch.float32)

    if env.common_step_counter > 0:
        env._wild_foot_friction_cache = friction
    return friction


def thigh_calf_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """(N, 8) binary contact indicators for thighs and calves."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    return (torch.linalg.vector_norm(forces, dim=-1) > threshold).float()


def external_wrench_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """(N, 6) scaled external force (N * 0.05) and torque (Nm * 0.2) applied to base in base frame."""
    force_b = getattr(env, "_wild_ext_force_b", None)
    torque_b = getattr(env, "_wild_ext_torque_b", None)
    if force_b is None or torque_b is None:
        return torch.zeros(env.num_envs, 6, device=env.device)
    return torch.cat([force_b * 0.05, torque_b * 0.2], dim=-1)


def foot_air_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """(N, 4) current swing/air time per foot."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return sensor.data.current_air_time[:, sensor_cfg.body_ids]


# =============================================================================
# Events
# =============================================================================


def apply_random_external_wrench_b(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    force_range: tuple[float, float],
    torque_range: tuple[float, float],
    zero_prob: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="base"),
) -> None:
    """Apply random body-frame external force/torque to base and record exact values for Teacher."""
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return

    if not hasattr(env, "_wild_ext_force_b"):
        env._wild_ext_force_b = torch.zeros(env.num_envs, 3, device=env.device)
        env._wild_ext_torque_b = torch.zeros(env.num_envs, 3, device=env.device)

    n = len(env_ids)
    forces = torch.empty(n, 3, device=env.device).uniform_(force_range[0], force_range[1])
    torques = torch.empty(n, 3, device=env.device).uniform_(torque_range[0], torque_range[1])

    # Apply zero wrench with probability zero_prob so nominal unperturbed locomotion is well covered
    active = (torch.rand(n, 1, device=env.device) >= zero_prob).float()
    forces = forces * active
    torques = torques * active

    env._wild_ext_force_b[env_ids] = forces
    env._wild_ext_torque_b[env_ids] = torques

    # set_external_force_and_torque expects (len(env_ids), len(body_ids), 3)
    asset.set_external_force_and_torque(
        forces.unsqueeze(1),
        torques.unsqueeze(1),
        env_ids=env_ids,
        body_ids=asset_cfg.body_ids,
        is_global=False,
    )


# =============================================================================
# Rewards (all penalties return positive magnitude -> use negative weight in cfg)
# =============================================================================


def feet_air_time_clipped(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.25,
    max_air_time: float = 0.45,
) -> torch.Tensor:
    """Reward crisp swing durations without encouraging floating/hopping."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = torch.clamp(sensor.data.last_air_time[:, sensor_cfg.body_ids], max=max_air_time)
    rew = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.linalg.vector_norm(cmd[:, :2], dim=1) > 0.1) | (torch.abs(cmd[:, 2]) > 0.15)
    return rew * moving.float()


def feet_stumble(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    ratio: float = 4.0,
) -> torch.Tensor:
    """Penalize feet striking vertical surfaces (horizontal force >> vertical force)."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    horiz = torch.linalg.vector_norm(forces[..., :2], dim=-1)
    vert = torch.abs(forces[..., 2])
    stumble = (horiz > ratio * vert) & (horiz > 2.0)
    return torch.sum(stumble.float(), dim=1)


def foot_clearance_overlift(
    env: ManagerBasedRLEnv,
    contact_cfg: SceneEntityCfg,
    sensor_names: list[str],
    swing_threshold: float = 0.04,
    max_clearance: float = 0.18,
) -> torch.Tensor:
    """Miki 2022 S7 r_fc (Go2-scaled): penalize swing feet lifted > max_clearance above terrain."""
    contact: ContactSensor = env.scene.sensors[contact_cfg.name]
    air = contact.data.current_air_time[:, contact_cfg.body_ids]
    count = torch.zeros(env.num_envs, device=env.device)
    for i, name in enumerate(sensor_names):
        sensor: RayCaster = env.scene.sensors[name]
        rel_h = sensor.data.ray_hits_w[..., 2] - sensor.data.pos_w[:, 2:3]
        rel_h = torch.where(torch.isfinite(rel_h), rel_h, torch.full_like(rel_h, -1e3))
        max_h = rel_h.max(dim=1).values
        swinging = air[:, i] > swing_threshold
        count += (swinging & (max_h < -max_clearance)).float()
    return count


def action_smoothness_2_l2(env: ManagerBasedRLEnv, use_ck: bool = True) -> torch.Tensor:
    """Miki 2022 S7 r_s: 2nd-order finite difference ||a_t - 2*a_{t-1} + a_{t-2}||^2."""
    a_t = env.action_manager.action
    a_1 = env.action_manager.prev_action

    a_2 = getattr(env, "_wild_prev2_action", None)
    last_step = getattr(env, "_wild_prev2_step", -1)
    if a_2 is None or a_2.shape != a_t.shape:
        a_2 = a_1.clone()
        env._wild_prev2_action = a_2
        env._wild_prev1_cache = a_1.clone()
        env._wild_prev2_step = env.common_step_counter
    elif env.common_step_counter != last_step:
        env._wild_prev2_action = env._wild_prev1_cache.clone()
        env._wild_prev1_cache = a_1.clone()
        env._wild_prev2_step = env.common_step_counter
        a_2 = env._wild_prev2_action

    # Zero out 2nd-order spike right after episode reset
    just_reset = env.episode_length_buf <= 2
    diff2 = a_t - 2.0 * a_1 + a_2
    val = torch.sum(torch.square(diff2), dim=1)
    val = torch.where(just_reset, torch.zeros_like(val), val)
    return (_get_ck(env) if use_ck else 1.0) * val


def ck_action_rate_l2(env: ManagerBasedRLEnv, base_frac: float = 0.5) -> torch.Tensor:
    """First-order action rate ||a_t - a_{t-1}||^2 scaled by (base_frac + (1 - base_frac) * c_k)."""
    scale = base_frac + (1.0 - base_frac) * _get_ck(env)
    diff = env.action_manager.action - env.action_manager.prev_action
    return scale * torch.sum(torch.square(diff), dim=1)


def ck_joint_torques_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return _get_ck(env) * torch.sum(torch.square(asset.data.applied_torque[:, asset_cfg.joint_ids]), dim=1)


def ck_joint_acc_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return _get_ck(env) * torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)


def ck_joint_vel_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return _get_ck(env) * torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)


def ck_feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Miki 2022 S7 r_slip: penalize horizontal foot velocity during ground contact."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    in_contact = (torch.linalg.vector_norm(forces, dim=-1) > threshold).float()
    asset: Articulation = env.scene[asset_cfg.name]
    foot_vel_xy = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    return _get_ck(env) * torch.sum(torch.sum(torch.square(foot_vel_xy), dim=-1) * in_contact, dim=1)


def ck_undesired_contacts(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    base_frac: float = 0.3,
) -> torch.Tensor:
    """Penalize thigh/calf/hip/head collisions, gently ramped with c_k."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    hit = (torch.linalg.vector_norm(forces, dim=-1) > threshold).float()
    scale = base_frac + (1.0 - base_frac) * _get_ck(env)
    return scale * torch.sum(hit, dim=1)


def hip_deviation_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=".*_hip_joint"),
) -> torch.Tensor:
    """Mild hip abduction regularization so legs don't splay outward while leaving thighs/calves free for stairs."""
    asset: Articulation = env.scene[asset_cfg.name]
    diff = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(diff), dim=1)


# =============================================================================
# Curriculums
# =============================================================================


def ck_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    init: float = 0.25,
    decay: float = 0.98,
    steps_per_update: int = 500,
) -> torch.Tensor:
    """Deterministic Miki 2022 penalty curriculum: c_{k+1} = c_k ** decay."""
    updates = int(env.common_step_counter) // max(int(steps_per_update), 1)
    ck = float(init) ** (float(decay) ** updates)
    env._wild_ck = ck
    return torch.tensor(ck, device=env.device)


def terrain_levels_wild(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Adaptive terrain curriculum requiring genuine obstacle traversal + tracking + survival.

    Avoids two failure modes:
    - Pure distance criterion demotes envs given slow/turning commands.
    - Pure tracking criterion promotes envs that stay on the flat center platform.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    terrain = env.scene.terrain

    cmd = env.command_manager.get_command("base_velocity")[env_ids]
    cmd_speed = torch.linalg.vector_norm(cmd[:, :2], dim=1)
    distance = torch.linalg.vector_norm(
        asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
    )

    reward_cfg = env.reward_manager.get_term_cfg(reward_term_name)
    ep_sum = env.reward_manager._episode_sums[reward_term_name][env_ids]
    # Normalize by actual episode duration so short episodes don't masquerade as high score
    ep_len = env.episode_length_buf[env_ids].float()
    survived_frac = ep_len / max(float(env.max_episode_length), 1.0)
    track_score = ep_sum / max(float(env.max_episode_length_s), 1e-6) / max(float(reward_cfg.weight), 1e-6)

    # Tile size is 8.0 m with center platform 2.0 m -> distance > 3.0 m guarantees real obstacle traversal
    tile_half = float(terrain.cfg.terrain_generator.size[0]) * 0.38
    expected_dist = cmd_speed * float(env.max_episode_length_s)

    valid = ep_len > 10.0
    non_standing = cmd_speed > 0.20
    # A robot commanded with |wz| >= 0.25 rad/s traces a circle of diameter 2*v/|wz|
    # (often < 1.5 m), so straight-line Euclidean displacement MUST NOT demote turning envs!
    straight_moving = non_standing & (torch.abs(cmd[:, 2]) < 0.25)
    turning_moving = non_standing & (torch.abs(cmd[:, 2]) >= 0.25)

    up_dist_req = torch.minimum(torch.full_like(expected_dist, tile_half), expected_dist * 0.60)
    down_dist_req = torch.minimum(torch.full_like(expected_dist, tile_half * 0.55), expected_dist * 0.30)

    # Option A: only genuine straight-line obstacle traversal promotes; turning envs are protected from false demotion
    move_up = (
        valid
        & straight_moving
        & (survived_frac > 0.80)
        & (track_score > 0.65)
        & (distance > up_dist_req)
        & (distance > 2.2)
    )
    move_down = valid & (
        (survived_frac < 0.50)
        | (straight_moving & ((distance < down_dist_req) | (track_score < 0.38)))
        | (turning_moving & (track_score < 0.38))
    )
    move_down = move_down & (~move_up)

    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())

# =============================================================================
# Student Noisy Elevation Scan & Noise Curriculum
# =============================================================================

def _ensure_noise_buffers(env: ManagerBasedRLEnv) -> None:
    if hasattr(env, "_wild_noise_regime"):
        return
    n = env.num_envs
    dev = env.device
    env._wild_noise_regime = torch.zeros(n, dtype=torch.long, device=dev)
    # Per-episode, per-foot constant noise: (N, 4, 3) for (w_x, w_y, w_z)
    env._wild_noise_w = torch.zeros(n, 4, 3, dtype=torch.float32, device=dev)
    env._wild_c_sk = 0.0


def _sample_regimes_and_episodic_noise(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    _ensure_noise_buffers(env)
    n = len(env_ids)
    if n == 0:
        return
    dev = env.device
    c_sk = float(getattr(env, "_wild_c_sk", 0.0))

    u = torch.rand(n, device=dev)
    regime = torch.zeros(n, dtype=torch.long, device=dev)
    regime = torch.where(u >= REGIME_PROBS[0], torch.ones_like(regime), regime)
    regime = torch.where(u >= REGIME_PROBS[0] + REGIME_PROBS[1], torch.full_like(regime, 2), regime)
    env._wild_noise_regime[env_ids] = regime

    # Per-episode stds (w_x, w_y, w_z) per regime, scaled by c_sk
    # nominal: (0.03, 0.03, 0.02), offset: (0.05, 0.05, 0.12), noisy: (0.10, 0.10, 0.25)
    std_xy_table = torch.tensor([0.03, 0.05, 0.10], device=dev) * c_sk
    std_z_table = torch.tensor([0.02, 0.12, 0.25], device=dev) * c_sk

    std_xy = std_xy_table[regime].view(n, 1, 1)
    std_z = std_z_table[regime].view(n, 1, 1)

    w_xy = torch.randn(n, 4, 2, device=dev) * std_xy
    w_z = torch.randn(n, 4, 1, device=dev) * std_z
    env._wild_noise_w[env_ids] = torch.cat([w_xy, w_z], dim=-1)


def reset_student_noise(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None) -> None:
    """Event (mode='reset'): sample noise regime & episodic offsets per foot."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    _sample_regimes_and_episodic_noise(env, env_ids)


def switch_student_noise_regime(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None) -> None:
    """Event (mode='interval'): randomly switch mapping condition mid-trajectory (Miki SM S8)."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    _sample_regimes_and_episodic_noise(env, env_ids)


def student_noise_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    start_steps: int = 8000,   # ~20 iters at 400 steps/iter (Miki SM S3)
    ramp_steps: int = 32000,   # linearly ramps from iter 20 -> iter 100
    max_scale: float = 1.0,
) -> torch.Tensor:
    """Linear student noise curriculum factor c_sk: 0 for first 20 iters, 0->1 over 20..100 iters."""
    _ensure_noise_buffers(env)
    step = int(env.common_step_counter)
    if step <= start_steps:
        c_sk = 0.0
    else:
        c_sk = min(float(max_scale), float(step - start_steps) / max(float(ramp_steps), 1.0))
    env._wild_c_sk = c_sk
    return torch.tensor(c_sk, device=env.device)


def noisy_foot_height_scan(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    foot_idx: int = 0,
) -> torch.Tensor:
    """(N, 52) noisy height scan with true lateral re-raycasting + vertical noise + outliers."""
    _ensure_noise_buffers(env)
    c_sk = float(getattr(env, "_wild_c_sk", 0.0))
    if c_sk <= 1e-6:
        return foot_height_scan(env, sensor_cfg)

    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    n = env.num_envs
    num_rays = sensor.num_rays
    dev = env.device
    regime = env._wild_noise_regime  # (N,)

    # Per-regime noise stds (scaled by c_sk)
    # 0=nominal, 1=offset, 2=noisy
    z_pxy = torch.tensor([0.004, 0.004, 0.004], device=dev)[regime].view(n, 1, 1) * c_sk
    z_pz = torch.tensor([0.005, 0.005, 0.10], device=dev)[regime].view(n, 1) * c_sk
    z_fxy = torch.tensor([0.01, 0.01, 0.10], device=dev)[regime].view(n, 1, 1) * c_sk
    z_fz = torch.tensor([0.02, 0.08, 0.20], device=dev)[regime].view(n, 1) * c_sk
    z_out_std = torch.tensor([0.04, 0.10, 0.30], device=dev)[regime].view(n, 1) * c_sk
    z_out_prob = torch.tensor([0.03, 0.05, 0.25], device=dev)[regime].view(n, 1) * c_sk

    # Episodic per-foot offset w = (w_x, w_y, w_z)
    w_foot = env._wild_noise_w[:, foot_idx, :]  # (N, 3)

    # 1) Lateral shift in yaw-aligned foot frame -> true Warp mesh raycast
    eps_pxy = torch.randn(n, num_rays, 2, device=dev) * z_pxy
    eps_fxy = torch.randn(n, 1, 2, device=dev) * z_fxy
    w_xy = w_foot[:, :2].view(n, 1, 2)

    local_starts = sensor.ray_starts.clone()  # (N, 52, 3), includes z=+20m offset
    local_starts[:, :, :2] += eps_pxy + eps_fxy + w_xy

    pos_w = sensor.data.pos_w  # (N, 3)
    quat_w = sensor.data.quat_w  # (N, 4)
    ray_starts_w = quat_apply_yaw(quat_w.repeat_interleave(num_rays, dim=0), local_starts.reshape(-1, 3)).reshape(
        n, num_rays, 3
    )
    ray_starts_w += pos_w.unsqueeze(1)
    ray_dirs_w = sensor.ray_directions  # (N, 52, 3), all (0, 0, -1)

    hits_w = raycast_mesh(
        ray_starts_w,
        ray_dirs_w,
        max_dist=sensor.cfg.max_distance,
        mesh=sensor.meshes[sensor.cfg.mesh_prim_paths[0]],
    )[0]

    rel_h = hits_w[..., 2] - pos_w[:, 2:3]
    rel_h = torch.where(torch.isfinite(rel_h), rel_h, torch.zeros_like(rel_h))

    # 2) Vertical height perturbations + intermittent outliers
    eps_pz = torch.randn(n, num_rays, device=dev) * z_pz
    eps_fz = torch.randn(n, 1, device=dev) * z_fz
    w_z = w_foot[:, 2:3]
    outlier_mask = (torch.rand(n, num_rays, device=dev) < z_out_prob).float()
    eps_outlier = outlier_mask * torch.randn(n, num_rays, device=dev) * z_out_std

    return rel_h + eps_pz + eps_fz + w_z + eps_outlier
