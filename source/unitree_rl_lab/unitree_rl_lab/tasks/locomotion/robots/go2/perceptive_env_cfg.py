"""Perceptive Locomotion Environment Configs for Unitree Go2 (Teacher & Student).

Single clean final recipe:
  - 50 Hz control (Kp=30.0, Kd=1.0, 0..25 ms delay, -0.5..+4.5 kg payload DR)
  - 16-dim linear FTG + analytical Go2 IK (`lift_height=0.16 m`, `always_step=True`)
  - 4x52 foot-centered concentric height scans (370-dim Teacher / 317-dim Student)
  - High-stair focused terrain suite (`difficulty_range=(0.50, 1.0)`, 12-19 cm stairs, 4-22 cm boxes)
  - Go2-tuned rewards (`hip_deviation_l2`, `foot_slip=0.075`, `feet_stumble=-0.25`)
"""

from __future__ import annotations

import copy
import torch

import isaaclab.envs.mdp as mdp
import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from .foot_scan import Go2FootRingCfg
from .ftg_ik_action import FTGIKActionCfg, ftg_phase_obs
from . import perceptive_mdp as pmdp
from . import perceptive_rewards as prew
from .velocity_env_cfg import RobotEnvCfg, RobotSceneCfg

FOOT_NAMES = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
THIGH_CALF_NAMES = [
    "FL_thigh", "FR_thigh", "RL_thigh", "RR_thigh",
    "FL_calf", "FR_calf", "RL_calf", "RR_calf",
]
FOOT_SCANNERS = [
    "height_scanner_FL",
    "height_scanner_FR",
    "height_scanner_RL",
    "height_scanner_RR",
]


# =============================================================================
# Terrain Suite (Go2-scaled high-stair & rough terrain)
# =============================================================================

PERCEPTIVE_TERRAINS_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.50, 1.0),
    curriculum=False,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.08),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.08,
            noise_range=(0.01, 0.04),
            noise_step=0.005,
            border_width=0.25,
        ),
        "pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.07,
            slope_range=(0.0, 0.45),
            platform_width=2.0,
            border_width=0.25,
        ),
        "pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.07,
            slope_range=(0.0, 0.45),
            platform_width=2.0,
            border_width=0.25,
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.20,
            grid_width=0.36,
            grid_height_range=(0.04, 0.22),
            platform_width=2.0,
        ),
        "stairs_down_24": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.10,
            step_height_range=(0.05, 0.18),
            step_width=0.24,
            platform_width=2.0,
            border_width=1.0,
            holes=False,
        ),
        "stairs_up_24": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.10,
            step_height_range=(0.05, 0.18),
            step_width=0.24,
            platform_width=2.0,
            border_width=1.0,
            holes=False,
        ),
        "stairs_down_30": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.05, 0.19),
            step_width=0.30,
            platform_width=2.0,
            border_width=1.0,
            holes=False,
        ),
        "stairs_up_30": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.05, 0.19),
            step_width=0.30,
            platform_width=2.0,
            border_width=1.0,
            holes=False,
        ),
    },
)


def _foot_scanner_cfg(prim_path: str) -> RayCasterCfg:
    return RayCasterCfg(
        prim_path=prim_path,
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=Go2FootRingCfg(),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class Go2PerceptiveSceneCfg(RobotSceneCfg):
    height_scanner_FL: RayCasterCfg = _foot_scanner_cfg("{ENV_REGEX_NS}/Robot/FL_foot")
    height_scanner_FR: RayCasterCfg = _foot_scanner_cfg("{ENV_REGEX_NS}/Robot/FR_foot")
    height_scanner_RL: RayCasterCfg = _foot_scanner_cfg("{ENV_REGEX_NS}/Robot/RL_foot")
    height_scanner_RR: RayCasterCfg = _foot_scanner_cfg("{ENV_REGEX_NS}/Robot/RR_foot")


@configclass
class Go2PerceptiveActionsCfg:
    ftg_ik = FTGIKActionCfg(
        asset_name="robot",
        command_name="base_velocity",
        base_freq_hz=1.6,
        phase_offset_scale=0.30,
        lift_height=0.16,
        nominal_x=0.0,
        nominal_z=-0.31,
        joint_residual_scale=0.25,
        always_step=True,
    )


# =============================================================================
# Observations (370-dim Teacher / 317-dim Student)
# =============================================================================

@configclass
class TeacherPolicyObsCfg(ObsGroup):
    """370-dim Teacher obs: proprio (109) | height_scans (208) | privileged (53)."""

    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"}, clip=(-100.0, 100.0))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100.0, 100.0), noise=Unoise(n_min=-0.05, n_max=0.05))
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100.0, 100.0), noise=Unoise(n_min=-0.2, n_max=0.2))
    joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100.0, 100.0), history_length=3, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, clip=(-100.0, 100.0), history_length=2, noise=Unoise(n_min=-1.5, n_max=1.5))
    last_action = ObsTerm(func=mdp.last_action, clip=(-100.0, 100.0), history_length=2)
    ftg_phase = ObsTerm(func=ftg_phase_obs, params={"action_name": "ftg_ik"}, clip=(-1.0, 1.0))

    height_scan_FL = ObsTerm(func=pmdp.foot_height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner_FL")}, clip=(-0.5, 0.5))
    height_scan_FR = ObsTerm(func=pmdp.foot_height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner_FR")}, clip=(-0.5, 0.5))
    height_scan_RL = ObsTerm(func=pmdp.foot_height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner_RL")}, clip=(-0.5, 0.5))
    height_scan_RR = ObsTerm(func=pmdp.foot_height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner_RR")}, clip=(-0.5, 0.5))

    base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-100.0, 100.0))
    contact_state = ObsTerm(func=pmdp.foot_contact_state, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_NAMES, preserve_order=True)}, clip=(0.0, 1.0))
    contact_forces_b = ObsTerm(func=pmdp.foot_contact_forces_b, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_NAMES, preserve_order=True)}, scale=0.01, clip=(-10.0, 10.0))
    contact_normals_b = ObsTerm(func=pmdp.foot_contact_normals_b, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_NAMES, preserve_order=True)}, clip=(-1.0, 1.0))
    foot_friction = ObsTerm(func=pmdp.foot_friction, params={"asset_cfg": SceneEntityCfg("robot", body_names=FOOT_NAMES, preserve_order=True)}, clip=(0.0, 3.0))
    thigh_calf_contact = ObsTerm(func=pmdp.thigh_calf_contact, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=THIGH_CALF_NAMES, preserve_order=True)}, clip=(0.0, 1.0))
    external_wrench_b = ObsTerm(func=pmdp.external_wrench_b, clip=(-10.0, 10.0))
    air_time = ObsTerm(func=pmdp.foot_air_time, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_NAMES, preserve_order=True)}, clip=(0.0, 1.0))

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class TeacherCriticObsCfg(TeacherPolicyObsCfg):
    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class TeacherObservationsCfg:
    policy: TeacherPolicyObsCfg = TeacherPolicyObsCfg()
    critic: TeacherCriticObsCfg = TeacherCriticObsCfg()


@configclass
class StudentPolicyObsCfg(ObsGroup):
    """317-dim Student obs: proprio (109) | noisy height_scans (208)."""

    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"}, clip=(-100.0, 100.0))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100.0, 100.0), noise=Unoise(n_min=-0.05, n_max=0.05))
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100.0, 100.0), noise=Unoise(n_min=-0.2, n_max=0.2))
    joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100.0, 100.0), history_length=3, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, clip=(-100.0, 100.0), history_length=2, noise=Unoise(n_min=-1.5, n_max=1.5))
    last_action = ObsTerm(func=mdp.last_action, clip=(-100.0, 100.0), history_length=2)
    ftg_phase = ObsTerm(func=ftg_phase_obs, params={"action_name": "ftg_ik"}, clip=(-1.0, 1.0))

    height_scan_FL = ObsTerm(func=pmdp.noisy_foot_height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner_FL"), "foot_idx": 0}, clip=(-0.5, 0.5))
    height_scan_FR = ObsTerm(func=pmdp.noisy_foot_height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner_FR"), "foot_idx": 1}, clip=(-0.5, 0.5))
    height_scan_RL = ObsTerm(func=pmdp.noisy_foot_height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner_RL"), "foot_idx": 2}, clip=(-0.5, 0.5))
    height_scan_RR = ObsTerm(func=pmdp.noisy_foot_height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner_RR"), "foot_idx": 3}, clip=(-0.5, 0.5))

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class StudentObservationsCfg:
    policy: StudentPolicyObsCfg = StudentPolicyObsCfg()
    teacher: TeacherPolicyObsCfg = TeacherPolicyObsCfg()


# =============================================================================
# Rewards (Final Go2-tuned recipe)
# =============================================================================

@configclass
class Go2PerceptiveRewardsCfg:
    track_lin_vel_xy = RewTerm(func=prew.r_lin_vel, weight=0.75, params={"command_name": "base_velocity", "stand_eps": 0.05})
    track_ang_vel_z = RewTerm(func=prew.r_ang_vel, weight=0.75, params={"command_name": "base_velocity", "stand_eps": 0.05})
    lin_vel_ortho = RewTerm(func=prew.r_lin_vel_ortho, weight=0.75, params={"command_name": "base_velocity", "stand_eps": 0.05})
    body_motion = RewTerm(func=prew.r_body_motion, weight=1.0)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-0.35)
    hip_deviation_l2 = RewTerm(
        func=prew.hip_deviation_l2,
        weight=-0.35,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint"])},
    )
    foot_clearance = RewTerm(
        func=prew.r_foot_clearance,
        weight=0.003,
        params={"action_name": "ftg_ik", "sensor_names": FOOT_SCANNERS, "max_clearance": 0.14},
    )
    shank_knee_collision = RewTerm(
        func=prew.r_link_collision,
        weight=0.1,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf", ".*_hip", "Head_.*"]), "threshold": 1.0},
    )
    joint_motion = RewTerm(func=prew.JointMotionReward, weight=0.001, params={"asset_cfg": SceneEntityCfg("robot")})
    knee_constraint = RewTerm(
        func=prew.r_knee_constraint,
        weight=0.08,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_calf_joint"]), "q_th": -0.90},
    )
    target_smoothness = RewTerm(func=prew.TargetSmoothnessReward, weight=0.003, params={"action_name": "ftg_ik"})
    joint_torques = RewTerm(func=prew.r_joint_torques, weight=1.0e-5, params={"asset_cfg": SceneEntityCfg("robot")})
    foot_slip = RewTerm(
        func=prew.r_foot_slip,
        weight=0.075,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_NAMES, preserve_order=True),
            "threshold": 1.0,
        },
    )
    feet_stumble = RewTerm(
        func=prew.feet_stumble_penalty,
        weight=-0.25,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_foot"]), "ratio": 3.0, "min_xy_force": 2.0},
    )


# =============================================================================
# Stage 1 Teacher & Stage 2 Student Environment Configs
# =============================================================================

@configclass
class Go2PerceptiveTeacherEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        self.scene = Go2PerceptiveSceneCfg(num_envs=self.scene.num_envs, env_spacing=self.scene.env_spacing)
        super().__post_init__()

        if hasattr(self.commands, "base_velocity"):
            self.commands.base_velocity.debug_vis = False

        # Go2 actuators: Kp=30, Kd=1.0, 0..25 ms delay
        act = self.scene.robot.actuators["GO2HV"]
        act.stiffness = 30.0
        act.damping = 1.0
        act.min_delay = 0
        act.max_delay = 5

        self.scene.terrain.terrain_generator = copy.deepcopy(PERCEPTIVE_TERRAINS_CFG)
        self.scene.terrain.max_init_terrain_level = 9

        self.actions = Go2PerceptiveActionsCfg()
        self.observations = TeacherObservationsCfg()
        self.rewards = Go2PerceptiveRewardsCfg()

        # Commands
        self.commands.base_velocity.resampling_time_range = (20.0, 20.0)
        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.rel_heading_envs = 0.7
        self.commands.base_velocity.rel_standing_envs = 0.08
        self.commands.base_velocity.ranges = copy.deepcopy(self.commands.base_velocity.ranges)
        self.commands.base_velocity.ranges.lin_vel_x = (-0.8, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.4, 0.4)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.2, 1.2)
        self.commands.base_velocity.ranges.heading = (-3.14159, 3.14159)
        self.commands.base_velocity.limit_ranges.heading = (-3.14159, 3.14159)

        # Domain Randomization (Go2 Edu + ~2 kg compute/sensor payload)
        self.events.physics_material.params["static_friction_range"] = (0.15, 1.4)
        self.events.physics_material.params["dynamic_friction_range"] = (0.15, 1.4)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.15)
        self.events.physics_material.params["num_buckets"] = 128

        self.events.add_base_mass.params["mass_distribution_params"] = (-0.5, 4.5)
        self.events.add_base_mass.params["recompute_inertia"] = True
        self.events.randomize_leg_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*_hip", ".*_thigh", ".*_calf"]), "mass_distribution_params": (0.85, 1.15), "operation": "scale"},
        )
        self.events.randomize_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", body_names="base"), "com_range": {"x": (-0.05, 0.07), "y": (-0.03, 0.03), "z": (-0.02, 0.08)}},
        )
        self.events.randomize_actuator_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "stiffness_distribution_params": (0.8, 1.2), "damping_distribution_params": (0.8, 1.2), "operation": "scale", "distribution": "uniform"},
        )
        self.events.reset_base.params["pose_range"] = {"x": (-0.4, 0.4), "y": (-0.4, 0.4), "yaw": (-3.14, 3.14)}
        self.events.reset_base.params["velocity_range"] = {"x": (-0.25, 0.25), "y": (-0.25, 0.25), "z": (-0.1, 0.1), "roll": (-0.15, 0.15), "pitch": (-0.15, 0.15), "yaw": (-0.3, 0.3)}
        self.events.reset_robot_joints.params["position_range"] = (0.85, 1.15)
        self.events.reset_robot_joints.params["velocity_range"] = (-0.5, 0.5)

        self.events.base_external_force_torque = EventTerm(
            func=pmdp.apply_random_external_wrench_b,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot", body_names="base"), "force_range": (-12.0, 12.0), "torque_range": (-2.0, 2.0), "zero_prob": 0.5},
        )
        self.events.interval_external_force_torque = EventTerm(
            func=pmdp.apply_random_external_wrench_b,
            mode="interval",
            interval_range_s=(6.0, 10.0),
            params={"asset_cfg": SceneEntityCfg("robot", body_names="base"), "force_range": (-12.0, 12.0), "torque_range": (-2.0, 2.0), "zero_prob": 0.5},
        )
        self.events.push_robot.interval_range_s = (5.0, 9.0)
        self.events.push_robot.params["velocity_range"] = {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}

        self.terminations.bad_orientation.params["limit_angle"] = 1.05
        self.curriculum.terrain_levels = None
        self.curriculum.lin_vel_cmd_levels = None
        self.curriculum.ck_scale = CurrTerm(func=pmdp.ck_curriculum, params={"init": 0.05, "decay": 0.975, "steps_per_update": 500})

        period = self.decimation * self.sim.dt
        for name in FOOT_SCANNERS:
            getattr(self.scene, name).update_period = period
        self.scene.height_scanner.update_period = 10.0
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class Go2PerceptiveTeacherPlayEnvCfg(Go2PerceptiveTeacherEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 4
        self.scene.terrain.max_init_terrain_level = 4
        self.events.push_robot = None
        self.events.base_external_force_torque = None
        self.events.interval_external_force_torque = None


@configclass
class Go2PerceptiveStudentEnvCfg(Go2PerceptiveTeacherEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 2048
        self.observations = StudentObservationsCfg()
        self.commands.base_velocity.rel_standing_envs = 0.10

        self.events.reset_student_noise = EventTerm(func=pmdp.reset_student_noise, mode="reset")
        self.events.switch_student_noise = EventTerm(
            func=pmdp.switch_student_noise_regime,
            mode="interval",
            interval_range_s=(8.0, 12.0),
        )
        self.curriculum.student_noise = CurrTerm(
            func=pmdp.student_noise_curriculum,
            params={"start_steps": 6000, "ramp_steps": 24000, "max_scale": 1.0},
        )


@configclass
class Go2PerceptiveStudentPlayEnvCfg(Go2PerceptiveStudentEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 4
        self.scene.terrain.max_init_terrain_level = 4
        self.events.push_robot = None
        self.events.base_external_force_torque = None
        self.events.interval_external_force_torque = None
