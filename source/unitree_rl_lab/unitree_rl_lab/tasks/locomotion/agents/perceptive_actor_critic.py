"""Perceptive Actor-Critic (Miki et al. 2022, SM S6) for Unitree Go2.

Key fixes over previous perceptive_actor_critic.py:
1. Exact observation layout verified at init and forward:
     proprio (93) | height_scans (4 x 52 = 208) | privileged (53)  =>  354 dims.
2. SHARED per-foot exteroceptive encoder g_e: 52 -> [80, 60] -> 24 (x4 feet = 96),
   matching Miki 2022 S6 and allowing direct weight reuse in Stage 2 Student distillation.
3. Privileged encoder g_p: 53 -> [64, 32] -> 24.
4. Main MLP head: (93 + 96 + 24 = 213) -> [256, 160, 128] -> out_dim (LeakyReLU).
5. SYMMETRIC Perceptive Critic: the Critic uses the exact same structured architecture
   over noiseless (proprio + height_scans + privileged), so value estimates see the terrain!
6. Bounded action noise std (log_std clamped to [log(0.05), log(1.5)]) so std can never explode.
7. Pure tensor ops in forward() for seamless TorchScript & ONNX export.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.distributions import Normal

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg
from rsl_rl.modules import ActorCritic
from rsl_rl.networks import MLP

PROPRIO_DIM = 93
SCAN_PER_FOOT = 52
NUM_FEET = 4
SCAN_DIM = SCAN_PER_FOOT * NUM_FEET  # 208
PRIV_DIM = 53
TEACHER_OBS_DIM = PROPRIO_DIM + SCAN_DIM + PRIV_DIM  # 354

FOOT_LATENT_DIM = 24
PRIV_LATENT_DIM = 24
MIN_LOG_STD = math.log(0.05)
MAX_LOG_STD = math.log(1.5)


class PerceptiveEncoderNet(nn.Module):
    """Miki 2022 structured MLP with shared per-foot encoder g_e and privileged encoder g_p."""

    def __init__(
        self,
        out_dim: int,
        head_hidden_dims: list[int] = [256, 160, 128],
        activation: str = "lrelu",
        proprio_dim: int = PROPRIO_DIM,
    ):
        super().__init__()
        self.proprio_dim = int(proprio_dim)
        self.scan_dim = SCAN_DIM
        self.priv_dim = PRIV_DIM
        self.expected_obs_dim = self.proprio_dim + SCAN_DIM + PRIV_DIM

        # Shared per-foot encoder g_e (Miki 2022 SM S6: {80, 60} -> 24)
        self.foot_encoder = MLP(SCAN_PER_FOOT, FOOT_LATENT_DIM, [80, 60], activation)
        # Privileged encoder g_p (Miki 2022 SM S6: {64, 32} -> 24)
        self.priv_encoder = MLP(PRIV_DIM, PRIV_LATENT_DIM, [64, 32], activation)
        # Main MLP (Miki 2022 SM S6: {256, 160, 128})
        in_dim = self.proprio_dim + NUM_FEET * FOOT_LATENT_DIM + PRIV_LATENT_DIM
        self.head = MLP(in_dim, out_dim, head_hidden_dims, activation)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        batch = obs.shape[0]
        p = self.proprio_dim
        proprio = obs[:, :p]
        scans = obs[:, p : p + SCAN_DIM].reshape(batch * NUM_FEET, SCAN_PER_FOOT)
        priv = obs[:, p + SCAN_DIM : self.expected_obs_dim]

        l_e = self.foot_encoder(scans).reshape(batch, NUM_FEET * FOOT_LATENT_DIM)
        l_p = self.priv_encoder(priv)
        z = torch.cat([proprio, l_e, l_p], dim=-1)
        return self.head(z)


class PerceptiveActorCritic(ActorCritic):
    """ActorCritic with Miki 2022 structured encoders for both Actor and Critic + bounded log_std."""

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions: int,
        actor_obs_normalization: bool = True,
        critic_obs_normalization: bool = True,
        actor_hidden_dims: list[int] = [256, 160, 128],
        critic_hidden_dims: list[int] = [256, 160, 128],
        activation: str = "lrelu",
        init_noise_std: float = 0.8,
        noise_std_type: str = "log",
        **kwargs,
    ):
        super().__init__(
            obs,
            obs_groups,
            num_actions,
            actor_obs_normalization=actor_obs_normalization,
            critic_obs_normalization=critic_obs_normalization,
            actor_hidden_dims=actor_hidden_dims,
            critic_hidden_dims=critic_hidden_dims,
            activation=activation,
            init_noise_std=init_noise_std,
            noise_std_type=noise_std_type,
            **kwargs,
        )

        # Verify exact dimensions before replacing actor & critic
        num_actor_obs = sum(obs[g].shape[-1] for g in obs_groups["policy"])
        num_critic_obs = sum(obs[g].shape[-1] for g in obs_groups["critic"])
        if num_actor_obs != num_critic_obs:
            raise ValueError(f"Expected symmetric actor/critic obs dims, got {num_actor_obs} vs {num_critic_obs}")
        proprio_dim = num_actor_obs - SCAN_DIM - PRIV_DIM
        if proprio_dim <= 0:
            raise ValueError(f"Invalid teacher obs dim {num_actor_obs}")

        self.actor = PerceptiveEncoderNet(num_actions, actor_hidden_dims, activation, proprio_dim=proprio_dim)
        self.critic = PerceptiveEncoderNet(1, critic_hidden_dims, activation, proprio_dim=proprio_dim)
        print(f"Perceptive Actor: {self.actor}")
        print(f"Perceptive Critic: {self.critic}")

    def update_distribution(self, obs: torch.Tensor):
        mean = self.actor(obs)
        if self.noise_std_type == "log":
            std = torch.exp(torch.clamp(self.log_std, MIN_LOG_STD, MAX_LOG_STD)).expand_as(mean)
        else:
            std = torch.clamp(self.std, math.exp(MIN_LOG_STD), math.exp(MAX_LOG_STD)).expand_as(mean)
        self.distribution = Normal(mean, std)


# Register custom class into rsl_rl runner's eval() namespace
import rsl_rl.runners.on_policy_runner as _rsl_on_policy_runner  # noqa: E402

_rsl_on_policy_runner.PerceptiveActorCritic = PerceptiveActorCritic


@configclass
class PerceptiveTeacherPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Stage 1 Teacher PPO runner with exact left-right sagittal mirror symmetry."""

    num_steps_per_env = 24
    max_iterations = 5000
    save_interval = 200
    experiment_name = "go2_perceptive_teacher"
    empirical_normalization = False
    clip_actions = 4.0

    policy = RslRlPpoActorCriticCfg(
        class_name="PerceptiveActorCritic",
        init_noise_std=0.6,
        noise_std_type="log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 160, 128],
        critic_hidden_dims=[256, 160, 128],
        activation="lrelu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

    def __post_init__(self):
        from isaaclab_rl.rsl_rl import RslRlSymmetryCfg
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=1.0,
            data_augmentation_func="unitree_rl_lab.tasks.locomotion.robots.go2.symmetry:mirror_go2_perceptive",
        )
