# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import os

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class BasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 100
    experiment_name = ""  # same as task name
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class PerceptivePPORunnerCfg(BasePPORunnerCfg):
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[768, 384, 192],
        critic_hidden_dims=[768, 384, 192],
        activation="elu",
    )


# resolve the custom perceptive actor-critic through rsl_rl's eval() namespace
import rsl_rl.runners.on_policy_runner as _rsl_runner

from unitree_rl_lab.tasks.locomotion.agents.perceptive_actor_critic import (  # noqa: E402
    PerceptiveActorCritic,
)

_rsl_runner.PerceptiveActorCritic = PerceptiveActorCritic


@configclass
class PaperPerceptivePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 250
    max_iterations = int(os.environ.get("PPO_MAX_ITERS", 2000))
    save_interval = 50
    experiment_name = ""
    clip_actions = 4.0  # bound the raw action so the critic cannot be driven to extremes
    # env-var driven so fine-tuning needs no CLI change
    resume = os.environ.get("RESUME_RUN") is not None
    load_run = os.environ.get("RESUME_RUN", ".*")
    load_checkpoint = os.environ.get("RESUME_CKPT", "model_.*.pt")

    policy = RslRlPpoActorCriticCfg(
        class_name="PerceptiveActorCritic",
        init_noise_std=1.0,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 160, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="lrelu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=2,
        num_mini_batches=30,
        learning_rate=float(os.environ.get("PPO_LR", 5.0e-4)),
        schedule="fixed",
        gamma=0.996,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class MergedPerceptivePPORunnerCfg(BasePPORunnerCfg):
    """Proven flat-walk PPO recipe (24 steps, lr 1e-3 adaptive) with the perceptive actor."""

    max_iterations = 4000
    save_interval = 100
    clip_actions = 4.0

    policy = RslRlPpoActorCriticCfg(
        class_name="PerceptiveActorCritic",
        init_noise_std=1.0,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 160, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="lrelu",
    )
