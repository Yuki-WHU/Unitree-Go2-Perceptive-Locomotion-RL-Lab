"""Train Stage 2 Go2 Perceptive Belief Student by distilling a Stage 1 Teacher."""

import argparse
import os
from datetime import datetime

import gymnasium as gym
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train Go2 Go2 Perceptive Belief Student.")
parser.add_argument("--task", default="Go2-Perceptive-Student")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--teacher_checkpoint", required=True)
parser.add_argument("--resume_checkpoint", type=str, default=None)
parser.add_argument("--max_iterations", type=int, default=400)
parser.add_argument("--clip_actions", type=float, default=10.0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--run_name", type=str, default="wild_student_v1")
parser.add_argument("--log_root", default="logs/rsl_rl")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app = AppLauncher(args).app

import unitree_rl_lab.tasks  # noqa: F401, E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import DistillationRunner  # noqa: E402
from unitree_rl_lab.tasks.locomotion.agents.perceptive_student_net import (  # noqa: E402
    PerceptiveStudentDistillRunnerCfg,
    export_wild_student_onnx,
)
from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg  # noqa: E402


def main():
    torch.manual_seed(args.seed)
    env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed

    raw_env = gym.make(args.task, cfg=env_cfg).unwrapped
    env = RslRlVecEnvWrapper(raw_env, clip_actions=args.clip_actions)

    agent_cfg = PerceptiveStudentDistillRunnerCfg()
    agent_cfg.seed = args.seed
    agent_cfg.max_iterations = args.max_iterations

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = f"{ts}_{args.run_name}" if args.run_name else ts
    log_dir = os.path.join(args.log_root, agent_cfg.experiment_name, run_dir)
    os.makedirs(log_dir, exist_ok=True)

    # Export deploy.yaml right away so kp/kd/joint_map are always saved with the run
    export_deploy_cfg(raw_env, log_dir)

    runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device="cuda:0")
    if args.resume_checkpoint:
        runner.alg.policy.load_teacher(args.teacher_checkpoint, init_student_from_teacher=False)
        runner.load(args.resume_checkpoint, load_optimizer=True)
        runner.alg.policy._frozen_student_norm = True
        for p in runner.alg.policy.student_obs_normalizer.parameters():
            p.requires_grad_(False)
        runner.alg.policy.student_obs_normalizer.eval()
        print(f"Resumed student from {args.resume_checkpoint} with FROZEN normalizer!")
    else:
        runner.alg.policy.load_teacher(args.teacher_checkpoint, init_student_from_teacher=True)

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)

    # Export self-contained ONNX student policy (with normalizer + GRU hidden state)
    export_wild_student_onnx(runner.alg.policy, os.path.join(log_dir, "exported"), "student_policy.onnx")

    env.close()
    app.close()


if __name__ == "__main__":
    main()
