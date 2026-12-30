"""Evaluate an exported Go2 policy in Isaac Lab with a fixed velocity command.

Usage:
  python scripts/eval_fixed_cmd.py --task Unitree-Go2-Velocity \
      --checkpoint .../exported/policy.pt --cmd 0.5,0,0 --steps 500 --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Unitree-Go2-Velocity")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--cmd", default="0.5,0,0")
parser.add_argument("--steps", type=int, default=500)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import unitree_rl_lab  # noqa: F401,E402
import unitree_rl_lab.tasks.locomotion.robots.go2  # noqa: F401,E402  (registers the task)
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402


def main():
    env_cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
    env = gym.make(args.task, cfg=env_cfg).unwrapped
    cmd_term = env.command_manager.get_term("base_velocity")
    cmd = torch.tensor([float(x) for x in args.cmd.split(",")], device=env.device,
                       dtype=torch.float32)

    env = RslRlVecEnvWrapper(env)
    policy = torch.jit.load(args.checkpoint, map_location=env.device)
    policy.eval()

    def flat(o):
        if hasattr(o, "keys") and "policy" in o.keys():
            o = o["policy"]
        if isinstance(o, (tuple, list)):
            o = o[0]
        if not torch.is_tensor(o):
            o = torch.as_tensor(np.asarray(o), device=env.device, dtype=torch.float32)
        return o

    obs, _ = env.reset()
    print("reset ok", flush=True)
    vel = []
    height = []
    for i in range(args.steps):
        cmd_term.command[:] = cmd
        with torch.no_grad():
            actions = policy(flat(obs))
        if i == 0:
            o = flat(obs)[0].detach().cpu().numpy()
            print("action0", actions[0].detach().cpu().numpy().round(2).tolist(), flush=True)
            print("obs0 ang", o[0:3].round(3), "grav", o[3:6].round(3), "cmd", o[6:9].round(3),
                  "q", o[9:12].round(3), "scan mean/min/max", round(float(o[45:253].mean()), 3),
                  round(float(o[45:253].min()), 3), round(float(o[45:253].max()), 3),
                  "lin", o[253:256].round(3), flush=True)
        obs, _, dones, _ = env.step(actions)
        vel.append(env.unwrapped.scene["robot"].data.root_lin_vel_b[0].cpu().numpy())
        height.append(float(env.unwrapped.scene["robot"].data.root_pos_w[0, 2].cpu()))
        if i % 20 == 0:
            print("step", i, "vx", round(float(vel[-1][0]), 3), flush=True)

    v = np.asarray(vel)
    print("command:", cmd.cpu().numpy().tolist())
    print("mean body vel (x,y,z):", np.round(v.mean(axis=0), 3).tolist())
    print("mean |vx - cmd_x|:", round(float(np.mean(np.abs(v[:, 0] - cmd[0].item()))), 3))
    print("mean height:", round(float(np.mean(height)), 3))
    print("min height:", round(float(np.min(height)), 3))
    app.close()


if __name__ == "__main__":
    main()