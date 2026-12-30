import gymnasium as gym

gym.register(
    id="Go2-Perceptive-Teacher",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.perceptive_env_cfg:Go2PerceptiveTeacherEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.perceptive_env_cfg:Go2PerceptiveTeacherPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.perceptive_actor_critic:PerceptiveTeacherPPORunnerCfg",
    },
)

gym.register(
    id="Go2-Perceptive-Student",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.perceptive_env_cfg:Go2PerceptiveStudentEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.perceptive_env_cfg:Go2PerceptiveStudentPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.perceptive_student_net:PerceptiveStudentDistillRunnerCfg",
    },
)
