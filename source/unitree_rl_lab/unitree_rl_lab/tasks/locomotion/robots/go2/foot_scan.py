"""Go2-scaled circular foot-centered height scan pattern (52 points per foot, 208 total)."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from isaaclab.sensors.ray_caster.patterns.patterns_cfg import PatternBaseCfg
from isaaclab.utils import configclass


def go2_foot_ring_pattern(cfg: "Go2FootRingCfg", device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate 5 concentric circular rings of downward rays around a foot."""
    starts = []
    for count, radius in cfg.rings:
        for k in range(int(count)):
            angle = 2.0 * math.pi * k / float(count)
            starts.append([radius * math.cos(angle), radius * math.sin(angle), 0.0])
    ray_starts = torch.tensor(starts, dtype=torch.float32, device=device)
    ray_directions = torch.zeros_like(ray_starts)
    ray_directions[:, 2] = -1.0
    return ray_starts, ray_directions


@configclass
class Go2FootRingCfg(PatternBaseCfg):
    """5 concentric rings centered on each Go2 foot ({6, 8, 10, 12, 16} = 52 points/foot)."""

    func: Callable = go2_foot_ring_pattern

    rings: tuple[tuple[int, float], ...] = (
        (6, 0.06),
        (8, 0.12),
        (10, 0.20),
        (12, 0.30),
        (16, 0.42),
    )

    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)
