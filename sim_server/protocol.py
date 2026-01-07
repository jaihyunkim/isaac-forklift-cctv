from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Optional


# REP ops
# - ping
# - reset_episode
# - set_cmd
# - set_stream
# - get_metrics
# - snapshot
# - stop (ends current episode)
# - shutdown (requests process exit)

@dataclass
class EpisodeSpec:
    seed: int = 0
    # Randomization ranges (world units in meters, yaw in radians)
    crate_xy_min: tuple[float, float] = (-0.5, -0.5)
    crate_xy_max: tuple[float, float] = ( 0.5,  0.5)
    crate_yaw_min: float = -0.3
    crate_yaw_max: float =  0.3

    fork_xy_min: tuple[float, float] = (-4.0, -2.0)
    fork_xy_max: tuple[float, float] = (-2.5,  2.0)
    fork_yaw_min: float = -0.5
    fork_yaw_max: float =  0.5

    # Staging target relative to crate (approach along crate -X in crate frame)
    approach_dist: float = 1.2
    success_pos_eps: float = 0.25
    success_yaw_eps: float = 0.25  # rad (~14 deg)

    # Episode limits
    max_sim_s: float = 20.0


def ok(**kw) -> Dict[str, Any]:
    d = {"ok": True}
    d.update(kw)
    return d


def err(msg: str, **kw) -> Dict[str, Any]:
    d = {"ok": False, "err": msg}
    d.update(kw)
    return d


def get(d: Dict[str, Any], k: str, default=None):
    return d.get(k, default)
