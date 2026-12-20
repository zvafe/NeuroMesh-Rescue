"""Decentralized heuristic baselines (including relay-aware heuristic) for v0.2."""

from __future__ import annotations

import numpy as np

from neuromesh.core.types import FrontierCandidate


class GreedyNearestFrontierPolicy:
    """Each robot independently picks the nearest exploration frontier on its own belief map."""

    name = "GreedyNearest"

    def select_actions(
        self, frontiers_by_robot: dict[str, list[FrontierCandidate]]
    ) -> dict[str, int]:
        actions: dict[str, int] = {}
        for rid, cands in frontiers_by_robot.items():
            explore_idxs = [i for i, c in enumerate(cands) if not c.is_relay]
            if not explore_idxs:
                continue
            actions[rid] = min(explore_idxs, key=lambda i: cands[i].dist_m)
        return actions


class GreedyWithRelayPolicy:
    """Heuristic baseline: ~1 in 4 robots picks a relay-bridge waypoint when available."""

    name = "GreedyWithRelay"

    def select_actions(
        self, frontiers_by_robot: dict[str, list[FrontierCandidate]]
    ) -> dict[str, int]:
        actions: dict[str, int] = {}
        for r_idx, (rid, cands) in enumerate(sorted(frontiers_by_robot.items())):
            if not cands:
                continue
            relay_idxs = [i for i, c in enumerate(cands) if c.is_relay]
            explore_idxs = [i for i, c in enumerate(cands) if not c.is_relay]
            if relay_idxs and len(frontiers_by_robot) >= 4 and (r_idx % 4 == 3):
                actions[rid] = max(relay_idxs, key=lambda i: cands[i].relay_gain)
            elif explore_idxs:
                actions[rid] = min(explore_idxs, key=lambda i: cands[i].dist_m)
            else:
                actions[rid] = relay_idxs[0]
        return actions


class RandomFrontierPolicy:
    """Each robot uniformly samples a candidate frontier from its own belief map."""

    name = "RandomFrontier"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def select_actions(
        self, frontiers_by_robot: dict[str, list[FrontierCandidate]]
    ) -> dict[str, int]:
        actions: dict[str, int] = {}
        for rid, cands in frontiers_by_robot.items():
            explore_idxs = [i for i, c in enumerate(cands) if not c.is_relay]
            if not explore_idxs:
                continue
            actions[rid] = int(self.rng.choice(explore_idxs))
        return actions
