"""Decentralized heuristic baselines for comparing emergent SNN cooperation."""

from __future__ import annotations

import numpy as np

from neuromesh.core.types import FrontierCandidate


class GreedyNearestFrontierPolicy:
    """Each robot independently picks the nearest frontier on its own belief map."""

    name = "GreedyNearest"

    def select_actions(
        self, frontiers_by_robot: dict[str, list[FrontierCandidate]]
    ) -> dict[str, int]:
        actions: dict[str, int] = {}
        for rid, cands in frontiers_by_robot.items():
            if not cands:
                continue
            best_idx = min(range(len(cands)), key=lambda i: cands[i].dist_m)
            actions[rid] = best_idx
        return actions


class RandomFrontierPolicy:
    """Each robot uniformly samples a frontier from its own belief map."""

    name = "RandomFrontier"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def select_actions(
        self, frontiers_by_robot: dict[str, list[FrontierCandidate]]
    ) -> dict[str, int]:
        actions: dict[str, int] = {}
        for rid, cands in frontiers_by_robot.items():
            if not cands:
                continue
            actions[rid] = int(self.rng.integers(0, len(cands)))
        return actions
