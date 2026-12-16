"""Summary of the elbow checks of ``scripts/distribution_matching_matrix.sh`` as two Markdown tables, per target,
bound and kernel density capacity: the share of frames beyond the bound, and the outcome of training.

Usage: ``python scripts/distribution_matching_summary.py [folder]``, by default ``logs/distribution_matching_elbow``.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

STAGES = ("clipped_first_10", "clipped_10_to_100", "clipped_last_100")


def load(folder: Path) -> dict[tuple[str, str, int], list[dict[str, Any]]]:
    """Each setting's runs, as ``{readout: result}``, from the JSON files in *folder*."""
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(folder.glob("*.json")):
        runs = {r["readout"]: r for r in json.loads(path.read_text(encoding="utf-8"))}
        last = runs["last"]
        groups[(last["target"], last["bound"], last["capacity"])].append(runs)
    return dict(sorted(groups.items()))


def tables(groups: dict[tuple[str, str, int], list[dict[str, Any]]]) -> str:
    """The clipped shares and the outcomes, means over seeds."""
    clip = [
        "| Target | Bound | Capacity | Runs | r > c, % of frames: iterations 0-9 | 10-99 | last 100 | r < -c, % (max) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    outcome = [
        "| Target | Bound | Capacity | Passes: last | mean of 10 | SD ratio (last) | W1 / target SD: last | mean of 10 "
        "| SD of iteration means (last half) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (target, bound, capacity), runs in groups.items():
        last, mean10 = [r["last"] for r in runs], [r["average"] for r in runs]
        n = len(runs)
        above = " | ".join(
            f"{100 * np.mean([r[s]['above'] for r in last]):.4f}" for s in STAGES
        )
        below = 100 * max(r[s]["below"] for r in last for s in STAGES)
        clip.append(
            f"| {target} | {bound} | {capacity} | {n} | {above} | {below:.4f} |"
        )
        outcome.append(
            f"| {target} | {bound} | {capacity} | {sum(r['passes'] for r in last)}/{n} "
            f"| {sum(r['passes'] for r in mean10)}/{n} | {np.mean([r['sd_ratio'] for r in last]):.3f} "
            f"| {np.mean([r['w1_in_target_sd'] for r in last]):.3f} "
            f"| {np.mean([r['w1_in_target_sd'] for r in mean10]):.3f} "
            f"| {np.mean([r['iteration_mean_sd_last_half'] for r in last]):.4f} |"
        )
    return "\n".join(clip) + "\n\n" + "\n".join(outcome)


if __name__ == "__main__":
    folder = Path(
        sys.argv[1] if len(sys.argv) > 1 else "logs/distribution_matching_elbow"
    )
    print(tables(load(folder)))
