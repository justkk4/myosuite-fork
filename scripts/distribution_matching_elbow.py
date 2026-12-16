# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Muscle-actuated check of ``myosuite.terms.distribution_reward``: the elbow of ``myoElbowPose1D6MRandom-v0`` on mjlab
trained to match a distribution of its joint angle.

The task's own rewards and its ``pose_diverged`` termination are removed, so the term is the only reward, and the
episode is 10 s, so the frames after the uniform reset pose are a small share. Each run trains PPO with one reward
(``log_p`` or ``ratio``, as in ``scripts/distribution_matching_demo.py``) and measures the angle of the sampled policy
over one episode of 256 envs, for the last policy and for the mixture of snapshots of the last half of training. The
pass criteria are the demo's.

The training env logs, per step, the frames whose log ratio ``r`` lies beyond the bound ``c`` and the feature's
moments, in ``train_stats.npz`` beside the checkpoints. The summary gives the share of frames the bound clips early and
late in training, and how far the feature's per-iteration mean moves in the last half. ``--bound tanh`` pays
``c * tanh(r / c)`` in place of the clip.

It trains and evaluates on a CUDA GPU (about 10 min per run)::

    python scripts/distribution_matching_elbow.py --reward ratio --seed 0 --json out.json
"""

from __future__ import annotations

import argparse
import functools
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from myosuite.terms.distribution_reward import (
    DistributionMatchingCfg,
    GaussianMixtureSpec,
)
from myosuite.utils.policy_mixture import PolicyMixture, select_snapshots

ENV_ID = "myoElbowPose1D6MRandom-v0"
TARGETS = {
    "gaussian": GaussianMixtureSpec.from_gaussian(
        [1.1], [[0.09]], feature_names=("elbow angle (rad)",)
    ),
    "bimodal": GaussianMixtureSpec.from_components(
        [0.5, 0.5],
        [[0.6], [1.6]],
        [[[0.0225]], [[0.0225]]],
        feature_names=("elbow angle (rad)",),
    ),
}
EPISODE_S, EVAL_ENVS, SNAPSHOTS = 10.0, 256, 10
TRAIN_LOG: list[Any] = []  # the logged terms of the envs built while training


def elbow_angle(accessor: Any, task_state: dict[str, Any]) -> Any:
    """The elbow's joint angle, ``(N, 1)``."""
    return accessor.joint_pos()[..., :1]


@functools.cache
def logged_term() -> type:
    """``mdp.DistributionMatchingReward`` with a ``bound`` parameter (``clip`` or ``tanh``) that logs each step's
    frames, those with ``r < -c`` and ``r > c``, and the sums of the feature and its square, on the device."""
    import torch

    from myosuite.envs.myo.backends.mjlab.tasks import mdp
    from myosuite.terms.distribution_reward import distribution_matching_reward

    class LoggedDistributionReward(mdp.DistributionMatchingReward):
        def __init__(self, cfg: Any, env: Any) -> None:
            super().__init__(cfg, env)
            self.rows: Any = None
            self.n = 0
            TRAIN_LOG.append(self)

        def __call__(
            self,
            env: Any,
            distribution: DistributionMatchingCfg,
            entity_name: str = "robot",
            task_state: Any = None,
            bound: str = "clip",
        ) -> Any:
            state = {} if task_state is None else task_state(env)
            out = distribution_matching_reward(
                self._accessor, state, distribution=distribution
            )
            # the estimator's temporaries grow with its buffer while it fills, and PyTorch
            # caches each size; Windows then spills into system RAM instead of failing
            if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 2**31:
                torch.cuda.empty_cache()
            x = distribution.feature(self._accessor, state)[:, 0]
            r, c = out["log_p"] - out["log_q"], distribution.clip
            counted = torch.isfinite(x)
            xs = torch.where(counted, x, 0.0)
            row = torch.stack(
                [
                    counted.float().sum(),
                    (counted & (r < -c)).float().sum(),
                    (counted & (r > c)).float().sum(),
                    xs.float().sum(),
                    (xs * xs).float().sum(),
                ]
            )
            if self.rows is None or self.n == len(self.rows):
                grown = torch.zeros((max(2 * self.n, 4096), 5), device=x.device)
                if self.rows is not None:
                    grown[: self.n] = self.rows
                self.rows = grown
            self.rows[self.n] = row
            self.n += 1
            if bound == "tanh":
                return torch.where(counted, c * torch.tanh(r / c), 0.0)
            return out["dense"]

    return LoggedDistributionReward


def train_summary(path: Path) -> dict[str, Any]:
    """The share of frames below ``-c`` and above ``c`` in iterations 0-9, 10-99 and the last 100, and the per-iteration
    mean and SD of the feature."""
    z = np.load(path)
    t = int(z["steps_per_iteration"])
    k = len(z["rows"]) // t
    frames, below, above, sx, sxx = z["rows"][: k * t].reshape(k, t, 5).sum(1).T
    mean = sx / frames
    sd = np.sqrt(np.maximum(sxx / frames - mean**2, 0.0))

    def share(a: int, b: int) -> dict[str, float]:
        f = frames[a:b].sum()
        return {
            "below": float(below[a:b].sum() / f),
            "above": float(above[a:b].sum() / f),
        }

    half = k // 2
    return {
        "clipped_first_10": share(0, min(10, k)),
        "clipped_10_to_100": share(min(10, k - 1), min(100, k)),
        "clipped_last_100": share(max(k - 100, 0), k),
        "iteration_mean_sd_last_half": float(mean[half:].std()),
        "iteration_mean": [round(float(m), 5) for m in mean],
        "iteration_sd": [round(float(s), 5) for s in sd],
    }


def env_cfg(
    target: str,
    reward: str,
    bandwidth_scale: float,
    num_envs: int,
    capacity: int = 4096,
    bound: str | None = None,
) -> Any:
    """The elbow task with the distribution term as its only reward; with a *bound*, the logged term."""
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.tasks.registry import load_env_cfg

    from distribution_matching_demo import make_estimator

    from myosuite.envs.myo.backends.mjlab.tasks import mdp

    cfg = load_env_cfg(ENV_ID)
    estimator = (
        make_estimator("kernel", bandwidth_scale, capacity)
        if reward == "ratio"
        else None
    )
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = EPISODE_S
    cfg.terminations.pop("pose_diverged")
    params: dict[str, Any] = {
        "distribution": DistributionMatchingCfg(
            feature=elbow_angle, target=TARGETS[target], estimator=estimator
        )
    }
    if bound is not None:
        params["bound"] = bound
    cfg.rewards = {
        "distribution": RewardTermCfg(
            func=mdp.DistributionMatchingReward if bound is None else logged_term(),
            weight=1.0,
            params=params,
        )
    }
    return cfg


def rollout(cfg: Any, paths: list[Path], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Angles ``(EVAL_ENVS, steps)`` of one episode of the sampled policies in *paths*, one per env, and each env's
    index into *paths*."""
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from myosuite.envs.myo.backends.mjlab.mjlab_env_base import MjlabEntityAccessor
    from myosuite.utils.rslrl_policy import load_rslrl_policy

    cfg.seed = seed
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        policies = [
            load_rslrl_policy(p, env.action_manager.total_action_dim).to("cuda:0")
            for p in paths
        ]
        mixture = PolicyMixture(policies, EVAL_ENVS, seed)
        accessor = MjlabEntityAccessor(env, "robot")
        obs, _ = env.reset()
        angles = []
        with torch.no_grad():
            for _ in range(env.max_episode_length - 1):
                action = mixture.apply(lambda p, o: p.sample(o), obs["actor"])
                obs = env.step(action)[0]
                angles.append(
                    elbow_angle(accessor, {})[:, 0].cpu().numpy()
                )  # the reward's feature
        return np.stack(angles, axis=1).astype(np.float64), mixture.index.copy()
    finally:
        env.close()


def run(
    target: str,
    reward: str,
    seed: int,
    iterations: int,
    num_envs: int,
    bandwidth_scale: float,
    log_dir: Path,
    capacity: int = 4096,
    bound: str = "clip",
) -> list[dict[str, Any]]:
    """Train one policy (skipped when *log_dir* holds the final checkpoint) and measure the angle it reaches."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("MUJOCO_GL", "egl")
    import myosuite.envs.myo.backends.mjlab  # noqa: F401  (registers the twins)
    from distribution_matching_demo import measure
    from train_mjlab import TrainConfig, run_train

    if not (log_dir / f"model_{iterations - 1}.pt").exists():
        train = TrainConfig.from_task(ENV_ID)
        train.agent.seed = seed
        train.agent.max_iterations = iterations
        train.agent.logger = "tensorboard"
        train.agent.save_interval = max(iterations // (2 * SNAPSHOTS), 1)
        cfg = TrainConfig(
            env=env_cfg(target, reward, bandwidth_scale, num_envs, capacity, bound),
            agent=train.agent,
            stop_on_success=False,
        )
        TRAIN_LOG.clear()
        run_train(ENV_ID, cfg, log_dir)
        term = max(TRAIN_LOG, key=lambda term: term.n)
        np.savez(
            log_dir / "train_stats.npz",
            rows=term.rows[: term.n].double().cpu().numpy(),
            steps_per_iteration=train.agent.num_steps_per_env,
        )

    spec = TARGETS[target]
    reference = spec.sample(100_000, np.random.default_rng(seed))[:, 0]
    snapshots = select_snapshots(log_dir, SNAPSHOTS, last=0.5)
    common = {
        "target": target,
        "reward": reward,
        "seed": seed,
        "iterations": iterations,
        "num_envs": num_envs,
        "bandwidth_scale": bandwidth_scale if reward == "ratio" else None,
        "capacity": capacity if reward == "ratio" else None,
        "bound": bound,
        **train_summary(log_dir / "train_stats.npz"),
    }
    out = []
    for readout, paths in (("last", snapshots[-1:]), ("average", snapshots)):
        # the estimator plays no part in the measurement, so the evaluation env has none
        angles, index = rollout(
            env_cfg(target, "log_p", 1.0, EVAL_ENVS), paths, 10_000 + seed
        )
        extra = {}
        if len(paths) > 1:
            means = [float(angles[index == k].mean()) for k in range(len(paths))]
            extra = {"snapshot_means": means, "snapshot_mean_sd": float(np.std(means))}
        out.append(
            {
                **common,
                "readout": readout,
                "snapshots": [p.name for p in paths],
                **extra,
                **measure(angles, spec, reward, reference, seed),
            }
        )
    return out


def main() -> None:
    """Run one condition and print (and optionally save) its measures."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--target", choices=sorted(TARGETS), default="bimodal")
    p.add_argument("--reward", choices=("log_p", "ratio"), default="ratio")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--bandwidth-scale", type=float, default=0.3)
    p.add_argument(
        "--capacity", type=int, default=4096, help="the kernel density's capacity"
    )
    p.add_argument("--bound", choices=("clip", "tanh"), default="clip")
    p.add_argument("--log-dir", type=Path, default=None)
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args()
    name = f"{args.target}_{args.reward}_seed{args.seed}_it{args.iterations}_envs{args.num_envs}"
    if args.reward == "ratio":
        name += f"_bw{args.bandwidth_scale:g}"  # a finished run is reused only with its own settings
        name += f"_cap{args.capacity}" if args.capacity != 4096 else ""
    name += "_tanh" if args.bound == "tanh" else ""
    log_dir = args.log_dir or Path("logs") / "distribution_matching_elbow" / name
    results = run(
        args.target,
        args.reward,
        args.seed,
        args.iterations,
        args.num_envs,
        args.bandwidth_scale,
        log_dir,
        args.capacity,
        args.bound,
    )
    for r in results:
        print(
            f"{r['target']} {r['reward']} seed {r['seed']} {r['readout']}: mean {r['mean']:.3f}, "
            f"SD ratio {r['sd_ratio']:.2f}, within-component {r['within_sd_ratio']:.2f}, "
            f"W1 {r['w1_in_target_sd']:.3f} target SD, {'pass' if r['passes'] else 'FAIL'}"
        )
    r = results[0]
    print(
        "clipped (below, above): "
        + ", ".join(
            f"{k[8:]} {r[k]['below']:.4f} {r[k]['above']:.4f}"
            for k in ("clipped_first_10", "clipped_10_to_100", "clipped_last_100")
        )
        + f"; SD of the per-iteration mean, last half: {r['iteration_mean_sd_last_half']:.4f}"
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
