# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Toy check of ``myosuite.terms.distribution_reward``: a point on a line trained with PPO to match a distribution.

The policy moves a point ``x`` on a line; its observation holds ``x`` and the phase of a 50-step cycle, so it can
realise any distribution of ``x``. Each run trains with one reward and reports the distribution of ``x`` it reaches:

- ``log_p``: ``log p*(x)`` alone. The return is largest at the mode, so the spread should collapse (the negative
  control).
- ``ratio``: ``log p*(x) - log q(x)`` with an online estimate ``q`` of the policy's own distribution. The spread
  should match the target.

Pass criteria, fixed before the first runs: with ``log_p`` the spread of ``x`` is below 0.3 of the target's; with
``ratio`` the SD is within 10% of the target's and the Wasserstein-1 distance is below 0.1 target SD, in each seed.
Changed after the first runs (2026-11-23): the spread of ``log_p`` is measured within the target's components (the
RMS distance of each ``x`` from the mean of its most likely component, over the components' pooled SD). A policy that
collapses onto both modes of a bimodal target keeps the overall SD of the target, so the overall SD does not show the
collapse.

The runs reported in docs/wiki/distribution-matching-reward.md (seeds and settings fixed before them)::

    python scripts/distribution_matching_demo.py --targets gaussian --estimator kernel --bandwidth-scale 1.0 --steps 1000000 --average-last 0.5 --snapshots 10 --eval-episodes 200 --seeds 3 4 5 6 7
    python scripts/distribution_matching_demo.py --targets bimodal --estimator kernel --bandwidth-scale 0.3 --steps 1000000 --average-last 0.5 --snapshots 10 --eval-episodes 200 --seeds 3 4 5 6 7
"""

from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from scipy import stats

from myosuite.terms.distribution_reward import (
    DistributionMatchingCfg,
    GaussianMixtureSpec,
    distribution_matching_reward,
)
from myosuite.utils.density_estimator import KernelDensity, RunningGaussian

TARGETS = {
    "gaussian": GaussianMixtureSpec.from_gaussian(
        [1.0], [[0.25]], feature_names=("x (m)",)
    ),
    "bimodal": GaussianMixtureSpec.from_components(
        [0.5, 0.5], [[-1.5], [1.5]], [[[0.16]], [[0.16]]], feature_names=("x (m)",)
    ),
}
# one Gaussian per context; the policy observes the context, drawn at each reset
CONTEXT_PARTS = [
    GaussianMixtureSpec.from_gaussian([-1.0], [[0.09]], feature_names=("x (m)",)),
    GaussianMixtureSpec.from_gaussian([1.0], [[0.36]], feature_names=("x (m)",)),
]
TARGETS["percontext"] = GaussianMixtureSpec.stack(CONTEXT_PARTS)
DEFAULT_ESTIMATOR = {
    "gaussian": "running_gaussian",
    "bimodal": "kernel",
    "percontext": "kernel",
}


def make_estimator(
    name: str, bandwidth_scale: float, capacity: int = 4096
) -> RunningGaussian | KernelDensity:
    """The estimate of the policy's own distribution: ``running_gaussian`` or ``kernel``."""
    if name == "running_gaussian":
        return RunningGaussian(1, decay=0.9999)
    return KernelDensity(1, capacity=capacity, bandwidth_scale=bandwidth_scale)


PERIOD, EPISODE, STEP = 50, 200, 0.2


class _Point:
    """The accessor the reward term reads: the array module and the point's position."""

    def __init__(self) -> None:
        self.x = np.zeros(1)

    def array_module(self) -> Any:
        return np


class PointEnv(gym.Env):
    """A point on ``[-4, 4]`` moved by ``STEP`` times the action; rewarded by the distribution term.

    With *contexts* the env draws a context at each reset, observes it and passes it to the term
    (``task_state["c"]``). With *mask_half* only the frames of the second half of an episode count
    (``task_state["counted"]``), and the observation holds the episode's progress.
    """

    def __init__(
        self, cfg: DistributionMatchingCfg, contexts: int = 0, mask_half: bool = False
    ) -> None:
        self.cfg, self.point = cfg, _Point()
        self.contexts, self.mask_half = contexts, mask_half
        dim = 3 + (contexts > 0) + mask_half
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.t = self.c = 0

    def _obs(self) -> np.ndarray:
        phase = 2.0 * np.pi * self.t / PERIOD
        obs = [self.point.x[0], np.sin(phase), np.cos(phase)]
        obs += [float(self.c)] if self.contexts else []
        obs += [self.t / EPISODE] if self.mask_half else []
        return np.array(obs, dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self.t = 0
        self.c = int(self.np_random.integers(self.contexts)) if self.contexts else 0
        self.point.x = self.np_random.uniform(-1.0, 1.0, 1)
        return self._obs(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        self.point.x = np.clip(
            self.point.x + STEP * np.clip(action, -1.0, 1.0), -4.0, 4.0
        )
        self.t += 1
        state = {"c": self.c, "counted": self.t > EPISODE // 2}
        out = distribution_matching_reward(self.point, state, distribution=self.cfg)
        return (
            self._obs(),
            float(out["dense"]),
            False,
            self.t >= EPISODE,
            {"log_p": float(out["log_p"])},
        )


def within_sd_ratio(x: np.ndarray, spec: GaussianMixtureSpec) -> float:
    """RMS distance of each ``x`` from the mean of its most likely component, over the components' pooled SD."""
    means, sds = spec.means[:, 0], np.sqrt(spec.covariances[:, 0, 0])
    log_resp = (
        np.log(spec.weights) - np.log(sds) - 0.5 * ((x[:, None] - means) / sds) ** 2
    )
    nearest = means[np.argmax(log_resp, axis=1)]
    return float(
        np.sqrt(np.mean((x - nearest) ** 2)) / np.sqrt(np.sum(spec.weights * sds**2))
    )


def _rollouts(
    model: Any, env: PointEnv, seeds: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """The positions ``(episodes, EPISODE)`` of *model*'s stochastic policy, one episode per seed, and each
    episode's context."""
    xs, cs = np.empty((len(seeds), EPISODE)), np.empty(len(seeds), dtype=int)
    for e, s in enumerate(seeds):
        obs, _ = env.reset(seed=s)
        cs[e] = env.c
        for i in range(EPISODE):
            action, _ = model.predict(obs, deterministic=False)
            obs, *_ = env.step(action)
            xs[e, i] = env.point.x[0]
    return xs, cs


def measure(
    x: np.ndarray,
    spec: GaussianMixtureSpec,
    reward: str,
    reference: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    """The distribution of the positions ``(episodes, steps)`` against the target, the pass criteria, and a 90%
    bootstrap interval of W1 over episodes (frames within an episode are correlated)."""
    flat = x.ravel()
    target_sd = float(reference.std())
    sd_ratio = float(flat.std() / target_sd)
    w1 = float(stats.wasserstein_distance(flat, reference) / target_sd)
    within = within_sd_ratio(flat, spec)
    passed = (
        within < 0.3 if reward == "log_p" else abs(sd_ratio - 1.0) <= 0.1 and w1 < 0.1
    )
    boot = stats.bootstrap(  # over episodes: frames within an episode are correlated
        (np.arange(len(x)),),
        lambda i: stats.wasserstein_distance(x[i].ravel(), reference) / target_sd,
        vectorized=False,
        method="percentile",
        confidence_level=0.9,
        n_resamples=999,
        random_state=np.random.default_rng(seed),  # also on SciPy < 1.15
    ).confidence_interval
    return {
        "mean": float(flat.mean()),
        "sd_ratio": sd_ratio,
        "within_sd_ratio": within,
        "w1_in_target_sd": w1,
        "w1_bootstrap_90": [float(boot.low), float(boot.high)],
        "episode_means": [float(m) for m in x.mean(1)],
        "passes": bool(passed),
    }


def run(
    target: str,
    reward: str,
    seed: int,
    steps: int,
    estimator_name: str = "auto",
    bandwidth_scale: float = 1.0,
    average_last: float = 0.0,
    snapshots: int = 10,
    eval_episodes: int = 20,
    mask_half: bool = False,
    capacity: int = 4096,
) -> list[dict[str, Any]]:
    """Train one PPO policy and measure the distribution of ``x`` it reaches.

    The ``last`` readout runs the final policy for *eval_episodes* episodes. With *average_last* > 0 the ``average``
    readout runs the mixture of *snapshots* policies saved evenly over the last *average_last* of training,
    *eval_episodes* episodes in all: the historical averaging of Lee et al. (2019), whose distribution converges where the last policy need not.
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env

    class Snapshots(BaseCallback):
        """Saves the policy over the last part of training, at most once per rollout: PPO updates the policy once per
        rollout, so two saves within one would be the same policy."""

        def __init__(self) -> None:
            super().__init__()
            self.every = steps * average_last / snapshots
            self.next = steps * (1.0 - average_last) + self.every
            self.saved: list[dict[str, Any]] = []

        def _on_step(self) -> bool:
            return True

        def _on_rollout_end(self) -> None:
            if (
                average_last > 0
                and len(self.saved) < snapshots
                and self.num_timesteps >= self.next
            ):
                self.saved.append(copy.deepcopy(self.model.policy.state_dict()))
                self.next += self.every

    spec = TARGETS[target]
    contexts = spec.n_contexts or 0
    if estimator_name == "auto":
        estimator_name = DEFAULT_ESTIMATOR[target]
    estimator: Any = None
    if reward == "ratio":
        estimator = [
            make_estimator(estimator_name, bandwidth_scale, capacity)
            for _ in range(max(contexts, 1))
        ]
        estimator = estimator if contexts else estimator[0]
    cfg = DistributionMatchingCfg(
        feature=lambda a, state: a.x,
        target=spec,
        estimator=estimator,
        context_key="c" if contexts else None,
        mask_key="counted" if mask_half else None,
    )
    # one estimator (one per context) for the four envs
    envs = make_vec_env(lambda: PointEnv(cfg, contexts, mask_half), n_envs=4, seed=seed)
    saver = Snapshots()
    model = PPO("MlpPolicy", envs, seed=seed, verbose=0, device="cpu").learn(
        steps, callback=saver
    )
    for est in estimator if isinstance(estimator, list) else [estimator]:
        if est is not None:
            est.freeze()
    env = PointEnv(cfg, contexts, mask_half)
    common = {
        "target": target,
        "reward": reward,
        "estimator": estimator_name if reward == "ratio" else None,
        "bandwidth_scale": bandwidth_scale,
        "capacity": capacity if estimator_name == "kernel" else None,
        "mask_half": mask_half,
        "seed": seed,
    }

    def measured(x: np.ndarray, c: np.ndarray) -> list[dict[str, Any]]:
        """The measures of the counted frames, one entry per context."""
        x = x[:, EPISODE // 2 :] if mask_half else x
        rng = np.random.default_rng(seed)
        if not contexts:
            reference = spec.sample(100_000, rng)[:, 0]
            return [measure(x, spec, reward, reference, seed)]
        return [
            {
                "context": k,
                "episodes": int((c == k).sum()),
                **measure(
                    x[c == k],
                    CONTEXT_PARTS[k],
                    reward,
                    spec.sample(100_000, rng, context=k)[:, 0],
                    seed,
                ),
            }
            for k in range(contexts)
        ]

    last, last_c = _rollouts(model, env, [10_000 + e for e in range(eval_episodes)])
    out = [{**common, "readout": "last", **m} for m in measured(last, last_c)]
    if saver.saved:
        parts, part_cs = [], []
        k = len(
            saver.saved
        )  # fewer than asked when the snapshots fall in fewer rollouts
        base, extra = divmod(
            eval_episodes, k
        )  # all eval_episodes, the remainder to the first snapshots
        for i, state in enumerate(saver.saved):
            model.policy.load_state_dict(state)
            each = base + (i < extra)
            first = 20_000 + base * i + min(i, extra)
            xs, cs = _rollouts(model, env, [first + e for e in range(each)])
            parts.append(xs)
            part_cs.append(cs)
        means = [float(x.mean()) for x in parts]
        out += [
            {
                **common,
                "readout": "average",
                "snapshots": len(parts),
                "snapshot_means": means,
                "snapshot_mean_sd": float(np.std(means)),
                **m,
            }
            for m in measured(np.concatenate(parts), np.concatenate(part_cs))
        ]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--targets", nargs="+", default=list(TARGETS), choices=list(TARGETS)
    )
    parser.add_argument(
        "--rewards", nargs="+", default=["log_p", "ratio"], choices=["log_p", "ratio"]
    )
    parser.add_argument(
        "--estimator",
        default="auto",
        choices=["auto", "running_gaussian", "kernel"],
        help="auto: running_gaussian for the Gaussian target, kernel for the bimodal one",
    )
    parser.add_argument(
        "--bandwidth-scale", type=float, default=1.0, help="factor on Scott's bandwidth"
    )
    parser.add_argument(
        "--average-last",
        type=float,
        default=0.0,
        help="fraction of training whose snapshots are averaged (0: off)",
    )
    parser.add_argument(
        "--snapshots", type=int, default=10, help="policies saved for the average"
    )
    parser.add_argument(
        "--eval-episodes", type=int, default=20, help="episodes of each readout"
    )
    parser.add_argument(
        "--mask-half",
        action="store_true",
        help="count only the second half of each episode (mask_key)",
    )
    parser.add_argument(
        "--capacity", type=int, default=4096, help="the kernel density's capacity"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.average_last > 0 and args.snapshots > args.eval_episodes:
        parser.error(
            "--snapshots must not exceed --eval-episodes: each snapshot runs at least one episode"
        )
    jobs = [
        (
            t,
            r,
            s,
            args.steps,
            args.estimator,
            args.bandwidth_scale,
            args.average_last,
            args.snapshots,
            args.eval_episodes,
            args.mask_half,
            args.capacity,
        )
        for t in args.targets
        for r in args.rewards
        for s in args.seeds
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        results = [r for out in pool.map(run, *zip(*jobs)) for r in out]
    for r in results:
        print(
            f"{r['target']:10s} {r['reward']:6s} {r['estimator'] or '-':16s} {r['readout']:7s} seed {r['seed']}"
            f"{' context ' + str(r['context']) if 'context' in r else ''}{' masked' if r['mask_half'] else ''}: mean {r['mean']:+.2f}, SD {r['sd_ratio']:.2f} of the "
            f"target's (within components {r['within_sd_ratio']:.2f}), W1 {r['w1_in_target_sd']:.3f} target SD (90% {r['w1_bootstrap_90'][0]:.3f} to {r['w1_bootstrap_90'][1]:.3f}), {'passes' if r['passes'] else 'FAILS'}"
        )
    if args.json:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
