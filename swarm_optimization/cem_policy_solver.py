# swarm_optimization/cem_policy_solver.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import os
import time

import numpy as np

from swarm_optimization.policy_builder import build_schedule_with_policy_params
from swarm_optimization.policy_network import FixedMLPPolicy

Schedule = list[list[str]]


@dataclass(frozen=True)
class CEMPolicyConfig:
    elite_frac: float = 0.20
    lr_mean: float = 0.70
    lr_std: float = 0.40
    init_std: float = 0.50
    min_std: float = 0.02

    hidden_sizes: tuple[int, ...] = (128, 128)
    activation: str = "tanh"
    seed: int = 123


class CEMPolicySolver:
    """CEM in policy-weight space, inherits global budget."""

    def __init__(self, inst, *, config: CEMPolicyConfig, evaluate_fn: Callable[..., Tuple[float, dict]]):
        self.inst = inst
        self.cfg = config
        self.evaluate_fn = evaluate_fn

        A = 1 + len(inst.shifts)

        dummy = [["Off" for _ in range(inst.horizon)] for _ in range(len(inst.nurse_ids))]
        from nurse_rostering.neat_interface import compute_state_features
        input_dim = len(compute_state_features(dummy, inst, 0, 0))

        self.net = FixedMLPPolicy(
            input_dim=input_dim,
            output_dim=A,
            hidden_sizes=self.cfg.hidden_sizes,
            activation=self.cfg.activation,
        )

    def _set_generation_env(self, idx: int, total: int) -> None:
        os.environ["NURSE_POLICY_GENERATION_IDX"] = str(int(idx))
        os.environ["NRP_POLICY_GENERATION_IDX"] = str(int(idx))
        os.environ["NURSE_POLICY_GENERATION_TOTAL"] = str(int(total))
        os.environ["NRP_POLICY_GENERATION_TOTAL"] = str(int(total))

    def _eval(self, theta: np.ndarray, *, genome_id: int, gen_idx: int, gen_total: int) -> Tuple[float, Schedule]:
        self._set_generation_env(gen_idx, gen_total)
        sch = build_schedule_with_policy_params(
            self.net,
            theta,
            self.inst,
            genome_id=genome_id,
            generation_idx=gen_idx,
            generation_total=gen_total,
        )
        total, _breakdown = self.evaluate_fn(sch, self.inst, return_breakdown=True)
        return float(total), sch

    def run(self, *, generations: int, population_size: int, verbose: bool = True) -> Tuple[Schedule, float]:
        rng = np.random.default_rng(int(self.cfg.seed))

        iters = int(generations)
        pop = max(4, int(population_size))
        elite_n = max(1, int(round(float(self.cfg.elite_frac) * pop)))

        n_dim = int(self.net.num_params)

        mean = rng.normal(0.0, 0.05, size=(n_dim,)).astype(np.float64)
        std = float(self.cfg.init_std) * np.ones((n_dim,), dtype=np.float64)

        best_pen = float("inf")
        best_sch: Optional[Schedule] = None

        for it in range(iters):
            t0 = time.perf_counter()

            thetas = rng.normal(loc=mean[None, :], scale=std[None, :], size=(pop, n_dim)).astype(np.float64)

            penalties = np.zeros((pop,), dtype=np.float64)
            schedules: list[Optional[Schedule]] = [None] * pop

            for k in range(pop):
                pen, sch = self._eval(thetas[k], genome_id=40_000 + k, gen_idx=it, gen_total=iters)
                penalties[k] = pen
                schedules[k] = sch

            idx = np.argsort(penalties)
            elites = thetas[idx[:elite_n]]

            if float(penalties[idx[0]]) < best_pen:
                best_pen = float(penalties[idx[0]])
                best_sch = schedules[idx[0]]

            elite_mean = elites.mean(axis=0)
            elite_std = elites.std(axis=0)

            mean = (1.0 - float(self.cfg.lr_mean)) * mean + float(self.cfg.lr_mean) * elite_mean
            std = (1.0 - float(self.cfg.lr_std)) * std + float(self.cfg.lr_std) * elite_std
            std = np.maximum(std, float(self.cfg.min_std))

            dt = time.perf_counter() - t0
            if verbose:
                print(
                    f"Iteration {it+1}/{iters}: best_penalty={best_pen:,.0f}  "
                    f"elite={elite_n}/{pop}  std_med={float(np.median(std)):.4f}  (iter_time={dt:,.2f}s)"
                )

        if best_sch is None:
            best_sch = [["Off" for _ in range(self.inst.horizon)] for _ in range(len(self.inst.nurse_ids))]
            best_pen = float(self.evaluate_fn(best_sch, self.inst, return_breakdown=False))

        return best_sch, float(best_pen)
