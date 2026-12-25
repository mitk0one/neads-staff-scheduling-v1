# swarm_optimization/es_solver.py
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
class ESConfig:
    sigma: float = 0.10
    learning_rate: float = 0.02
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.0

    hidden_sizes: tuple[int, ...] = (128, 128)
    activation: str = "tanh"

    seed: int = 123


class ESSolver:
    def __init__(self, inst, *, config: ESConfig, evaluate_fn: Callable[..., Tuple[float, dict]]):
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

    def _evaluate_theta(
        self,
        theta: np.ndarray,
        *,
        genome_id: int,
        gen_idx: int,
        gen_total: int,
    ) -> Tuple[float, Schedule]:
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
        pop_total = max(2, int(population_size))
        n_dirs = (pop_total + 1) // 2

        theta = rng.normal(0.0, 0.05, size=(self.net.num_params,)).astype(np.float64)
        m = np.zeros_like(theta)
        v = np.zeros_like(theta)

        # Track *final iteration* best (overwritten each iteration)
        final_best_pen = float("inf")
        final_best_sch: Optional[Schedule] = None

        sigma = float(self.cfg.sigma)
        lr = float(self.cfg.learning_rate)
        b1 = float(self.cfg.beta1)
        b2 = float(self.cfg.beta2)
        eps_adam = float(self.cfg.eps)
        wd = float(self.cfg.weight_decay)

        for it in range(iters):
            t0 = time.perf_counter()

            eps = rng.standard_normal(size=(n_dirs, theta.size)).astype(np.float64)

            penalties_pos = np.zeros((n_dirs,), dtype=np.float64)
            penalties_neg = np.zeros((n_dirs,), dtype=np.float64)

            # Best within THIS iteration
            iter_best_pen = float("inf")
            iter_best_sch: Optional[Schedule] = None

            for i in range(n_dirs):
                pen_p, sch_p = self._evaluate_theta(
                    theta + sigma * eps[i], genome_id=10_000 + i, gen_idx=it, gen_total=iters
                )
                pen_n, sch_n = self._evaluate_theta(
                    theta - sigma * eps[i], genome_id=20_000 + i, gen_idx=it, gen_total=iters
                )
                penalties_pos[i] = pen_p
                penalties_neg[i] = pen_n

                if pen_p < iter_best_pen:
                    iter_best_pen = float(pen_p)
                    iter_best_sch = sch_p
                if pen_n < iter_best_pen:
                    iter_best_pen = float(pen_n)
                    iter_best_sch = sch_n

            r_pos = -penalties_pos
            r_neg = -penalties_neg

            r_all = np.concatenate([r_pos, r_neg], axis=0)
            r_mean = float(r_all.mean())
            r_std = float(r_all.std() + 1e-8)
            r_pos = (r_pos - r_mean) / r_std
            r_neg = (r_neg - r_mean) / r_std

            grad = np.zeros_like(theta)
            for i in range(n_dirs):
                grad += (r_pos[i] - r_neg[i]) * eps[i]
            grad /= (2.0 * n_dirs * max(sigma, 1e-12))

            if wd > 0.0:
                grad -= wd * theta

            m = b1 * m + (1.0 - b1) * grad
            v = b2 * v + (1.0 - b2) * (grad * grad)
            m_hat = m / (1.0 - (b1 ** (it + 1)))
            v_hat = v / (1.0 - (b2 ** (it + 1)))
            theta = theta + lr * (m_hat / (np.sqrt(v_hat) + eps_adam))

            pen_mean, sch_mean = self._evaluate_theta(theta, genome_id=999, gen_idx=it, gen_total=iters)
            if pen_mean < iter_best_pen:
                iter_best_pen = float(pen_mean)
                iter_best_sch = sch_mean

            # FINAL overwrite
            final_best_pen = float(iter_best_pen)
            final_best_sch = iter_best_sch

            dt = time.perf_counter() - t0
            if verbose:
                approx_evals = 2 * n_dirs + 1
                print(
                    f"Iteration {it+1}/{iters}: best penalty = {final_best_pen:,.0f}  "
                    f"(evals≈{approx_evals} per iter, iter_time={dt:,.2f}s)"
                )

        if final_best_sch is None:
            final_best_sch = [["Off" for _ in range(self.inst.horizon)] for _ in range(len(self.inst.nurse_ids))]
            final_best_pen = float(self.evaluate_fn(final_best_sch, self.inst, return_breakdown=False))

        return final_best_sch, float(final_best_pen)
