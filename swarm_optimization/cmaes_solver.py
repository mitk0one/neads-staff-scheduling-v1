# swarm_optimization/cmaes_solver.py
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
class CMAESConfig:
    elite_frac: float = 0.25
    sigma_init: float = 0.30
    min_sigma: float = 1e-3
    diag_init: float = 1.0

    hidden_sizes: tuple[int, ...] = (128, 128)
    activation: str = "tanh"
    seed: int = 123


class CMAESSolver:
    """Separable (diagonal) CMA-ES, inherits global budget."""

    def __init__(self, inst, *, config: CMAESConfig, evaluate_fn: Callable[..., Tuple[float, dict]]):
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
        lam = max(4, int(population_size))  # CMA-ES needs at least a few samples
        mu = max(1, int(round(float(self.cfg.elite_frac) * lam)))

        n_dim = int(self.net.num_params)

        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        w = w / np.sum(w)
        mu_eff = 1.0 / np.sum(w * w)

        c_sigma = (mu_eff + 2.0) / (n_dim + mu_eff + 5.0)
        d_sigma = 1.0 + 2.0 * max(0.0, np.sqrt((mu_eff - 1.0) / (n_dim + 1.0)) - 1.0) + c_sigma
        c_c = (4.0 + mu_eff / n_dim) / (n_dim + 4.0 + 2.0 * mu_eff / n_dim)
        c1 = 2.0 / ((n_dim + 1.3) ** 2 + mu_eff)
        c_mu = min(
            1.0 - c1,
            2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n_dim + 2.0) ** 2 + mu_eff),
        )

        sigma = max(float(self.cfg.sigma_init), float(self.cfg.min_sigma))

        m = rng.normal(0.0, 0.05, size=(n_dim,)).astype(np.float64)
        C = float(self.cfg.diag_init) * np.ones((n_dim,), dtype=np.float64)

        p_sigma = np.zeros((n_dim,), dtype=np.float64)
        p_c = np.zeros((n_dim,), dtype=np.float64)

        best_pen = float("inf")
        best_sch: Optional[Schedule] = None

        for it in range(iters):
            t0 = time.perf_counter()

            z = rng.standard_normal(size=(lam, n_dim)).astype(np.float64)
            y = z * np.sqrt(C)[None, :]
            x = m[None, :] + sigma * y

            penalties = np.zeros((lam,), dtype=np.float64)
            schedules: list[Optional[Schedule]] = [None] * lam

            for k in range(lam):
                pen, sch = self._eval(x[k], genome_id=30_000 + k, gen_idx=it, gen_total=iters)
                penalties[k] = pen
                schedules[k] = sch

            idx = np.argsort(penalties)
            elites = idx[:mu]

            if float(penalties[idx[0]]) < best_pen:
                best_pen = float(penalties[idx[0]])
                best_sch = schedules[idx[0]]

            x_mu = np.zeros((n_dim,), dtype=np.float64)
            y_mu = np.zeros((n_dim,), dtype=np.float64)

            for i, k in enumerate(elites):
                x_mu += w[i] * x[k]
                y_mu += w[i] * y[k]

            m_old = m.copy()
            m = x_mu

            inv_sqrt_C = 1.0 / np.sqrt(C + 1e-12)
            p_sigma = (1.0 - c_sigma) * p_sigma + np.sqrt(c_sigma * (2.0 - c_sigma) * mu_eff) * (
                inv_sqrt_C * (m - m_old) / max(sigma, 1e-12)
            )

            norm_p = float(np.linalg.norm(p_sigma))
            expected_norm = np.sqrt(n_dim) * (1.0 - 1.0 / (4.0 * n_dim) + 1.0 / (21.0 * n_dim * n_dim))
            sigma *= np.exp((c_sigma / d_sigma) * ((norm_p / expected_norm) - 1.0))
            sigma = max(sigma, float(self.cfg.min_sigma))

            denom = np.sqrt(1.0 - (1.0 - c_sigma) ** (2.0 * (it + 1)))
            lhs = norm_p / max(denom, 1e-12)
            rhs = (1.4 + 2.0 / (n_dim + 1.0)) * expected_norm
            h_sigma = 1.0 if lhs < rhs else 0.0

            p_c = (1.0 - c_c) * p_c + h_sigma * np.sqrt(c_c * (2.0 - c_c) * mu_eff) * (
                (m - m_old) / max(sigma, 1e-12)
            )

            C = (1.0 - c1 - c_mu) * C + c1 * (p_c * p_c)
            for i, k in enumerate(elites):
                C += c_mu * w[i] * (y[k] * y[k])
            C = np.maximum(C, 1e-12)

            dt = time.perf_counter() - t0
            if verbose:
                print(
                    f"Iteration {it+1}/{iters}: best_penalty={best_pen:,.0f}  "
                    f"sigma={sigma:.4f}  (lambda={lam}, mu={mu}, iter_time={dt:,.2f}s)"
                )

        if best_sch is None:
            best_sch = [["Off" for _ in range(self.inst.horizon)] for _ in range(len(self.inst.nurse_ids))]
            best_pen = float(self.evaluate_fn(best_sch, self.inst, return_breakdown=False))

        return best_sch, float(best_pen)
