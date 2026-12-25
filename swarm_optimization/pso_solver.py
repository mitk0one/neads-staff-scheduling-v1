from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore

from nurse_rostering.evaluator import evaluate as default_evaluate
from nurse_rostering.instance import NurseRosteringInstance
from nurse_rostering.neat_interface import build_schedule_with_network, compute_state_features

Schedule = List[List[str]]


@dataclass
class PSOConfig:
    # Core budget
    num_particles: int = 40
    iterations: int = 200

    # PSO hyperparams
    inertia: float = 0.7298
    cognitive: float = 1.49618
    social: float = 1.49618

    # Initialization / stability
    init_scale: float = 0.10
    velocity_clip: float = 0.50
    position_clip: float = 5.0

    # Policy parameterization
    policy_type: str = "linear"  # "linear" | "mlp"
    hidden_sizes: Tuple[int, ...] = (128, 128)  # only for mlp
    activation: str = "tanh"  # "tanh" | "relu" (mlp hidden)

    # Noisy evaluation control (only matters if selection policy uses softmax sampling)
    eval_rollouts: int = 1

    # Reproducibility
    seed: int = 0


def _tanh(x: "np.ndarray") -> "np.ndarray":
    return np.tanh(x)


class _ParamPolicy:
    """Policy wrapper compatible with build_schedule_with_network().

    Exposes: activate(state)->logits aligned with shift_order:
      ["Off"] + list(inst.shifts.keys())

    This reuses your decoder logic:
      - day-by-day nurse-by-nurse build order
      - compute_state_features (69) + BuilderCache
      - argmax/softmax sampling + deterministic seeding
      - optional masking v1
      - decision-level and generation-level temperature schedules
    """

    def __init__(
        self,
        vec: "np.ndarray",
        *,
        num_inputs: int,
        num_outputs: int,
        policy_type: str,
        hidden_sizes: Sequence[int],
        activation: str,
    ):
        self.vec = vec
        self.F = int(num_inputs)
        self.A = int(num_outputs)
        self.policy_type = str(policy_type).strip().lower()
        self.hidden_sizes = tuple(int(x) for x in hidden_sizes)
        self.activation = str(activation).strip().lower()
        self._views = None
        self._build_views()

    @staticmethod
    def dim(*, num_inputs: int, num_outputs: int, policy_type: str, hidden_sizes: Sequence[int]) -> int:
        F = int(num_inputs)
        A = int(num_outputs)
        pt = str(policy_type).strip().lower()
        if pt == "linear":
            return A * F + A
        if pt == "mlp":
            hs = [int(h) for h in hidden_sizes]
            sizes = [F] + hs + [A]
            d = 0
            for i in range(len(sizes) - 1):
                d += sizes[i + 1] * sizes[i]  # W
                d += sizes[i + 1]             # b
            return int(d)
        raise ValueError(f"Unknown policy_type='{policy_type}'. Expected 'linear' or 'mlp'.")

    def set_vec(self, vec: "np.ndarray") -> None:
        self.vec = vec
        self._build_views()

    def _build_views(self) -> None:
        if np is None:
            raise RuntimeError("PSO requires numpy in this implementation.")

        v = self.vec
        if v.ndim != 1:
            v = v.reshape(-1)

        idx = 0
        if self.policy_type == "linear":
            W = v[idx: idx + self.A * self.F].reshape(self.A, self.F)
            idx += self.A * self.F
            b = v[idx: idx + self.A]
            idx += self.A
            if idx != v.size:
                raise ValueError(f"Vector dim mismatch for linear policy: used {idx}, vec has {v.size}")
            self._views = (W, b)
            return

        if self.policy_type == "mlp":
            sizes = [self.F] + list(self.hidden_sizes) + [self.A]
            Ws = []
            bs = []
            for i in range(len(sizes) - 1):
                out_dim = sizes[i + 1]
                in_dim = sizes[i]
                W = v[idx: idx + out_dim * in_dim].reshape(out_dim, in_dim)
                idx += out_dim * in_dim
                b = v[idx: idx + out_dim]
                idx += out_dim
                Ws.append(W)
                bs.append(b)
            if idx != v.size:
                raise ValueError(f"Vector dim mismatch for mlp policy: used {idx}, vec has {v.size}")
            self._views = (Ws, bs)
            return

        raise ValueError(f"Unknown policy_type='{self.policy_type}'")

    def activate(self, state: Sequence[float]) -> List[float]:
        """Return logits for each action."""
        x = np.asarray(state, dtype=np.float32)

        if self.policy_type == "linear":
            W, b = self._views  # type: ignore[misc]
            y = W @ x + b
            return y.astype(float).tolist()

        Ws, bs = self._views  # type: ignore[misc]
        h = x
        for i in range(len(Ws)):
            W = Ws[i]
            b = bs[i]
            h = W @ h + b
            if i < len(Ws) - 1:
                if self.activation == "tanh":
                    h = _tanh(h)
                elif self.activation == "relu":
                    h = np.maximum(h, 0)
                else:
                    raise ValueError(f"Unknown activation='{self.activation}'")
        return h.astype(float).tolist()


class PSOSolver:
    """Particle Swarm Optimization baseline over a fixed-topology policy.

    Closer comparison to NEAT than GA/EDA, because it searches policy parameters (continuous weights)
    rather than directly manipulating schedules.

    Two parameterizations:
      - policy_type="linear": logits = W @ features + b         (Option A)
      - policy_type="mlp":    fixed MLP over same features      (Option B)
    """

    def __init__(
        self,
        inst: NurseRosteringInstance,
        *,
        config: Optional[PSOConfig] = None,
        evaluate_fn: Callable[..., float] = default_evaluate,
    ):
        if np is None:
            raise RuntimeError("PSO baseline requires numpy (import failed).")

        self.inst = inst
        self.cfg = config or PSOConfig()
        self.evaluate_fn = evaluate_fn

        dummy = [["Off" for _ in range(inst.horizon)] for _ in range(len(inst.nurse_ids))]
        self.F = len(compute_state_features(dummy, inst, 0, 0))
        self.shift_order = ["Off"] + list(inst.shifts.keys())
        self.A = len(self.shift_order)

        self.dim = _ParamPolicy.dim(
            num_inputs=self.F,
            num_outputs=self.A,
            policy_type=self.cfg.policy_type,
            hidden_sizes=self.cfg.hidden_sizes,
        )

        self.best_schedule: Schedule = [["Off" for _ in range(inst.horizon)] for _ in range(len(inst.nurse_ids))]
        self.best_penalty: float = float("inf")

    def run(self, verbose: bool = True) -> Tuple[Schedule, float]:
        P = int(self.cfg.num_particles)
        iters = int(self.cfg.iterations)

        w = float(self.cfg.inertia)
        c1 = float(self.cfg.cognitive)
        c2 = float(self.cfg.social)

        init_scale = float(self.cfg.init_scale)
        v_clip = float(self.cfg.velocity_clip)
        x_clip = float(self.cfg.position_clip)

        rng = np.random.default_rng(int(self.cfg.seed))

        pos = rng.normal(0.0, init_scale, size=(P, self.dim)).astype(np.float32)
        vel = rng.normal(0.0, init_scale, size=(P, self.dim)).astype(np.float32)

        pbest_pos = pos.copy()
        pbest_pen = np.full((P,), np.inf, dtype=np.float64)

        gbest_pos = pos[0].copy()
        gbest_pen = float("inf")
        gbest_gid = 0
        gbest_iter = 0

        if verbose:
            print(
                f"[PSO] policy_type={self.cfg.policy_type} dim={self.dim} particles={P} iterations={iters} "
                f"eval_rollouts={self.cfg.eval_rollouts}"
            )

        policy = _ParamPolicy(
            pos[0],
            num_inputs=self.F,
            num_outputs=self.A,
            policy_type=self.cfg.policy_type,
            hidden_sizes=self.cfg.hidden_sizes,
            activation=self.cfg.activation,
        )

        for it in range(iters):
            # Evaluate particles
            for p in range(P):
                policy.set_vec(pos[p])
                pen = self._evaluate_policy(policy, particle_id=p, iter_idx=it, iter_total=iters)

                if pen < float(pbest_pen[p]):
                    pbest_pen[p] = pen
                    pbest_pos[p] = pos[p].copy()

                if pen < gbest_pen:
                    gbest_pen = float(pen)
                    gbest_pos = pos[p].copy()
                    gbest_gid = p * 1000
                    gbest_iter = it

            # Print EVERY iteration in the SAME format as other methods
            # (so runner_core._parse_best_penalty_series_from_log picks it up)
            if verbose:
                print(f"Generation {it}: best penalty = {gbest_pen:.1f}")

            # Update velocities/positions
            r1 = rng.random(size=(P, self.dim), dtype=np.float32)
            r2 = rng.random(size=(P, self.dim), dtype=np.float32)

            cognitive = c1 * r1 * (pbest_pos - pos)
            social = c2 * r2 * (gbest_pos[None, :] - pos)

            vel = w * vel + cognitive + social
            if v_clip > 0:
                vel = np.clip(vel, -v_clip, v_clip)

            pos = pos + vel
            if x_clip > 0:
                pos = np.clip(pos, -x_clip, x_clip)

        # Decode final best
        policy.set_vec(gbest_pos)
        sch = build_schedule_with_network(
            policy,
            self.inst,
            compute_state_features_fn=compute_state_features,
            genome_id=gbest_gid,
            generation_idx=gbest_iter,
            generation_total=iters,
        )

        best_total = float(self.evaluate_fn(sch, self.inst, return_breakdown=False))

        self.best_schedule = sch
        self.best_penalty = best_total

        return [row[:] for row in self.best_schedule], float(self.best_penalty)

    def _evaluate_policy(self, policy: _ParamPolicy, *, particle_id: int, iter_idx: int, iter_total: int) -> float:
        """Average multiple rollouts if decoding is stochastic (softmax sampling)."""
        R = max(1, int(self.cfg.eval_rollouts))
        penalties = []
        for r in range(R):
            gid = int(particle_id) * 1000 + int(r)
            sch = build_schedule_with_network(
                policy,
                self.inst,
                compute_state_features_fn=compute_state_features,
                genome_id=gid,
                generation_idx=int(iter_idx),
                generation_total=int(iter_total),
            )
            pen = float(self.evaluate_fn(sch, self.inst, return_breakdown=False))
            penalties.append(pen)

        return float(sum(penalties) / len(penalties))
