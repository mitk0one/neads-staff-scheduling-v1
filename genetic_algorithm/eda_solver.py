# genetic_algorithm/eda_solver.py

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from nurse_rostering.instance import NurseRosteringInstance
from nurse_rostering.evaluator import evaluate as default_evaluate


Action = str  # "Off" or shift ids (e.g. "E","D","L")


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name, None)
    if v is None:
        return default
    return str(v).strip().lower() in ("1", "true", "yes", "y", "on")


def _cosine_anneal(start: float, end: float, frac: float) -> float:
    frac = min(max(float(frac), 0.0), 1.0)
    return float(end) + 0.5 * (float(start) - float(end)) * (1.0 + math.cos(math.pi * frac))


def _apply_temperature(probs: Sequence[float], temperature: float) -> List[float]:
    """Sharpen/flatten a categorical distribution.

    We apply p_i^(1/T) then renormalize.
    - T < 1 -> sharper (more greedy)
    - T > 1 -> flatter (more exploratory)
    """
    T = max(float(temperature), 1e-8)
    power = 1.0 / T
    xs = [max(float(p), 0.0) ** power for p in probs]
    s = sum(xs)
    if s <= 0:
        return [1.0 / len(xs) for _ in xs]
    return [x / s for x in xs]


def _sample_categorical(probs: Sequence[float], rng: random.Random) -> int:
    r = rng.random()
    c = 0.0
    for i, p in enumerate(probs):
        c += float(p)
        if r <= c:
            return i
    return len(probs) - 1


@dataclass
class EDAConfig:
    # Core budget
    population_size: int = 200
    max_generations: int = 200

    # Truncation selection
    elite_frac: float = 0.20  # top 20% updates the model

    # Model update (EMA)
    learning_rate: float = 0.70  # 1.0 = replace with elite frequencies
    min_prob: float = 1e-4       # floor to avoid premature collapse

    # Sampling temperature over generations
    temperature_schedule: str = "cosine"  # constant|cosine
    temperature_start: float = 1.5
    temperature_end: float = 0.7

    # Optional constraint-aware masking (mirrors NEAT decoder masking v1)
    masking_enabled: bool = True
    mask_planned_off: bool = True
    mask_forbidden_successions: bool = True

    # Reproducibility
    seed: int = 0


class EDASolver:
    """Univariate EDA (UMDA/PBIL-style) baseline.

    This turns the baseline GA into a *policy-like* optimizer:
    - Maintains a probability model P(a | position) over the N×H decision positions.
    - Samples schedules from the model.
    - Updates the model from the best (elite) samples.

    Notes:
      *Representation/order* matches the decoder: day-by-day, nurse-by-nurse.
      Optional masking v1 is supported at sampling time (planned-off + forbidden successions).
    """

    def __init__(
        self,
        inst: NurseRosteringInstance,
        *,
        config: Optional[EDAConfig] = None,
        evaluate_fn: Callable[..., float] = default_evaluate,
    ):
        self.inst = inst
        self.evaluate_fn = evaluate_fn

        self.cfg = config or EDAConfig()

        self.nurse_ids = inst.nurse_ids
        self.N = len(self.nurse_ids)
        self.H = inst.horizon

        self.shift_ids = list(inst.shifts.keys())
        self.actions: List[Action] = ["Off"] + self.shift_ids
        self.A = len(self.actions)

        self.num_positions = self.N * self.H  # day-by-day, nurse-by-nurse

        # Planned-off map (for masking)
        planned_off_days = getattr(inst, "planned_days_off", None)
        if planned_off_days is None:
            planned_off_days = getattr(inst, "planned_day_off", None)
        if planned_off_days is None:
            planned_off_days = getattr(inst, "planned_off_days", None)
        self._planned_sets: List[set[int]] = []
        for nid in self.nurse_ids:
            s: set[int] = set()
            if isinstance(planned_off_days, dict):
                v = planned_off_days.get(nid, None)
                if isinstance(v, (set, list, tuple)):
                    s = set(v)
            self._planned_sets.append(s)

        # Masking env is respected if present (runner already sets these for NEAT)
        if os.environ.get("NURSE_DECODER_MASKING") is not None:
            self.cfg.masking_enabled = _env_bool("NURSE_DECODER_MASKING", self.cfg.masking_enabled)
        if os.environ.get("NURSE_MASK_PLANNED_OFF") is not None:
            self.cfg.mask_planned_off = _env_bool("NURSE_MASK_PLANNED_OFF", self.cfg.mask_planned_off)
        if os.environ.get("NURSE_MASK_FORBIDDEN_SUCCESSIONS") is not None:
            self.cfg.mask_forbidden_successions = _env_bool(
                "NURSE_MASK_FORBIDDEN_SUCCESSIONS", self.cfg.mask_forbidden_successions
            )

        # Probability model: probs[pos][action]
        uni = 1.0 / float(self.A)
        self.probs: List[List[float]] = [[uni for _ in range(self.A)] for _ in range(self.num_positions)]

        self.best_schedule: List[List[str]] = [["Off" for _ in range(self.H)] for _ in range(self.N)]
        self.best_penalty: float = float("inf")

        self._rng = random.Random(int(self.cfg.seed))

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------

    def run(self, verbose: bool = True) -> Tuple[List[List[str]], float]:
        pop = int(self.cfg.population_size)
        gens = int(self.cfg.max_generations)

        elite_k = max(1, int(round(float(self.cfg.elite_frac) * pop)))
        lr = float(self.cfg.learning_rate)
        lr = min(max(lr, 0.0), 1.0)

        if verbose:
            print(
                f"[EDA] positions={self.num_positions}, actions={self.actions}, pop={pop}, gens={gens}, "
                f"elite={elite_k} ({self.cfg.elite_frac:.2f}), lr={lr:.2f}"
            )
            print(
                f"[EDA] masking_enabled={self.cfg.masking_enabled} planned_off={self.cfg.mask_planned_off} "
                f"forbidden_successions={self.cfg.mask_forbidden_successions}"
            )

        # Track FINAL generation best (not best-ever)
        final_best_schedule: List[List[str]] = [["Off" for _ in range(self.H)] for _ in range(self.N)]
        final_best_penalty: float = float("inf")

        for g in range(gens):
            # Temperature schedule across generations
            if self.cfg.temperature_schedule == "constant":
                T = float(self.cfg.temperature_start)
            else:
                frac = g / (gens - 1) if gens > 1 else 0.0
                T = _cosine_anneal(self.cfg.temperature_start, self.cfg.temperature_end, frac)

            # Sample population
            sampled: List[Tuple[float, List[List[str]]]] = []
            for _ in range(pop):
                sch = self._sample_schedule(temperature=T)
                pen = float(self.evaluate_fn(sch, self.inst, return_breakdown=False))
                sampled.append((pen, sch))

            sampled.sort(key=lambda x: x[0])
            elites = sampled[:elite_k]

            # Best of THIS generation -> overwrite final
            final_best_penalty, best_sch = sampled[0]
            final_best_schedule = [row[:] for row in best_sch]

            # Update distribution/model from elites
            self._update_model(elites, lr=lr)

            # Print EVERY generation (compatible with runner_core parser)
            if verbose:
                print(f"Generation {g}: best penalty = {final_best_penalty:.1f}")

        return [row[:] for row in final_best_schedule], float(final_best_penalty)

    # ---------------------------------------------------------------------
    # Internals
    # ---------------------------------------------------------------------

    def _sample_schedule(self, *, temperature: float) -> List[List[str]]:
        sch: List[List[str]] = [["Off" for _ in range(self.H)] for _ in range(self.N)]

        # day-by-day, nurse-by-nurse
        for day in range(self.H):
            for nurse_idx in range(self.N):
                pos = day * self.N + nurse_idx

                p = self.probs[pos]
                pT = _apply_temperature(p, temperature)

                if self.cfg.masking_enabled:
                    pT = self._apply_mask_to_probs(pT, nurse_idx=nurse_idx, day=day, schedule=sch)

                a_idx = _sample_categorical(pT, self._rng)
                sch[nurse_idx][day] = self.actions[a_idx]

        return sch

    def _apply_mask_to_probs(self, probs: Sequence[float], *, nurse_idx: int, day: int, schedule: List[List[str]]) -> List[float]:
        allowed = [True] * self.A
        allowed[0] = True  # Off always allowed

        # Planned off => only Off
        if self.cfg.mask_planned_off and (day in self._planned_sets[nurse_idx]):
            for i in range(1, self.A):
                allowed[i] = False

        # Forbidden successions: yesterday -> today
        if self.cfg.mask_forbidden_successions and day > 0:
            yday = schedule[nurse_idx][day - 1]
            if yday != "Off":
                try:
                    forbidden_next = set(getattr(self.inst.shifts[yday], "forbidden_next", []))
                except Exception:
                    forbidden_next = set()
                for i in range(1, self.A):
                    act = self.actions[i]
                    if act in forbidden_next:
                        allowed[i] = False

        # Zero out disallowed and renormalize
        masked = [float(p) if ok else 0.0 for p, ok in zip(probs, allowed)]
        s = sum(masked)
        if s <= 0:
            # Safety: fall back to "Off" only
            out = [0.0 for _ in range(self.A)]
            out[0] = 1.0
            return out
        return [m / s for m in masked]

    def _update_model(self, elites: List[Tuple[float, List[List[str]]]], *, lr: float) -> None:
        # Count frequencies per position
        counts: List[List[float]] = [[0.0 for _ in range(self.A)] for _ in range(self.num_positions)]

        for _pen, sch in elites:
            for day in range(self.H):
                for nurse_idx in range(self.N):
                    pos = day * self.N + nurse_idx
                    act = sch[nurse_idx][day]
                    try:
                        a_idx = self.actions.index(act)
                    except ValueError:
                        a_idx = 0
                    counts[pos][a_idx] += 1.0

        elite_n = float(len(elites))
        minp = float(self.cfg.min_prob)
        for pos in range(self.num_positions):
            # Normalize counts to frequencies
            freqs = [c / elite_n for c in counts[pos]]

            # EMA update
            newp = [(1.0 - lr) * float(old) + lr * float(f) for old, f in zip(self.probs[pos], freqs)]

            # Floor and renormalize
            newp = [max(x, minp) for x in newp]
            s = sum(newp)
            if s <= 0:
                uni = 1.0 / float(self.A)
                self.probs[pos] = [uni for _ in range(self.A)]
            else:
                self.probs[pos] = [x / s for x in newp]
