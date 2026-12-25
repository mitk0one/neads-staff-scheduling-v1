# nurse_rostering/selection_policy.py
from __future__ import annotations

import hashlib
import math
import os
import random
from dataclasses import dataclass
from typing import Any, List, Sequence


@dataclass(frozen=True)
class PolicyConfig:
    """Policy for converting network outputs (logits) into an action index.

    Environment variables:
      - NURSE_SELECTION_MODE:        'argmax' | 'softmax'
      - NURSE_TEMPERATURE_SCHEDULE:  'constant' | 'cosine'
      - NURSE_TEMPERATURE_START:     float (default 1.0)
      - NURSE_TEMPERATURE_END:       float (default 1.0)
      - NURSE_BASE_SEED:             int   (default 0)

    Deterministic sampling uses a stable hash of:
      base_seed, genome_id, decision_idx
    """

    selection_mode: str = "argmax"
    temperature_schedule: str = "constant"
    temperature_start: float = 1.0
    temperature_end: float = 1.0
    base_seed: int = 0

    @staticmethod
    def _get_env(name: str) -> str | None:
        v = os.environ.get(name)
        if v is None:
            return None
        v = v.strip()
        return v if v else None

    @classmethod
    def from_env(cls) -> "PolicyConfig":
        sel = (cls._get_env("NURSE_SELECTION_MODE") or "argmax").lower()
        temp_sched = (cls._get_env("NURSE_TEMPERATURE_SCHEDULE") or "constant").lower()

        def _to_float(env_name: str, default: float) -> float:
            v = cls._get_env(env_name)
            if v is None:
                return default
            try:
                return float(v)
            except Exception:
                return default

        def _to_int(env_name: str, default: int) -> int:
            v = cls._get_env(env_name)
            if v is None:
                return default
            try:
                return int(v)
            except Exception:
                return default

        t0 = _to_float("NURSE_TEMPERATURE_START", 1.0)
        t1 = _to_float("NURSE_TEMPERATURE_END", t0)
        base_seed = _to_int("NURSE_BASE_SEED", 0)

        # Normalize/guard
        if sel not in ("argmax", "softmax"):
            sel = "argmax"
        if temp_sched not in ("constant", "cosine"):
            temp_sched = "constant"

        # Avoid invalid temps
        if not math.isfinite(t0) or t0 <= 0:
            t0 = 1.0
        if not math.isfinite(t1) or t1 <= 0:
            t1 = t0

        return cls(
            selection_mode=sel,
            temperature_schedule=temp_sched,
            temperature_start=float(t0),
            temperature_end=float(t1),
            base_seed=int(base_seed),
        )

    def temperature_at(self, progress_0_1: float) -> float:
        """Return temperature for progress in [0, 1]."""
        p = 0.0 if progress_0_1 <= 0 else 1.0 if progress_0_1 >= 1 else float(progress_0_1)
        if self.temperature_schedule == "constant":
            return self.temperature_start
        # cosine anneal from start -> end
        # T(p) = T_end + 0.5*(T_start - T_end)*(1 + cos(pi*p))
        return self.temperature_end + 0.5 * (self.temperature_start - self.temperature_end) * (1.0 + math.cos(math.pi * p))


def _stable_int_seed(base_seed: int, genome_id: Any, decision_idx: int) -> int:
    """Stable deterministic seed across processes and Python versions."""
    key = f"{int(base_seed)}:{genome_id}:{int(decision_idx)}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    # Use 8 bytes -> 64-bit integer for Random seed
    return int.from_bytes(digest[:8], "big", signed=False)


def _softmax(logits: Sequence[float], temperature: float) -> List[float]:
    """Numerically stable softmax(logits / temperature)."""
    if temperature <= 0:
        m = max(range(len(logits)), key=lambda i: logits[i])
        return [1.0 if i == m else 0.0 for i in range(len(logits))]

    scaled = [float(x) / float(temperature) for x in logits]
    m = max(scaled) if scaled else 0.0
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps)
    if not math.isfinite(s) or s <= 0:
        n = len(logits) if logits else 1
        return [1.0 / n for _ in range(n)]
    return [e / s for e in exps]


def choose_action_index(
    logits: Sequence[float],
    *,
    policy: PolicyConfig,
    genome_id: Any,
    decision_idx: int,
    total_decisions: int,
) -> int:
    """Choose an action index from logits according to policy.

    - selection_mode='argmax': deterministic argmax (temperature ignored)
    - selection_mode='softmax': softmax(logits/temperature) + deterministic sampling
    """
    n = len(logits)
    if n == 0:
        return 0

    if policy.selection_mode == "argmax":
        return max(range(n), key=lambda i: logits[i])

    # softmax sampling
    progress = 0.0
    if total_decisions > 1:
        progress = decision_idx / float(total_decisions - 1)

    temp = policy.temperature_at(progress)
    probs = _softmax(logits, temp)

    if os.environ.get("NURSE_POLICY_DEBUG", "").strip() == "1" and decision_idx < 5:
        print(f"[PolicyDebug] genome={genome_id} idx={decision_idx}/{total_decisions} T={temp:.4f} logits={list(logits)} probs={probs}")


    seed = _stable_int_seed(policy.base_seed, genome_id, decision_idx)
    rng = random.Random(seed)
    r = rng.random()

    cum = 0.0
    for i, p in enumerate(probs):
        cum += float(p)
        if r <= cum:
            return i

    return n - 1
