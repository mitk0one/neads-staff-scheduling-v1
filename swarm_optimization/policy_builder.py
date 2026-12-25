# swarm_optimization/policy_builder.py
from __future__ import annotations

from typing import List, Optional, Sequence

import os

from nurse_rostering.neat_interface import (
    BuilderCache,
    SelectionPolicy,
    _apply_action_mask,
    _get_consecutive_limits,
    _get_shift_type_quota,
    choose_action_index,
    compute_state_features,
)

from swarm_optimization.policy_network import FixedMLPPolicy


Schedule = List[List[str]]


def _env_bool(key: str, default: bool) -> bool:
    v = os.environ.get(key, None)
    if v is None:
        return bool(default)
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    return bool(default)


def build_schedule_with_policy_params(
    policy_net: FixedMLPPolicy,
    theta,
    inst,
    *,
    genome_id: int,
    generation_idx: int,
    generation_total: int,
    compute_state_features_fn=compute_state_features,
) -> Schedule:
    """
    Day-by-day, nurse-by-nurse builder that:
      - uses BuilderCache (69 features + prefix stats)
      - uses env-driven masking switches (v1 and optional extras)
      - uses SelectionPolicy.from_env() + choose_action_index() for exact NEAT-like selection
    """
    N = len(inst.nurse_ids)
    H = inst.horizon
    shift_types = list(inst.shifts.keys())
    shift_order = ["Off"] + shift_types
    A = len(shift_order)

    if policy_net.output_dim != A:
        raise ValueError(f"policy output_dim={policy_net.output_dim} must equal num actions={A}")

    schedule: Schedule = [["Off" for _ in range(H)] for _ in range(N)]
    cache = BuilderCache.init_from_instance(inst)

    # planned-off sets per nurse
    planned_off_days = getattr(inst, "planned_day_off", None)
    if planned_off_days is None:
        planned_off_days = getattr(inst, "planned_days_off", None)
    if planned_off_days is None:
        planned_off_days = getattr(inst, "planned_off_days", None)

    planned_sets: List[set[int]] = []
    for nid in inst.nurse_ids:
        s: set[int] = set()
        if isinstance(planned_off_days, dict):
            v = planned_off_days.get(nid, None)
            if isinstance(v, (set, list, tuple)):
                s = set(v)
        planned_sets.append(s)

    # consecutive constraints (global)
    min_consec_work, max_consec_work, _min_consec_off = _get_consecutive_limits(inst)

    # masking switches (v1 + optional extras)
    masking_enabled = _env_bool("NURSE_DECODER_MASKING", True)
    mask_planned_off = _env_bool("NURSE_MASK_PLANNED_OFF", True)
    mask_forbidden_succ = _env_bool("NURSE_MASK_FORBIDDEN_SUCCESSIONS", True)
    mask_max_consec = _env_bool("NURSE_MASK_MAX_CONSEC", False)
    mask_type_quota = _env_bool("NURSE_MASK_TYPE_QUOTA", False)

    # selection policy from env (argmax/softmax + temperature schedules + combine + base_seed)
    sel_policy = SelectionPolicy.from_env(default_base_seed=0)

    total_decisions = N * H
    decision_idx = 0

    for day in range(H):
        cache.reset_day_prefix()

        for nurse_idx in range(N):
            obs = compute_state_features_fn(schedule, inst, nurse_idx, day, cache=cache)

            # forward policy -> logits
            logits = policy_net.forward(obs, theta).tolist()

            # apply masking (same style as neat_interface build)
            if masking_enabled:
                nurse_id = inst.nurse_ids[nurse_idx]
                planned_set = planned_sets[nurse_idx]
                yday = schedule[nurse_idx][day - 1] if day - 1 >= 0 else "Off"

                allowed = [True] * A

                # planned day off => only Off
                if mask_planned_off and (day in planned_set):
                    for i in range(1, A):
                        allowed[i] = False

                # forbidden succession
                if mask_forbidden_succ and day > 0 and yday != "Off":
                    try:
                        forbidden_next = set(getattr(inst.shifts[yday], "forbidden_next", []))
                    except Exception:
                        forbidden_next = set()
                    for i in range(1, A):
                        act = shift_order[i]
                        if act in forbidden_next:
                            allowed[i] = False

                # optional: max consecutive work
                if mask_max_consec and max_consec_work > 0:
                    work_streak = int(cache.work_streak[nurse_idx])
                    if work_streak >= max_consec_work:
                        for i in range(1, A):
                            allowed[i] = False

                # optional: type quota
                if mask_type_quota:
                    used_by_type = dict(cache.used_by_type[nurse_idx])
                    for i in range(1, A):
                        act = shift_order[i]
                        mx = _get_shift_type_quota(inst, nurse_id, act)
                        if mx is None or mx <= 0:
                            continue
                        used = int(used_by_type.get(act, 0))
                        if used >= mx:
                            allowed[i] = False

                logits = _apply_action_mask(logits, allowed)

            a_i = choose_action_index(
                logits,
                policy=sel_policy,
                genome_id=int(genome_id),
                decision_idx=int(decision_idx),
                total_decisions=int(total_decisions),
                generation_idx=int(generation_idx),
                generation_total=int(max(generation_total, 1)),
            )

            act = shift_order[a_i]
            schedule[nurse_idx][day] = act

            # update cache
            yday = schedule[nurse_idx][day - 1] if day - 1 >= 0 else "Off"
            cache.update_after_assignment(
                inst,
                nurse_idx=nurse_idx,
                day=day,
                act=act,
                min_consec_work=min_consec_work,
                max_consec_work=max_consec_work,
                planned_set_for_nurse=planned_sets[nurse_idx],
                yday=yday,
            )

            decision_idx += 1

        # day boundary update
        cache.refresh_min_minutes_impossible(day_next=day + 1)

    return schedule
