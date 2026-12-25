from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from nurse_rostering.instance import NurseRosteringInstance

# ======================================================================================
# INPUT VECTOR (num_inputs = 69) -- actions ["Off","E","D","L"]
# ======================================================================================

NUM_INPUTS_EXPECTED = 69


# -----------------------------
# Helpers (robust instance access)
# -----------------------------
def _tanh_map_0_1(x01: float) -> float:
    """Map [0,1] -> [-1,+1]."""
    x01 = 0.0 if x01 is None else float(x01)
    if x01 < 0.0:
        x01 = 0.0
    if x01 > 1.0:
        x01 = 1.0
    return 2.0 * x01 - 1.0


def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    b = float(b)
    if abs(b) < 1e-12:
        return float(default)
    return float(a) / b


def _cap_ratio_minus1(ratio: float, cap: float = 2.0) -> float:
    """Cap ratio to [0, cap] then return ratio-1 (so around 1.0 -> 0.0)."""
    r = float(ratio)
    if r < 0.0:
        r = 0.0
    if r > cap:
        r = cap
    return r - 1.0


def _get_first_attr(obj: Any, names: Sequence[str]) -> Any:
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    return None


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name, None)
    if v is None:
        return default
    s = str(v).strip().lower()
    return s in ("1", "true", "yes", "y", "on")


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name, None)
    if v is None:
        return default
    try:
        return int(str(v).strip())
    except Exception:
        return default


def _get_required_for_day(inst: NurseRosteringInstance, day: int, sid: str) -> int:
    """
    Robustly read 'required coverage' for (day, shift_id).
    Returns 0 if not found (feature will be neutral).
    """
    cr = _get_first_attr(inst, ["cover_requirements", "coverage_requirements", "cover", "coverage"])
    if cr is None:
        return 0

    try:
        day_obj = cr[day]
        if hasattr(day_obj, "required"):
            req = getattr(day_obj, "required")
            if isinstance(req, dict):
                return int(req.get(sid, 0))
        if isinstance(day_obj, dict):
            return int(day_obj.get(sid, 0))
    except Exception:
        pass

    try:
        if isinstance(cr, dict):
            day_obj = cr.get(day, None)
            if hasattr(day_obj, "required") and isinstance(day_obj.required, dict):
                return int(day_obj.required.get(sid, 0))
            if isinstance(day_obj, dict):
                return int(day_obj.get(sid, 0))
    except Exception:
        pass

    return 0


def _get_nurse_dict(inst: NurseRosteringInstance, names: Sequence[str]) -> Optional[dict]:
    v = _get_first_attr(inst, names)
    return v if isinstance(v, dict) else None


def _get_nurse_limit_minutes(
    inst: NurseRosteringInstance,
    nurse_id: str,
    which: str,  # "min" or "max"
) -> Optional[int]:
    if which == "min":
        d = _get_nurse_dict(inst, ["min_total_minutes", "min_minutes", "min_work_minutes", "min_total_mins"])
    else:
        d = _get_nurse_dict(inst, ["max_total_minutes", "max_minutes", "max_work_minutes", "max_total_mins"])

    if d is None:
        return None

    v = d.get(nurse_id, None)
    if v is None:
        return None
    try:
        return int(v)
    except Exception:
        return None


def _get_consecutive_limits(inst: NurseRosteringInstance) -> Tuple[int, int, int]:
    """
    Returns (min_consec_work, max_consec_work, min_consec_off).
    Falls back to safe-ish defaults if not present.
    """
    min_w = _get_first_attr(inst, ["min_consecutive_work", "min_consecutive_on", "min_work_streak", "min_working_days"])
    max_w = _get_first_attr(inst, ["max_consecutive_work", "max_consecutive_on", "max_work_streak", "max_working_days"])
    min_o = _get_first_attr(inst, ["min_consecutive_off", "min_consecutive_rest", "min_off_streak", "min_rest_days"])

    def to_int(x: Any, default: int) -> int:
        try:
            return int(x)
        except Exception:
            return int(default)

    return to_int(min_w, 1), to_int(max_w, inst.horizon), to_int(min_o, 1)


def _get_shift_type_quota(inst: NurseRosteringInstance, nurse_id: str, sid: str) -> Optional[int]:
    """
    Try to read per-nurse per-shift-type max quota (count of that shift).
    If not found, return None.
    """
    quota_maps = [
        "shift_type_limits",
        "type_limits",
        "max_shifts_per_type",
        "max_shift_types",
        "max_by_shift_type",
    ]
    d = _get_nurse_dict(inst, quota_maps)
    if d is None:
        return None

    v = d.get(nurse_id, None)
    if v is None:
        return None

    if isinstance(v, dict):
        if sid in v:
            try:
                return int(v[sid])
            except Exception:
                return None

    return None


def _count_used_shift_types(schedule: List[List[str]], nurse_idx: int, up_to_day_exclusive: int) -> Dict[str, int]:
    used: Dict[str, int] = {}
    for d in range(max(0, up_to_day_exclusive)):
        a = schedule[nurse_idx][d]
        if a == "Off":
            continue
        used[a] = used.get(a, 0) + 1
    return used


def _work_off_streaks(schedule: List[List[str]], nurse_idx: int, day: int) -> Tuple[int, int]:
    """
    Returns (work_streak, off_streak) ending at day-1.
    If day == 0, both are 0.
    """
    if day <= 0:
        return 0, 0

    work = 0
    off = 0

    last = schedule[nurse_idx][day - 1]
    if last != "Off":
        d = day - 1
        while d >= 0 and schedule[nurse_idx][d] != "Off":
            work += 1
            d -= 1
        off = 0
    else:
        d = day - 1
        while d >= 0 and schedule[nurse_idx][d] == "Off":
            off += 1
            d -= 1
        work = 0

    return work, off


# ======================================================================================
# Incremental BuilderCache for features 34..40
# ======================================================================================
@dataclass
class BuilderCache:
    N: int
    H: int
    shift_types: List[str]
    max_shift_len: int

    # prefix-global counters
    planned_seen: int = 0
    planned_viol: int = 0
    pairs_seen: int = 0
    forb_viol: int = 0

    # per-nurse tracked flags/counters
    used_by_type: List[Dict[str, int]] = field(default_factory=list)
    quota_exceeded_flag: List[bool] = field(default_factory=list)
    max_consec_viol_flag: List[bool] = field(default_factory=list)
    work_streak: List[int] = field(default_factory=list)
    max_work_streak: List[int] = field(default_factory=list)
    mins_worked: List[int] = field(default_factory=list)

    # min-minutes impossibility (updated once per day)
    min_total: List[Optional[int]] = field(default_factory=list)
    cannot_reach_min_flag: List[bool] = field(default_factory=list)
    cannot_reach_min_count: int = 0

    # per-day prefix counts
    assigned_today: Dict[str, int] = field(default_factory=dict)

    @classmethod
    def init_from_instance(cls, inst: NurseRosteringInstance) -> "BuilderCache":
        N = len(inst.nurse_ids)
        H = inst.horizon
        shift_types = list(inst.shifts.keys())
        max_shift_len = max((getattr(s, "length", 480) for s in inst.shifts.values()), default=480)

        cache = cls(
            N=N,
            H=H,
            shift_types=shift_types,
            max_shift_len=int(max_shift_len),
        )

        cache.used_by_type = [dict() for _ in range(N)]
        cache.quota_exceeded_flag = [False for _ in range(N)]
        cache.max_consec_viol_flag = [False for _ in range(N)]
        cache.work_streak = [0 for _ in range(N)]
        cache.max_work_streak = [0 for _ in range(N)]
        cache.mins_worked = [0 for _ in range(N)]

        cache.min_total = []
        for nid in inst.nurse_ids:
            cache.min_total.append(_get_nurse_limit_minutes(inst, nid, "min"))

        cache.cannot_reach_min_flag = [False for _ in range(N)]
        cache.cannot_reach_min_count = 0

        cache.assigned_today = {sid: 0 for sid in shift_types}
        return cache

    def reset_day_prefix(self) -> None:
        self.assigned_today = {sid: 0 for sid in self.shift_types}

    def update_after_assignment(
        self,
        inst: NurseRosteringInstance,
        nurse_idx: int,
        day: int,
        act: str,
        *,
        min_consec_work: int,
        max_consec_work: int,
        planned_set_for_nurse: set[int],
        yday: str,
        **_ignored,
    ) -> None:
        # 1) planned-off seen/viol (prefix-based)
        if day in planned_set_for_nurse:
            self.planned_seen += 1
            if act != "Off":
                self.planned_viol += 1

        # 2) forbidden succession seen/viol (prefix-based)
        if day > 0 and yday != "Off" and act != "Off":
            self.pairs_seen += 1
            try:
                forbidden_next = set(getattr(inst.shifts[yday], "forbidden_next", []))
            except Exception:
                forbidden_next = set()
            if act in forbidden_next:
                self.forb_viol += 1

        # 3) update day prefix counts
        if act in self.assigned_today:
            self.assigned_today[act] += 1

        # 4) update minutes worked
        if act != "Off":
            try:
                self.mins_worked[nurse_idx] += int(inst.shifts[act].length)
            except Exception:
                self.mins_worked[nurse_idx] += 480

        # 5) update work streak / max consecutive work violation flag
        if act != "Off":
            self.work_streak[nurse_idx] += 1
            if self.work_streak[nurse_idx] > self.max_work_streak[nurse_idx]:
                self.max_work_streak[nurse_idx] = self.work_streak[nurse_idx]
        else:
            self.work_streak[nurse_idx] = 0

        if max_consec_work > 0 and not self.max_consec_viol_flag[nurse_idx]:
            if self.max_work_streak[nurse_idx] > max_consec_work:
                self.max_consec_viol_flag[nurse_idx] = True

        # 6) update quota usage / quota-exceeded flag
        if act != "Off":
            self.used_by_type[nurse_idx][act] = self.used_by_type[nurse_idx].get(act, 0) + 1
            if not self.quota_exceeded_flag[nurse_idx]:
                mx = _get_shift_type_quota(inst, inst.nurse_ids[nurse_idx], act)
                if mx is not None and mx > 0:
                    if self.used_by_type[nurse_idx].get(act, 0) > mx:
                        self.quota_exceeded_flag[nurse_idx] = True

        # (min_consec_work is currently not used in cache, but kept for compatibility)
        _ = min_consec_work

    def refresh_min_minutes_impossible(self, *, day_next: int) -> None:
        """Call once per day boundary (after finishing day d, before day d+1 decisions)."""
        days_rem = max(self.H - day_next, 0)
        for i in range(self.N):
            mn = self.min_total[i]
            if mn is None or mn <= 0:
                continue
            if self.cannot_reach_min_flag[i]:
                continue

            max_future = days_rem * self.max_shift_len
            if self.mins_worked[i] + max_future < mn:
                self.cannot_reach_min_flag[i] = True
                self.cannot_reach_min_count += 1

    # convenience getters for features 34..40
    def planned_violation_rate(self) -> float:
        return 0.0 if self.planned_seen <= 0 else _safe_div(self.planned_viol, self.planned_seen, 0.0)

    def forbidden_violation_rate(self) -> float:
        return 0.0 if self.pairs_seen <= 0 else _safe_div(self.forb_viol, self.pairs_seen, 0.0)

    def frac_quota_exceeded(self) -> float:
        return _safe_div(sum(1 for x in self.quota_exceeded_flag if x), self.N, 0.0) if self.N > 0 else 0.0

    def frac_max_consec_viol(self) -> float:
        return _safe_div(sum(1 for x in self.max_consec_viol_flag if x), self.N, 0.0) if self.N > 0 else 0.0

    def frac_cannot_reach_min(self) -> float:
        return _safe_div(self.cannot_reach_min_count, self.N, 0.0) if self.N > 0 else 0.0


# ======================================================================================
# Feature computation (69 inputs)
# ======================================================================================
def compute_state_features(
    schedule: List[List[str]],
    inst: NurseRosteringInstance,
    nurse_idx: int,
    day: int,
    *,
    cache: Optional[BuilderCache] = None,
) -> List[float]:
    N = len(inst.nurse_ids)
    H = inst.horizon

    shift_types = list(inst.shifts.keys())  # e.g. ["E","D","L"]
    shift_order = ["Off"] + shift_types

    nurse_id = inst.nurse_ids[nurse_idx]

    # ---- (0..3) basic normalized indices & workload
    nurse_norm = _tanh_map_0_1(_safe_div(nurse_idx, (N - 1), 0.0) if N > 1 else 0.0)
    day_norm = _tanh_map_0_1(_safe_div(day, (H - 1), 0.0) if H > 1 else 0.0)

    days_worked = 0
    mins_worked = 0
    for d in range(day):
        a = schedule[nurse_idx][d]
        if a != "Off":
            days_worked += 1
            try:
                mins_worked += int(inst.shifts[a].length)
            except Exception:
                mins_worked += 480

    max_shift_len = max((getattr(s, "length", 480) for s in inst.shifts.values()), default=480)
    max_total_mins = max_shift_len * H

    days_worked_norm = _tanh_map_0_1(_safe_div(days_worked, H, 0.0) if H > 0 else 0.0)
    mins_worked_norm = _tanh_map_0_1(min(_safe_div(mins_worked, max_total_mins, 0.0), 1.0))

    feats: List[float] = [
        nurse_norm,          # 0
        day_norm,            # 1
        days_worked_norm,    # 2
        mins_worked_norm,    # 3
    ]

    # ---- (4..15) last 3 days one-hot over shift_order
    def one_hot_action(act: str) -> List[float]:
        return [1.0 if act == s else 0.0 for s in shift_order]

    for back in (2, 1, 0):
        t = day - back
        if t < 0:
            feats.extend(one_hot_action("Off"))
        else:
            feats.extend(one_hot_action(schedule[nurse_idx][t]))

    # ---- (16..18) day coverage ratios for each shift type (assigned/required capped at 2 then -1)
    if day < H:
        for sid in shift_types:
            req = _get_required_for_day(inst, day, sid)
            if req <= 0:
                feats.append(0.0)
                continue
            assigned = 0
            for n in range(N):
                if schedule[n][day] == sid:
                    assigned += 1
            feats.append(_cap_ratio_minus1(_safe_div(assigned, req, 0.0), cap=2.0))

    # ---- (19..20) planned off info
    planned_off_days = _get_first_attr(inst, ["planned_day_off", "planned_days_off", "planned_off_days"])
    planned_set: set[int] = set()
    if isinstance(planned_off_days, dict):
        v = planned_off_days.get(nurse_id, None)
        if isinstance(v, (set, list, tuple)):
            planned_set = set(v)

    remaining_planned_off = sum(1 for d in planned_set if d >= day)
    feats.append(_tanh_map_0_1(_safe_div(remaining_planned_off, H, 0.0) if H > 0 else 0.0))  # 19
    feats.append(1.0 if day in planned_set else 0.0)  # 20

    # ---- (21..23) time remaining + min/max minutes remaining
    days_remaining = max(H - day, 0)
    feats.append(_tanh_map_0_1(_safe_div(days_remaining, H, 0.0) if H > 0 else 0.0))  # 21

    min_total = _get_nurse_limit_minutes(inst, nurse_id, "min")
    max_total = _get_nurse_limit_minutes(inst, nurse_id, "max")

    if min_total is None or min_total <= 0:
        feats.append(0.0)  # 22
    else:
        mins_needed = max(min_total - mins_worked, 0)
        feats.append(_tanh_map_0_1(min(_safe_div(mins_needed, max_total_mins, 0.0), 1.0)))

    if max_total is None or max_total <= 0:
        feats.append(0.0)  # 23
    else:
        mins_left = max(max_total - mins_worked, 0)
        feats.append(_tanh_map_0_1(min(_safe_div(mins_left, max_total_mins, 0.0), 1.0)))

    # ---- (24..26) remaining quota E/D/L in tanh-map form
    used_by_type = _count_used_shift_types(schedule, nurse_idx, day)
    for sid in shift_types:
        mx = _get_shift_type_quota(inst, nurse_id, sid)
        if mx is None or mx <= 0:
            feats.append(0.0)
        else:
            used = used_by_type.get(sid, 0)
            rem = max(mx - used, 0)
            feats.append(_tanh_map_0_1(_safe_div(rem, mx, 0.0)))

    # ---- (27..28) max possible future minutes, avg required minutes ratio
    if max_total is None or max_total <= 0:
        feats.append(0.0)  # 27
    else:
        possible = mins_worked + days_remaining * max_shift_len
        feats.append(_cap_ratio_minus1(_safe_div(possible, max_total, 0.0), cap=2.0))

    if min_total is None or min_total <= 0 or days_remaining <= 0:
        feats.append(0.0)  # 28
    else:
        mins_needed = max(min_total - mins_worked, 0)
        avg_need_per_day = _safe_div(mins_needed, days_remaining, 0.0)
        ratio = _safe_div(avg_need_per_day, max_shift_len, 0.0)
        feats.append(_cap_ratio_minus1(ratio, cap=2.0))

    # ---- (29..33) streak features and needs/slack
    min_consec_work, max_consec_work, min_consec_off = _get_consecutive_limits(inst)
    work_streak, off_streak = _work_off_streaks(schedule, nurse_idx, day)

    feats.append(_tanh_map_0_1(_safe_div(work_streak, H, 0.0) if H > 0 else 0.0))  # 29
    feats.append(_tanh_map_0_1(_safe_div(off_streak, H, 0.0) if H > 0 else 0.0))   # 30

    if min_consec_work > 0:
        need = max(min_consec_work - work_streak, 0)
        feats.append(_tanh_map_0_1(_safe_div(need, min_consec_work, 0.0)))  # 31
    else:
        feats.append(0.0)

    if max_consec_work > 0:
        slack = max(max_consec_work - work_streak, 0)
        feats.append(_tanh_map_0_1(_safe_div(slack, max_consec_work, 0.0)))  # 32
    else:
        feats.append(0.0)

    if min_consec_off > 0:
        need = max(min_consec_off - off_streak, 0)
        feats.append(_tanh_map_0_1(_safe_div(need, min_consec_off, 0.0)))  # 33
    else:
        feats.append(0.0)

    # ---- (34..40) global stats at current prefix + day deficit/surplus
    if cache is None:
        feats.extend([0.0] * 7)
    else:
        feats.append(_tanh_map_0_1(cache.planned_violation_rate()))   # 34
        feats.append(_tanh_map_0_1(cache.forbidden_violation_rate())) # 35
        feats.append(_tanh_map_0_1(cache.frac_quota_exceeded()))      # 36
        feats.append(_tanh_map_0_1(cache.frac_max_consec_viol()))     # 37
        feats.append(_tanh_map_0_1(cache.frac_cannot_reach_min()))    # 38

        required_total = 0
        deficit = 0
        surplus = 0
        for sid in shift_types:
            req = _get_required_for_day(inst, day, sid)
            required_total += max(req, 0)
            asg = cache.assigned_today.get(sid, 0)
            if req > asg:
                deficit += (req - asg)
            elif asg > req:
                surplus += (asg - req)

        if required_total <= 0:
            feats.append(0.0)  # 39
            feats.append(0.0)  # 40
        else:
            feats.append(_tanh_map_0_1(min(_safe_div(deficit, required_total, 0.0), 1.0)))  # 39
            feats.append(_tanh_map_0_1(min(_safe_div(surplus, required_total, 0.0), 1.0)))  # 40

    # ---- (41..68) per-action consequence flags: 4 actions x 7 flags
    def shift_len(act: str) -> int:
        if act == "Off":
            return 0
        try:
            return int(inst.shifts[act].length)
        except Exception:
            return 480

    yday = schedule[nurse_idx][day - 1] if day - 1 >= 0 else "Off"
    try:
        yday_forbidden = set(getattr(inst.shifts[yday], "forbidden_next", [])) if yday != "Off" else set()
    except Exception:
        yday_forbidden = set()

    used_counts_now = _count_used_shift_types(schedule, nurse_idx, day)

    def action_flags(act: str) -> List[float]:
        # (1) planned off violation
        f1 = 1.0 if (day in planned_set and act != "Off") else 0.0

        # (2) forbidden succession
        f2 = 1.0 if (act != "Off" and yday != "Off" and act in yday_forbidden) else 0.0

        # (3) quota exceeded
        if act == "Off":
            f3 = 0.0
        else:
            mx = _get_shift_type_quota(inst, nurse_id, act)
            if mx is None or mx <= 0:
                f3 = 0.0
            else:
                used = used_counts_now.get(act, 0)
                f3 = 1.0 if (used + 1 > mx) else 0.0

        # (4) max consecutive work exceeded
        if act == "Off":
            f4 = 0.0
        else:
            f4 = 1.0 if (max_consec_work > 0 and (work_streak + 1) > max_consec_work) else 0.0

        # (5) end work block too early
        if act == "Off":
            f5 = 1.0 if (min_consec_work > 0 and 0 < work_streak < min_consec_work) else 0.0
        else:
            f5 = 0.0

        # (6) end off block too early
        if act != "Off":
            f6 = 1.0 if (min_consec_off > 0 and 0 < off_streak < min_consec_off) else 0.0
        else:
            f6 = 0.0

        # (7) min total minutes impossible after action
        if min_total is None or min_total <= 0:
            f7 = 0.0
        else:
            mins_after = mins_worked + shift_len(act)
            days_rem_after = max(H - (day + 1), 0)
            max_future = days_rem_after * max_shift_len
            f7 = 1.0 if (mins_after + max_future < min_total) else 0.0

        return [f1, f2, f3, f4, f5, f6, f7]

    for act in ["Off", "E", "D", "L"]:
        feats.extend(action_flags(act))

    if len(feats) != NUM_INPUTS_EXPECTED:
        raise ValueError(
            f"compute_state_features produced {len(feats)} inputs, expected {NUM_INPUTS_EXPECTED}. "
            f"Shift types={shift_types}, shift_order={shift_order}."
        )

    return feats


# ======================================================================================
# Policy (argmax or softmax sampling) + decision-level and generation-level temperature
# ======================================================================================
@dataclass(frozen=True)
class SelectionPolicy:
    selection_mode: str  # "argmax" | "softmax"

    # decision-level annealing inside ONE schedule construction
    temperature_schedule: str  # "constant" | "cosine"
    temperature_start: float
    temperature_end: float

    # generation-level annealing across generations
    gen_temperature_schedule: str  # "constant" | "cosine"
    gen_temperature_start: float
    gen_temperature_end: float

    # how to combine decision-T and gen-T
    temperature_combine: str  # "multiply" | "override"

    base_seed: int

    @staticmethod
    def from_env(default_base_seed: int = 0) -> "SelectionPolicy":
        def getenv_any(keys: Sequence[str], default: str | None = None) -> str | None:
            for k in keys:
                v = os.getenv(k)
                if v is not None and str(v).strip() != "":
                    return str(v).strip()
            return default

        selection_mode = (getenv_any(
            ["NURSE_POLICY_SELECTION_MODE", "NRP_POLICY_SELECTION_MODE", "NURSE_SELECTION_MODE"],
            "argmax",
        ) or "argmax").strip().lower()
        if selection_mode == "softmax_sampling":
            selection_mode = "softmax"
        if selection_mode not in ("argmax", "softmax"):
            raise ValueError(
                f"Invalid selection_mode='{selection_mode}'. Allowed: 'argmax', 'softmax' (or 'softmax_sampling')."
            )

        allowed_sched = ("constant", "cosine")

        temp_schedule = (getenv_any(
            ["NURSE_POLICY_TEMPERATURE_SCHEDULE", "NRP_POLICY_TEMPERATURE_SCHEDULE", "NURSE_TEMPERATURE_SCHEDULE"],
            "constant",
        ) or "constant").strip().lower()
        if temp_schedule not in allowed_sched:
            raise ValueError(f"Invalid temperature_schedule='{temp_schedule}'. Allowed: {allowed_sched}.")

        gen_temp_schedule = (getenv_any(
            ["NURSE_POLICY_GEN_TEMPERATURE_SCHEDULE", "NRP_POLICY_GEN_TEMPERATURE_SCHEDULE"],
            "constant",
        ) or "constant").strip().lower()
        if gen_temp_schedule not in allowed_sched:
            raise ValueError(f"Invalid gen_temperature_schedule='{gen_temp_schedule}'. Allowed: {allowed_sched}.")

        def get_float(keys: Sequence[str], default: float) -> float:
            v = getenv_any(keys, None)
            if v is None:
                return float(default)
            return float(v)

        def get_int(keys: Sequence[str], default: int) -> int:
            v = getenv_any(keys, None)
            if v is None:
                return int(default)
            return int(v)

        t_start = get_float(["NURSE_POLICY_TEMPERATURE_START", "NRP_POLICY_TEMPERATURE_START", "NURSE_TEMPERATURE_START"], 1.0)
        t_end = get_float(["NURSE_POLICY_TEMPERATURE_END", "NRP_POLICY_TEMPERATURE_END", "NURSE_TEMPERATURE_END"], 1.0)

        gt_start = get_float(["NURSE_POLICY_GEN_TEMPERATURE_START", "NRP_POLICY_GEN_TEMPERATURE_START"], 1.0)
        gt_end = get_float(["NURSE_POLICY_GEN_TEMPERATURE_END", "NRP_POLICY_GEN_TEMPERATURE_END"], 1.0)

        combine = (getenv_any(
            ["NURSE_POLICY_TEMPERATURE_COMBINE", "NRP_POLICY_TEMPERATURE_COMBINE"],
            "multiply",
        ) or "multiply").strip().lower()
        if combine not in ("multiply", "override"):
            raise ValueError("temperature_combine must be 'multiply' or 'override'")

        base_seed = get_int(["NURSE_POLICY_BASE_SEED", "NRP_POLICY_BASE_SEED", "NURSE_BASE_SEED"], int(default_base_seed))

        if t_start <= 0 or t_end <= 0 or gt_start <= 0 or gt_end <= 0:
            raise ValueError("temperature_start/end and gen_temperature_start/end must be > 0")

        return SelectionPolicy(
            selection_mode=selection_mode,
            temperature_schedule=temp_schedule,
            temperature_start=float(t_start),
            temperature_end=float(t_end),
            gen_temperature_schedule=gen_temp_schedule,
            gen_temperature_start=float(gt_start),
            gen_temperature_end=float(gt_end),
            temperature_combine=combine,
            base_seed=int(base_seed),
        )

    @staticmethod
    def _anneal(schedule: str, start: float, end: float, frac: float) -> float:
        if schedule == "constant":
            return float(start)
        frac = min(max(frac, 0.0), 1.0)
        return float(end) + 0.5 * (float(start) - float(end)) * (1.0 + math.cos(math.pi * frac))

    def temperature(self, frac_decision: float, frac_generation: float) -> float:
        T_dec = self._anneal(self.temperature_schedule, self.temperature_start, self.temperature_end, frac_decision)
        T_gen = self._anneal(self.gen_temperature_schedule, self.gen_temperature_start, self.gen_temperature_end, frac_generation)

        if self.temperature_combine == "override":
            return T_gen

        # multiply (normalized so gt_start is neutral)
        return T_dec * (T_gen / max(self.gen_temperature_start, 1e-8))


def _mix_seed(base_seed: int, genome_id: int, decision_idx: int) -> int:
    x = (base_seed & 0xFFFFFFFF)
    x ^= (genome_id * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= (decision_idx * 0xC2B2AE35) & 0xFFFFFFFF
    x = (x * 0x27D4EB2D) & 0xFFFFFFFF
    return x


def _softmax(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(float(x) - m) for x in logits]
    s = sum(exps)
    if s <= 0:
        return [1.0 / len(logits) for _ in logits]
    return [e / s for e in exps]


def _sample_categorical(probs: Sequence[float], rng: random.Random) -> int:
    r = rng.random()
    c = 0.0
    for i, p in enumerate(probs):
        c += float(p)
        if r <= c:
            return i
    return len(probs) - 1


def choose_action_index(
    logits: Sequence[float],
    *,
    policy: SelectionPolicy,
    genome_id: int,
    decision_idx: int,
    total_decisions: int,
    generation_idx: int = 0,
    generation_total: int = 1,
) -> int:
    frac_dec = decision_idx / (total_decisions - 1) if total_decisions > 1 else 0.0
    frac_gen = generation_idx / (generation_total - 1) if generation_total > 1 else 0.0
    T = policy.temperature(frac_dec, frac_gen)

    seed = _mix_seed(policy.base_seed, int(genome_id), int(decision_idx))
    rng = random.Random(seed)

    if policy.selection_mode == "softmax":
        scaled = [float(x) / max(T, 1e-8) for x in logits]
        probs = _softmax(scaled)
        return _sample_categorical(probs, rng)

    # argmax tie-break
    m = max(logits)
    best = [i for i, v in enumerate(logits) if v == m]
    return best[0] if len(best) == 1 else best[rng.randrange(len(best))]


def _apply_action_mask(
    logits: Sequence[float],
    allowed: Sequence[bool],
    *,
    disallowed_value: float = -1e9,
) -> List[float]:
    """Return masked logits where disallowed actions get a very negative value."""
    masked = list(map(float, logits))
    any_allowed = False
    for i, ok in enumerate(allowed):
        if ok:
            any_allowed = True
        else:
            masked[i] = float(disallowed_value)

    # Safety: if everything got disallowed (shouldn't happen), fall back to original logits.
    if not any_allowed:
        return list(map(float, logits))
    return masked


def build_schedule_with_network(
    network,
    inst: NurseRosteringInstance,
    compute_state_features_fn=compute_state_features,
    *,
    genome_id: int | None = 0,
    generation_idx: Optional[int] = None,
    generation_total: Optional[int] = None,
) -> List[List[str]]:
    N = len(inst.nurse_ids)
    H = inst.horizon
    shift_types = list(inst.shifts.keys())
    shift_order = ["Off"] + shift_types

    schedule: List[List[str]] = [["Off" for _ in range(H)] for _ in range(N)]

    # Incremental cache (for features 34..40 + cheap streak/quota tracking)
    cache = BuilderCache.init_from_instance(inst)

    # Precompute planned-off sets per nurse once
    planned_off_days = _get_first_attr(inst, ["planned_day_off", "planned_days_off", "planned_off_days"])
    planned_sets: List[set[int]] = []
    for nid in inst.nurse_ids:
        s: set[int] = set()
        if isinstance(planned_off_days, dict):
            v = planned_off_days.get(nid, None)
            if isinstance(v, (set, list, tuple)):
                s = set(v)
        planned_sets.append(s)

    # Global consecutive limits (used in cache + optional masking)
    min_consec_work, max_consec_work, _min_consec_off = _get_consecutive_limits(inst)

    # Policy (argmax / softmax + temperature schedule)
    policy = SelectionPolicy.from_env(default_base_seed=0)
    total_decisions = N * H

    # Generation context:
    # - prefer explicit args if given
    # - else read env (set by solver per generation)
    gen_idx = int(generation_idx) if generation_idx is not None else _env_int("NURSE_POLICY_GENERATION_IDX", _env_int("NRP_POLICY_GENERATION_IDX", 0))
    gen_total = int(generation_total) if generation_total is not None else _env_int("NURSE_POLICY_GENERATION_TOTAL", _env_int("NRP_POLICY_GENERATION_TOTAL", 1))
    gen_total = max(gen_total, 1)
    gen_idx = max(0, min(gen_idx, gen_total - 1))

    # ------------------------------------------------------------------
    # Switchable masking configuration (ENV)
    # ------------------------------------------------------------------
    masking_enabled = _env_bool("NURSE_DECODER_MASKING", default=False)

    mask_planned_off = _env_bool("NURSE_MASK_PLANNED_OFF", default=True)
    mask_forbidden_succ = _env_bool("NURSE_MASK_FORBIDDEN_SUCCESSIONS", default=True)

    mask_max_consec = _env_bool("NURSE_MASK_MAX_CONSEC", default=False)
    mask_type_quota = _env_bool("NURSE_MASK_TYPE_QUOTA", default=False)
    # ------------------------------------------------------------------

    gid_int = 0
    try:
        gid_int = int(genome_id) if genome_id is not None else 0
    except Exception:
        gid_int = 0

    for day in range(H):
        cache.reset_day_prefix()

        for nurse_idx in range(N):
            decision_idx = day * N + nurse_idx

            state = compute_state_features_fn(schedule, inst, nurse_idx, day, cache=cache)
            out = network.activate(state)

            # Guard output length
            if len(out) != len(shift_order):
                out = list(out)[: len(shift_order)]
                if len(out) < len(shift_order):
                    out = list(out) + [0.0] * (len(shift_order) - len(out))

            # --------------------------------------------------------------
            # Decoder masking (switchable)
            # --------------------------------------------------------------
            if masking_enabled:
                allowed = [True] * len(shift_order)
                allowed[0] = True  # Off always allowed

                nurse_id = inst.nurse_ids[nurse_idx]
                planned_set = planned_sets[nurse_idx]

                # Yesterday assignment (for forbidden successions)
                yday = schedule[nurse_idx][day - 1] if day - 1 >= 0 else "Off"

                # Work streak so far (ending yesterday) — cache is updated incrementally
                try:
                    work_streak = int(cache.work_streak[nurse_idx])
                except Exception:
                    work_streak, _ = _work_off_streaks(schedule, nurse_idx, day)

                # Used-by-type so far (quota masking)
                try:
                    used_by_type = dict(cache.used_by_type[nurse_idx])
                except Exception:
                    used_by_type = _count_used_shift_types(schedule, nurse_idx, day)

                # Planned day off => only Off
                if mask_planned_off and (day in planned_set):
                    for i in range(1, len(shift_order)):
                        allowed[i] = False

                # Forbidden succession from yesterday -> today
                if mask_forbidden_succ and yday != "Off":
                    try:
                        forbidden_next = set(getattr(inst.shifts[yday], "forbidden_next", []))
                    except Exception:
                        forbidden_next = set()
                    for i in range(1, len(shift_order)):
                        act = shift_order[i]
                        if act in forbidden_next:
                            allowed[i] = False

                # Optional: max consecutive work
                if mask_max_consec and max_consec_work > 0 and work_streak >= max_consec_work:
                    for i in range(1, len(shift_order)):
                        allowed[i] = False

                # Optional: type quota
                if mask_type_quota:
                    for i in range(1, len(shift_order)):
                        act = shift_order[i]
                        mx = _get_shift_type_quota(inst, nurse_id, act)
                        if mx is None or mx <= 0:
                            continue
                        used = int(used_by_type.get(act, 0))
                        if used >= mx:
                            allowed[i] = False

                out = _apply_action_mask(out, allowed)
            # --------------------------------------------------------------

            action_i = choose_action_index(
                out,
                policy=policy,
                genome_id=int(gid_int),
                decision_idx=int(decision_idx),
                total_decisions=int(total_decisions),
                generation_idx=int(gen_idx),
                generation_total=int(gen_total),
            )

            act = shift_order[action_i]
            schedule[nurse_idx][day] = act

            # Update cache after assignment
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

        # After finishing day, update "cannot reach min minutes" once
        cache.refresh_min_minutes_impossible(day_next=day + 1)

    return schedule
