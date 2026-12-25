from __future__ import annotations

import math
from typing import Dict, List, Tuple, Union

from .instance import NurseRosteringInstance

# =============================================================================
# Penalty model (consistent per-shift units; 480 minutes per shift)
# =============================================================================

SHIFT_MINUTES = 480

# Coverage: understaffing must dominate
COVER_UNDER_MULT = 50  # instance under_penalty * 50
COVER_OVER_MULT = 1    # instance over_penalty * 1

# Contract / legality / major constraint penalties
P_FORBIDDEN_SUCCESSION = 2000
P_DAYS_OFF_VIOLATED = 1500

# Workload & limits (per shift or per day)
P_WORKLOAD_OUTSIDE_MINMAX_PER_SHIFT = 400
P_TYPE_LIMITS_PER_EXTRA_SHIFT = 600
P_MAX_CONSEC_WORK_PER_EXTRA_DAY = 700
P_MIN_CONSEC_WORK_PER_MISSING_DAY = 80
P_MIN_CONSEC_OFF_PER_MISSING_OFF_DAY = 250
P_WEEKENDS_PER_EXTRA_WEEKEND = 350

# Preferences
PREFERENCE_MULT = 10  # request weight * 10


def evaluate(
    schedule: List[List[str]],
    inst: NurseRosteringInstance,
    return_breakdown: bool = False,
) -> Union[int, Tuple[int, Dict[str, int]]]:
    """
    Compute the total penalty (objective) for a complete schedule.

    Args:
        schedule: 2D list where schedule[nurse_index][day] is one of {"Off", "E", "D", "L"} (or shift IDs in inst.shifts).
        inst: Parsed NurseRosteringInstance.
        return_breakdown: If True, return (total, breakdown_dict). If False, return just total.

    Returns:
        If return_breakdown=False: int (total penalty)
        If return_breakdown=True: (int, dict) breakdown contains cover, preferences, workload, etc.
    """
    nurse_ids = inst.nurse_ids
    num_nurses = len(nurse_ids)
    horizon = inst.horizon

    breakdown: Dict[str, int] = {
        "cover": 0,
        "preferences": 0,
        "workload": 0,
        "type_limits": 0,
        "days_off": 0,
        "consecutive_work": 0,
        "consecutive_off": 0,
        "forbidden_successions": 0,
        "weekends": 0,
        "unknown_shift": 0,
    }

    # 1) Coverage
    breakdown["cover"] += _coverage_penalty(schedule, inst, num_nurses, horizon)

    # 2) Preferences (scaled)
    breakdown["preferences"] += _preference_penalty(schedule, inst, nurse_ids)

    # 3) Per-nurse contract penalties
    for nurse_index, nurse_id in enumerate(nurse_ids):
        nurse_breakdown = _nurse_penalties(schedule, inst, nurse_id, nurse_index, horizon)
        for k, v in nurse_breakdown.items():
            breakdown[k] += v

    total = int(sum(breakdown.values()))
    if return_breakdown:
        return total, breakdown
    return total


def _coverage_penalty(
    schedule: List[List[str]],
    inst: NurseRosteringInstance,
    num_nurses: int,
    horizon: int,
) -> int:
    """
    Coverage penalties:
      - understaff: missing * (under_penalty * 50)
      - overstaff:  extra   * (over_penalty  * 1)
    """
    penalty = 0

    for day in range(horizon):
        for shift_id in inst.shifts.keys():
            assigned_count = 0
            for nurse_index in range(num_nurses):
                if schedule[nurse_index][day] == shift_id:
                    assigned_count += 1

            cover_req = inst.cover.get((day, shift_id), None)
            if cover_req is None:
                continue

            req = int(cover_req.required)
            if assigned_count < req:
                missing = req - assigned_count
                penalty += missing * int(cover_req.under_penalty) * COVER_UNDER_MULT
            elif assigned_count > req:
                extra = assigned_count - req
                penalty += extra * int(cover_req.over_penalty) * COVER_OVER_MULT

    return int(penalty)


def _preference_penalty(
    schedule: List[List[str]],
    inst: NurseRosteringInstance,
    nurse_ids: List[str],
) -> int:
    """
    Preference penalties from SHIFT_ON and SHIFT_OFF requests:
      - request weight * 10
    """
    penalty = 0
    id_to_index: Dict[str, int] = {nid: i for i, nid in enumerate(nurse_ids)}

    # ON requests: if not satisfied, add weight*10
    for req in inst.shift_on_requests:
        nurse_idx = id_to_index[req.nurse]
        assigned_shift = schedule[nurse_idx][req.day]
        if assigned_shift != req.shift:
            penalty += int(req.weight) * PREFERENCE_MULT

    # OFF requests: if violated (nurse works that shift), add weight*10
    for req in inst.shift_off_requests:
        nurse_idx = id_to_index[req.nurse]
        assigned_shift = schedule[nurse_idx][req.day]
        if assigned_shift == req.shift:
            penalty += int(req.weight) * PREFERENCE_MULT

    return int(penalty)


def _ceil_shifts_from_minutes(minutes: int, shift_minutes: int = SHIFT_MINUTES) -> int:
    """Convert a minute difference to a count of shift-equivalents (ceil)."""
    if minutes <= 0:
        return 0
    return int(math.ceil(minutes / float(shift_minutes)))


def _nurse_penalties(
    schedule: List[List[str]],
    inst: NurseRosteringInstance,
    nurse_id: str,
    nurse_index: int,
    horizon: int,
) -> Dict[str, int]:
    """
    Contract-related penalties for a single nurse.
    Uses the proposed penalty weights (per shift / per day).
    """
    p: Dict[str, int] = {
        "workload": 0,
        "type_limits": 0,
        "days_off": 0,
        "consecutive_work": 0,
        "consecutive_off": 0,
        "forbidden_successions": 0,
        "weekends": 0,
        "unknown_shift": 0,
    }

    staff_member = inst.staff[nurse_id]
    shifts_for_nurse = schedule[nurse_index]

    # --- Minutes worked + shift type counts ---
    shift_counts: Dict[str, int] = {sid: 0 for sid in inst.shifts.keys()}
    total_minutes = 0

    for day in range(horizon):
        shift_id = shifts_for_nurse[day]
        if shift_id == "Off":
            continue
        if shift_id not in inst.shifts:
            p["unknown_shift"] += 1  # tracked separately
            continue

        shift_counts[shift_id] += 1
        try:
            total_minutes += int(inst.shifts[shift_id].length)
        except Exception:
            total_minutes += SHIFT_MINUTES

    # --- Type limits exceeded: 600 per extra shift ---
    for shift_id, max_allowed in staff_member.max_shifts.items():
        used = shift_counts.get(shift_id, 0)
        if used > max_allowed:
            extra = used - max_allowed
            p["type_limits"] += int(extra) * P_TYPE_LIMITS_PER_EXTRA_SHIFT

    # --- Workload outside min/max: 400 per shift-equivalent (ceil(diff/480)) ---
    min_total = int(getattr(staff_member, "min_total_minutes", 0) or 0)
    max_total = int(getattr(staff_member, "max_total_minutes", 0) or 0)

    if min_total > 0 and total_minutes < min_total:
        diff = min_total - total_minutes
        diff_shifts = _ceil_shifts_from_minutes(diff, SHIFT_MINUTES)
        p["workload"] += diff_shifts * P_WORKLOAD_OUTSIDE_MINMAX_PER_SHIFT

    if max_total > 0 and total_minutes > max_total:
        diff = total_minutes - max_total
        diff_shifts = _ceil_shifts_from_minutes(diff, SHIFT_MINUTES)
        p["workload"] += diff_shifts * P_WORKLOAD_OUTSIDE_MINMAX_PER_SHIFT

    # --- Planned days off violated: 1500 each ---
    planned_off_days = inst.days_off.get(nurse_id, set())
    for day in planned_off_days:
        if 0 <= day < horizon and shifts_for_nurse[day] != "Off":
            p["days_off"] += P_DAYS_OFF_VIOLATED

    # --- Forbidden successions: 2000 each ---
    for day in range(horizon - 1):
        today = shifts_for_nurse[day]
        tomorrow = shifts_for_nurse[day + 1]
        if today == "Off" or tomorrow == "Off":
            continue
        if today in inst.shifts:
            forbidden_next = getattr(inst.shifts[today], "forbidden_next", []) or []
            if tomorrow in forbidden_next:
                p["forbidden_successions"] += P_FORBIDDEN_SUCCESSION

    # --- Consecutive blocks: min/max consecutive work + min consecutive off ---
    max_consec_work = int(getattr(staff_member, "max_consec_shifts", 0) or 0)
    min_consec_work = int(getattr(staff_member, "min_consec_shifts", 0) or 0)
    min_consec_off = int(getattr(staff_member, "min_consec_days_off", 0) or 0)

    consec_work = 0
    consec_off = 0
    work_blocks: List[int] = []
    off_blocks: List[int] = []

    for day in range(horizon):
        if shifts_for_nurse[day] == "Off":
            if consec_work > 0:
                work_blocks.append(consec_work)
                consec_work = 0
            consec_off += 1
        else:
            if consec_off > 0:
                off_blocks.append(consec_off)
                consec_off = 0
            consec_work += 1

    if consec_work > 0:
        work_blocks.append(consec_work)
    if consec_off > 0:
        off_blocks.append(consec_off)

    # Max consecutive work exceeded: 700 per extra day beyond max
    if max_consec_work > 0:
        for length in work_blocks:
            if length > max_consec_work:
                extra_days = length - max_consec_work
                p["consecutive_work"] += int(extra_days) * P_MAX_CONSEC_WORK_PER_EXTRA_DAY

    # Min consecutive work violated: 80 per missing day
    if min_consec_work > 0:
        for length in work_blocks:
            if length < min_consec_work:
                missing_days = min_consec_work - length
                p["consecutive_work"] += int(missing_days) * P_MIN_CONSEC_WORK_PER_MISSING_DAY

    # Min consecutive off violated: 250 per missing off day
    if min_consec_off > 0:
        for length in off_blocks:
            if length < min_consec_off:
                missing_off = min_consec_off - length
                p["consecutive_off"] += int(missing_off) * P_MIN_CONSEC_OFF_PER_MISSING_OFF_DAY

    # --- Weekends exceeded: 350 per extra weekend ---
    max_weekends = int(getattr(staff_member, "max_weekends", 0) or 0)

    weekends_worked = 0
    day = 0
    while day < horizon:
        week_start = day
        week_end = min(day + 6, horizon - 1)
        sat = week_start + 5
        sun = week_start + 6

        worked_this_weekend = False
        if sat <= week_end and shifts_for_nurse[sat] != "Off":
            worked_this_weekend = True
        if sun <= week_end and shifts_for_nurse[sun] != "Off":
            worked_this_weekend = True

        if worked_this_weekend:
            weekends_worked += 1

        day += 7

    if max_weekends > 0 and weekends_worked > max_weekends:
        extra_weekends = weekends_worked - max_weekends
        p["weekends"] += int(extra_weekends) * P_WEEKENDS_PER_EXTRA_WEEKEND

    return p

def summarize_schedule_basic(schedule: List[List[str]], inst: NurseRosteringInstance) -> Dict[str, int]:
    """Basic schedule summary stats used by printing code."""
    N = len(inst.nurse_ids)
    H = inst.horizon
    total_assignments = 0
    for n in range(N):
        for d in range(H):
            if schedule[n][d] != "Off":
                total_assignments += 1
    return {
        "num_nurses": N,
        "horizon": H,
        "total_assignments": total_assignments,
        "avg_assignments_per_nurse_x10": int(round((total_assignments / max(N, 1)) * 10)),  # store *10 to avoid float churn
    }


def format_breakdown_table(total: int, breakdown: Dict[str, int], *, top_k: int | None = None) -> str:
    """
    Nicely format the penalty breakdown.

    - Shows value and share of total.
    - Sorts by contribution descending by default.
    - If top_k is set, only prints the top_k terms (+ an 'other' line if needed).
    """
    if total <= 0:
        total = max(int(total), 0)

    items = [(k, int(v)) for k, v in breakdown.items() if int(v) != 0]
    if not items:
        return "  (no penalties; all terms are 0)\n"

    items.sort(key=lambda kv: kv[1], reverse=True)

    if top_k is not None and top_k > 0 and len(items) > top_k:
        head = items[:top_k]
        tail = items[top_k:]
        other = sum(v for _, v in tail)
        items = head + [("other", other)]

    key_w = max(len(k) for k, _ in items)
    val_w = max(len(f"{v:,}") for _, v in items)
    lines = []
    for k, v in items:
        pct = (100.0 * v / total) if total > 0 else 0.0
        lines.append(f"  - {k:<{key_w}} : {v:>{val_w},}   ({pct:5.1f}%)")
    return "\n".join(lines) + "\n"

def print_human_interpretation_custom(
    schedule: List[List[str]],
    inst: NurseRosteringInstance,
    total: int,
    breakdown: Dict[str, int],
    *,
    title: str = "HUMAN INTERPRETATION",
    top_k: int | None = None,
) -> None:
    """
    Standardized printout for your custom evaluator.
    Call this from runner/main after you evaluate(..., return_breakdown=True).
    """
    shift_types = list(inst.shifts.keys())
    s = summarize_schedule_basic(schedule, inst)
    avg_x10 = s["avg_assignments_per_nurse_x10"]
    avg_str = f"{avg_x10 // 10}.{avg_x10 % 10}"

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    print("\nSchedule Summary:")
    print(f"  - Planning horizon: {s['horizon']} days")
    print(f"  - Number of nurses: {s['num_nurses']}")
    print(f"  - Shift types: {shift_types}")
    print(f"  - Total shift assignments: {s['total_assignments']} (avg {avg_str} per nurse)")
    print("\nPenalty Breakdown (custom evaluator):")
    print(f"  Total penalty score: {int(total):,}")
    print(format_breakdown_table(int(total), breakdown, top_k=top_k))

    # ------------------------------------------------------------------
    # Human-friendly qualitative interpretation (custom task)
    # NOTE: These thresholds are tuned for your *custom* per-shift penalties,
    # not the NRP benchmark scale.
    # ------------------------------------------------------------------
    print("\nWhat this means:")
    t = float(total)
    if t < 50_000:
        print("  [OK] EXCELLENT: Very few violations; schedule is close to ideal.")
    elif t < 250_000:
        print("  [OK] GOOD: Acceptable violations; most nurses and coverage look fine.")
    elif t < 1_000_000:
        print("  [!] FAIR: Significant violations; several nurses/constraints are problematic.")
    else:
        print("  [X] POOR: Many serious violations; schedule is not acceptable in practice.")

    denom = max(t, 1.0)

    def share(key: str) -> float:
        try:
            return float(breakdown.get(key, 0)) / denom
        except Exception:
            return 0.0

    if breakdown.get("cover", 0) > 0 and share("cover") >= 0.35:
        print("\n  Key issue: Coverage dominates (under/over-staffing penalties).")
        print("  Fix coverage first; other constraints are easier once staffing is feasible.")

    if breakdown.get("forbidden_successions", 0) > 0 and share("forbidden_successions") >= 0.25:
        print("\n  Key issue: Rest rules (forbidden shift successions) are frequently violated.")
        print("  Consider stronger decoder masking or higher penalties for forbidden transitions.")

    if breakdown.get("days_off", 0) > 0 and share("days_off") >= 0.20:
        print("\n  Key issue: Planned days off are being violated.")
        print("  If planned off is a hard requirement, enforce it via masking.")

    if breakdown.get("workload", 0) > 0 and share("workload") >= 0.20:
        print("\n  Key issue: Contract workload (min/max shifts) is imbalanced across nurses.")
        print("  Improve workload distribution once coverage feasibility is reached.")
