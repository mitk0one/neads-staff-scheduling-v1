# nurse_rostering/evaluator_nrp.py

from typing import List, Dict, Tuple, Union
from .instance import NurseRosteringInstance


# A big number so infeasible schedules are always worse than any feasible one.
# You can tune this, but keep it safely above any plausible cover+pref score.
INFEASIBLE_PENALTY_BASE = 10_000_000
INFEASIBLE_PENALTY_PER_VIOLATION = 10_000

def evaluate_nrp(schedule: List[List[str]],
                 inst: NurseRosteringInstance,
                 return_breakdown: bool = False
                 ) -> Union[int, Tuple[int, Dict[str, int]]]:
    nurse_ids = inst.nurse_ids
    num_nurses = len(nurse_ids)
    horizon = inst.horizon

    # Compute objective terms ALWAYS (so you can inspect them even if infeasible)
    cover_penalty = _coverage_penalty(schedule, inst, num_nurses, horizon)
    pref_penalty = _preference_penalty(schedule, inst, nurse_ids)

    hard_breakdown, hard_violations = _hard_violations(schedule, inst, nurse_ids, num_nurses, horizon)

    if hard_violations > 0:
        total = INFEASIBLE_PENALTY_BASE + hard_violations * INFEASIBLE_PENALTY_PER_VIOLATION
        # (Optional) keep infeasible dominance but still add objective for tie-breaking:
        # total = total + cover_penalty + pref_penalty

        if return_breakdown:
            breakdown = {
                "objective_cover": cover_penalty,
                "objective_preferences": pref_penalty,
                "hard_violations": hard_violations,
                **{f"hard_{k}": v for k, v in hard_breakdown.items()},
                "total": total,
            }
            return total, breakdown
        return total

    # Feasible => objective is ONLY cover + preferences
    total = cover_penalty + pref_penalty

    if return_breakdown:
        breakdown = {
            "objective_cover": cover_penalty,
            "objective_preferences": pref_penalty,
            "hard_violations": 0,
            "total": total,
        }
        return total, breakdown

    return total



def _coverage_penalty(schedule: List[List[str]],
                      inst: NurseRosteringInstance,
                      num_nurses: int,
                      horizon: int) -> int:
    """
    Soft objective component: SECTION_COVER weights.
    """
    penalty = 0
    for day in range(horizon):
        for shift_id in inst.shifts.keys():
            assigned_count = 0
            for nurse_index in range(num_nurses):
                if schedule[nurse_index][day] == shift_id:
                    assigned_count += 1

            cover_req = inst.cover.get((day, shift_id))
            if cover_req is None:
                continue

            if assigned_count < cover_req.required:
                missing = cover_req.required - assigned_count
                penalty += missing * cover_req.under_penalty
            elif assigned_count > cover_req.required:
                extra = assigned_count - cover_req.required
                penalty += extra * cover_req.over_penalty

    return penalty


def _preference_penalty(schedule: List[List[str]],
                        inst: NurseRosteringInstance,
                        nurse_ids: List[str]) -> int:
    """
    Soft objective component: SHIFT_ON and SHIFT_OFF request weights.
    """
    penalty = 0
    id_to_index: Dict[str, int] = {nid: i for i, nid in enumerate(nurse_ids)}

    # ON: if not satisfied, add weight
    for req in inst.shift_on_requests:
        nurse_idx = id_to_index[req.nurse]
        if schedule[nurse_idx][req.day] != req.shift:
            penalty += req.weight

    # OFF: if violated (assigned that shift), add weight
    for req in inst.shift_off_requests:
        nurse_idx = id_to_index[req.nurse]
        if schedule[nurse_idx][req.day] == req.shift:
            penalty += req.weight

    return penalty


def _hard_violations(schedule: List[List[str]],
                     inst: NurseRosteringInstance,
                     nurse_ids: List[str],
                     num_nurses: int,
                     horizon: int) -> Tuple[Dict[str, int], int]:
    """
    Count HARD constraint violations (feasibility).
    Returns: (breakdown_dict, total_violation_count)

    Hard constraints enforced here (per NRP spec style):
      - Days off must be Off
      - Forbidden successions
      - Max shifts per type
      - Min/max total minutes
      - Max consecutive working days
      - Min consecutive working days
      - Min consecutive days off
      - Max weekends
      - Unknown shift codes (not Off and not in inst.shifts)
    """
    b = {
        "unknown_shift": 0,
        "days_off": 0,
        "forbidden_successions": 0,
        "type_limits": 0,
        "total_minutes": 0,
        "max_consecutive_work": 0,
        "min_consecutive_work": 0,
        "min_consecutive_off": 0,
        "max_weekends": 0,
    }

    # Per-nurse checks
    for nurse_index, nurse_id in enumerate(nurse_ids):
        staff = inst.staff[nurse_id]
        shifts_for_nurse = schedule[nurse_index]

        # Unknown shifts + minutes + shift type counts
        shift_counts: Dict[str, int] = {sid: 0 for sid in inst.shifts.keys()}
        total_minutes = 0

        for day in range(horizon):
            s = shifts_for_nurse[day]
            if s == "Off":
                continue
            if s not in inst.shifts:
                b["unknown_shift"] += 1
                continue
            shift_counts[s] += 1
            total_minutes += inst.shifts[s].length

        # Max shifts per type
        for shift_id, max_allowed in staff.max_shifts.items():
            used = shift_counts.get(shift_id, 0)
            if used > max_allowed:
                b["type_limits"] += (used - max_allowed)

        # Min/max total minutes
        if total_minutes < staff.min_total_minutes:
            b["total_minutes"] += 1
        if total_minutes > staff.max_total_minutes:
            b["total_minutes"] += 1

        # Planned days off must be Off
        planned_off_days = inst.days_off.get(nurse_id, set())
        for day in planned_off_days:
            if shifts_for_nurse[day] != "Off":
                b["days_off"] += 1

        # Forbidden successions
        for day in range(horizon - 1):
            today = shifts_for_nurse[day]
            tomorrow = shifts_for_nurse[day + 1]
            if today == "Off" or tomorrow == "Off":
                continue
            if today in inst.shifts and tomorrow in inst.shifts[today].forbidden_next:
                b["forbidden_successions"] += 1

        # Consecutive blocks
        consec_work = 0
        consec_off = 0
        work_blocks = []
        off_blocks = []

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

        for length in work_blocks:
            if length > staff.max_consec_shifts:
                b["max_consecutive_work"] += 1
            if length < staff.min_consec_shifts:
                b["min_consecutive_work"] += 1

        for length in off_blocks:
            if length < staff.min_consec_days_off:
                b["min_consecutive_off"] += 1

        # Weekends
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

        if weekends_worked > staff.max_weekends:
            b["max_weekends"] += (weekends_worked - staff.max_weekends)

    total_violations = sum(b.values())
    return b, total_violations
