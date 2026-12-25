# experiment_utils/pretty_print.py
from __future__ import annotations

from typing import Any, Dict, List


def print_schedule(schedule: List[List[str]], inst, title: str = "Schedule") -> None:
    """Prints a wide table schedule (kept identical to your previous formatting)."""
    nurse_ids = inst.nurse_ids
    horizon = inst.horizon

    print(f"\n{'=' * 120}")
    print(f"{title:^120}")
    print(f"{'=' * 120}")

    header = "Nurse".ljust(10)
    for day in range(horizon):
        week = day // 7 + 1
        day_of_week = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][day % 7]
        header += f" W{week}_{day_of_week}".center(8)
    print(header)
    print("-" * 120)

    for nurse_idx, nurse_id in enumerate(nurse_ids):
        row = nurse_id.ljust(10)
        for day in range(horizon):
            shift = schedule[nurse_idx][day]
            row += f"{shift:^8}"
        print(row)

    print("=" * 120)


def schedule_to_string(schedule: List[List[str]], inst) -> str:
    """Condensed schedule string, e.g. `N1: --EDL...` (kept identical to prior)."""
    lines: List[str] = []
    for nurse_idx, nurse_id in enumerate(inst.nurse_ids):
        shifts_str = "".join([schedule[nurse_idx][day][0] for day in range(inst.horizon)])
        shifts_str = shifts_str.replace("O", "-")
        lines.append(f"{nurse_id}: {shifts_str}")
    return "\n".join(lines)


def human_interpretation_classic(schedule: List[List[str]], inst, penalty: float, breakdown: Dict[str, Any]) -> None:
    """Original (non-NRP) human interpretation block (copied verbatim)."""
    print(f"\n{'=' * 80}")
    print("HUMAN INTERPRETATION")
    print(f"{'=' * 80}")

    total_shifts_assigned = sum(
        1 for row in schedule for day in range(inst.horizon) if row[day] != "Off"
    )
    avg_shifts_per_nurse = total_shifts_assigned / max(1, len(inst.nurse_ids))

    print(f"\nSchedule Summary:")
    print(f"  - Planning horizon: {inst.horizon} days (2 weeks)")
    print(f"  - Number of nurses: {len(inst.nurse_ids)}")
    print(f"  - Shift types: {list(inst.shifts.keys())}")
    print(f"  - Total shift assignments: {total_shifts_assigned} (avg {avg_shifts_per_nurse:.1f} per nurse)")

    print(f"\nConstraint Violations Breakdown:")
    print(f"  Total penalty score: {penalty}")

    denom = penalty if penalty and penalty > 0 else 1.0

    def pct(x):
        return 100.0 * float(x) / float(denom)

    print(f"    - Workload (hours too few/many): {breakdown['workload']:,} ({pct(breakdown['workload']):.1f}%)")
    print(f"    - Forbidden shift sequences (rest): {breakdown['forbidden_successions']:,} ({pct(breakdown['forbidden_successions']):.1f}%)")
    print(f"    - Pre-booked days off violated: {breakdown['days_off']:,} ({pct(breakdown['days_off']):.1f}%)")
    print(f"    - Coverage gaps (understaffed): {breakdown['cover']:,} ({pct(breakdown['cover']):.1f}%)")
    print(f"    - Consecutive working days: {breakdown['consecutive_work']:,} ({pct(breakdown['consecutive_work']):.1f}%)")
    print(f"    - Consecutive days off: {breakdown['consecutive_off']:,} ({pct(breakdown['consecutive_off']):.1f}%)")
    print(f"    - Shift type limits: {breakdown['type_limits']:,} ({pct(breakdown['type_limits']):.1f}%)")
    print(f"    - Weekend overload: {breakdown['weekends']:,} ({pct(breakdown['weekends']):.1f}%)")
    print(f"    - Preference requests unmet: {breakdown['preferences']:,} ({pct(breakdown['preferences']):.1f}%)")

    print(f"\nWhat this means:")
    if penalty < 10000:
        print("  [OK] EXCELLENT: Very few violations, schedule is close to ideal.")
    elif penalty < 100000:
        print("  [OK] GOOD: Acceptable number of violations, most nurses are fine.")
    elif penalty < 500000:
        print("  [!] FAIR: Significant violations; some nurses have bad schedules.")
    else:
        print("  [X] POOR: Many serious violations; schedule is not acceptable in practice.")

    if breakdown.get("workload", 0) > penalty * 0.5:
        print("\n  Key issue: Many nurses are not working their required hours.")
        print("  (This workload balance is often the hardest constraint to satisfy.)")

    if breakdown.get("forbidden_successions", 0) > breakdown.get("cover", 0):
        print("\n  Key issue: Rest rules (shift sequences) are frequently violated.")
        print("  (E.g., forbidden patterns like D→E or L→E.)")

    if breakdown.get("cover", 0) > 10000:
        print("\n  Key issue: Many shifts are understaffed.")
        print("  (Coverage requirements are not met.)")


def human_interpretation_nrp(schedule: List[List[str]], inst, penalty: float, breakdown: Dict[str, Any]) -> None:
    """NRP-style human interpretation block (copied verbatim from main_experiments_nrp.py)."""
    print(f"\n{'=' * 80}")
    print("HUMAN INTERPRETATION")
    print(f"{'=' * 80}")

    total_shifts_assigned = sum(
        1 for row in schedule for day in range(inst.horizon) if row[day] != "Off"
    )
    avg_shifts_per_nurse = total_shifts_assigned / max(1, len(inst.nurse_ids))

    print(f"\nSchedule Summary:")
    print(f"  - Planning horizon: {inst.horizon} days (2 weeks)")
    print(f"  - Number of nurses: {len(inst.nurse_ids)}")
    print(f"  - Shift types: {list(inst.shifts.keys())}")
    print(f"  - Total shift assignments: {total_shifts_assigned} (avg {avg_shifts_per_nurse:.1f} per nurse)")

    total = breakdown.get("total", penalty)
    denom = float(total) if total and float(total) > 0 else 1.0

    def pct(x: float) -> float:
        return 100.0 * float(x) / float(denom)

    print(f"\nObjective / Constraints Breakdown:")
    print(f"  Total penalty score: {int(total) if isinstance(total, (int, float)) else total}")

    is_nrp = (
        ("objective_cover" in breakdown)
        or ("objective_preferences" in breakdown)
        or ("hard_violations" in breakdown)
        or any(k.startswith("hard_") for k in breakdown.keys())
    )

    if is_nrp:
        obj_cover = breakdown.get("objective_cover", 0)
        obj_pref = breakdown.get("objective_preferences", 0)
        hard_v = breakdown.get("hard_violations", 0)

        print(f"    - Objective: cover:        {obj_cover:,} ({pct(obj_cover):.1f}%)")
        print(f"    - Objective: preferences:  {obj_pref:,} ({pct(obj_pref):.1f}%)")
        print(f"    - Hard violations:         {hard_v:,} ({pct(hard_v):.1f}%)")

        hard_items = [(k, v) for k, v in breakdown.items() if k.startswith("hard_") and k not in ("hard_violations",)]
        hard_items = [(k, v) for k, v in hard_items if isinstance(v, (int, float)) and v != 0]
        if hard_items:
            print("\n  Hard-constraint violations (details):")
            for k, v in sorted(hard_items, key=lambda kv: (-kv[1], kv[0])):
                print(f"    - {k}: {int(v):,}")

        print(f"\nWhat this means:")
        if int(hard_v) > 0:
            print("  [X] INFEASIBLE: hard constraints violated (score dominated by infeasibility penalty).")
            print("    Reduce hard_violations first to reach feasibility, then optimize cover/preferences.")
        else:
            print("  [OK] FEASIBLE: hard constraints satisfied.")
            score = float(obj_cover) + float(obj_pref)
            if score < 1000:
                print("  [OK] EXCELLENT: close to benchmark-level objective values.")
            elif score < 10000:
                print("  [OK] GOOD: reasonable objective; can likely be improved.")
            else:
                print("  [!] FAIR/POOR: feasible but objective is still high; improve cover/preferences.")
    else:
        # fallback / old schema if ever used
        keys = [
            ("workload", "Workload (hours too few/many)"),
            ("forbidden_successions", "Forbidden shift sequences (rest)"),
            ("days_off", "Pre-booked days off violated"),
            ("cover", "Coverage gaps (understaffed)"),
            ("consecutive_work", "Consecutive working days"),
            ("consecutive_off", "Consecutive days off"),
            ("type_limits", "Shift type limits"),
            ("weekends", "Weekend overload"),
            ("preferences", "Preference requests unmet"),
        ]
        for k, label in keys:
            v = breakdown.get(k, 0)
            print(f"    - {label}: {v:,} ({pct(v):.1f}%)")
