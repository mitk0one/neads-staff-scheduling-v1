import os
# nurse_rostering/instance.py

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Set


@dataclass
class ShiftType:
    """
    Represents a single working shift type.

    Attributes:
        length: Duration of this shift in minutes (e.g. 480 for 8 hours).
        forbidden_next: List of shift IDs that cannot be assigned on the next day
                        after this shift for the same nurse (e.g. D -> no E).
    """
    length: int
    forbidden_next: List[str]


@dataclass
class StaffMember:
    """
    Represents one nurse's contract and scheduling constraints.

    Attributes:
        max_shifts: Maximum allowed number of shifts per type over the whole horizon,
                    e.g. {'E': 14, 'D': 14, 'L': 0}.
        max_total_minutes: Maximum allowed working minutes in the planning horizon.
        min_total_minutes: Minimum required working minutes in the planning horizon.
        max_consec_shifts: Maximum allowed number of consecutive working days.
        min_consec_shifts: Minimum required number of consecutive working days once
                           the nurse starts working.
        min_consec_days_off: Minimum required number of consecutive days off.
        max_weekends: Maximum allowed number of weekends (Sat/Sun) with at least
                      one working day.
    """
    max_shifts: Dict[str, int]
    max_total_minutes: int
    min_total_minutes: int
    max_consec_shifts: int
    min_consec_shifts: int
    min_consec_days_off: int
    max_weekends: int


@dataclass
class ShiftRequest:
    """
    Represents a single shift preference request (ON or OFF).

    Attributes:
        nurse: Nurse ID (e.g. 'A').
        day: Day index (0-based, 0..horizon-1).
        shift: Shift ID ('E', 'D' or 'L').
        weight: Importance of this preference; used as penalty weight if violated.
    """
    nurse: str
    day: int
    shift: str
    weight: int


@dataclass
class CoverRequirement:
    """
    Represents required staffing for a given day and shift.

    Attributes:
        required: Required number of nurses for this day/shift.
        under_penalty: Penalty per missing nurse if assigned < required.
        over_penalty: Penalty per extra nurse if assigned > required.
    """
    required: int
    under_penalty: int
    over_penalty: int


@dataclass
class NurseRosteringInstance:
    """
    Container for all parsed data from an NRP instance file (e.g. Instance3.txt).

    Attributes:
        horizon: Planning horizon length in days.
        shifts: Mapping from shift ID to ShiftType.
        staff: Mapping from nurse ID to StaffMember.
        days_off: Mapping from nurse ID to a set of days that must be off.
        shift_on_requests: List of preferred ON shift requests.
        shift_off_requests: List of preferred OFF shift requests.
        cover: Mapping from (day, shift) to CoverRequirement.
        nurse_ids: Ordered list of nurse IDs, used to index nurses in matrices.
    """
    horizon: int = 0
    shifts: Dict[str, ShiftType] = field(default_factory=dict)
    staff: Dict[str, StaffMember] = field(default_factory=dict)
    days_off: Dict[str, Set[int]] = field(default_factory=dict)
    shift_on_requests: List[ShiftRequest] = field(default_factory=list)
    shift_off_requests: List[ShiftRequest] = field(default_factory=list)
    cover: Dict[Tuple[int, str], CoverRequirement] = field(default_factory=dict)
    nurse_ids: List[str] = field(default_factory=list)

    def finalize(self) -> None:
        """
        Finalize instance initialization after parsing.

        Currently:
        - Creates a stable ordering of nurse IDs, so that you can map between
          index-based schedules (e.g. schedule[nurse_index][day]) and nurse IDs.

        Call this method once after parsing before using the instance.
        """
        self.nurse_ids = sorted(self.staff.keys())


def parse_instance(path: str) -> NurseRosteringInstance:
    """
    Parse a nurse rostering instance file (e.g. Instance3.txt) into a
    NurseRosteringInstance object.

    The file is expected to follow the NRP format:
    - SECTION_HORIZON
    - SECTION_SHIFTS
    - SECTION_STAFF
    - SECTION_DAYS_OFF
    - SECTION_SHIFT_ON_REQUESTS
    - SECTION_SHIFT_OFF_REQUESTS
    - SECTION_COVER

    Comments (lines starting with '#') and empty lines are ignored.

    Args:
        path: Filesystem path to the instance text file.

    Returns:
        A fully populated NurseRosteringInstance ready to be used by evaluation
        and optimization algorithms.
    """
    inst = NurseRosteringInstance()
    section = None

    with open(path, "r") as f:
        for raw_line in f:
            line = raw_line.strip()

            # Skip comments and empty lines
            if not line or line.startswith("#"):
                continue

            # Detect section headers
            if line.startswith("SECTION_"):
                section = line
                continue

            # Dispatch by section
            if section == "SECTION_HORIZON":
                inst.horizon = int(line)

            elif section == "SECTION_SHIFTS":
                _parse_shift_line(line, inst)

            elif section == "SECTION_STAFF":
                _parse_staff_line(line, inst)

            elif section == "SECTION_DAYS_OFF":
                _parse_day_off_line(line, inst)

            elif section == "SECTION_SHIFT_ON_REQUESTS":
                _parse_shift_request_line(line, inst, on_request=True)

            elif section == "SECTION_SHIFT_OFF_REQUESTS":
                _parse_shift_request_line(line, inst, on_request=False)

            elif section == "SECTION_COVER":
                _parse_cover_line(line, inst)

    inst.finalize()
    # Optional parser diagnostics. Kept off by default because parse_instance()
    # is called repeatedly during Custom NEAT, HPO, and parallel-worker runs.
    debug_instance = os.environ.get("NURSE_DEBUG_INSTANCE", "0").strip().lower() in {"1", "true", "yes", "on"}
    if debug_instance:
        print("[Debug] cover entries:", len(getattr(inst, "cover", {}) or {}))
        print("[Debug] shift_on_requests:", len(getattr(inst, "shift_on_requests", []) or []))
        print("[Debug] shift_off_requests:", len(getattr(inst, "shift_off_requests", []) or []))
    return inst


def _parse_shift_line(line: str, inst: NurseRosteringInstance) -> None:
    """
    Parse one line from SECTION_SHIFTS and update the instance.

    Line format:
        ShiftID,LengthMinutes,ForbiddenNext
    where ForbiddenNext is a '|' separated list of shift IDs or empty.

    Example:
        E,480,
        D,480,E
        L,480,E|D
    """
    parts = [p.strip() for p in line.split(",")]
    shift_id = parts[0]
    length = int(parts[1])
    forbidden_str = parts[2] if len(parts) > 2 else ""
    forbidden_next = [s for s in forbidden_str.split("|") if s]

    inst.shifts[shift_id] = ShiftType(length=length, forbidden_next=forbidden_next)


def _parse_staff_line(line: str, inst: NurseRosteringInstance) -> None:
    """
    Parse one line from SECTION_STAFF and update the instance.

    Line format:
        ID,MaxShifts,MaxTotalMinutes,MinTotalMinutes,
           MaxConsecutiveShifts,MinConsecutiveShifts,
           MinConsecutiveDaysOff,MaxWeekends

    Example:
        A,E=14|D=14|L=0,4320,3360,5,2,2,1

    This function extracts:
        - max_shifts as a dict of shift_type -> max_count
        - numeric contract parameters
    """
    parts = [p.strip() for p in line.split(",")]
    nurse_id = parts[0]

    # MaxShifts is a '|' separated list of 'ShiftID=MaxCount'
    max_shifts_str = parts[1]
    max_shifts_items = max_shifts_str.split("|")
    max_shifts: Dict[str, int] = {}
    for item in max_shifts_items:
        shift_id, max_count_str = item.split("=")
        max_shifts[shift_id] = int(max_count_str)

    max_total_minutes = int(parts[2])
    min_total_minutes = int(parts[3])
    max_consec_shifts = int(parts[4])
    min_consec_shifts = int(parts[5])
    min_consec_days_off = int(parts[6])
    max_weekends = int(parts[7])

    inst.staff[nurse_id] = StaffMember(
        max_shifts=max_shifts,
        max_total_minutes=max_total_minutes,
        min_total_minutes=min_total_minutes,
        max_consec_shifts=max_consec_shifts,
        min_consec_shifts=min_consec_shifts,
        min_consec_days_off=min_consec_days_off,
        max_weekends=max_weekends,
    )

    # Ensure days_off entry exists (may be filled later)
    if nurse_id not in inst.days_off:
        inst.days_off[nurse_id] = set()


def _parse_day_off_line(line: str, inst: NurseRosteringInstance) -> None:
    """
    Parse one line from SECTION_DAYS_OFF and update the instance.

    Line format:
        EmployeeID,DayIndexes

    Example:
        A,0
        B,6

    Multiple day indexes may appear separated by '|', but Instance3 uses a single
    day per line.
    """
    parts = [p.strip() for p in line.split(",")]
    nurse_id = parts[0]
    # Day indexes might be '1' or '1|3|5' in other instances
    days_str = parts[1]
    day_tokens = [d for d in days_str.split("|") if d]
    days = {int(d) for d in day_tokens}

    if nurse_id not in inst.days_off:
        inst.days_off[nurse_id] = set()

    inst.days_off[nurse_id].update(days)


def _parse_shift_request_line(line: str,
                              inst: NurseRosteringInstance,
                              on_request: bool) -> None:
    """
    Parse one line from SECTION_SHIFT_ON_REQUESTS or SECTION_SHIFT_OFF_REQUESTS.

    Line format:
        EmployeeID,Day,ShiftID,Weight

    Example (ON):
        B,0,D,1

    If on_request is True, the request is appended to shift_on_requests,
    otherwise to shift_off_requests.
    """
    parts = [p.strip() for p in line.split(",")]
    nurse_id = parts[0]
    day = int(parts[1])
    shift_id = parts[2]
    weight = int(parts[3])

    request = ShiftRequest(nurse=nurse_id, day=day, shift=shift_id, weight=weight)

    if on_request:
        inst.shift_on_requests.append(request)
    else:
        inst.shift_off_requests.append(request)


def _parse_cover_line(line: str, inst: NurseRosteringInstance) -> None:
    """
    Parse one line from SECTION_COVER and update the instance.

    Line format:
        Day,ShiftID,Requirement,WeightUnder,WeightOver

    Example:
        0,E,2,100,1
    """
    parts = [p.strip() for p in line.split(",")]
    day = int(parts[0])
    shift_id = parts[1]
    required = int(parts[2])
    under_penalty = int(parts[3])
    over_penalty = int(parts[4])

    inst.cover[(day, shift_id)] = CoverRequirement(
        required=required,
        under_penalty=under_penalty,
        over_penalty=over_penalty,
    )
