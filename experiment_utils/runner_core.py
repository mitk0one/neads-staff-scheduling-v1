# experiment_utils/runner_core.py
from __future__ import annotations

import configparser
import csv
import json
import os
import random
import re
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib

# Draw plots to files only. The default Tk backend on Windows can crash the
# process when Tk objects are released from a worker thread
# ("main thread is not in main loop" / "Tcl_AsyncDelete").
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from experiment_utils.experiment_config import load_experiment_config
from experiment_utils.neat_ini_writer import GeneratedNeatConfigs, generate_neat_ini_files
from nurse_rostering.instance import parse_instance


# =============================================================================
# Public types / hooks
# =============================================================================

Schedule = List[List[str]]

EvaluateFn = Callable[[Schedule, Any], Any]
ComputeFeaturesFn = Callable[[Schedule, Any, int, int], List[float]]
PrintScheduleFn = Callable[[Schedule, Any, str], None]
ScheduleToStringFn = Callable[[Schedule, Any], str]
HumanInterpretationFn = Callable[[Schedule, Any, float, Dict[str, Any]], None]


@dataclass(frozen=True)
class RunnerHooks:
    """Pluggable printing to keep each entrypoint's preferred text intact."""
    print_schedule: PrintScheduleFn
    schedule_to_string: ScheduleToStringFn
    human_interpretation: HumanInterpretationFn
    run_dir_suffix: str = ""
    summary_title: str = "SUMMARY COMPARISON"
    plot_title: str = "Best penalty progression by generation"
    footer_lines: Tuple[str, ...] = ()


@dataclass
class AlgoRunResult:
    algorithm: str
    best_penalty: float
    runtime_seconds: float  # main algorithm runtime for this seed
    best_penalty_history: Optional[List[float]]  # per-generation (if parseable)
    log_path: str
    schedule_path: str
    breakdown_path: str
    hpo_runtime_seconds: float = 0.0  # one-time startup HPO time, if applicable
    hpo_results_dir: str = ""
    hpo_trials_path: str = ""
    hpo_best_history_path: str = ""
    hpo_best_improvements_path: str = ""
    hpo_summary_path: str = ""
    hpo_best_params_path: str = ""
    hpo_tuned_config_path: str = ""
    hpo_selected_config_copy_path: str = ""
    hpo_best_trial_config_copy_path: str = ""


# =============================================================================
# Internal utilities
# =============================================================================

class _Tee:
    """Write to console and a file simultaneously (captures 'terminal-like' output into run logs)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s: str) -> int:
        n = 0
        for st in self.streams:
            try:
                n = st.write(s)
                st.flush()
            except Exception:
                pass
        return n

    def flush(self) -> None:
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def _validate_and_apply_neat_policy_from_yaml(raw_cfg: dict) -> None:
    """
    Reads cfg.neat.policy.* and sets environment variables for schedule-building policy.

    We set BOTH NURSE_POLICY_* and NRP_POLICY_*.
    We also keep legacy NURSE_* keys for older code paths.
    """
    neat_policy = ((raw_cfg.get("neat", {}) or {}).get("policy", {}) or {})
    if not isinstance(neat_policy, dict):
        return

    allowed_mode = {"argmax", "softmax"}
    allowed_sched = {"constant", "cosine"}
    allowed_combine = {"multiply", "override"}

    def set_env_all(policy_key: str, val: str, *, legacy_short: str | None = None) -> None:
        os.environ[f"NURSE_POLICY_{policy_key}"] = val
        os.environ[f"NRP_POLICY_{policy_key}"] = val
        if legacy_short is not None:
            os.environ[f"NURSE_{legacy_short}"] = val

    # selection mode
    if "selection_mode" in neat_policy:
        mode = str(neat_policy["selection_mode"]).strip().lower()
        if mode == "softmax_sampling":
            mode = "softmax"
        if mode not in allowed_mode:
            raise ValueError(f"Invalid neat.policy.selection_mode='{mode}'. Allowed: {sorted(allowed_mode)}")
        set_env_all("SELECTION_MODE", mode, legacy_short="SELECTION_MODE")

    # decision-level temperature schedule
    if "temperature_schedule" in neat_policy:
        sched = str(neat_policy["temperature_schedule"]).strip().lower()
        if sched not in allowed_sched:
            raise ValueError(f"Invalid neat.policy.temperature_schedule='{sched}'. Allowed: {sorted(allowed_sched)}")
        set_env_all("TEMPERATURE_SCHEDULE", sched, legacy_short="TEMPERATURE_SCHEDULE")

    # decision-level temperature start/end
    if "temperature_start" in neat_policy:
        set_env_all("TEMPERATURE_START", str(neat_policy["temperature_start"]), legacy_short="TEMPERATURE_START")
    if "temperature_end" in neat_policy:
        set_env_all("TEMPERATURE_END", str(neat_policy["temperature_end"]), legacy_short="TEMPERATURE_END")

    # generation-level temperature schedule
    if "gen_temperature_schedule" in neat_policy:
        gsch = str(neat_policy["gen_temperature_schedule"]).strip().lower()
        if gsch not in allowed_sched:
            raise ValueError(
                f"Invalid neat.policy.gen_temperature_schedule='{gsch}'. Allowed: {sorted(allowed_sched)}"
            )
        set_env_all("GEN_TEMPERATURE_SCHEDULE", gsch)

    if "gen_temperature_start" in neat_policy:
        set_env_all("GEN_TEMPERATURE_START", str(neat_policy["gen_temperature_start"]))
    if "gen_temperature_end" in neat_policy:
        set_env_all("GEN_TEMPERATURE_END", str(neat_policy["gen_temperature_end"]))

    if "temperature_combine" in neat_policy:
        comb = str(neat_policy["temperature_combine"]).strip().lower()
        if comb not in allowed_combine:
            raise ValueError(f"Invalid neat.policy.temperature_combine='{comb}'. Allowed: {sorted(allowed_combine)}")
        set_env_all("TEMPERATURE_COMBINE", comb)


def _validate_and_apply_masking_from_yaml(raw_cfg: dict) -> None:
    """
    Reads cfg.neat.decoder_masking.* and sets environment variables for decoder masking.
    """
    masking = ((raw_cfg.get("neat", {}) or {}).get("decoder_masking", {}) or {})
    if not isinstance(masking, dict):
        return

    def set_bool_env(key: str, val: bool) -> None:
        os.environ[key] = "1" if bool(val) else "0"

    # Global on/off
    if "enabled" in masking:
        set_bool_env("NURSE_DECODER_MASKING", bool(masking["enabled"]))

    # Individual masks
    if "planned_off" in masking:
        set_bool_env("NURSE_MASK_PLANNED_OFF", bool(masking["planned_off"]))
    if "forbidden_successions" in masking:
        set_bool_env("NURSE_MASK_FORBIDDEN_SUCCESSIONS", bool(masking["forbidden_successions"]))
    if "max_consec" in masking:
        set_bool_env("NURSE_MASK_MAX_CONSEC", bool(masking["max_consec"]))
    if "type_quota" in masking:
        set_bool_env("NURSE_MASK_TYPE_QUOTA", bool(masking["type_quota"]))


def _make_run_dir(experiment_name: str, *, suffix: str = "") -> Path:
    runs_root = Path(__file__).resolve().parent.parent / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = runs_root / f"{ts}__{experiment_name}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (run_dir / "tables").mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)
    return run_dir


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp_{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp_{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        _atomic_write_text(path, "")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _write_markdown_table(path: Path, headers: List[str], rows: List[List[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out_lines = []
    out_lines.append("| " + " | ".join(headers) + " |")
    out_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        out_lines.append("| " + " | ".join(r) + " |")
    _atomic_write_text(path, "\n".join(out_lines) + "\n")


def _save_schedule_artifacts(
    run_dir: Path,
    prefix: str,
    schedule: Schedule,
    inst: Any,
    *,
    schedule_to_string: ScheduleToStringFn,
) -> Tuple[Path, Path]:
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    full_path = artifacts_dir / f"{prefix}_schedule_full.txt"
    condensed_path = artifacts_dir / f"{prefix}_schedule_condensed.txt"

    _atomic_write_text(full_path, schedule_to_string(schedule, inst))
    _atomic_write_text(condensed_path, schedule_to_string(schedule, inst))

    return full_path, condensed_path


def _print_breakdown_stable(total: float, breakdown: Dict[str, Any], *, indent: str = "  ") -> None:
    keys = sorted(breakdown.keys())
    for k in keys:
        try:
            v = breakdown.get(k, 0)
        except Exception:
            v = 0
        print(f"{indent}{k:<28} {v:>12,.0f}")
    print(f"{indent}{'-'*28} {'-'*12}")
    print(f"{indent}{'TOTAL':<28} {float(total):>12,.0f}")


def _parse_best_penalty_series_from_log(log_text: str) -> List[float]:
    """Extracts a best-penalty series from lines like: 'Generation 12: best penalty = 12345'."""
    series: List[float] = []
    for line in log_text.splitlines():
        m = re.search(r"Generation\s+(\d+)\s*:\s*best penalty\s*=\s*([0-9eE\+\-\.]+)", line)
        if m:
            try:
                series.append(float(m.group(2)))
            except Exception:
                pass
    return series


def _parse_best_fitness_series_from_log(log_text: str) -> List[float]:
    """Extracts neat-python best fitness series from StdOutReporter lines."""
    series: List[float] = []
    for line in log_text.splitlines():
        # neat-python: "Best fitness: 123.456"
        m = re.search(r"Best fitness:\s*([0-9eE\+\-\.]+)", line)
        if m:
            try:
                series.append(float(m.group(1)))
            except Exception:
                pass
    return series


def _parse_neat_penalty_history_from_log(log_text: str) -> List[float]:
    """
    Extract per-generation penalty history for both vanilla and custom NEAT.

    Preferred source is the explicit wrapper line:
        Generation 12: best penalty = 12345

    This line is printed by both vanilla and custom nurse NEAT wrappers and
    represents the final best penalty produced in that outer generation.
    Fallback is neat-style fitness output, converted via penalty = -fitness.
    """
    penalty_series = _parse_best_penalty_series_from_log(log_text)
    if penalty_series:
        return penalty_series

    best_fit = _parse_best_fitness_series_from_log(log_text)
    return [-x for x in best_fit] if best_fit else []


def _history_rows(seed: int, results: List[AlgoRunResult]) -> List[Dict[str, Any]]:
    """Convert available per-generation histories to long CSV/JSON-friendly rows."""
    rows: List[Dict[str, Any]] = []
    for r in results:
        if not r.best_penalty_history:
            continue
        for generation, penalty in enumerate(r.best_penalty_history):
            rows.append(
                {
                    "seed": int(seed),
                    "algorithm": r.algorithm,
                    "generation": int(generation),
                    "best_penalty": float(penalty),
                }
            )
    return rows


def _write_history_tables(
    tables_dir: Path,
    rows: List[Dict[str, Any]],
    *,
    long_name: str = "best_penalty_history_long.csv",
    pivot_name: str = "best_penalty_history_pivot.csv",
) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Write per-generation histories in both long and pivot form.

    Long format columns:
        seed, algorithm, generation, best_penalty

    Pivot format columns:
        seed, generation, <algorithm 1>, <algorithm 2>, ...
    """
    if not rows:
        return None, None

    tables_dir.mkdir(parents=True, exist_ok=True)

    long_path = tables_dir / long_name
    rows_sorted = sorted(rows, key=lambda r: (int(r["seed"]), int(r["generation"]), str(r["algorithm"])))
    _write_csv(long_path, rows_sorted)

    algorithms = sorted({str(r["algorithm"]) for r in rows_sorted})
    keys = sorted({(int(r["seed"]), int(r["generation"])) for r in rows_sorted})

    lut: Dict[Tuple[int, int, str], float] = {}
    for r in rows_sorted:
        lut[(int(r["seed"]), int(r["generation"]), str(r["algorithm"]))] = float(r["best_penalty"])

    pivot_rows: List[Dict[str, Any]] = []
    for seed, generation in keys:
        pr: Dict[str, Any] = {"seed": seed, "generation": generation}
        for algo in algorithms:
            pr[algo] = lut.get((seed, generation, algo), "")
        pivot_rows.append(pr)

    pivot_path = tables_dir / pivot_name
    _write_csv(pivot_path, pivot_rows)

    return long_path, pivot_path


def _plot_histories(run_dir: Path, histories: Dict[str, List[float]], *, title: str) -> Optional[Path]:
    if not histories:
        return None

    # Filter empty series
    histories = {k: v for k, v in histories.items() if v}
    if not histories:
        return None

    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib.ticker as mticker

    # --- Figure / axes ---
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=200)

    # Consistent marker cycle (no explicit colors -> keep matplotlib default palette)
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">"]
    marker_i = 0

    # Plot each history
    max_len = 0
    for name, series in histories.items():
        xs = list(range(len(series)))
        max_len = max(max_len, len(series))
        ax.plot(
            xs,
            series,
            linewidth=2.0,
            marker=markers[marker_i % len(markers)],
            markersize=4,
            markevery=max(1, len(series) // 10),  # markers not too dense
            label=name,
        )
        marker_i += 1

    # --- Labels / title ---
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel("Generation / Iteration", fontsize=10)
    ax.set_ylabel("Best penalty (lower is better)", fontsize=10)

    # --- Ticks / formatting ---
    ax.tick_params(axis="both", labelsize=9)

    # Force integer ticks on X
    if max_len > 0:
        ax.set_xticks(list(range(max_len)))

    # Thousands separator on Y
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, pos: f"{int(x):,}"))

    # Minor ticks
    ax.minorticks_on()

    # --- Grid (paper-friendly) ---
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, alpha=0.25)
    ax.grid(True, which="minor", linestyle="--", linewidth=0.4, alpha=0.15)

    # Clean spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    ax.legend(
        loc="upper right",
        fontsize=9,
        frameon=True,
        framealpha=0.9,
        borderpad=0.6,
        handlelength=2.0,
    )

    fig.tight_layout()

    # Save both PNG (quick viewing) and PDF (paper)
    png_path = plots_dir / "best_penalty_progression.png"
    pdf_path = plots_dir / "best_penalty_progression.pdf"
    fig.savefig(png_path, dpi=250, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    return png_path


# =============================================================================
# Multi-seed helpers (NEW)
# =============================================================================

def _make_seed_run_dir(base_run_dir: Path, seed: int) -> Path:
    """Create per-seed subdirectory under the main run directory."""
    seed_dir = base_run_dir / f"seed_{int(seed):04d}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "logs").mkdir(parents=True, exist_ok=True)
    (seed_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (seed_dir / "tables").mkdir(parents=True, exist_ok=True)
    (seed_dir / "plots").mkdir(parents=True, exist_ok=True)
    return seed_dir


def _resolve_seeds(experiment_cfg: Dict[str, Any]) -> List[int]:
    """
    Seeds-only resolver (STRICT).

    Requires:
      experiment.seeds: non-empty list[int]

    Optional:
      experiment.repeats: int >= 1
        - If repeats > 1, we expand deterministically using (seed + 1000 * repeat_idx)
          to avoid collisions in logs/artifacts.
        - If you want "repeat the same seed exactly", just list it multiple times in seeds.
    """
    exp = experiment_cfg or {}

    seeds_val = exp.get("seeds", None)
    if not isinstance(seeds_val, (list, tuple)) or len(seeds_val) == 0:
        raise ValueError("Config requires experiment.seeds to be a non-empty list of integers")

    try:
        base_seeds = [int(s) for s in seeds_val]
    except Exception as e:
        raise ValueError("experiment.seeds must contain only integers") from e

    repeats = int(exp.get("repeats", 1) or 1)
    if repeats <= 0:
        raise ValueError("experiment.repeats must be > 0")

    # Expand by repeats (deterministic offsets)
    seeds: List[int] = []
    if repeats > 1:
        for r in range(repeats):
            for s in base_seeds:
                seeds.append(int(s) + 1000 * r)
    else:
        seeds = list(base_seeds)

    # De-dup while preserving order
    seen = set()
    out: List[int] = []
    for s in seeds:
        if s not in seen:
            seen.add(s)
            out.append(s)

    return out


def _write_multi_seed_tables(base_run_dir: Path, rows: List[Dict[str, Any]]) -> None:
    """Write multi-seed comparison tables into base_run_dir/tables.

    rows: list of dicts with keys:
      seed, algorithm, best_penalty, runtime_seconds, log_path, schedule_path, breakdown_path
    """
    tables_dir = base_run_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    long_path = tables_dir / "multi_seed_results_long.csv"
    _write_csv(long_path, rows)

    # pivot: algorithm x seed -> best_penalty
    algos = sorted({str(r.get("algorithm", "")) for r in rows if r.get("algorithm")})
    seeds = sorted({int(r.get("seed")) for r in rows if "seed" in r})

    lut: Dict[Tuple[str, int], float] = {}
    for r in rows:
        try:
            a = str(r["algorithm"])
            s = int(r["seed"])
            lut[(a, s)] = float(r["best_penalty"])
        except Exception:
            continue

    pivot_rows: List[Dict[str, Any]] = []
    for a in algos:
        pr: Dict[str, Any] = {"algorithm": a}
        for s in seeds:
            pr[f"seed_{s}"] = lut.get((a, s), "")
        pivot_rows.append(pr)

    pivot_path = tables_dir / "multi_seed_results_pivot.csv"
    _write_csv(pivot_path, pivot_rows)

    print("\n[Multi-seed tables saved]")
    print(f"  - {long_path}")
    print(f"  - {pivot_path}")

def _dc(cls, **kwargs):
    """
    Safe dataclass constructor:
    - keeps only keys that exist in cls.__dataclass_fields__
    - prevents crashes when YAML contains old/alias keys
    """
    fields = getattr(cls, "__dataclass_fields__", None)
    if not fields:
        # not a dataclass; just call it
        return cls(**kwargs)
    allowed = set(fields.keys())
    filtered = {k: v for k, v in kwargs.items() if k in allowed}
    return cls(**filtered)




def _set_ini_option_text(text: str, section: str, option: str, value: Any) -> str:
    """Set an INI option while preserving comments as much as possible."""
    value_s = str(value)
    section_re = re.compile(rf"(?im)^\s*\[{re.escape(section)}\]\s*$")
    m = section_re.search(text)
    if not m:
        suffix = "" if text.endswith("\n") else "\n"
        return text + suffix + f"\n[{section}]\n{option} = {value_s}\n"

    body_start = m.end()
    next_section = re.search(r"(?m)^\s*\[[^\]]+\]\s*$", text[body_start:])
    body_end = body_start + next_section.start() if next_section else len(text)
    body = text[body_start:body_end]

    opt_re = re.compile(rf"(?im)^(\s*{re.escape(option)}\s*=\s*).*$")
    if opt_re.search(body):
        new_body = opt_re.sub(rf"\g<1>{value_s}", body, count=1)
    else:
        insertion = f"\n{option} = {value_s}\n"
        new_body = insertion + body
    return text[:body_start] + new_body + text[body_end:]


def _force_custom_neat_main_budget_in_ini(ini_path: Path, *, pop_size: int, max_generations: int) -> None:
    """Force final/main Custom NEAT runtime budget to match experiment.yaml.

    This is mainly a safety net after HPO writes a tuned config: even if a future
    HPO space includes NEAT.pop_size or NEAT.max_generations, the main run still
    uses the experiment YAML budget.
    """
    text = ini_path.read_text(encoding="utf-8")
    text = _set_ini_option_text(text, "NEAT", "pop_size", int(pop_size))
    text = _set_ini_option_text(text, "NEAT", "max_generations", int(max_generations))
    ini_path.write_text(text, encoding="utf-8")


def _force_custom_hpo_enabled_in_ini(ini_path: Path, *, enabled: bool) -> None:
    """Force [HyperparameterOptimization].enabled in a generated custom NEAT INI."""
    text = ini_path.read_text(encoding="utf-8")
    text = _set_ini_option_text(
        text,
        "HyperparameterOptimization",
        "enabled",
        "true" if bool(enabled) else "false",
    )
    ini_path.write_text(text, encoding="utf-8")


def _copy_custom_ini_variant(
    src_ini: Path,
    dst_ini: Path,
    *,
    hpo_enabled: bool,
    pop_size: int,
    max_generations: int,
) -> Path:
    """Create a custom NEAT INI variant with explicit HPO and YAML budget settings."""
    dst_ini.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_ini, dst_ini)
    _force_custom_neat_main_budget_in_ini(
        dst_ini,
        pop_size=int(pop_size),
        max_generations=int(max_generations),
    )
    _force_custom_hpo_enabled_in_ini(dst_ini, enabled=bool(hpo_enabled))
    return dst_ini
def _read_custom_neat_runtime_budget(
    ini_path: Path,
    *,
    fallback_pop_size: int,
    fallback_generations: int,
) -> Tuple[int, int]:
    """Read Custom NEAT runtime budget from [NEAT] in the generated/tuned INI.

    The generated/tuned INI is patched from experiment.yaml for the final/main
    run budget, then read back here so the wrapper and config agree.
    """
    cp = configparser.ConfigParser()
    cp.optionxform = str
    try:
        cp.read(str(ini_path))
    except Exception:
        return int(fallback_pop_size), int(fallback_generations)

    pop = int(fallback_pop_size)
    gens = int(fallback_generations)

    if cp.has_section("NEAT"):
        if cp.has_option("NEAT", "pop_size"):
            try:
                pop = cp.getint("NEAT", "pop_size")
            except Exception:
                pop = int(str(cp.get("NEAT", "pop_size")).strip())
        if cp.has_option("NEAT", "max_generations"):
            try:
                gens = cp.getint("NEAT", "max_generations")
            except Exception:
                gens = int(str(cp.get("NEAT", "max_generations")).strip())

    return int(pop), int(gens)


# =============================================================================
# Runner entry
# =============================================================================
def run_experiment(
    *,
    config_path: str,
    evaluate_fn: Callable[..., Any],
    compute_state_features_fn: ComputeFeaturesFn,
    hooks: RunnerHooks,
    evaluator_env_module: str,
    evaluator_env_fn: str,
) -> Path:
    # -------------------------------------------------------------------------
    # Safe dataclass constructor (prevents "unexpected keyword argument" crashes)
    # -------------------------------------------------------------------------
    def _dc(cls, **kwargs):
        fields = getattr(cls, "__dataclass_fields__", None)
        if not fields:
            return cls(**kwargs)
        allowed = set(fields.keys())
        return cls(**{k: v for k, v in kwargs.items() if k in allowed})

    cfg = load_experiment_config(config_path)
    raw = cfg.raw
    out = cfg.output

    # Controls parser diagnostics in nurse_rostering/instance.py.
    # This must be set before parse_instance(), and worker processes inherit it.
    os.environ["NURSE_DEBUG_INSTANCE"] = "1" if bool(out.get("debug_instance", False)) else "0"

    seeds = _resolve_seeds(cfg.experiment)

    base_run_dir = _make_run_dir(str(cfg.experiment["name"]), suffix=hooks.run_dir_suffix)

    # Copy YAML config to base run dir
    try:
        shutil.copy2(Path(config_path).resolve(), base_run_dir / Path(config_path).name)
    except Exception:
        pass

    # Instance (shared across seeds)
    instance_path = str(cfg.experiment["instance_path"])
    inst = parse_instance(instance_path)

    # Needed for Custom NEAT parallel workers (Windows multiprocessing)
    os.environ["NURSE_INSTANCE_PATH"] = str(Path(instance_path).resolve())

    # Ensure Custom NEAT workers use the SAME evaluator as this runner
    os.environ["NURSE_EVALUATOR_MODULE"] = evaluator_env_module
    os.environ["NURSE_EVALUATOR_FN"] = evaluator_env_fn

    pop_size = int(cfg.budget_population_size)
    generations = int(cfg.budget_generations)
    verbose = bool(out.get("verbose", True))

    # Generation-level temperature context (TOTAL known here; IDX set per generation by solvers)
    os.environ["NURSE_POLICY_GENERATION_TOTAL"] = str(int(generations))
    os.environ["NRP_POLICY_GENERATION_TOTAL"] = str(int(generations))
    os.environ["NURSE_POLICY_GENERATION_IDX"] = "0"
    os.environ["NRP_POLICY_GENERATION_IDX"] = "0"

    # STRICT validate + apply policy from YAML (fail fast on typos)
    _validate_and_apply_neat_policy_from_yaml(raw)
    _validate_and_apply_masking_from_yaml(raw)

    print(
        "[Policy] selection_mode="
        f"{os.environ.get('NURSE_POLICY_SELECTION_MODE', os.environ.get('NURSE_SELECTION_MODE', 'argmax'))} | "
        "temp_schedule="
        f"{os.environ.get('NURSE_POLICY_TEMPERATURE_SCHEDULE', os.environ.get('NURSE_TEMPERATURE_SCHEDULE', 'constant'))} | "
        "T_start="
        f"{os.environ.get('NURSE_POLICY_TEMPERATURE_START', os.environ.get('NURSE_TEMPERATURE_START', '1.0'))} | "
        "T_end="
        f"{os.environ.get('NURSE_POLICY_TEMPERATURE_END', os.environ.get('NURSE_TEMPERATURE_END', '1.0'))} | "
        "gen_temp_schedule="
        f"{os.environ.get('NURSE_POLICY_GEN_TEMPERATURE_SCHEDULE', 'constant')} | "
        "gen_T_start="
        f"{os.environ.get('NURSE_POLICY_GEN_TEMPERATURE_START', '1.0')} | "
        "gen_T_end="
        f"{os.environ.get('NURSE_POLICY_GEN_TEMPERATURE_END', '1.0')} | "
        "combine="
        f"{os.environ.get('NURSE_POLICY_TEMPERATURE_COMBINE', 'multiply')} | "
        "gen_idx/total="
        f"{os.environ.get('NURSE_POLICY_GENERATION_IDX', '0')}/"
        f"{os.environ.get('NURSE_POLICY_GENERATION_TOTAL', str(generations))}"
    )
    print(
        "[Masking] enabled="
        f"{os.environ.get('NURSE_DECODER_MASKING', '0')} | "
        "planned_off="
        f"{os.environ.get('NURSE_MASK_PLANNED_OFF', '1')} | "
        "forbidden="
        f"{os.environ.get('NURSE_MASK_FORBIDDEN_SUCCESSIONS', '1')} | "
        "max_consec="
        f"{os.environ.get('NURSE_MASK_MAX_CONSEC', '0')} | "
        "type_quota="
        f"{os.environ.get('NURSE_MASK_TYPE_QUOTA', '0')}"
    )

    print(f"\n[RunDir] {base_run_dir}")
    print(f"Instance parsed: {len(inst.nurse_ids)} nurses, {inst.horizon} days")
    print(f"Shifts: {list(inst.shifts.keys())}")
    print("Shift details:")
    for sid, sdata in inst.shifts.items():
        print(f"  {sid}: {sdata.length} minutes, forbidden next: {sdata.forbidden_next}")

    # Determine NEAT I/O sizes
    dummy_schedule = [["Off" for _ in range(inst.horizon)] for _ in range(len(inst.nurse_ids))]
    dummy_features = compute_state_features_fn(dummy_schedule, inst, 0, 0)
    num_inputs = len(dummy_features)
    num_outputs = int(((raw.get("neat", {}) or {}).get("io", {}) or {}).get("num_outputs", 4))

    # Generate INI files under base run dir (shared for all seeds)
    neat_paths = generate_neat_ini_files(
        yaml_root=raw,
        run_dir=base_run_dir,
        num_inputs=num_inputs,
        num_outputs=num_outputs,
        pop_size=int(pop_size),
        max_generations=int(generations),
    )
    print(f"[NEAT] Generated vanilla INI: {neat_paths.vanilla_ini_path}")
    print(f"[NEAT] Generated custom  INI: {neat_paths.custom_ini_path}")

    # Custom NEAT variants for direct comparisons.
    #
    # Supported algorithm names:
    #   neat_custom      -> Custom NEAT without startup HPO.
    #   neat_custom_hpo  -> Run startup HPO once, then run Custom NEAT with the tuned config.
    #
    # This lets one experiment compare, for example:
    #   algorithms: ["eda", "neat_vanilla", "neat_custom", "neat_custom_hpo"]
    #
    # The YAML experiment budget remains the main-run budget for both variants.
    custom_no_hpo_aliases = {"neat_custom", "custom_neat", "neat-custom"}
    custom_hpo_aliases = {
        "neat_custom_hpo",
        "custom_neat_hpo",
        "neat-custom-hpo",
        "neat_custom+hpo",
        "custom_neat+hpo",
    }

    requested_algorithms = [str(a).strip().lower() for a in cfg.algorithms]
    custom_no_hpo_requested = any(a in custom_no_hpo_aliases for a in requested_algorithms)
    custom_hpo_requested = any(a in custom_hpo_aliases for a in requested_algorithms)
    custom_block_enabled = bool(((raw.get("neat", {}) or {}).get("custom", {}) or {}).get("enabled", True))

    # Always keep an explicit no-HPO config available when Custom NEAT is requested.
    # This avoids ambiguity if the template INI has [HyperparameterOptimization] enabled=true.
    custom_no_hpo_ini_path = base_run_dir / "neat_custom_no_hpo.ini"
    if (custom_no_hpo_requested or custom_hpo_requested) and custom_block_enabled:
        _copy_custom_ini_variant(
            Path(neat_paths.custom_ini_path),
            custom_no_hpo_ini_path,
            hpo_enabled=False,
            pop_size=int(pop_size),
            max_generations=int(generations),
        )
        if custom_no_hpo_requested:
            print(f"[NEAT] Custom no-HPO INI: {custom_no_hpo_ini_path}")

    # Optional startup HPO for the explicit neat_custom_hpo algorithm.
    # HPO is run once per experiment config, before the per-seed loop. All seed
    # runs for NEAT (custom + HPO) use the same tuned config.
    custom_hpo_ini_path: Optional[Path] = None
    custom_hpo_runtime_seconds: float = 0.0
    custom_hpo_run_after_optimization: bool = True
    custom_hpo_results_dir: Optional[Path] = None
    custom_hpo_trials_path: Optional[Path] = None
    custom_hpo_best_history_path: Optional[Path] = None
    custom_hpo_best_improvements_path: Optional[Path] = None
    custom_hpo_summary_path: Optional[Path] = None
    custom_hpo_best_params_path: Optional[Path] = None
    custom_hpo_tuned_config_path: Optional[Path] = None
    custom_hpo_selected_config_copy_path: Optional[Path] = None
    custom_hpo_best_trial_config_copy_path: Optional[Path] = None

    if custom_hpo_requested and custom_block_enabled:
        try:
            from custom_neat.hyperparameter_optimization import read_hpo_settings, run_startup_hpo

            custom_hpo_source_ini = base_run_dir / "neat_custom_hpo_source.ini"
            _copy_custom_ini_variant(
                Path(neat_paths.custom_ini_path),
                custom_hpo_source_ini,
                hpo_enabled=True,
                pop_size=int(pop_size),
                max_generations=int(generations),
            )

            print(f"[NEAT] Custom HPO source INI: {custom_hpo_source_ini}")

            hpo_settings = read_hpo_settings(custom_hpo_source_ini)
            custom_hpo_run_after_optimization = bool(hpo_settings.run_after_optimization)

            hpo_t0 = time.perf_counter()
            tuned_custom_ini = run_startup_hpo(
                custom_hpo_source_ini,
                instance_path=Path(instance_path).resolve(),
                evaluator_module=evaluator_env_module,
                evaluator_fn=evaluator_env_fn,
                mode="parallel",
                main_pop_size=int(pop_size),
                main_max_generations=int(generations),
            )
            custom_hpo_runtime_seconds = time.perf_counter() - hpo_t0

            if tuned_custom_ini is not None:
                custom_hpo_tuned_config_path = Path(tuned_custom_ini)
                _force_custom_neat_main_budget_in_ini(
                    custom_hpo_tuned_config_path,
                    pop_size=int(pop_size),
                    max_generations=int(generations),
                )

                # Keep a clearly named copy of the final selected HPO config next
                # to the experiment.yaml copy in the base run directory.  The
                # original remains in the HPO results directory with all HPO
                # sidecars, but this copy makes the chosen config easy to find
                # from the experiment run folder.
                custom_hpo_selected_config_copy_path = base_run_dir / "neat_custom_hpo_selected.ini"
                try:
                    shutil.copy2(custom_hpo_tuned_config_path, custom_hpo_selected_config_copy_path)
                    custom_hpo_ini_path = custom_hpo_selected_config_copy_path
                except Exception:
                    custom_hpo_ini_path = custom_hpo_tuned_config_path
                    custom_hpo_selected_config_copy_path = None

                custom_hpo_results_dir = custom_hpo_tuned_config_path.parent
                custom_hpo_trials_path = custom_hpo_results_dir / "hpo_trials.csv"
                custom_hpo_best_history_path = custom_hpo_results_dir / "hpo_best_history.csv"
                custom_hpo_best_improvements_path = custom_hpo_results_dir / "hpo_best_improvements.csv"
                custom_hpo_summary_path = custom_hpo_results_dir / "hpo_summary.json"
                custom_hpo_best_params_path = custom_hpo_results_dir / "hpo_best_params.json"
                custom_hpo_best_trial_config_copy_path = (
                    custom_hpo_results_dir / f"{custom_hpo_source_ini.stem}__hpo_best_trial.ini"
                )

                print(
                    f"[HPO] Using tuned custom NEAT INI for neat_custom_hpo: {custom_hpo_ini_path} | "
                    f"main_run_pop_size={int(pop_size)} | "
                    f"main_run_max_generations={int(generations)} | "
                    f"hpo_runtime={custom_hpo_runtime_seconds:,.2f}s | "
                    "budget_source=experiment.yaml"
                )
                print(f"[HPO] HPO results dir: {custom_hpo_results_dir}")
                print(f"[HPO] Tuned config in HPO dir: {custom_hpo_tuned_config_path}")
                if custom_hpo_selected_config_copy_path is not None:
                    print(f"[HPO] Selected config copy in run dir: {custom_hpo_selected_config_copy_path}")
                print(f"[HPO] Best trial config copy: {custom_hpo_best_trial_config_copy_path}")
                print(f"[HPO] Best-score history: {custom_hpo_best_history_path}")
            else:
                print("[HPO] No tuned config was produced; neat_custom_hpo will be skipped.")

            if not custom_hpo_run_after_optimization:
                print("[HPO] run_after_optimization=false; neat_custom_hpo main runs will be skipped.")

        except Exception as e:
            raise RuntimeError(f"Startup hyperparameter optimization failed: {e}") from e

    # Import solvers
    from genetic_algorithm.ga_solver import GASolver
    from genetic_algorithm.eda_solver import EDASolver, EDAConfig
    from reinforcement_learning.ppo_solver import PPOSolver, PPOConfig
    from swarm_optimization.pso_solver import PSOSolver, PSOConfig
    from original_neat.neat_solver import NEATSolver
    from custom_neat.neat_solver import CustomNEATSolver
    from swarm_optimization.es_solver import ESSolver, ESConfig
    from swarm_optimization.cmaes_solver import CMAESSolver, CMAESConfig
    from swarm_optimization.cem_policy_solver import CEMPolicySolver, CEMPolicyConfig

    # Baseline: all-off (computed once; identical across seeds)
    baseline_penalty: Optional[float] = None
    if out.get("run_baseline_all_off", True):
        print("\n" + "=" * 80)
        print("BASELINE: All nurses off (worst case)")
        print("=" * 80)

        schedule = [["Off" for _ in range(inst.horizon)] for _ in range(len(inst.nurse_ids))]
        total, breakdown = evaluate_fn(schedule, inst, return_breakdown=True)
        baseline_penalty = float(total)

        print(f"\nAll-Off penalty: {int(total) if isinstance(total, (int, float)) else total}")
        if out.get("print_breakdown", True):
            print("Breakdown (stable, includes zeros):")
            _print_breakdown_stable(total, dict(breakdown), indent="  ")

        if out.get("print_human_interpretation", True):
            hooks.human_interpretation(schedule, inst, float(total), dict(breakdown))

    multi_seed_rows: List[Dict[str, Any]] = []
    multi_seed_history_rows: List[Dict[str, Any]] = []

    for seed in seeds:
        seed = int(seed)
        seed_dir = _make_seed_run_dir(base_run_dir, seed)

        # Reproducibility (Python + schedule-building policies)
        random.seed(seed)
        base_seed = str(seed)
        os.environ["NURSE_BASE_SEED"] = base_seed
        os.environ["NURSE_POLICY_BASE_SEED"] = base_seed
        os.environ["NRP_POLICY_BASE_SEED"] = base_seed

        print("\n" + "=" * 80)
        print(f"SEED RUN: {seed}")
        print(f"Artifacts -> {seed_dir}")
        print("=" * 80)

        run_dir = seed_dir  # per-seed outputs

        results: List[AlgoRunResult] = []
        histories_for_plot: Dict[str, List[float]] = {}

        for algo in cfg.algorithms:
            algo = algo.strip().lower()

            # Same starting point for every method, so that the result of one
            # method does not depend on which methods were run before it.
            random.seed(seed)
            os.environ["NURSE_POLICY_GENERATION_IDX"] = "0"
            os.environ["NRP_POLICY_GENERATION_IDX"] = "0"

            # ---------------------------------------------------------------------
            # GA
            # ---------------------------------------------------------------------
            if algo == "ga":
                if not (raw.get("ga", {}) or {}).get("enabled", True):
                    continue

                algo_name = "GA"
                log_path = run_dir / "logs" / "ga.log"
                t0 = time.perf_counter()

                ga_cfg = raw.get("ga", {}) or {}
                solver = GASolver(
                    inst,
                    population_size=int(pop_size),
                    crossover_rate=float(ga_cfg.get("crossover_rate", 0.8)),
                    mutation_rate=float(ga_cfg.get("mutation_rate", 0.1)),
                    elitism=int(ga_cfg.get("elitism", 2)),
                    max_generations=int(ga_cfg.get("max_generations", generations)),
                    evaluate_fn=evaluate_fn,
                )

                with log_path.open("w", encoding="utf-8") as lf:
                    old_out, old_err = sys.stdout, sys.stderr
                    sys.stdout = _Tee(old_out, lf)
                    sys.stderr = _Tee(old_err, lf)
                    try:
                        print("\n" + "=" * 80)
                        print("EXPERIMENT: Genetic Algorithm (GA)")
                        print("=" * 80)

                        sch, pen = solver.run(verbose=bool(verbose))
                        total, breakdown = evaluate_fn(sch, inst, return_breakdown=True)

                        if out.get("print_full_schedule", True):
                            print("\nGA Best Schedule:")
                            hooks.print_schedule(sch, inst, "GA Best Schedule")
                        if out.get("print_condensed", True):
                            print("\nGA Best Schedule (condensed):")
                            print(hooks.schedule_to_string(sch, inst))

                        if out.get("print_breakdown", True):
                            print("\nGA Breakdown (stable, includes zeros):")
                            print(f"  Total penalty: {int(total) if isinstance(total, (int, float)) else total}")
                            _print_breakdown_stable(total, dict(breakdown), indent="    ")

                        if out.get("print_human_interpretation", True):
                            hooks.human_interpretation(sch, inst, float(total), dict(breakdown))
                    finally:
                        sys.stdout, sys.stderr = old_out, old_err

                dt = time.perf_counter() - t0

                full_s, _ = _save_schedule_artifacts(
                    run_dir, "ga", sch, inst, schedule_to_string=hooks.schedule_to_string
                )
                breakdown_path = run_dir / "artifacts" / "ga_breakdown.json"
                _atomic_write_json(breakdown_path, {"total_penalty": float(total), "breakdown": breakdown})

                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                penalty_series = _parse_best_penalty_series_from_log(log_text)
                if penalty_series:
                    histories_for_plot[algo_name] = penalty_series

                results.append(
                    AlgoRunResult(
                        algorithm=algo_name,
                        best_penalty=float(pen),
                        runtime_seconds=float(dt),
                        best_penalty_history=penalty_series if penalty_series else None,
                        log_path=str(log_path),
                        schedule_path=str(full_s),
                        breakdown_path=str(breakdown_path),
                    )
                )

            # ---------------------------------------------------------------------
            # EDA
            # ---------------------------------------------------------------------
            elif algo == "eda":
                eda_cfg = raw.get("eda", {}) or {}
                if not eda_cfg.get("enabled", True):
                    continue

                algo_name = "EDA"
                log_path = run_dir / "logs" / "eda.log"
                t0 = time.perf_counter()

                cfg_obj = _dc(
                    EDAConfig,
                    population_size=int(pop_size),
                    max_generations=int(eda_cfg.get("max_generations", generations)),
                    elite_frac=float(eda_cfg.get("elite_frac", 0.20)),
                    learning_rate=float(eda_cfg.get("learning_rate", 0.70)),
                    min_prob=float(eda_cfg.get("min_prob", 1e-4)),
                    temperature_schedule=str(eda_cfg.get("temperature_schedule", "cosine")).strip().lower(),
                    temperature_start=float(eda_cfg.get("temperature_start", 1.5)),
                    temperature_end=float(eda_cfg.get("temperature_end", 0.7)),
                    masking_enabled=bool(eda_cfg.get("masking_enabled", True)),
                    mask_planned_off=bool(eda_cfg.get("mask_planned_off", True)),
                    mask_forbidden_successions=bool(eda_cfg.get("mask_forbidden_successions", True)),
                    seed=int(seed),
                )

                solver = EDASolver(inst, config=cfg_obj, evaluate_fn=evaluate_fn)

                with log_path.open("w", encoding="utf-8") as lf:
                    old_out, old_err = sys.stdout, sys.stderr
                    sys.stdout = _Tee(old_out, lf)
                    sys.stderr = _Tee(old_err, lf)
                    try:
                        print("\n" + "=" * 80)
                        print("EXPERIMENT: EDA (policy-like baseline)")
                        print("=" * 80)

                        sch, pen = solver.run(verbose=bool(verbose))
                        total, breakdown = evaluate_fn(sch, inst, return_breakdown=True)

                        if out.get("print_full_schedule", True):
                            print("\nEDA Best Schedule:")
                            hooks.print_schedule(sch, inst, "EDA Best Schedule")
                        if out.get("print_condensed", True):
                            print("\nEDA Best Schedule (condensed):")
                            print(hooks.schedule_to_string(sch, inst))

                        if out.get("print_breakdown", True):
                            print("\nEDA Breakdown (stable, includes zeros):")
                            print(f"  Total penalty: {int(total) if isinstance(total, (int, float)) else total}")
                            _print_breakdown_stable(total, dict(breakdown), indent="    ")

                        if out.get("print_human_interpretation", True):
                            hooks.human_interpretation(sch, inst, float(total), dict(breakdown))
                    finally:
                        sys.stdout, sys.stderr = old_out, old_err

                dt = time.perf_counter() - t0

                full_s, _ = _save_schedule_artifacts(
                    run_dir, "eda", sch, inst, schedule_to_string=hooks.schedule_to_string
                )
                breakdown_path = run_dir / "artifacts" / "eda_breakdown.json"
                _atomic_write_json(breakdown_path, {"total_penalty": float(total), "breakdown": breakdown})

                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                penalty_series = _parse_best_penalty_series_from_log(log_text)
                if penalty_series:
                    histories_for_plot[algo_name] = penalty_series

                results.append(
                    AlgoRunResult(
                        algorithm=algo_name,
                        best_penalty=float(pen),
                        runtime_seconds=float(dt),
                        best_penalty_history=penalty_series if penalty_series else None,
                        log_path=str(log_path),
                        schedule_path=str(full_s),
                        breakdown_path=str(breakdown_path),
                    )
                )

            # ---------------------------------------------------------------------
            # PPO
            # ---------------------------------------------------------------------
            elif algo == "ppo":
                ppo_cfg = raw.get("ppo", {}) or {}
                if not ppo_cfg.get("enabled", True):
                    continue

                algo_name = "PPO"
                log_path = run_dir / "logs" / "ppo.log"
                t0 = time.perf_counter()

                cfg_obj = _dc(
                    PPOConfig,
                    total_timesteps=int(ppo_cfg.get("total_timesteps", 200_000)),
                    n_envs=int(ppo_cfg.get("n_envs", 8)),
                    rollout_steps=int(ppo_cfg.get("rollout_steps", 2048)),
                    update_epochs=int(ppo_cfg.get("update_epochs", 10)),
                    minibatch_size=int(ppo_cfg.get("minibatch_size", 256)),
                    gamma=float(ppo_cfg.get("gamma", 0.995)),
                    gae_lambda=float(ppo_cfg.get("gae_lambda", 0.95)),
                    clip_range=float(ppo_cfg.get("clip_range", 0.20)),
                    vf_coef=float(ppo_cfg.get("vf_coef", 0.50)),
                    ent_coef=float(ppo_cfg.get("ent_coef", 0.01)),
                    max_grad_norm=float(ppo_cfg.get("max_grad_norm", 0.5)),
                    learning_rate=float(ppo_cfg.get("learning_rate", 3e-4)),
                    ent_schedule=str(ppo_cfg.get("ent_schedule", "constant")).strip().lower(),
                    ent_start=float(ppo_cfg.get("ent_start", 0.01)),
                    ent_end=float(ppo_cfg.get("ent_end", 0.001)),
                    masking_enabled=bool(ppo_cfg.get("masking_enabled", True)),
                    mask_planned_off=bool(ppo_cfg.get("mask_planned_off", True)),
                    mask_forbidden_successions=bool(ppo_cfg.get("mask_forbidden_successions", True)),
                    seed=int(seed),
                    device=str(ppo_cfg.get("device", "cpu")),
                    hidden_sizes=tuple(ppo_cfg.get("hidden_sizes", (128, 128))),
                )
                solver = PPOSolver(inst, config=cfg_obj)

                with log_path.open("w", encoding="utf-8") as lf:
                    old_out, old_err = sys.stdout, sys.stderr
                    sys.stdout = _Tee(old_out, lf)
                    sys.stderr = _Tee(old_err, lf)
                    try:
                        print("\n" + "=" * 80)
                        print("EXPERIMENT: PPO (policy-gradient baseline)")
                        print("=" * 80)

                        sch, pen, breakdown = solver.train(verbose=bool(verbose))

                        if out.get("print_full_schedule", True):
                            print("\nPPO Best Schedule:")
                            hooks.print_schedule(sch, inst, "PPO Best Schedule")
                        if out.get("print_condensed", True):
                            print("\nPPO Best Schedule (condensed):")
                            print(hooks.schedule_to_string(sch, inst))

                        if out.get("print_breakdown", True):
                            print("\nPPO Breakdown (stable, includes zeros):")
                            print(f"  Total penalty: {int(pen) if isinstance(pen, (int, float)) else pen}")
                            _print_breakdown_stable(pen, dict(breakdown), indent="    ")

                        if out.get("print_human_interpretation", True):
                            hooks.human_interpretation(sch, inst, float(pen), dict(breakdown))
                    finally:
                        sys.stdout, sys.stderr = old_out, old_err

                dt = time.perf_counter() - t0

                full_s, _ = _save_schedule_artifacts(
                    run_dir, "ppo", sch, inst, schedule_to_string=hooks.schedule_to_string
                )
                breakdown_path = run_dir / "artifacts" / "ppo_breakdown.json"
                _atomic_write_json(breakdown_path, {"total_penalty": float(pen), "breakdown": breakdown})

                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                penalty_series = _parse_best_penalty_series_from_log(log_text)
                if penalty_series:
                    histories_for_plot[algo_name] = penalty_series

                results.append(
                    AlgoRunResult(
                        algorithm=algo_name,
                        best_penalty=float(pen),
                        runtime_seconds=float(dt),
                        best_penalty_history=penalty_series if penalty_series else None,
                        log_path=str(log_path),
                        schedule_path=str(full_s),
                        breakdown_path=str(breakdown_path),
                    )
                )

            # ---------------------------------------------------------------------
            # PSO
            # ---------------------------------------------------------------------
            elif algo == "pso":
                pso_cfg = raw.get("pso", {}) or {}
                if not pso_cfg.get("enabled", True):
                    continue

                algo_name = "PSO"
                log_path = run_dir / "logs" / "pso.log"
                t0 = time.perf_counter()

                cfg_obj = _dc(
                    PSOConfig,
                    iterations=int(pso_cfg.get("iterations", generations)),
                    num_particles=int(pso_cfg.get("num_particles", pso_cfg.get("swarm_size", pop_size))),
                    inertia=float(pso_cfg.get("inertia", 0.7298)),
                    cognitive=float(pso_cfg.get("cognitive", 1.49618)),
                    social=float(pso_cfg.get("social", 1.49618)),
                    init_scale=float(pso_cfg.get("init_scale", pso_cfg.get("sigma", 0.10))),
                    velocity_clip=float(pso_cfg.get("velocity_clip", 0.50)),
                    position_clip=float(pso_cfg.get("position_clip", 5.0)),
                    policy_type=str(pso_cfg.get("policy_type", "linear")).strip().lower(),
                    hidden_sizes=tuple(pso_cfg.get("hidden_sizes", (128, 128))),
                    activation=str(pso_cfg.get("activation", "tanh")).strip().lower(),
                    eval_rollouts=int(pso_cfg.get("eval_rollouts", 1)),
                    seed=int(seed),
                )

                solver = PSOSolver(inst, config=cfg_obj, evaluate_fn=evaluate_fn)

                with log_path.open("w", encoding="utf-8") as lf:
                    old_out, old_err = sys.stdout, sys.stderr
                    sys.stdout = _Tee(old_out, lf)
                    sys.stderr = _Tee(old_err, lf)
                    try:
                        print("\n" + "=" * 80)
                        print("EXPERIMENT: PSO (policy-parameter search)")
                        print("=" * 80)

                        sch, pen = solver.run(verbose=bool(verbose))
                        total, breakdown = evaluate_fn(sch, inst, return_breakdown=True)

                        if out.get("print_full_schedule", True):
                            print("\nPSO Best Schedule:")
                            hooks.print_schedule(sch, inst, "PSO Best Schedule")
                        if out.get("print_condensed", True):
                            print("\nPSO Best Schedule (condensed):")
                            print(hooks.schedule_to_string(sch, inst))

                        if out.get("print_breakdown", True):
                            print("\nPSO Breakdown (stable, includes zeros):")
                            print(f"  Total penalty: {int(total) if isinstance(total, (int, float)) else total}")
                            _print_breakdown_stable(total, dict(breakdown), indent="    ")

                        if out.get("print_human_interpretation", True):
                            hooks.human_interpretation(sch, inst, float(total), dict(breakdown))
                    finally:
                        sys.stdout, sys.stderr = old_out, old_err

                dt = time.perf_counter() - t0

                full_s, _ = _save_schedule_artifacts(
                    run_dir, "pso", sch, inst, schedule_to_string=hooks.schedule_to_string
                )
                breakdown_path = run_dir / "artifacts" / "pso_breakdown.json"
                _atomic_write_json(breakdown_path, {"total_penalty": float(total), "breakdown": breakdown})

                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                penalty_series = _parse_best_penalty_series_from_log(log_text)
                if penalty_series:
                    histories_for_plot[algo_name] = penalty_series

                results.append(
                    AlgoRunResult(
                        algorithm=algo_name,
                        best_penalty=float(pen),
                        runtime_seconds=float(dt),
                        best_penalty_history=penalty_series if penalty_series else None,
                        log_path=str(log_path),
                        schedule_path=str(full_s),
                        breakdown_path=str(breakdown_path),
                    )
                )

            # ---------------------------------------------------------------------
            # ES
            # ---------------------------------------------------------------------
            elif algo == "es":
                es_cfg = raw.get("es", {}) or {}
                if not es_cfg.get("enabled", True):
                    continue

                algo_name = "ES"
                log_path = run_dir / "logs" / "es.log"
                t0 = time.perf_counter()

                cfg_obj = _dc(
                    ESConfig,
                    sigma=float(es_cfg.get("sigma", 0.10)),
                    learning_rate=float(es_cfg.get("learning_rate", 0.02)),
                    beta1=float(es_cfg.get("beta1", 0.9)),
                    beta2=float(es_cfg.get("beta2", 0.999)),
                    eps=float(es_cfg.get("eps", 1e-8)),
                    weight_decay=float(es_cfg.get("weight_decay", 0.0)),
                    hidden_sizes=tuple(es_cfg.get("hidden_sizes", (128, 128))),
                    activation=str(es_cfg.get("activation", "tanh")).strip().lower(),
                    seed=int(seed),
                )
                solver = ESSolver(inst, config=cfg_obj, evaluate_fn=evaluate_fn)

                # alias-safe run args
                es_gens = int(es_cfg.get("generations", es_cfg.get("iterations", generations)))
                es_pop = int(es_cfg.get("population_size", es_cfg.get("population", pop_size)))

                with log_path.open("w", encoding="utf-8") as lf:
                    old_out, old_err = sys.stdout, sys.stderr
                    sys.stdout = _Tee(old_out, lf)
                    sys.stderr = _Tee(old_err, lf)
                    try:
                        print("\n" + "=" * 80)
                        print("EXPERIMENT: ES (policy-parameter search)")
                        print("=" * 80)

                        sch, pen = solver.run(generations=es_gens, population_size=es_pop, verbose=bool(verbose))
                        total, breakdown = evaluate_fn(sch, inst, return_breakdown=True)

                        if out.get("print_full_schedule", True):
                            print("\nES Best Schedule:")
                            hooks.print_schedule(sch, inst, "ES Best Schedule")
                        if out.get("print_condensed", True):
                            print("\nES Best Schedule (condensed):")
                            print(hooks.schedule_to_string(sch, inst))

                        if out.get("print_breakdown", True):
                            print("\nES Breakdown (stable, includes zeros):")
                            print(f"  Total penalty: {int(total) if isinstance(total, (int, float)) else total}")
                            _print_breakdown_stable(total, dict(breakdown), indent="    ")

                        if out.get("print_human_interpretation", True):
                            hooks.human_interpretation(sch, inst, float(total), dict(breakdown))
                    finally:
                        sys.stdout, sys.stderr = old_out, old_err

                dt = time.perf_counter() - t0

                full_s, _ = _save_schedule_artifacts(
                    run_dir, "es", sch, inst, schedule_to_string=hooks.schedule_to_string
                )
                breakdown_path = run_dir / "artifacts" / "es_breakdown.json"
                _atomic_write_json(breakdown_path, {"total_penalty": float(total), "breakdown": breakdown})

                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                penalty_series = _parse_best_penalty_series_from_log(log_text)
                if penalty_series:
                    histories_for_plot[algo_name] = penalty_series

                results.append(
                    AlgoRunResult(
                        algorithm=algo_name,
                        best_penalty=float(pen),
                        runtime_seconds=float(dt),
                        best_penalty_history=penalty_series if penalty_series else None,
                        log_path=str(log_path),
                        schedule_path=str(full_s),
                        breakdown_path=str(breakdown_path),
                    )
                )

            # ---------------------------------------------------------------------
            # CMA-ES
            # ---------------------------------------------------------------------
            elif algo in ("cmaes", "cma-es"):
                cma_cfg = raw.get("cmaes", {}) or {}
                if not cma_cfg.get("enabled", True):
                    continue

                algo_name = "CMA-ES"
                log_path = run_dir / "logs" / "cmaes.log"
                t0 = time.perf_counter()

                cfg_obj = _dc(
                    CMAESConfig,
                    iterations=int(cma_cfg.get("iterations", generations)),
                    population_size=int(cma_cfg.get("population_size", cma_cfg.get("population", pop_size))),
                    elite_frac=float(cma_cfg.get("elite_frac", 0.25)),
                    sigma=float(cma_cfg.get("sigma", cma_cfg.get("sigma_init", 0.30))),
                    seed=int(seed),
                    hidden_sizes=tuple(cma_cfg.get("hidden_sizes", (128, 128))),
                    activation=str(cma_cfg.get("activation", "tanh")).strip().lower(),
                )
                solver = CMAESSolver(inst, config=cfg_obj, evaluate_fn=evaluate_fn)

                with log_path.open("w", encoding="utf-8") as lf:
                    old_out, old_err = sys.stdout, sys.stderr
                    sys.stdout = _Tee(old_out, lf)
                    sys.stderr = _Tee(old_err, lf)
                    try:
                        print("\n" + "=" * 80)
                        print("EXPERIMENT: CMA-ES (policy-parameter search)")
                        print("=" * 80)

                        sch, pen = solver.run(verbose=bool(verbose))
                        total, breakdown = evaluate_fn(sch, inst, return_breakdown=True)

                        if out.get("print_full_schedule", True):
                            print("\nCMA-ES Best Schedule:")
                            hooks.print_schedule(sch, inst, "CMA-ES Best Schedule")
                        if out.get("print_condensed", True):
                            print("\nCMA-ES Best Schedule (condensed):")
                            print(hooks.schedule_to_string(sch, inst))

                        if out.get("print_breakdown", True):
                            print("\nCMA-ES Breakdown (stable, includes zeros):")
                            print(f"  Total penalty: {int(total) if isinstance(total, (int, float)) else total}")
                            _print_breakdown_stable(total, dict(breakdown), indent="    ")

                        if out.get("print_human_interpretation", True):
                            hooks.human_interpretation(sch, inst, float(total), dict(breakdown))
                    finally:
                        sys.stdout, sys.stderr = old_out, old_err

                dt = time.perf_counter() - t0

                full_s, _ = _save_schedule_artifacts(
                    run_dir, "cmaes", sch, inst, schedule_to_string=hooks.schedule_to_string
                )
                breakdown_path = run_dir / "artifacts" / "cmaes_breakdown.json"
                _atomic_write_json(breakdown_path, {"total_penalty": float(total), "breakdown": breakdown})

                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                penalty_series = _parse_best_penalty_series_from_log(log_text)
                if penalty_series:
                    histories_for_plot[algo_name] = penalty_series

                results.append(
                    AlgoRunResult(
                        algorithm=algo_name,
                        best_penalty=float(pen),
                        runtime_seconds=float(dt),
                        best_penalty_history=penalty_series if penalty_series else None,
                        log_path=str(log_path),
                        schedule_path=str(full_s),
                        breakdown_path=str(breakdown_path),
                    )
                )

            # ---------------------------------------------------------------------
            # CEM (policy)  (your YAML key: cem_policy)
            # ---------------------------------------------------------------------
            elif algo == "cem_policy":
                cem_cfg = raw.get("cem_policy", raw.get("cem", {})) or {}
                if not cem_cfg.get("enabled", True):
                    continue

                algo_name = "CEM"
                log_path = run_dir / "logs" / "cem.log"
                t0 = time.perf_counter()

                # Provide MANY aliases; _dc(...) will keep only the fields your dataclass actually defines.
                cfg_obj = _dc(
                    CEMPolicyConfig,
                    iterations=int(cem_cfg.get("iterations", generations)),
                    generations=int(cem_cfg.get("generations", cem_cfg.get("iterations", generations))),
                    population=int(cem_cfg.get("population", pop_size)),
                    population_size=int(cem_cfg.get("population_size", cem_cfg.get("population", pop_size))),
                    pop_size=int(cem_cfg.get("pop_size", cem_cfg.get("population", pop_size))),
                    elite_frac=float(cem_cfg.get("elite_frac", 0.20)),
                    lr_mean=float(cem_cfg.get("lr_mean", 0.70)),
                    lr_std=float(cem_cfg.get("lr_std", 0.40)),
                    init_std=float(cem_cfg.get("init_std", 0.50)),
                    min_std=float(cem_cfg.get("min_std", 0.02)),
                    smoothing=float(cem_cfg.get("smoothing", 0.7)),
                    seed=int(seed),
                    hidden_sizes=tuple(cem_cfg.get("hidden_sizes", (128, 128))),
                    activation=str(cem_cfg.get("activation", "tanh")).strip().lower(),
                )
                solver = CEMPolicySolver(inst, config=cfg_obj, evaluate_fn=evaluate_fn)

                with log_path.open("w", encoding="utf-8") as lf:
                    old_out, old_err = sys.stdout, sys.stderr
                    sys.stdout = _Tee(old_out, lf)
                    sys.stderr = _Tee(old_err, lf)
                    try:
                        print("\n" + "=" * 80)
                        print("EXPERIMENT: CEM (policy-parameter search)")
                        print("=" * 80)

                        cem_generations = int(cem_cfg.get("generations", cem_cfg.get("iterations", generations)))
                        cem_population_size = int(cem_cfg.get("population_size", cem_cfg.get("population", pop_size)))

                        sch, pen = solver.run(
                            generations=cem_generations,
                            population_size=cem_population_size,
                            verbose=bool(verbose),
                        )

                        total, breakdown = evaluate_fn(sch, inst, return_breakdown=True)

                        if out.get("print_full_schedule", True):
                            print("\nCEM Best Schedule:")
                            hooks.print_schedule(sch, inst, "CEM Best Schedule")
                        if out.get("print_condensed", True):
                            print("\nCEM Best Schedule (condensed):")
                            print(hooks.schedule_to_string(sch, inst))

                        if out.get("print_breakdown", True):
                            print("\nCEM Breakdown (stable, includes zeros):")
                            print(f"  Total penalty: {int(total) if isinstance(total, (int, float)) else total}")
                            _print_breakdown_stable(total, dict(breakdown), indent="    ")

                        if out.get("print_human_interpretation", True):
                            hooks.human_interpretation(sch, inst, float(total), dict(breakdown))
                    finally:
                        sys.stdout, sys.stderr = old_out, old_err

                dt = time.perf_counter() - t0

                full_s, _ = _save_schedule_artifacts(
                    run_dir, "cem", sch, inst, schedule_to_string=hooks.schedule_to_string
                )
                breakdown_path = run_dir / "artifacts" / "cem_breakdown.json"
                _atomic_write_json(breakdown_path, {"total_penalty": float(total), "breakdown": breakdown})

                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                penalty_series = _parse_best_penalty_series_from_log(log_text)
                if penalty_series:
                    histories_for_plot[algo_name] = penalty_series

                results.append(
                    AlgoRunResult(
                        algorithm=algo_name,
                        best_penalty=float(pen),
                        runtime_seconds=float(dt),
                        best_penalty_history=penalty_series if penalty_series else None,
                        log_path=str(log_path),
                        schedule_path=str(full_s),
                        breakdown_path=str(breakdown_path),
                    )
                )

            # ---------------------------------------------------------------------
            # NEAT (vanilla)  (your YAML key: neat_vanilla)
            # ---------------------------------------------------------------------
            elif algo in ("neat_vanilla", "vanilla_neat", "neat"):
                neat_cfg = raw.get("neat", {}) or {}
                vanilla_block = (neat_cfg.get("vanilla", {}) or {})
                if not vanilla_block.get("enabled", True):
                    continue

                algo_name = "NEAT"
                log_path = run_dir / "logs" / "neat_vanilla.log"
                t0 = time.perf_counter()

                with log_path.open("w", encoding="utf-8") as lf:
                    old_out, old_err = sys.stdout, sys.stderr
                    sys.stdout = _Tee(old_out, lf)
                    sys.stderr = _Tee(old_err, lf)
                    try:
                        print("\n" + "=" * 80)
                        print("EXPERIMENT: NEAT (vanilla neat-python)")
                        print("=" * 80)

                        solver = NEATSolver(
                            inst,
                            config_path=str(neat_paths.vanilla_ini_path),
                            pop_size=int(pop_size),
                            num_generations=int(generations),
                            evaluate_fn=evaluate_fn,
                        )
                        sch, pen = solver.run(verbose=bool(verbose))
                        total, breakdown = evaluate_fn(sch, inst, return_breakdown=True)

                        if out.get("print_full_schedule", True):
                            print("\nNEAT Best Schedule:")
                            hooks.print_schedule(sch, inst, "NEAT Best Schedule")
                        if out.get("print_condensed", True):
                            print("\nNEAT Best Schedule (condensed):")
                            print(hooks.schedule_to_string(sch, inst))

                        if out.get("print_breakdown", True):
                            print("\nNEAT Breakdown (stable, includes zeros):")
                            print(f"  Total penalty: {int(total) if isinstance(total, (int, float)) else total}")
                            _print_breakdown_stable(total, dict(breakdown), indent="    ")

                        if out.get("print_human_interpretation", True):
                            hooks.human_interpretation(sch, inst, float(total), dict(breakdown))
                    finally:
                        sys.stdout, sys.stderr = old_out, old_err

                dt = time.perf_counter() - t0

                full_s, _ = _save_schedule_artifacts(
                    run_dir, "neat_vanilla", sch, inst, schedule_to_string=hooks.schedule_to_string
                )
                breakdown_path = run_dir / "artifacts" / "neat_vanilla_breakdown.json"
                _atomic_write_json(breakdown_path, {"total_penalty": float(total), "breakdown": breakdown})

                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                penalty_series = _parse_best_penalty_series_from_log(log_text)
                if penalty_series:
                    histories_for_plot[algo_name] = penalty_series

                results.append(
                    AlgoRunResult(
                        algorithm=algo_name,
                        best_penalty=float(pen),
                        runtime_seconds=float(dt),
                        best_penalty_history=penalty_series if penalty_series else None,
                        log_path=str(log_path),
                        schedule_path=str(full_s),
                        breakdown_path=str(breakdown_path),
                    )
                )

            # ---------------------------------------------------------------------
            # NEADS (Custom NEAT)  (YAML key: neat_custom)
            # ---------------------------------------------------------------------
            elif algo in ("neat_custom", "custom_neat"):
                neat_cfg = raw.get("neat", {}) or {}
                custom_block = (neat_cfg.get("custom", {}) or {})
                if not custom_block.get("enabled", True):
                    continue

                algo_name = "NEADS (Custom NEAT)"
                log_path = run_dir / "logs" / "neat_custom.log"
                t0 = time.perf_counter()

                with log_path.open("w", encoding="utf-8") as lf:
                    old_out, old_err = sys.stdout, sys.stderr
                    sys.stdout = _Tee(old_out, lf)
                    sys.stderr = _Tee(old_err, lf)
                    try:
                        print("\n" + "=" * 80)
                        print("EXPERIMENT: NEADS (Custom NEAT)")
                        print("=" * 80)

                        print(
                            f"[CustomNEAT] Runtime budget from experiment.yaml: "
                            f"pop_size={int(pop_size)}, max_generations={int(generations)}"
                        )

                        solver = CustomNEATSolver(
                            inst,
                            config_path=str(custom_no_hpo_ini_path),
                            pop_size=int(pop_size),
                            num_generations=int(generations),
                            instance_path=instance_path,
                            evaluate_fn=evaluate_fn,
                        )
                        sch, pen = solver.run(verbose=bool(verbose))
                        total, breakdown = evaluate_fn(sch, inst, return_breakdown=True)

                        if out.get("print_full_schedule", True):
                            print("\nNEADS Best Schedule:")
                            hooks.print_schedule(sch, inst, "NEADS Best Schedule")
                        if out.get("print_condensed", True):
                            print("\nNEADS Best Schedule (condensed):")
                            print(hooks.schedule_to_string(sch, inst))

                        if out.get("print_breakdown", True):
                            print("\nNEADS Breakdown (stable, includes zeros):")
                            print(f"  Total penalty: {int(total) if isinstance(total, (int, float)) else total}")
                            _print_breakdown_stable(total, dict(breakdown), indent="    ")

                        if out.get("print_human_interpretation", True):
                            hooks.human_interpretation(sch, inst, float(total), dict(breakdown))
                    finally:
                        sys.stdout, sys.stderr = old_out, old_err

                dt = time.perf_counter() - t0

                full_s, _ = _save_schedule_artifacts(
                    run_dir, "neat_custom", sch, inst, schedule_to_string=hooks.schedule_to_string
                )
                breakdown_path = run_dir / "artifacts" / "neat_custom_breakdown.json"
                _atomic_write_json(breakdown_path, {"total_penalty": float(total), "breakdown": breakdown})

                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                penalty_series = _parse_neat_penalty_history_from_log(log_text)
                if penalty_series:
                    histories_for_plot[algo_name] = penalty_series

                results.append(
                    AlgoRunResult(
                        algorithm=algo_name,
                        best_penalty=float(pen),
                        runtime_seconds=float(dt),
                        best_penalty_history=penalty_series if penalty_series else None,
                        log_path=str(log_path),
                        schedule_path=str(full_s),
                        breakdown_path=str(breakdown_path),
                    )
                )

            # ---------------------------------------------------------------------
            # NEADS + HPO  (YAML key: neat_custom_hpo)
            # ---------------------------------------------------------------------
            elif algo in ("neat_custom_hpo", "custom_neat_hpo", "neat-custom-hpo", "neat_custom+hpo", "custom_neat+hpo"):
                neat_cfg = raw.get("neat", {}) or {}
                custom_block = (neat_cfg.get("custom", {}) or {})
                if not custom_block.get("enabled", True):
                    continue

                if custom_hpo_ini_path is None or not custom_hpo_run_after_optimization:
                    print("[WARN] neat_custom_hpo requested, but no runnable tuned HPO config is available; skipping.")
                    continue

                algo_name = "NEADS + HPO"
                log_path = run_dir / "logs" / "neat_custom_hpo.log"
                t0 = time.perf_counter()

                with log_path.open("w", encoding="utf-8") as lf:
                    old_out, old_err = sys.stdout, sys.stderr
                    sys.stdout = _Tee(old_out, lf)
                    sys.stderr = _Tee(old_err, lf)
                    try:
                        print("\n" + "=" * 80)
                        print("EXPERIMENT: NEADS + startup HPO")
                        print("=" * 80)

                        print(
                            f"[CustomNEAT+HPO] Runtime budget from experiment.yaml: "
                            f"pop_size={int(pop_size)}, max_generations={int(generations)}"
                        )
                        print(f"[CustomNEAT+HPO] Tuned config: {custom_hpo_ini_path}")
                        print(f"[CustomNEAT+HPO] Startup HPO runtime: {custom_hpo_runtime_seconds:,.2f}s")

                        solver = CustomNEATSolver(
                            inst,
                            config_path=str(custom_hpo_ini_path),
                            pop_size=int(pop_size),
                            num_generations=int(generations),
                            instance_path=instance_path,
                            evaluate_fn=evaluate_fn,
                        )
                        sch, pen = solver.run(verbose=bool(verbose))
                        total, breakdown = evaluate_fn(sch, inst, return_breakdown=True)

                        if out.get("print_full_schedule", True):
                            print("\nNEADS + HPO Best Schedule:")
                            hooks.print_schedule(sch, inst, "NEADS + HPO Best Schedule")
                        if out.get("print_condensed", True):
                            print("\nNEADS + HPO Best Schedule (condensed):")
                            print(hooks.schedule_to_string(sch, inst))

                        if out.get("print_breakdown", True):
                            print("\nNEADS + HPO Breakdown (stable, includes zeros):")
                            print(f"  Total penalty: {int(total) if isinstance(total, (int, float)) else total}")
                            _print_breakdown_stable(total, dict(breakdown), indent="    ")

                        if out.get("print_human_interpretation", True):
                            hooks.human_interpretation(sch, inst, float(total), dict(breakdown))
                    finally:
                        sys.stdout, sys.stderr = old_out, old_err

                dt = time.perf_counter() - t0

                full_s, _ = _save_schedule_artifacts(
                    run_dir, "neat_custom_hpo", sch, inst, schedule_to_string=hooks.schedule_to_string
                )
                breakdown_path = run_dir / "artifacts" / "neat_custom_hpo_breakdown.json"
                _atomic_write_json(breakdown_path, {"total_penalty": float(total), "breakdown": breakdown})

                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                penalty_series = _parse_neat_penalty_history_from_log(log_text)
                if penalty_series:
                    histories_for_plot[algo_name] = penalty_series

                results.append(
                    AlgoRunResult(
                        algorithm=algo_name,
                        best_penalty=float(pen),
                        runtime_seconds=float(dt),
                        best_penalty_history=penalty_series if penalty_series else None,
                        log_path=str(log_path),
                        schedule_path=str(full_s),
                        breakdown_path=str(breakdown_path),
                        hpo_runtime_seconds=float(custom_hpo_runtime_seconds),
                        hpo_results_dir=str(custom_hpo_results_dir or ""),
                        hpo_trials_path=str(custom_hpo_trials_path or ""),
                        hpo_best_history_path=str(custom_hpo_best_history_path or ""),
                        hpo_best_improvements_path=str(custom_hpo_best_improvements_path or ""),
                        hpo_summary_path=str(custom_hpo_summary_path or ""),
                        hpo_best_params_path=str(custom_hpo_best_params_path or ""),
                        hpo_tuned_config_path=str(custom_hpo_tuned_config_path or ""),
                        hpo_selected_config_copy_path=str(custom_hpo_selected_config_copy_path or ""),
                        hpo_best_trial_config_copy_path=str(custom_hpo_best_trial_config_copy_path or ""),
                    )
                )

            else:
                print(f"[WARN] Unknown/unsupported algorithm '{algo}' in config; skipping.")

        # -------------------------------------------------------------------------
        # End-of-run comparison logs + saved comparison artifacts
        # -------------------------------------------------------------------------
        print("\n" + "=" * 80)
        print(f"{hooks.summary_title}  (seed={seed})")
        print("=" * 80)

        if baseline_penalty is not None:
            print(f"Baseline (all off): {baseline_penalty:,.0f}")

        results_sorted = sorted(results, key=lambda r: r.best_penalty)

        for r in results_sorted:
            hpo_time = float(getattr(r, "hpo_runtime_seconds", 0.0) or 0.0)
            if hpo_time > 0:
                time_txt = (
                    f"main_time={r.runtime_seconds:,.2f}s   "
                    f"hpo_once={hpo_time:,.2f}s   "
                    f"total={r.runtime_seconds + hpo_time:,.2f}s"
                )
            else:
                time_txt = f"time={r.runtime_seconds:,.2f}s"

            if baseline_penalty is not None and baseline_penalty > 0:
                improvement = 100.0 * (baseline_penalty - r.best_penalty) / baseline_penalty
                print(
                    f"{r.algorithm:<22} {r.best_penalty:>12,.0f}   "
                    f"({improvement:6.1f}% vs baseline)   {time_txt}"
                )
            else:
                print(f"{r.algorithm:<22} {r.best_penalty:>12,.0f}   {time_txt}")

        summary_path = run_dir / "tables" / "run_summary.json"
        summary_payload = {
            "experiment": cfg.experiment,
            "seed": seed,
            "budget": {"population_size": int(pop_size), "generations": int(generations)},
            "instance_path": instance_path,
            "baseline_all_off_penalty": baseline_penalty,
            "results": [asdict(r) for r in results],
        }
        _atomic_write_json(summary_path, summary_payload)

        rows: List[Dict[str, Any]] = []
        for r in results_sorted:
            hpo_time = float(getattr(r, "hpo_runtime_seconds", 0.0) or 0.0)
            row = {
                "algorithm": r.algorithm,
                "best_penalty": float(r.best_penalty),
                "runtime_seconds": float(r.runtime_seconds),  # main run only
                "hpo_runtime_seconds": float(hpo_time),       # one-time startup HPO, if used
                "total_runtime_seconds": float(r.runtime_seconds + hpo_time),
                "log_path": r.log_path,
                "schedule_path": r.schedule_path,
                "breakdown_path": r.breakdown_path,
                "hpo_results_dir": getattr(r, "hpo_results_dir", ""),
                "hpo_trials_path": getattr(r, "hpo_trials_path", ""),
                "hpo_best_history_path": getattr(r, "hpo_best_history_path", ""),
                "hpo_best_improvements_path": getattr(r, "hpo_best_improvements_path", ""),
                "hpo_summary_path": getattr(r, "hpo_summary_path", ""),
                "hpo_best_params_path": getattr(r, "hpo_best_params_path", ""),
                "hpo_tuned_config_path": getattr(r, "hpo_tuned_config_path", ""),
                "hpo_selected_config_copy_path": getattr(r, "hpo_selected_config_copy_path", ""),
                "hpo_best_trial_config_copy_path": getattr(r, "hpo_best_trial_config_copy_path", ""),
            }
            if baseline_penalty is not None and baseline_penalty > 0:
                row["improvement_vs_baseline_pct"] = 100.0 * (baseline_penalty - r.best_penalty) / baseline_penalty
            else:
                row["improvement_vs_baseline_pct"] = ""
            rows.append(row)

        csv_path = run_dir / "tables" / "comparison.csv"
        _write_csv(csv_path, rows)

        has_hpo_rows = any(float(getattr(r, "hpo_runtime_seconds", 0.0) or 0.0) > 0 for r in results_sorted)
        md_headers = ["Algorithm", "Best penalty", "Main runtime (s)"]
        if has_hpo_rows:
            md_headers.extend(["HPO runtime (s)", "Total runtime (s)"])
        if baseline_penalty is not None and baseline_penalty > 0:
            md_headers.append("Improvement vs baseline (%)")

        md_rows: List[List[str]] = []
        for r in results_sorted:
            hpo_time = float(getattr(r, "hpo_runtime_seconds", 0.0) or 0.0)
            rr = [r.algorithm, f"{r.best_penalty:,.0f}", f"{r.runtime_seconds:,.2f}"]
            if has_hpo_rows:
                rr.extend([f"{hpo_time:,.2f}", f"{r.runtime_seconds + hpo_time:,.2f}"])
            if baseline_penalty is not None and baseline_penalty > 0:
                imp = 100.0 * (baseline_penalty - r.best_penalty) / baseline_penalty
                rr.append(f"{imp:,.1f}")
            md_rows.append(rr)

        md_path = run_dir / "tables" / "comparison.md"
        _write_markdown_table(md_path, md_headers, md_rows)

        seed_history_rows = _history_rows(seed, results_sorted)
        hist_long_path, hist_pivot_path = _write_history_tables(run_dir / "tables", seed_history_rows)
        multi_seed_history_rows.extend(seed_history_rows)

        plot_path = _plot_histories(run_dir, histories_for_plot, title=f"{hooks.plot_title} (seed={seed})")
        if plot_path is not None:
            print(f"\n[Plot] Saved: {plot_path}")
        else:
            print("\n[Plot] No per-generation history detected in logs (nothing to plot).")

        print("\n[Saved]")
        print(f"  - JSON summary: {summary_path}")
        print(f"  - CSV table:    {csv_path}")
        print(f"  - MD table:     {md_path}")
        if hist_long_path is not None:
            print(f"  - History CSV:  {hist_long_path}")
        if hist_pivot_path is not None:
            print(f"  - History pivot:{hist_pivot_path}")
        if plot_path is not None:
            print(f"  - Plot:         {plot_path}")

        for r in results_sorted:
            hpo_time = float(getattr(r, "hpo_runtime_seconds", 0.0) or 0.0)
            multi_seed_rows.append(
                {
                    "seed": seed,
                    "algorithm": r.algorithm,
                    "best_penalty": float(r.best_penalty),
                    "runtime_seconds": float(r.runtime_seconds),
                    "hpo_runtime_seconds": float(hpo_time),
                    "total_runtime_seconds": float(r.runtime_seconds + hpo_time),
                    "log_path": r.log_path,
                    "schedule_path": r.schedule_path,
                    "breakdown_path": r.breakdown_path,
                    "hpo_results_dir": getattr(r, "hpo_results_dir", ""),
                    "hpo_trials_path": getattr(r, "hpo_trials_path", ""),
                    "hpo_best_history_path": getattr(r, "hpo_best_history_path", ""),
                    "hpo_best_improvements_path": getattr(r, "hpo_best_improvements_path", ""),
                    "hpo_summary_path": getattr(r, "hpo_summary_path", ""),
                    "hpo_best_params_path": getattr(r, "hpo_best_params_path", ""),
                    "hpo_tuned_config_path": getattr(r, "hpo_tuned_config_path", ""),
                    "hpo_selected_config_copy_path": getattr(r, "hpo_selected_config_copy_path", ""),
                    "hpo_best_trial_config_copy_path": getattr(r, "hpo_best_trial_config_copy_path", ""),
                }
            )

    _write_multi_seed_tables(base_run_dir, multi_seed_rows)
    hist_long_path, hist_pivot_path = _write_history_tables(
        base_run_dir / "tables",
        multi_seed_history_rows,
        long_name="multi_seed_best_penalty_history_long.csv",
        pivot_name="multi_seed_best_penalty_history_pivot.csv",
    )
    if hist_long_path is not None:
        print("  - " + str(hist_long_path))
    if hist_pivot_path is not None:
        print("  - " + str(hist_pivot_path))

    for line in hooks.footer_lines:
        print(line)

    return base_run_dir
