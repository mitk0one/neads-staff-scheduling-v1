from __future__ import annotations

"""Startup hyperparameter optimization for nurse-scheduling Custom NEAT configs.

It keeps the custom_neat engine untouched and only provides the
project-specific trial evaluation wrapper.

The generated INI passed to this module is already patched from experiment.yaml
for [NEAT].pop_size and [NEAT].max_generations. Those two values are treated as
experiment-budget controls, not HPO tunables, so comparative runs across
algorithms stay apples-to-apples. HPO still controls its own
generations_per_trial setting from [HyperparameterOptimization].
"""

import csv
import json
import os
import random
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import configparser

import numpy as np

# Make the embedded custom_neat engine importable exactly like custom_neat/neat_solver.py does.
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from skopt import gp_minimize
    from skopt.space import Categorical, Integer, Real, Space
    from skopt.utils import use_named_args
except Exception:  # pragma: no cover - optional dependency guard
    gp_minimize = None
    Categorical = Integer = Real = Space = None
    use_named_args = None


# Alias -> (section, option, kind).  The kind is only used for formatting.
PARAM_TARGETS: Dict[str, Tuple[str, str, str]] = {
    # Main loop
    "pop_size": ("NEAT", "pop_size", "int"),
    "fitness_threshold": ("NEAT", "fitness_threshold", "float"),

    # Genome / mutation
    "num_hidden": ("DefaultGenome", "num_hidden", "int"),
    "initial_hidden_layers": ("DefaultGenome", "initial_hidden_layers", "int"),
    "initial_hidden_layer_mode": ("DefaultGenome", "initial_hidden_layer_mode", "str"),
    "initial_hidden_layers_min": ("DefaultGenome", "initial_hidden_layers_min", "int"),
    "initial_hidden_layers_max": ("DefaultGenome", "initial_hidden_layers_max", "int"),
    "initial_hidden_distribution": ("DefaultGenome", "initial_hidden_distribution", "str"),
    "initial_connection_fraction": ("DefaultGenome", "initial_connection", "initial_connection_fraction"),
    "conn_add_prob": ("DefaultGenome", "conn_add_prob", "float"),
    "conn_delete_prob": ("DefaultGenome", "conn_delete_prob", "float"),
    "node_add_prob": ("DefaultGenome", "node_add_prob", "float"),
    "node_delete_prob": ("DefaultGenome", "node_delete_prob", "float"),
    "weight_mutate_power": ("DefaultGenome", "weight_mutate_power", "float"),
    "weight_mutate_rate": ("DefaultGenome", "weight_mutate_rate", "float"),
    "weight_replace_rate": ("DefaultGenome", "weight_replace_rate", "float"),
    "bias_mutate_power": ("DefaultGenome", "bias_mutate_power", "float"),
    "bias_mutate_rate": ("DefaultGenome", "bias_mutate_rate", "float"),
    "response_mutate_power": ("DefaultGenome", "response_mutate_power", "float"),
    "response_mutate_rate": ("DefaultGenome", "response_mutate_rate", "float"),
    "activation_default": ("DefaultGenome", "activation_default", "str"),
    "activation_mutate_rate": ("DefaultGenome", "activation_mutate_rate", "float"),
    "weight_crossover_method": ("DefaultGenome", "weight_crossover_method", "str"),
    "compatibility_disjoint_coefficient": ("DefaultGenome", "compatibility_disjoint_coefficient", "float"),
    "compatibility_weight_coefficient": ("DefaultGenome", "compatibility_weight_coefficient", "float"),

    # Speciation / stagnation / reproduction
    "compatibility_threshold": ("DefaultSpeciesSet", "compatibility_threshold", "float"),
    "max_stagnation": ("DefaultStagnation", "max_stagnation", "int"),
    "species_elitism": ("DefaultStagnation", "species_elitism", "int"),
    "rejuvenation_after": ("DefaultStagnation", "rejuvenation_after", "int"),
    "rejuvenation_generations": ("DefaultStagnation", "rejuvenation_generations", "int"),
    "rejuvenation_cooldown": ("DefaultStagnation", "rejuvenation_cooldown", "int"),
    "elitism": ("DefaultReproduction", "elitism", "int"),
    "survival_threshold": ("DefaultReproduction", "survival_threshold", "float"),
    "global_elite_k": ("DefaultReproduction", "global_elite_k", "int"),
    "hall_of_fame_k": ("DefaultReproduction", "hall_of_fame_k", "int"),
    "local_elitism": ("DefaultReproduction", "local_elitism", "int"),
    "min_species_size": ("DefaultReproduction", "min_species_size", "int"),
    "fresh_genome_strategy": ("DefaultReproduction", "fresh_genome_strategy", "str"),
    "fresh_mix_profile": ("DefaultReproduction", "fresh_mix_profile", "str"),
    "fresh_genome_injection_count": ("DefaultReproduction", "fresh_genome_injection_count", "int"),
    "fresh_genome_injection_interval": ("DefaultReproduction", "fresh_genome_injection_interval", "int"),
    "fresh_genome_pruned_species_replacement_fraction": (
        "DefaultReproduction",
        "fresh_genome_pruned_species_replacement_fraction",
        "float",
    ),
    "fresh_elite_mutation_strength": ("DefaultReproduction", "fresh_elite_mutation_strength", "str"),
    "fresh_elite_weight_mode": ("DefaultReproduction", "fresh_elite_weight_mode", "str"),

    # Local optimization / PSO
    "lo_budget_level": ("LocalOptimization", "budget_level", "int"),
    "budget_level": ("LocalOptimization", "budget_level", "int"),
    "pso_strength": ("LocalOptimization", "pso_strength", "str"),
    "confirmation_policy": ("LocalOptimization", "confirmation_policy", "str"),
    "trigger_policy": ("LocalOptimization", "trigger_policy", "str"),
    "periodic_every_generations": ("LocalOptimization", "periodic_every_generations", "int"),
    "stagnating_species_candidates": ("LocalOptimization", "stagnating_species_candidates", "int"),
    "stagnating_species_random_candidates": ("LocalOptimization", "stagnating_species_random_candidates", "int"),
    "periodic_candidates": ("LocalOptimization", "periodic_candidates", "int"),
    "global_plateau_candidates": ("LocalOptimization", "global_plateau_candidates", "int"),
    "global_plateau_patience": ("LocalOptimization", "global_plateau_patience", "int"),
    "global_plateau_cooldown": ("LocalOptimization", "global_plateau_cooldown", "int"),
    "pso_window_generations": ("LocalOptimization", "pso_window_generations", "int"),
    "periodic_genome_cooldown": ("LocalOptimization", "periodic_genome_cooldown", "int"),
    "fresh_structure_max_age": ("LocalOptimization", "fresh_structure_max_age", "int"),
    "swarm_size": ("LocalOptimization", "swarm_size", "int"),
    "iterations": ("LocalOptimization", "iterations", "int"),
    "initialization_sigma": ("LocalOptimization", "initialization_sigma", "float"),
}


FRESH_GENOME_CONCRETE_STRATEGIES = [
    "config_random",
    "elite_mutant",
    "species_champion_mutant",
    "complexity_matched_random",
    "elite_pruned",
    "elite_expansion",
    "elite_weight_reset",
    "mixed",
]

FRESH_GENOME_PROFILE_STRATEGIES = [
    "conservative",
    "balanced",
    "exploratory",
    "exploitative",
    "prune_bloat",
]

FRESH_MIX_PROFILE_FRACTIONS: Dict[str, Dict[str, float]] = {
    "conservative": {
        "fresh_genome_config_fraction": 0.20,
        "fresh_genome_elite_mutant_fraction": 0.45,
        "fresh_genome_species_champion_fraction": 0.25,
        "fresh_genome_complexity_matched_fraction": 0.10,
        "fresh_genome_elite_pruned_fraction": 0.00,
        "fresh_genome_elite_expansion_fraction": 0.00,
        "fresh_genome_elite_weight_reset_fraction": 0.00,
    },
    "balanced": {
        "fresh_genome_config_fraction": 0.15,
        "fresh_genome_elite_mutant_fraction": 0.35,
        "fresh_genome_species_champion_fraction": 0.20,
        "fresh_genome_complexity_matched_fraction": 0.10,
        "fresh_genome_elite_pruned_fraction": 0.10,
        "fresh_genome_elite_expansion_fraction": 0.07,
        "fresh_genome_elite_weight_reset_fraction": 0.03,
    },
    "exploratory": {
        "fresh_genome_config_fraction": 0.30,
        "fresh_genome_elite_mutant_fraction": 0.20,
        "fresh_genome_species_champion_fraction": 0.20,
        "fresh_genome_complexity_matched_fraction": 0.20,
        "fresh_genome_elite_pruned_fraction": 0.05,
        "fresh_genome_elite_expansion_fraction": 0.05,
        "fresh_genome_elite_weight_reset_fraction": 0.00,
    },
    "exploitative": {
        "fresh_genome_config_fraction": 0.05,
        "fresh_genome_elite_mutant_fraction": 0.55,
        "fresh_genome_species_champion_fraction": 0.20,
        "fresh_genome_complexity_matched_fraction": 0.05,
        "fresh_genome_elite_pruned_fraction": 0.10,
        "fresh_genome_elite_expansion_fraction": 0.05,
        "fresh_genome_elite_weight_reset_fraction": 0.00,
    },
    "prune_bloat": {
        "fresh_genome_config_fraction": 0.10,
        "fresh_genome_elite_mutant_fraction": 0.25,
        "fresh_genome_species_champion_fraction": 0.20,
        "fresh_genome_complexity_matched_fraction": 0.05,
        "fresh_genome_elite_pruned_fraction": 0.30,
        "fresh_genome_elite_expansion_fraction": 0.07,
        "fresh_genome_elite_weight_reset_fraction": 0.03,
    },
}


@dataclass
class TunableParam:
    name: str
    section: str
    option: str
    kind: str
    dimension: Any


@dataclass
class HPOSettings:
    enabled: bool
    method: str
    budget: int
    initial_points: int
    generations_per_trial: int
    seeds: List[int]
    run_after_optimization: bool
    disable_in_tuned_config: bool
    random_seed: int
    output_config: str
    results_dir: str


def _read_ini(path: Path) -> configparser.ConfigParser:
    cp = configparser.ConfigParser()
    cp.optionxform = str  # preserve case for Section.option search-space entries
    cp.read(str(path), encoding="utf-8")
    return cp


def _bool(cp: configparser.ConfigParser, section: str, option: str, fallback: bool) -> bool:
    try:
        return cp.getboolean(section, option, fallback=fallback)
    except Exception:
        raw = cp.get(section, option, fallback=str(fallback))
        return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}


def _parse_int_list(raw: str, fallback: Sequence[int]) -> List[int]:
    s = (raw or "").strip()
    if not s:
        return [int(x) for x in fallback]
    parts = [p.strip() for p in re.split(r"[\s,]+", s) if p.strip()]
    return [int(p) for p in parts]



def read_neat_budget_from_ini(config_path: Path, *, fallback_pop_size: int = 0, fallback_generations: int = 0) -> Tuple[int, int]:
    """Read [NEAT] pop_size and max_generations from an INI file.

    Used only for diagnostics/budget reporting. HPO trial generation count is
    still controlled by [HyperparameterOptimization].generations_per_trial.
    """
    cp = _read_ini(config_path)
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


def _hpo_pop_size_is_tuned(tunables: Sequence[HPOTunable]) -> bool:
    for t in tunables:
        try:
            if str(t.section) == "NEAT" and str(t.option) == "pop_size":
                return True
        except Exception:
            continue
    return False

def read_hpo_settings(config_path: Path) -> HPOSettings:
    cp = _read_ini(config_path)
    sec = "HyperparameterOptimization"
    if not cp.has_section(sec):
        return HPOSettings(False, "bayes", 0, 0, 1, [0], True, True, 0, "auto", "hpo")

    budget = max(1, cp.getint(sec, "budget", fallback=20))
    init = max(1, cp.getint(sec, "initial_points", fallback=min(5, budget)))
    init = min(init, budget)
    seeds = _parse_int_list(cp.get(sec, "seeds", fallback="0"), [0])

    return HPOSettings(
        enabled=_bool(cp, sec, "enabled", False),
        method=cp.get(sec, "method", fallback="bayes").strip().lower(),
        budget=budget,
        initial_points=init,
        generations_per_trial=max(1, cp.getint(sec, "generations_per_trial", fallback=20)),
        seeds=seeds,
        run_after_optimization=_bool(cp, sec, "run_after_optimization", True),
        disable_in_tuned_config=_bool(cp, sec, "disable_in_tuned_config", True),
        random_seed=cp.getint(sec, "random_seed", fallback=0),
        output_config=cp.get(sec, "output_config", fallback="auto").strip() or "auto",
        results_dir=cp.get(sec, "results_dir", fallback="hpo").strip() or "hpo",
    )


def _resolve_target(name: str) -> Tuple[str, str, str]:
    if name in PARAM_TARGETS:
        return PARAM_TARGETS[name]
    if "." in name:
        section, option = name.split(".", 1)
        return section.strip(), option.strip(), "auto"
    raise ValueError(f"Unknown HPO parameter {name!r}. Use a known alias, or full Section.option syntax.")


def _make_dimension(name: str, spec: str):
    if Integer is None or Real is None or Categorical is None:
        raise RuntimeError("scikit-optimize is required for HyperparameterOptimization but is not importable.")

    s = str(spec).strip()
    if not s:
        raise ValueError(f"Empty HPO search-space spec for {name!r}")
    parts = s.split()
    kind = parts[0].strip().lower()
    if kind in {"int", "integer"}:
        if len(parts) != 3:
            raise ValueError(f"{name}: int space must be: int LOW HIGH")
        return Integer(int(float(parts[1])), int(float(parts[2])), name=name)
    if kind in {"real", "float"}:
        if len(parts) != 3:
            raise ValueError(f"{name}: real space must be: real LOW HIGH")
        return Real(float(parts[1]), float(parts[2]), name=name)
    if kind in {"cat", "categorical", "choice", "choices"}:
        vals = parts[1:]
        if len(vals) == 1 and "," in vals[0]:
            vals = [v.strip() for v in vals[0].split(",") if v.strip()]
        if not vals:
            raise ValueError(f"{name}: categorical space must list at least one value")
        return Categorical(vals, name=name)
    raise ValueError(f"{name}: unsupported HPO search-space kind {kind!r}")


_BUDGET_CONTROL_TARGETS = {
    ("NEAT", "pop_size"),
    ("NEAT", "max_generations"),
}


def read_search_space(config_path: Path) -> List[TunableParam]:
    cp = _read_ini(config_path)
    sec = "HyperparameterOptimizationSpace"
    raw_items: Dict[str, str] = {}
    if cp.has_section(sec):
        for k, v in cp.items(sec):
            kk = str(k).strip()
            vv = str(v).strip()
            if kk and vv:
                raw_items[kk] = vv
    if not raw_items:
        raise ValueError("[HyperparameterOptimizationSpace] is empty or missing")

    params: List[TunableParam] = []
    skipped_budget: List[str] = []
    for name, spec in raw_items.items():
        section, option, target_kind = _resolve_target(name)
        if (str(section), str(option)) in _BUDGET_CONTROL_TARGETS:
            skipped_budget.append(name)
            continue
        dim = _make_dimension(name, spec)
        params.append(TunableParam(name=name, section=section, option=option, kind=target_kind, dimension=dim))

    if skipped_budget:
        print(
            "[HPO] ignoring search-space budget parameter(s) controlled by experiment.yaml: "
            + ", ".join(skipped_budget)
        )

    return params


def _format_value(value: Any, kind: str, existing: str = "") -> str:
    if kind == "int":
        return str(int(round(float(value))))
    if kind == "float":
        return f"{float(value):.8g}"
    if kind == "initial_connection_fraction":
        prefix = "partial"
        m = re.match(r"\s*(partial(?:_direct|_nodirect)?)\b", existing or "")
        if m:
            prefix = m.group(1)
        return f"{prefix} {float(value):.8g}"
    if kind == "auto":
        # Preserve type mostly by looking at the current value.
        cur = (existing or "").strip()
        if cur:
            if re.fullmatch(r"[-+]?\d+", cur):
                return str(int(round(float(value))))
            if re.fullmatch(r"[-+]?(?:\d+\.\d*|\d*\.\d+)(?:[eE][-+]?\d+)?", cur):
                return f"{float(value):.8g}"
        return str(value)
    return str(value)


def _set_option_preserve_comments(text: str, section: str, option: str, value: str) -> str:
    section_re = re.compile(rf"^(\s*)\[{re.escape(section)}\]\s*$")
    option_re = re.compile(rf"^(\s*){re.escape(option)}(\s*=\s*)(.*?)(\s*(?:[#;].*)?)$")
    lines = text.splitlines()
    in_section = False
    inserted = False
    out: List[str] = []
    for line in lines:
        if section_re.match(line):
            in_section = True
            out.append(line)
            continue
        if in_section and re.match(r"^\s*\[.+\]\s*$", line):
            if not inserted:
                out.append(f"{option} = {value}")
            inserted = True
            in_section = False
            out.append(line)
            continue
        if in_section:
            m = option_re.match(line)
            if m:
                out.append(f"{m.group(1)}{option}{m.group(2)}{value}{m.group(4)}")
                inserted = True
                continue
        out.append(line)

    if in_section and not inserted:
        out.append(f"{option} = {value}")
        inserted = True
    if not inserted:
        out.extend(["", f"[{section}]", f"{option} = {value}"])
    return "\n".join(out) + "\n"


def _categorical_values_for_tunable(tunables: Sequence[TunableParam], name: str) -> List[str]:
    """Return categorical choices for a search-space parameter, if available."""
    for t in tunables:
        if t.name != name:
            continue
        cats = getattr(t.dimension, "categories", None)
        if cats is None:
            return []
        return [str(v).strip() for v in cats if str(v).strip()]
    return []


def _space_separated_unique(values: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for v in values:
        vv = str(v).strip()
        if not vv or vv in seen:
            continue
        seen.add(vv)
        out.append(vv)
    return out


def _sync_activation_options_for_hpo_choice(
    text: str,
    params: Dict[str, Any],
    tunables: Sequence[TunableParam],
) -> str:
    """
    Keep DefaultGenome.activation_options compatible with HPO activation_default.

    The custom_neat config validator requires activation_default to be one of
    activation_options.  If HPO samples, for example, activation_default=hat
    while the base config still has activation_options=tanh gauss, trial loading
    fails with: "Invalid initial value hat for activation".

    When activation_default is part of the HPO space, make activation_options
    contain the full categorical activation search space, so every sampled
    default is valid and activation mutation can use the same candidate set.
    """
    if "activation_default" not in params:
        return text

    chosen = str(params.get("activation_default", "")).strip()
    if not chosen:
        return text

    hpo_choices = _categorical_values_for_tunable(tunables, "activation_default")

    existing_options: List[str] = []
    existing = _get_option_from_section(text, "DefaultGenome", "activation_options")
    if existing:
        existing_options = [x.strip() for x in existing.split() if x.strip()]

    # Prefer the declared HPO categorical choices; fall back to extending the
    # current activation_options with the chosen value.
    if hpo_choices:
        options = _space_separated_unique(hpo_choices)
    else:
        options = _space_separated_unique(existing_options + [chosen])

    if chosen not in options:
        options.append(chosen)

    return _set_option_preserve_comments(text, "DefaultGenome", "activation_options", " ".join(options))


def apply_params_to_config_text(base_text: str, params: Dict[str, Any], tunables: Sequence[TunableParam]) -> str:
    text = base_text
    by_name = {t.name: t for t in tunables}
    for name, raw_val in params.items():
        t = by_name[name]
        existing = ""
        m = re.search(rf"^\s*{re.escape(t.option)}\s*=\s*(.*?)\s*(?:[#;].*)?$", text, flags=re.MULTILINE)
        if m:
            existing = m.group(1).strip()
        value = _format_value(raw_val, t.kind, existing=existing)
        text = _set_option_preserve_comments(text, t.section, t.option, value)

    text = _sync_activation_options_for_hpo_choice(text, params, tunables)
    return text


def disable_hpo_in_config_text(text: str) -> str:
    if re.search(r"^\s*\[HyperparameterOptimization\]\s*$", text, flags=re.MULTILINE):
        return _set_option_preserve_comments(text, "HyperparameterOptimization", "enabled", "false")
    return text


def set_max_generations_in_config_text(text: str, generations: int) -> str:
    return _set_option_preserve_comments(text, "NEAT", "max_generations", str(int(generations)))


def set_runtime_budget_in_config_text(
    text: str,
    *,
    pop_size: Optional[int] = None,
    max_generations: Optional[int] = None,
) -> str:
    """Force final/main-run NEAT budget values in an INI text.

    HPO may tune many evolutionary parameters, but comparative experiments keep
    the main runtime budget controlled by experiment.yaml.  Applying this before
    writing the tuned config ensures the selected HPO config itself already
    contains the exact budget that will be used by the main run.
    """
    if pop_size is not None:
        text = _set_option_preserve_comments(text, "NEAT", "pop_size", str(int(pop_size)))
    if max_generations is not None:
        text = _set_option_preserve_comments(text, "NEAT", "max_generations", str(int(max_generations)))
    return text


def _get_option_from_section(text: str, section: str, option: str) -> Optional[str]:
    section_re = re.compile(rf"^\s*\[{re.escape(section)}\]\s*$")
    option_re = re.compile(rf"^\s*{re.escape(option)}\s*=\s*(.*?)\s*(?:[#;].*)?$")
    in_section = False
    for line in text.splitlines():
        if section_re.match(line):
            in_section = True
            continue
        if in_section and re.match(r"^\s*\[.+\]\s*$", line):
            return None
        if in_section:
            m = option_re.match(line)
            if m:
                return m.group(1).strip()
    return None


def materialize_fresh_strategy_profile_in_config_text(text: str) -> Tuple[str, Optional[str]]:
    raw_strategy = _get_option_from_section(text, "DefaultReproduction", "fresh_genome_strategy")
    strategy = (raw_strategy or "").strip().lower()
    profile = strategy if strategy in FRESH_MIX_PROFILE_FRACTIONS else None

    if profile is None:
        raw_legacy = _get_option_from_section(text, "DefaultReproduction", "fresh_mix_profile")
        legacy = (raw_legacy or "").strip().lower()
        if legacy in FRESH_MIX_PROFILE_FRACTIONS:
            profile = legacy

    if profile is None:
        return text, None

    values = FRESH_MIX_PROFILE_FRACTIONS[profile]
    text = _set_option_preserve_comments(text, "DefaultReproduction", "fresh_genome_strategy", "mixed")
    text = _set_option_preserve_comments(text, "DefaultReproduction", "fresh_mix_profile", "custom")
    for option, value in values.items():
        text = _set_option_preserve_comments(text, "DefaultReproduction", option, f"{value:.2f}")
    return text, profile


def _seed_all(seed: int) -> None:
    seed = int(seed) & 0xFFFFFFFF
    random.seed(seed)
    np.random.seed(seed)


def _close_parallel_evaluator(evaluator: Any) -> None:
    if evaluator is None:
        return
    for attr in ("pool", "_pool", "p", "_p"):
        pool = getattr(evaluator, attr, None)
        if pool is None:
            continue
        for method in ("close", "terminate", "join"):
            try:
                getattr(pool, method)()
            except Exception:
                pass


def _read_parallel_settings(config_path: Path) -> Tuple[bool, int]:
    cp = _read_ini(config_path)
    enabled = True
    workers = 1
    if cp.has_section("ParallelEvaluation"):
        enabled = _bool(cp, "ParallelEvaluation", "enabled", True)
        try:
            workers = max(1, cp.getint("ParallelEvaluation", "num_workers", fallback=1))
        except Exception:
            workers = 1
    return enabled, workers


def _load_neat_config(path: Path):
    import neat_custom as neat
    return neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(path),
    )


def _eval_trial_config(
    config_path: Path,
    *,
    instance_path: Path,
    evaluator_module: str,
    evaluator_fn: str,
    generations: int,
    seeds: Sequence[int],
    trial_dir: Path,
) -> Tuple[float, Dict[str, Any]]:
    import neat_custom as neat
    try:
        from neat_custom.parallel import ParallelEvaluator
    except Exception:  # pragma: no cover
        ParallelEvaluator = None

    from custom_neat.evaluation import eval_genome, eval_genomes

    scores: List[float] = []
    times: List[float] = []

    old_instance = os.environ.get("NURSE_INSTANCE_PATH")
    old_mod = os.environ.get("NURSE_EVALUATOR_MODULE")
    old_fn = os.environ.get("NURSE_EVALUATOR_FN")
    old_gen_idx = os.environ.get("NURSE_POLICY_GENERATION_IDX")
    old_gen_total = os.environ.get("NURSE_POLICY_GENERATION_TOTAL")
    old_nrp_idx = os.environ.get("NRP_POLICY_GENERATION_IDX")
    old_nrp_total = os.environ.get("NRP_POLICY_GENERATION_TOTAL")

    try:
        os.environ["NURSE_INSTANCE_PATH"] = str(instance_path.resolve())
        os.environ["NURSE_EVALUATOR_MODULE"] = str(evaluator_module)
        os.environ["NURSE_EVALUATOR_FN"] = str(evaluator_fn)
        os.environ["NURSE_POLICY_GENERATION_TOTAL"] = str(int(generations))
        os.environ["NRP_POLICY_GENERATION_TOTAL"] = str(int(generations))

        for seed in seeds:
            _seed_all(int(seed))
            seed_dir = trial_dir / f"seed_{int(seed)}"
            seed_dir.mkdir(parents=True, exist_ok=True)

            # Clear cached instance/evaluator in sequential mode; worker processes
            # import fresh and read the environment themselves.
            try:
                import custom_neat.evaluation as evaluation_mod
                evaluation_mod._get_instance.cache_clear()  # type: ignore[attr-defined]
                evaluation_mod._get_evaluator_callable.cache_clear()  # type: ignore[attr-defined]
            except Exception:
                pass

            cfg = _load_neat_config(config_path)
            try:
                cfg.max_generations = int(generations)
            except Exception:
                pass
            pop = neat.Population(cfg)
            stats = neat.StatisticsReporter()
            pop.add_reporter(stats)

            parallel_enabled, num_workers = _read_parallel_settings(config_path)
            evaluator = None
            gen_counter = {"g": 0}

            def _set_gen_env(g: int) -> None:
                os.environ["NURSE_POLICY_GENERATION_IDX"] = str(int(g))
                os.environ["NRP_POLICY_GENERATION_IDX"] = str(int(g))
                os.environ["NURSE_POLICY_GENERATION_TOTAL"] = str(int(generations))
                os.environ["NRP_POLICY_GENERATION_TOTAL"] = str(int(generations))

            try:
                if parallel_enabled and ParallelEvaluator is not None and num_workers > 1:
                    evaluator = ParallelEvaluator(num_workers, eval_genome)

                def eval_callback(genomes, config):
                    g = int(gen_counter["g"])
                    _set_gen_env(g)
                    gen_counter["g"] = g + 1
                    if evaluator is not None:
                        return evaluator.evaluate(genomes, config)
                    return eval_genomes(genomes, config)

                def local_eval_callback(genomes, config):
                    current_outer_gen = max(0, int(gen_counter["g"]) - 1)
                    _set_gen_env(current_outer_gen)
                    if evaluator is not None:
                        return evaluator.evaluate(genomes, config)
                    return eval_genomes(genomes, config)

                eval_callback.local_optimization_fitness_function = local_eval_callback  # type: ignore[attr-defined]

                t0 = time.time()
                pop.run(eval_callback, int(generations))
                times.append(time.time() - t0)
            finally:
                _close_parallel_evaluator(evaluator)

            best = stats.best_genome()
            scores.append(float(getattr(best, "fitness", float("-inf"))) if best is not None else float("-inf"))

    finally:
        def restore(name: str, value: Optional[str]) -> None:
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

        restore("NURSE_INSTANCE_PATH", old_instance)
        restore("NURSE_EVALUATOR_MODULE", old_mod)
        restore("NURSE_EVALUATOR_FN", old_fn)
        restore("NURSE_POLICY_GENERATION_IDX", old_gen_idx)
        restore("NURSE_POLICY_GENERATION_TOTAL", old_gen_total)
        restore("NRP_POLICY_GENERATION_IDX", old_nrp_idx)
        restore("NRP_POLICY_GENERATION_TOTAL", old_nrp_total)

    return float(np.mean(scores)), {"scores": scores, "mean_time": float(np.mean(times)) if times else 0.0}


def _append_csv(csv_path: Path, row: Dict[str, Any], *, fieldnames: Sequence[str]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp_{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


_HPO_TRIAL_FIELDNAMES = [
    "trial",
    "method",
    "score",
    "best_score",
    "best_trial",
    "improved",
    "loss",
    "params",
    "scores",
    "mean_time",
    "config",
    "best_config",
    "ts",
]

_HPO_BEST_HISTORY_FIELDNAMES = [
    "trial",
    "score",
    "best_score",
    "best_trial",
    "improved",
    "params",
    "best_params",
    "scores",
    "mean_time",
    "config",
    "best_config",
    "ts",
]


def _write_hpo_history_artifacts(
    *,
    hpo_dir: Path,
    history_rows: List[Dict[str, Any]],
    best: Dict[str, Any],
    settings: HPOSettings,
    tunables: Sequence[TunableParam],
    csv_path: Path,
    best_history_csv_path: Path,
    improvements_csv_path: Path,
    tuned_config: Optional[Path] = None,
    best_trial_config_copy: Optional[Path] = None,
) -> None:
    """Persist HPO progress in analysis-friendly JSON sidecars.

    CSV files are appended during the search.  This function writes compact JSON
    files that make it easier to inspect the best-so-far fitness curve and the
    final selected configuration without reparsing console logs.
    """
    summary = {
        "best_score": float(best.get("score", float("-inf"))),
        "best_trial": best.get("trial"),
        "best_params": best.get("params", {}),
        "best_trial_config": best.get("trial_config"),
        "best_trial_config_copy": str(best_trial_config_copy) if best_trial_config_copy is not None else None,
        "tuned_config": str(tuned_config) if tuned_config is not None else None,
        "num_trials_completed": len(history_rows),
        "hpo_settings": {
            "enabled": bool(settings.enabled),
            "method": settings.method,
            "budget": int(settings.budget),
            "initial_points": int(settings.initial_points),
            "generations_per_trial": int(settings.generations_per_trial),
            "seeds": [int(s) for s in settings.seeds],
            "run_after_optimization": bool(settings.run_after_optimization),
            "random_seed": int(settings.random_seed),
        },
        "tuned_parameters": [t.name for t in tunables],
        "artifacts": {
            "hpo_trials_csv": str(csv_path),
            "hpo_best_history_csv": str(best_history_csv_path),
            "hpo_best_improvements_csv": str(improvements_csv_path),
            "hpo_best_history_json": str(hpo_dir / "hpo_best_history.json"),
            "hpo_summary_json": str(hpo_dir / "hpo_summary.json"),
            "hpo_best_params_json": str(hpo_dir / "hpo_best_params.json"),
            "hpo_tuned_config": str(tuned_config) if tuned_config is not None else None,
            "hpo_best_trial_config_copy": str(best_trial_config_copy) if best_trial_config_copy is not None else None,
        },
    }
    _atomic_write_json(hpo_dir / "hpo_best_history.json", history_rows)
    _atomic_write_json(hpo_dir / "hpo_summary.json", summary)
    _atomic_write_json(hpo_dir / "hpo_best_params.json", {
        "best_score": summary["best_score"],
        "best_trial": summary["best_trial"],
        "best_params": summary["best_params"],
        "best_trial_config": summary["best_trial_config"],
        "best_trial_config_copy": summary["best_trial_config_copy"],
        "tuned_config": summary["tuned_config"],
    })


def run_startup_hpo(
    config_path: Path,
    *,
    instance_path: Path,
    evaluator_module: str,
    evaluator_fn: str,
    mode: str = "parallel",
    main_pop_size: Optional[int] = None,
    main_max_generations: Optional[int] = None,
) -> Optional[Path]:
    """Run optional pre-training HPO and return the tuned config path.

    Returns None when HPO is disabled.  When enabled, this writes a
    comment-preserving tuned INI and returns that path.
    """
    settings = read_hpo_settings(config_path)
    if not settings.enabled:
        return None
    if settings.method.lower() in {"bayes", "bo"} and (gp_minimize is None or Space is None):
        raise RuntimeError(
            "HyperparameterOptimization.method=bayes requires scikit-optimize. "
            "Install it with: pip install scikit-optimize"
        )
    if Space is None:
        raise RuntimeError("HyperparameterOptimization requires scikit-optimize. Install with: pip install scikit-optimize")

    method = settings.method.lower()
    if method not in {"bayes", "bo", "random"}:
        raise ValueError(f"Unsupported HyperparameterOptimization.method={settings.method!r}. Supported now: bayes, random.")

    tunables = read_search_space(config_path)
    dimensions = [t.dimension for t in tunables]
    base_text = config_path.read_text(encoding="utf-8", errors="replace")

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if settings.results_dir.lower() in {"", "hpo", "auto"}:
        hpo_dir = Path("runs") / "hpo" / f"{stamp}__{config_path.stem}__hpo"
    else:
        hpo_dir = Path(settings.results_dir).expanduser()
        if not hpo_dir.is_absolute():
            hpo_dir = Path.cwd() / hpo_dir
        # If user gave a shared directory like runs/hpo, create a timestamped child.
        if hpo_dir.name.lower() == "hpo":
            hpo_dir = hpo_dir / f"{stamp}__{config_path.stem}__hpo"
    hpo_dir = hpo_dir.resolve()
    hpo_dir.mkdir(parents=True, exist_ok=True)
    trial_cfg_dir = hpo_dir / "trial_configs"
    trial_run_dir = hpo_dir / "trial_runs"
    trial_cfg_dir.mkdir(parents=True, exist_ok=True)
    trial_run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = hpo_dir / "hpo_trials.csv"
    best_history_csv_path = hpo_dir / "hpo_best_history.csv"
    improvements_csv_path = hpo_dir / "hpo_best_improvements.csv"

    source_pop_size, source_max_generations = read_neat_budget_from_ini(config_path)
    final_main_pop_size = int(main_pop_size) if main_pop_size is not None else int(source_pop_size)
    final_main_max_generations = (
        int(main_max_generations) if main_max_generations is not None else int(source_max_generations)
    )

    print(
        f"[HPO] enabled | method={settings.method} | budget={settings.budget} | "
        f"initial_points={settings.initial_points} | trial_pop_size={source_pop_size} | "
        f"generations_per_trial={settings.generations_per_trial} | "
        f"main_run_pop_size={final_main_pop_size} | "
        f"main_run_max_generations={final_main_max_generations} | "
        "budget_source=experiment.yaml | "
        f"seeds={settings.seeds} | run_after_optimization={settings.run_after_optimization}"
    )
    print(f"[HPO] tuning {len(tunables)} parameter(s); results_dir={hpo_dir}")

    best: Dict[str, Any] = {"score": float("-inf"), "params": {}, "trial_config": None, "trial": None}
    hpo_history_rows: List[Dict[str, Any]] = []
    trial_counter = {"i": 0}

    def evaluate_params(params: Dict[str, Any]) -> float:
        i = trial_counter["i"]
        trial_counter["i"] += 1
        clean_params = {
            k: (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v)
            for k, v in params.items()
        }
        text = apply_params_to_config_text(base_text, clean_params, tunables)
        text = set_max_generations_in_config_text(text, settings.generations_per_trial)
        text = disable_hpo_in_config_text(text)
        trial_cfg = trial_cfg_dir / f"trial_{i:04d}.ini"
        trial_cfg.write_text(text, encoding="utf-8")

        score, meta = _eval_trial_config(
            trial_cfg,
            instance_path=instance_path,
            evaluator_module=evaluator_module,
            evaluator_fn=evaluator_fn,
            generations=settings.generations_per_trial,
            seeds=settings.seeds,
            trial_dir=trial_run_dir / f"trial_{i:04d}",
        )

        previous_best = float(best["score"])
        improved = score > previous_best
        if improved:
            best.update({"score": score, "params": dict(clean_params), "trial_config": str(trial_cfg), "trial": i})

        ts = time.time()
        method_label = "bayes" if method in {"bayes", "bo"} else "random"
        scores_json = json.dumps(meta.get("scores", []))
        params_json = json.dumps(clean_params, sort_keys=True)
        best_params_json = json.dumps(best.get("params", {}), sort_keys=True)

        trial_row = {
            "trial": i,
            "method": method_label,
            "score": float(score),
            "best_score": float(best["score"]),
            "best_trial": best.get("trial"),
            "improved": int(bool(improved)),
            "loss": float(-score),
            "params": params_json,
            "scores": scores_json,
            "mean_time": meta.get("mean_time", 0.0),
            "config": str(trial_cfg),
            "best_config": best.get("trial_config"),
            "ts": ts,
        }
        history_row = {
            "trial": i,
            "score": float(score),
            "best_score": float(best["score"]),
            "best_trial": best.get("trial"),
            "improved": int(bool(improved)),
            "params": params_json,
            "best_params": best_params_json,
            "scores": scores_json,
            "mean_time": meta.get("mean_time", 0.0),
            "config": str(trial_cfg),
            "best_config": best.get("trial_config"),
            "ts": ts,
        }

        _append_csv(csv_path, trial_row, fieldnames=_HPO_TRIAL_FIELDNAMES)
        _append_csv(best_history_csv_path, history_row, fieldnames=_HPO_BEST_HISTORY_FIELDNAMES)
        if improved:
            _append_csv(improvements_csv_path, history_row, fieldnames=_HPO_BEST_HISTORY_FIELDNAMES)

        hpo_history_rows.append(history_row)
        _write_hpo_history_artifacts(
            hpo_dir=hpo_dir,
            history_rows=hpo_history_rows,
            best=best,
            settings=settings,
            tunables=tunables,
            csv_path=csv_path,
            best_history_csv_path=best_history_csv_path,
            improvements_csv_path=improvements_csv_path,
            tuned_config=None,
        )

        print(f"[HPO] trial={i:04d} score={score:.6f} best={float(best['score']):.6f} params={clean_params}", flush=True)
        return -score

    if method in {"bayes", "bo"}:
        assert use_named_args is not None

        @use_named_args(dimensions)
        def objective_named(**kwargs):
            return evaluate_params(kwargs)

        assert gp_minimize is not None
        gp_minimize(
            objective_named,
            dimensions,
            acq_func="EI",
            n_calls=settings.budget,
            n_initial_points=settings.initial_points,
            random_state=settings.random_seed,
            noise="gaussian",
        )
    else:
        rng = np.random.RandomState(settings.random_seed)
        space = Space(dimensions)
        for point in space.rvs(settings.budget, random_state=rng):
            evaluate_params({dim.name: val for dim, val in zip(dimensions, point)})

    if not best["params"]:
        raise RuntimeError("HPO finished without a successful trial.")

    tuned_text = apply_params_to_config_text(base_text, best["params"], tunables)
    tuned_text, materialized_fresh_strategy_profile = materialize_fresh_strategy_profile_in_config_text(tuned_text)
    if settings.disable_in_tuned_config:
        tuned_text = disable_hpo_in_config_text(tuned_text)

    # Ensure the selected HPO config itself contains the main-run budget from
    # experiment.yaml, even if a stale INI or old search space contains budget
    # values.  Trial configs still use generations_per_trial for HPO scoring.
    tuned_text = set_runtime_budget_in_config_text(
        tuned_text,
        pop_size=final_main_pop_size,
        max_generations=final_main_max_generations,
    )

    header_lines = [
        "# ============================================================",
        "# Auto-generated by startup HyperparameterOptimization",
        f"# source_config = {config_path}",
        f"# best_score = {float(best['score']):.6f}",
        f"# best_params = {json.dumps(best['params'], sort_keys=True)}",
    ]
    if materialized_fresh_strategy_profile:
        header_lines.append(
            f"# fresh_genome_strategy_selected_profile = {materialized_fresh_strategy_profile} "
            "(materialized below as explicit fresh_genome_*_fraction values)"
        )
    header_lines.extend(["# ============================================================", tuned_text.rstrip(), ""])
    tuned_text = "\n".join(header_lines)

    if settings.output_config.lower() in {"", "auto"}:
        tuned_cfg = hpo_dir / f"{config_path.stem}__hpo_best.ini"
    else:
        tuned_cfg = Path(settings.output_config).expanduser()
        if not tuned_cfg.is_absolute():
            tuned_cfg = hpo_dir / tuned_cfg
    tuned_cfg.parent.mkdir(parents=True, exist_ok=True)
    tuned_cfg.write_text(tuned_text, encoding="utf-8")

    best_trial_cfg_copy: Optional[Path] = None
    if best.get("trial_config"):
        try:
            best_trial_cfg_copy = hpo_dir / f"{config_path.stem}__hpo_best_trial.ini"
            shutil.copy2(str(best["trial_config"]), best_trial_cfg_copy)
        except Exception:
            best_trial_cfg_copy = None

    # Rewrite summary sidecars once more now that the final tuned config path is known.
    _write_hpo_history_artifacts(
        hpo_dir=hpo_dir,
        history_rows=hpo_history_rows,
        best=best,
        settings=settings,
        tunables=tunables,
        csv_path=csv_path,
        best_history_csv_path=best_history_csv_path,
        improvements_csv_path=improvements_csv_path,
        tuned_config=tuned_cfg,
        best_trial_config_copy=best_trial_cfg_copy,
    )

    try:
        shutil.copy2(config_path, hpo_dir / f"{config_path.stem}__source.ini")
        shutil.copy2(instance_path, hpo_dir / Path(instance_path).name)
    except Exception:
        pass

    tuned_pop_size, tuned_max_generations = read_neat_budget_from_ini(tuned_cfg)

    print(f"[HPO] best_score={float(best['score']):.6f}")
    print(f"[HPO] best_params={json.dumps(best['params'], sort_keys=True)}")
    print(
        f"[HPO] tuned_config={tuned_cfg} | "
        f"main_run_pop_size={tuned_pop_size} | main_run_max_generations={tuned_max_generations}"
    )
    return tuned_cfg
