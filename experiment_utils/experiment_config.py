# experiment_utils/experiment_config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict, cast


class Budget(TypedDict):
    population_size: int
    generations: int


class ExperimentBlock(TypedDict):
    name: str
    instance_path: str
    seeds: List[int]          # NOTE: seeds only (normalized)
    repeats: int
    algorithms: List[str]
    budget: Budget


class OutputBlock(TypedDict, total=False):
    verbose: bool
    debug_instance: bool
    run_baseline_all_off: bool
    print_full_schedule: bool
    print_condensed: bool
    print_breakdown: bool
    print_human_interpretation: bool


@dataclass(frozen=True)
class ExperimentConfig:
    raw: Dict[str, Any]
    experiment: ExperimentBlock
    output: OutputBlock

    @property
    def algorithms(self) -> List[str]:
        return list(self.experiment["algorithms"])

    @property
    def budget_population_size(self) -> int:
        return int(self.experiment["budget"]["population_size"])

    @property
    def budget_generations(self) -> int:
        return int(self.experiment["budget"]["generations"])

    @property
    def seeds(self) -> List[int]:
        return list(self.experiment["seeds"])

    @property
    def repeats(self) -> int:
        return int(self.experiment["repeats"])


def _require(d: Dict[str, Any], key: str, ctx: str) -> Any:
    if key not in d:
        raise KeyError(f"Missing required key '{key}' in {ctx}")
    return d[key]


def _parse_seeds(exp: Dict[str, Any]) -> List[int]:
    """
    Preferred: experiment.seeds: [10, 11, 12]
    Legacy support: experiment.seed: 10  -> seeds=[10]
    """
    if "seeds" in exp and exp["seeds"] is not None:
        seeds_raw = exp["seeds"]
        if not isinstance(seeds_raw, list) or len(seeds_raw) == 0:
            raise ValueError("experiment.seeds must be a non-empty list of integers")

        seeds: List[int] = []
        for i, s in enumerate(seeds_raw):
            try:
                seeds.append(int(s))
            except Exception as e:
                raise ValueError(f"experiment.seeds[{i}] must be an int (got {s!r})") from e
        return seeds

    # Legacy fallback
    seed_legacy = exp.get("seed", 123)
    try:
        return [int(seed_legacy)]
    except Exception as e:
        raise ValueError(f"experiment.seed must be an int (got {seed_legacy!r})") from e


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """
    Loads YAML config.

    Requires PyYAML:
        pip install pyyaml
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config YAML not found: {p}")

    try:
        import yaml  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "PyYAML is required to run experiments with YAML configs. "
            "Install with: pip install pyyaml"
        ) from e

    raw = cast(Dict[str, Any], yaml.safe_load(p.read_text(encoding="utf-8")) or {})
    exp = cast(Dict[str, Any], _require(raw, "experiment", "root"))
    out = cast(Dict[str, Any], raw.get("output", {}) or {})

    budget = cast(Dict[str, Any], _require(exp, "budget", "experiment"))

    # Defaults for output flags
    out_defaults: OutputBlock = {
        "verbose": True,
        "debug_instance": False,
        "run_baseline_all_off": True,
        "print_full_schedule": True,
        "print_condensed": True,
        "print_breakdown": True,
        "print_human_interpretation": True,
    }
    merged_out: OutputBlock = dict(out_defaults)
    merged_out.update(out)

    # Normalize + validate algorithms
    algorithms = exp.get("algorithms", ["ga", "neat_vanilla", "neat_custom"])
    if not isinstance(algorithms, list) or not algorithms:
        raise ValueError("experiment.algorithms must be a non-empty list")

    # Normalize + validate seeds
    seeds = _parse_seeds(exp)
    if len(seeds) <= 0:
        raise ValueError("experiment.seeds must be a non-empty list")

    # Validate repeats
    repeats = int(exp.get("repeats", 1))
    if repeats <= 0:
        raise ValueError("experiment.repeats must be > 0")

    expt: ExperimentBlock = {
        "name": str(exp.get("name", "run")).strip() or "run",
        "instance_path": str(_require(exp, "instance_path", "experiment")).strip(),
        "seeds": seeds,
        "repeats": repeats,
        "algorithms": [str(a).strip() for a in algorithms],
        "budget": {
            "population_size": int(budget.get("population_size", 50)),
            "generations": int(budget.get("generations", 100)),
        },
    }

    if expt["budget"]["population_size"] <= 0:
        raise ValueError("experiment.budget.population_size must be > 0")
    if expt["budget"]["generations"] <= 0:
        raise ValueError("experiment.budget.generations must be > 0")

    return ExperimentConfig(raw=raw, experiment=expt, output=merged_out)
