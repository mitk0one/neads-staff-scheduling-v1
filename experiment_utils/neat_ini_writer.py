# experiment_utils/neat_ini_writer.py
from __future__ import annotations

import configparser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


def _to_ini_value(v: Any) -> str:
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, (list, tuple)):
        return " ".join(str(x) for x in v)
    return str(v)


def _read_ini(path: Path) -> configparser.ConfigParser:
    if not path.exists():
        raise FileNotFoundError(f"INI not found: {path}")
    cp = configparser.ConfigParser()
    cp.optionxform = str  # preserve case
    cp.read(str(path))
    return cp


def _write_ini(cp: configparser.ConfigParser, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        cp.write(f)


def _apply_overrides(cp: configparser.ConfigParser, overrides: Dict[str, Any]) -> None:
    for section, kv in (overrides or {}).items():
        if not isinstance(kv, dict):
            continue
        if not cp.has_section(section):
            cp.add_section(section)
        for k, v in kv.items():
            cp.set(section, str(k), _to_ini_value(v))


def _patch_common_io_and_pop(
    cp: configparser.ConfigParser,
    *,
    pop_size: int,
    num_inputs: int,
    num_outputs: int,
) -> None:
    if not cp.has_section("NEAT"):
        cp.add_section("NEAT")
    cp.set("NEAT", "pop_size", _to_ini_value(int(pop_size)))

    _patch_io(cp, num_inputs=num_inputs, num_outputs=num_outputs)


def _patch_io(
    cp: configparser.ConfigParser,
    *,
    num_inputs: int,
    num_outputs: int,
) -> None:
    """Patch problem-specific network I/O values.

    The experiment budget (population size and main run generations) is
    patched separately from experiment.yaml. The template INI remains
    responsible for NEAT engine parameters and HPO-specific trial settings.
    """
    if not cp.has_section("DefaultGenome"):
        cp.add_section("DefaultGenome")
    cp.set("DefaultGenome", "num_inputs", _to_ini_value(int(num_inputs)))
    cp.set("DefaultGenome", "num_outputs", _to_ini_value(int(num_outputs)))


def _hpo_enabled(cp: configparser.ConfigParser) -> bool:
    if not cp.has_section("HyperparameterOptimization"):
        return False
    if not cp.has_option("HyperparameterOptimization", "enabled"):
        return False
    try:
        return cp.getboolean("HyperparameterOptimization", "enabled")
    except Exception:
        raw = str(cp.get("HyperparameterOptimization", "enabled", fallback="false")).strip().lower()
        return raw in {"1", "true", "yes", "y", "on"}


def _as_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    return str(v).strip().lower() in {"1", "true", "yes", "y", "on"}


def _custom_hpo_enabled_override_from_yaml(yaml_root: Dict[str, Any]) -> Optional[bool]:
    """Return neat.custom.hpo.enabled if the YAML defines it.

    This is intentionally separate from neat.custom.overrides so the common
    experiment knob is easy to find:

        neat:
          custom:
            hpo:
              enabled: true

    The rest of the HPO settings remain in the custom NEAT INI.
    """
    neat = yaml_root.get("neat", {}) or {}
    custom = neat.get("custom", {}) or {}
    hpo = custom.get("hpo", None)
    if not isinstance(hpo, dict) or "enabled" not in hpo:
        return None
    return _as_bool(hpo.get("enabled"))


def _set_custom_hpo_enabled(cp: configparser.ConfigParser, enabled: bool) -> None:
    if not cp.has_section("HyperparameterOptimization"):
        cp.add_section("HyperparameterOptimization")
    cp.set("HyperparameterOptimization", "enabled", "true" if bool(enabled) else "false")


def _patch_custom_max_generations(cp: configparser.ConfigParser, *, max_generations: int) -> None:
    """
    custom_neat accepts NEAT.max_generations (it is in your custom INI),
    but vanilla neat-python rejects it as an unknown key.
    """
    if not cp.has_section("NEAT"):
        cp.add_section("NEAT")
    cp.set("NEAT", "max_generations", _to_ini_value(int(max_generations)))


@dataclass(frozen=True)
class GeneratedNeatConfigs:
    vanilla_ini_path: Path
    custom_ini_path: Path


def _template_path_from_yaml(yaml_root: Dict[str, Any], variant: str) -> Optional[Path]:
    neat = yaml_root.get("neat", {}) or {}
    block = neat.get(variant, {}) or {}
    p = block.get("template_ini", None)
    if not p:
        return None
    return Path(str(p)).resolve()


def generate_neat_ini_files(
    *,
    yaml_root: Dict[str, Any],
    run_dir: Path,
    num_inputs: int,
    num_outputs: int,
    pop_size: int,
    max_generations: int,
) -> GeneratedNeatConfigs:
    neat = yaml_root.get("neat", {}) or {}

    default_vanilla_template = Path("original_neat/config-nurse.ini").resolve()
    default_custom_template = Path("custom_neat/config-custom-nurse.ini").resolve()

    vanilla_template = _template_path_from_yaml(yaml_root, "vanilla") or default_vanilla_template
    custom_template = _template_path_from_yaml(yaml_root, "custom") or default_custom_template

    vanilla_cp = _read_ini(vanilla_template)
    custom_cp = _read_ini(custom_template)

    # Patch common fields for vanilla NEAT from experiment.yaml.
    _patch_common_io_and_pop(
        vanilla_cp,
        pop_size=int(pop_size),
        num_inputs=int(num_inputs),
        num_outputs=int(num_outputs),
    )

    # Custom NEAT budget handling:
    #   experiment.yaml is the single source of truth for the OUTER experiment
    #   budget, for both HPO and non-HPO runs:
    #     - experiment.budget.population_size -> [NEAT] pop_size
    #     - experiment.budget.generations      -> [NEAT] max_generations
    #
    #   HPO-specific trial settings, such as generations_per_trial, budget,
    #   seeds, method, and search space, remain in the custom NEAT INI.
    _patch_common_io_and_pop(
        custom_cp,
        pop_size=int(pop_size),
        num_inputs=int(num_inputs),
        num_outputs=int(num_outputs),
    )
    # Patch max_generations ONLY for custom (vanilla neat-python forbids this key)
    _patch_custom_max_generations(custom_cp, max_generations=int(max_generations))

    # YAML overrides
    vanilla_overrides = (neat.get("vanilla", {}) or {}).get("overrides", {}) or {}
    custom_overrides = (neat.get("custom", {}) or {}).get("overrides", {}) or {}

    _apply_overrides(vanilla_cp, vanilla_overrides)
    _apply_overrides(custom_cp, custom_overrides)

    # HPO is selected by algorithm name in experiment.algorithms:
    #   neat_custom     -> no startup HPO
    #   neat_custom_hpo -> run startup HPO, then main Custom NEAT
    #
    # Therefore we intentionally do not let experiment.yaml rewrite
    # [HyperparameterOptimization].enabled here.  The runner creates explicit
    # no-HPO and HPO config variants from this generated template.

    vanilla_path = run_dir / "neat_vanilla.ini"
    custom_path = run_dir / "neat_custom.ini"

    _write_ini(vanilla_cp, vanilla_path)
    _write_ini(custom_cp, custom_path)

    return GeneratedNeatConfigs(vanilla_ini_path=vanilla_path, custom_ini_path=custom_path)
