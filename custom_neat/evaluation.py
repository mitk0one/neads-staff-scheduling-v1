# custom_neat/evaluation.py
from __future__ import annotations

import importlib
import os
from functools import lru_cache
from typing import Any

import neat_custom as neat

from nurse_rostering.instance import parse_instance, NurseRosteringInstance
from nurse_rostering.neat_interface import build_schedule_with_network


@lru_cache(maxsize=1)
def _get_evaluator_callable():
    """Resolve the evaluator function for both main process and worker processes.

    Env vars:
      - NURSE_EVALUATOR_MODULE: e.g. 'nurse_rostering.evaluator_nrp'
      - NURSE_EVALUATOR_FN:     e.g. 'evaluate_nrp'
    """
    mod_name = (os.environ.get("NURSE_EVALUATOR_MODULE") or "nurse_rostering.evaluator").strip()
    fn_name = (os.environ.get("NURSE_EVALUATOR_FN") or "evaluate").strip()
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name, None)
    if fn is None:
        raise AttributeError(f"Evaluator function '{fn_name}' not found in module '{mod_name}'")
    return fn


@lru_cache(maxsize=1)
def _get_instance() -> NurseRosteringInstance:
    """Each worker process calls this. Reconstruct instance from env var path."""
    p = (os.environ.get("NURSE_INSTANCE_PATH") or "").strip()
    if not p:
        raise RuntimeError(
            "NURSE_INSTANCE_PATH is not set. "
            "Set it before starting ParallelEvaluator/Population.run."
        )
    return parse_instance(p)


def _genome_id(genome: Any) -> Any:
    """Stable identifier used for deterministic sampling seeds."""
    for attr in ("key", "genome_id", "id"):
        if hasattr(genome, attr):
            v = getattr(genome, attr)
            if v is not None:
                return v
    return 0


def eval_genome(genome: Any, config: Any) -> float:
    """
    TOP-LEVEL FUNCTION (picklable) -> required for multiprocessing on Windows.
    Returns fitness (higher is better). We do fitness = -penalty.
    """
    inst = _get_instance()
    evaluate_fn = _get_evaluator_callable()

    try:
        if getattr(config.genome_config, "feed_forward", True):
            net = neat.nn.FeedForwardNetwork.create(genome, config)
        else:
            net = neat.nn.RecurrentNetwork.create(genome, config)

        # The generation index is passed through the config object, because worker
        # processes do not see environment variables changed after they start.
        gen_idx = getattr(config, "nurse_generation_idx", None)
        gen_total = getattr(config, "nurse_generation_total", None)
        schedule = build_schedule_with_network(
            net,
            inst,
            genome_id=_genome_id(genome),
            generation_idx=gen_idx,
            generation_total=gen_total,
        )
        penalty = evaluate_fn(schedule, inst, return_breakdown=False)
        return -float(penalty)

    except Exception:
        return float("-inf")


def eval_genomes(genomes, config) -> None:
    """Sequential fallback: loop genomes and set fitness."""
    for _gid, g in genomes:
        g.fitness = eval_genome(g, config)
