# custom_neat/neat_solver.py
from __future__ import annotations

"""Custom NEAT solver wrapper.

Project convention (important for your paper + log comparability):
  - We *log and return* the best penalty from the **FINAL generation**,
    not the best-ever seen during evolution.
"""

import configparser
import os
import sys
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(__file__))

import neat_custom as neat  # your custom NEAT package

from nurse_rostering.instance import NurseRosteringInstance
from nurse_rostering.evaluator import evaluate as default_evaluate
from nurse_rostering.neat_interface import build_schedule_with_network, compute_state_features

from custom_neat.evaluation import eval_genome, eval_genomes as seq_eval_genomes


def _read_parallel_settings(neat_cfg_path: str) -> tuple[bool, int]:
    cp = configparser.ConfigParser()
    try:
        cp.read(neat_cfg_path)
    except Exception:
        return True, 16

    enabled = True
    num_workers = 16

    if cp.has_section("ParallelEvaluation"):
        if cp.has_option("ParallelEvaluation", "enabled"):
            try:
                enabled = cp.getboolean("ParallelEvaluation", "enabled")
            except Exception:
                enabled = str(cp.get("ParallelEvaluation", "enabled")).strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "y",
                    "on",
                )

        if cp.has_option("ParallelEvaluation", "num_workers"):
            try:
                num_workers = cp.getint("ParallelEvaluation", "num_workers")
            except Exception:
                try:
                    num_workers = int(str(cp.get("ParallelEvaluation", "num_workers")).strip())
                except Exception:
                    pass

    return bool(enabled), max(1, int(num_workers))


def _close_parallel_evaluator(evaluator: Any) -> None:
    if evaluator is None:
        return
    for attr in ("pool", "_pool", "p", "_p"):
        pool = getattr(evaluator, attr, None)
        if pool is None:
            continue
        try:
            pool.close()
        except Exception:
            pass
        try:
            pool.terminate()
        except Exception:
            pass
        try:
            pool.join()
        except Exception:
            pass


class CustomNEATSolver:
    def __init__(
        self,
        inst: NurseRosteringInstance,
        config_path: str | None = None,
        pop_size: int = 50,
        num_generations: int = 100,
        instance_path: Optional[str] = None,
        *,
        evaluate_fn: Callable[..., float] = default_evaluate,
    ):
        self.inst = inst
        self.pop_size = int(pop_size)
        self.num_generations = int(num_generations)
        self.evaluate_fn = evaluate_fn

        dummy_schedule = [["Off" for _ in range(inst.horizon)] for _ in range(len(inst.nurse_ids))]
        dummy_features = compute_state_features(dummy_schedule, inst, 0, 0)
        self.input_size = len(dummy_features)
        self.output_size = 4

        print(f"[CustomNEAT] Input features: {self.input_size}, Output nodes: {self.output_size}")
        print(f"[CustomNEAT] Population size (expected in config): {self.pop_size}")
        print(f"[CustomNEAT] Generations: {self.num_generations}")

        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), "config-custom-nurse.ini")
        config_path = str(Path(config_path).resolve())

        if not os.path.exists(config_path):
            raise FileNotFoundError(f"[CustomNEAT] Config file not found at {config_path}")

        self.config_path = config_path
        print(f"[CustomNEAT] Loading config from: {self.config_path}")

        if instance_path is not None:
            os.environ["NURSE_INSTANCE_PATH"] = str(Path(instance_path).resolve())
            print(f"[CustomNEAT] NURSE_INSTANCE_PATH set to: {os.environ['NURSE_INSTANCE_PATH']}")

        os.environ.setdefault("NURSE_EVALUATOR_MODULE", "nurse_rostering.evaluator")
        os.environ.setdefault("NURSE_EVALUATOR_FN", "evaluate")

        os.environ["NURSE_POLICY_GENERATION_TOTAL"] = str(int(self.num_generations))
        os.environ["NRP_POLICY_GENERATION_TOTAL"] = str(int(self.num_generations))
        os.environ.setdefault("NURSE_POLICY_GENERATION_IDX", "0")
        os.environ.setdefault("NRP_POLICY_GENERATION_IDX", "0")

        self.config = neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            self.config_path,
        )

    def run(self, verbose: bool = True) -> Tuple[List[List[str]], float]:
        p = neat.Population(self.config)

        # Stats reporter lets us access per-generation best genomes; we want FINAL gen best
        stats = None
        try:
            stats = neat.StatisticsReporter()
            p.add_reporter(stats)
        except Exception:
            stats = None

        if verbose:
            try:
                p.add_reporter(neat.StdOutReporter(True))
            except Exception:
                pass

        parallel_enabled, num_workers = _read_parallel_settings(self.config_path)

        evaluator = None
        if parallel_enabled:
            try:
                from neat_custom.parallel import ParallelEvaluator
                evaluator = ParallelEvaluator(num_workers, eval_genome)
                print(f"[CustomNEAT] ParallelEvaluation enabled with {num_workers} workers")
            except Exception as e:
                evaluator = None
                print(f"[CustomNEAT] ParallelEvaluation init failed ({e}); falling back to sequential")

        gen_counter = {"g": 0}
        # Number of schedules evaluated: population evaluations and the extra
        # evaluations of the PSO weight refinement ([LocalOptimization]).
        eval_counter = {"population": 0, "local_optimization": 0}

        def _set_gen_env(g: int) -> None:
            # Also stored in the config, so that parallel workers use the same
            # generation index as the main process.
            self.config.nurse_generation_idx = int(g)
            self.config.nurse_generation_total = int(self.num_generations)
            os.environ["NURSE_POLICY_GENERATION_IDX"] = str(int(g))
            os.environ["NRP_POLICY_GENERATION_IDX"] = str(int(g))
            os.environ["NURSE_POLICY_GENERATION_TOTAL"] = str(int(self.num_generations))
            os.environ["NRP_POLICY_GENERATION_TOTAL"] = str(int(self.num_generations))

        def _wrapped_eval(genomes, config):
            g = int(gen_counter["g"])
            _set_gen_env(g)
            gen_counter["g"] = g + 1
            eval_counter["population"] += len(genomes)

            if evaluator is not None:
                out = evaluator.evaluate(genomes, config)
            else:
                out = seq_eval_genomes(genomes, config)

            # Log THIS outer NEAT generation best penalty (not best-ever).
            # LocalOptimization/PSO evaluations must not use this callback,
            # otherwise they look like fake outer generations in the logs.
            try:
                best_fit = max(float(genome.fitness) for _, genome in genomes if genome.fitness is not None)
                print(f"Generation {g}: best penalty = {-best_fit}")
            except Exception:
                pass

            return out

        def _local_optimization_eval(genomes, config):
            """Evaluate LocalOptimization/PSO candidates without generation side effects.

            This mirrors the reference project's pattern:
            the embedded custom_neat package checks for
            ``fitness_function.local_optimization_fitness_function`` and uses it
            for local-search candidate batches. Those batches are not real outer
            NEAT generations, so they must not increment ``gen_counter`` or print
            the generic ``Generation ... best penalty ...`` line used by plots.
            """
            # Keep decoder temperature/masking context aligned with the current
            # outer generation. gen_counter already points to the *next* outer
            # generation after _wrapped_eval, so max(g-1, 0) is the current one.
            current_outer_gen = max(0, int(gen_counter["g"]) - 1)
            _set_gen_env(current_outer_gen)
            eval_counter["local_optimization"] += len(genomes)

            if evaluator is not None:
                return evaluator.evaluate(genomes, config)
            return seq_eval_genomes(genomes, config)

        _wrapped_eval.local_optimization_fitness_function = _local_optimization_eval

        try:
            winner = p.run(_wrapped_eval, self.num_generations)
        finally:
            if evaluator is not None:
                _close_parallel_evaluator(evaluator)

        total_evals = eval_counter["population"] + eval_counter["local_optimization"]
        print(
            f"[CustomNEAT] Schedule evaluations: population={eval_counter['population']} | "
            f"local_optimization={eval_counter['local_optimization']} | total={total_evals}"
        )

        # FINAL generation best genome
        final_best = winner
        if stats is not None and getattr(stats, "most_fit_genomes", None):
            try:
                final_best = stats.most_fit_genomes[-1]
            except Exception:
                final_best = winner

        try:
            if getattr(self.config.genome_config, "feed_forward", True):
                best_net = neat.nn.FeedForwardNetwork.create(final_best, self.config)
            else:
                best_net = neat.nn.RecurrentNetwork.create(final_best, self.config)

            final_gen_idx = max(0, int(self.num_generations) - 1)
            best_schedule = build_schedule_with_network(
                best_net,
                self.inst,
                genome_id=getattr(final_best, "key", None),
                generation_idx=final_gen_idx,
                generation_total=int(self.num_generations),
            )
            best_penalty = float(self.evaluate_fn(best_schedule, self.inst, return_breakdown=False))
            print(f"[CustomNEAT] FINAL (generation {final_gen_idx}): best penalty = {best_penalty}")
            return best_schedule, best_penalty

        except Exception as e:
            print(f"[CustomNEAT] Error building best schedule: {e}")
            dummy_schedule = [["Off" for _ in range(self.inst.horizon)] for _ in range(len(self.inst.nurse_ids))]
            return dummy_schedule, float("inf")
