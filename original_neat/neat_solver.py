# original_neat/neat_solver.py

"""NEAT Solver for Nurse Rostering (neat-python / CodeReclaimers).

Project convention (important for your paper + log comparability):
  - We *log and return* the best penalty from the **FINAL generation**,
    not the best-ever seen during evolution.

Why this file needed a fix:
  - The previous implementation tracked `self.best_genome` as a reference to a
    live genome object inside neat-python’s population. neat-python mutates and
    reuses genome objects across generations; keeping a raw reference can lead
    to returning/logging a genome that is no longer the actual best.
  - It also logged/returned best-ever instead of final-generation best.
"""

from __future__ import annotations

import copy
import os
import sys
from typing import List, Optional, Tuple

# Add original_neat to path so we can import the bundled neat package
sys.path.insert(0, os.path.dirname(__file__))

try:
    import neat
except ImportError:
    print(
        "ERROR: neat-python library not found. Make sure CodeReclaimers' neat-python is installed under original_neat."
    )
    sys.exit(1)

from nurse_rostering.instance import NurseRosteringInstance
from nurse_rostering.evaluator import evaluate as default_evaluate
from nurse_rostering.neat_interface import build_schedule_with_network, compute_state_features


class NEATSolver:
    """Vanilla neat-python NEAT solver."""

    def __init__(
        self,
        inst: NurseRosteringInstance,
        config_path: str | None = None,
        pop_size: int = 50,
        num_generations: int = 100,
        *,
        evaluate_fn=default_evaluate,
    ):
        self.inst = inst
        self.pop_size = int(pop_size)
        self.num_generations = int(num_generations)
        self.evaluate_fn = evaluate_fn

        dummy_schedule = [["Off" for _ in range(inst.horizon)] for _ in range(len(inst.nurse_ids))]
        dummy_features = compute_state_features(dummy_schedule, inst, 0, 0)
        self.input_size = len(dummy_features)
        self.output_size = 4  # {Off, E, D, L}

        print(f"[NEAT] Input features: {self.input_size}, Output nodes: {self.output_size}")
        print(f"[NEAT] Population size (expected in config): {self.pop_size}")
        print(f"[NEAT] Generations: {self.num_generations}")

        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), "config-nurse.ini")

        if not os.path.exists(config_path):
            raise FileNotFoundError(
                f"[NEAT] Config file not found at {config_path}. "
                f"Create one based on config-feedforward with num_inputs={self.input_size}, "
                f"num_outputs={self.output_size}, pop_size={self.pop_size}."
            )

        print(f"[NEAT] Loading config from: {config_path}")

        self.config = neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            config_path,
        )

        # neat-python doesn't pass generation index into eval callback; we maintain it.
        self._gen_idx = 0

        # Track *final generation* best (not best-ever)
        self._last_gen_best_genome = None
        self._last_gen_best_pen = float("inf")

        # Set generation total for policy/decoder (runner also sets it; harmless)
        os.environ["NURSE_POLICY_GENERATION_TOTAL"] = str(int(self.num_generations))
        os.environ["NRP_POLICY_GENERATION_TOTAL"] = str(int(self.num_generations))
        os.environ.setdefault("NURSE_POLICY_GENERATION_IDX", "0")
        os.environ.setdefault("NRP_POLICY_GENERATION_IDX", "0")

    def _set_gen_env(self, g: int) -> None:
        os.environ["NURSE_POLICY_GENERATION_IDX"] = str(int(g))
        os.environ["NRP_POLICY_GENERATION_IDX"] = str(int(g))
        os.environ["NURSE_POLICY_GENERATION_TOTAL"] = str(int(self.num_generations))
        os.environ["NRP_POLICY_GENERATION_TOTAL"] = str(int(self.num_generations))

    def eval_genomes(self, genomes, config) -> None:
        """Per-generation evaluation callback.

        Fitness = -penalty.
        Also records the best genome of *this generation* (deepcopied where possible).
        """
        g = int(self._gen_idx)
        self._set_gen_env(g)
        self._gen_idx += 1

        gen_best_pen = float("inf")
        gen_best_genome = None

        for genome_id, genome in genomes:
            try:
                net = neat.nn.FeedForwardNetwork.create(genome, config)

                schedule = build_schedule_with_network(
                    net,
                    self.inst,
                    compute_state_features,
                    genome_id=int(getattr(genome, "key", genome_id)),
                    generation_idx=g,
                    generation_total=self.num_generations,
                )

                penalty = float(self.evaluate_fn(schedule, self.inst, return_breakdown=False))

                if penalty < gen_best_pen:
                    gen_best_pen = penalty
                    # avoid stale references to mutable genomes
                    try:
                        gen_best_genome = copy.deepcopy(genome)
                    except Exception:
                        gen_best_genome = genome

                genome.fitness = -float(penalty)

            except Exception as e:
                print(f"[NEAT] Error evaluating genome {genome_id}: {e}")
                genome.fitness = -1e18

        if gen_best_pen < float("inf"):
            print(f"Generation {g}: best penalty = {gen_best_pen}")

        self._last_gen_best_pen = float(gen_best_pen)
        self._last_gen_best_genome = gen_best_genome

    def run(self, verbose: bool = True) -> Tuple[List[List[str]], float]:
        """Run evolution and return (final_generation_best_schedule, final_generation_best_penalty)."""
        p = neat.Population(self.config)

        stats: Optional["neat.StatisticsReporter"] = None
        try:
            stats = neat.StatisticsReporter()
            p.add_reporter(stats)
        except Exception:
            stats = None

        if verbose:
            p.add_reporter(neat.StdOutReporter(True))

        winner = None
        try:
            winner = p.run(self.eval_genomes, self.num_generations)
        except Exception as e:
            print(f"[NEAT] Error during evolution: {e}")

        # Prefer the best genome from the FINAL generation.
        final_best = None
        if self._last_gen_best_genome is not None:
            final_best = self._last_gen_best_genome
        elif stats is not None and getattr(stats, "most_fit_genomes", None):
            try:
                final_best = stats.most_fit_genomes[-1]
            except Exception:
                final_best = None
        if final_best is None:
            final_best = winner

        if final_best is None:
            dummy = [["Off" for _ in range(self.inst.horizon)] for _ in range(len(self.inst.nurse_ids))]
            return dummy, float("inf")

        try:
            best_net = neat.nn.FeedForwardNetwork.create(final_best, self.config)
            final_gen_idx = max(0, int(self.num_generations) - 1)
            self._set_gen_env(final_gen_idx)

            best_schedule = build_schedule_with_network(
                best_net,
                self.inst,
                compute_state_features,
                genome_id=getattr(final_best, "key", None),
                generation_idx=final_gen_idx,
                generation_total=int(self.num_generations),
            )
            best_penalty = float(self.evaluate_fn(best_schedule, self.inst, return_breakdown=False))
        except Exception as e:
            print(f"[NEAT] Error building final-best schedule: {e}")
            dummy = [["Off" for _ in range(self.inst.horizon)] for _ in range(len(self.inst.nurse_ids))]
            return dummy, float("inf")

        print(f"[NEAT] FINAL (generation {max(0, self.num_generations - 1)}): best penalty = {best_penalty}")
        return best_schedule, best_penalty
