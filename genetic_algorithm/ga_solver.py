# genetic_algorithm/ga_solver.py

"""Simple Genetic Algorithm baseline.

Project convention:
  - Log + return the best penalty from the FINAL generation.
"""

import random
from typing import Callable, List, Tuple

from nurse_rostering.instance import NurseRosteringInstance
from nurse_rostering.evaluator import evaluate as default_evaluate


class GASolver:
    def __init__(
        self,
        inst: NurseRosteringInstance,
        population_size: int = 50,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.1,
        elitism: int = 2,
        max_generations: int = 200,
        *,
        evaluate_fn: Callable[..., int] = default_evaluate,
    ):
        self.inst = inst
        self.population_size = int(population_size)
        self.crossover_rate = float(crossover_rate)
        self.mutation_rate = float(mutation_rate)
        self.elitism = int(elitism)
        self.max_generations = int(max_generations)
        self.evaluate_fn = evaluate_fn

        self.num_nurses = len(inst.nurse_ids)
        self.horizon = inst.horizon
        self.shift_ids = list(inst.shifts.keys())
        self.all_gene_values = ["Off"] + self.shift_ids
        self.chromosome_length = self.num_nurses * self.horizon

    def run(self, verbose: bool = True) -> Tuple[List[List[str]], int]:
        population = [self._random_chromosome() for _ in range(self.population_size)]
        fitnesses = [self._fitness(ch) for ch in population]

        gen_best_idx = max(range(self.population_size), key=lambda i: fitnesses[i])
        gen_best_chrom = [g for g in population[gen_best_idx]]
        gen_best_penalty = int(-fitnesses[gen_best_idx])

        if verbose:
            print(f"Generation 0: best penalty = {gen_best_penalty}")

        for gen in range(1, self.max_generations):
            new_population: List[List[str]] = []

            elite_indices = sorted(
                range(self.population_size), key=lambda i: fitnesses[i], reverse=True
            )[: max(0, self.elitism)]
            for idx in elite_indices:
                new_population.append([g for g in population[idx]])

            while len(new_population) < self.population_size:
                parent1 = self._tournament_select(population, fitnesses)
                parent2 = self._tournament_select(population, fitnesses)

                if random.random() < self.crossover_rate:
                    child1, child2 = self._crossover(parent1, parent2)
                else:
                    child1 = [g for g in parent1]
                    child2 = [g for g in parent2]

                self._mutate(child1)
                new_population.append(child1)

                if len(new_population) < self.population_size:
                    self._mutate(child2)
                    new_population.append(child2)

            population = new_population
            fitnesses = [self._fitness(ch) for ch in population]

            # FINAL gen best is overwritten each generation
            gen_best_idx = max(range(self.population_size), key=lambda i: fitnesses[i])
            gen_best_chrom = [g for g in population[gen_best_idx]]
            gen_best_penalty = int(-fitnesses[gen_best_idx])

            if verbose and (gen % 10 == 0 or gen == self.max_generations - 1):
                print(f"Generation {gen}: best penalty = {gen_best_penalty}")

        return self._chromosome_to_schedule(gen_best_chrom), int(gen_best_penalty)

    def _random_chromosome(self) -> List[str]:
        return [random.choice(self.all_gene_values) for _ in range(self.chromosome_length)]

    def _chromosome_to_schedule(self, chrom: List[str]) -> List[List[str]]:
        schedule: List[List[str]] = []
        for nurse_idx in range(self.num_nurses):
            start = nurse_idx * self.horizon
            end = start + self.horizon
            schedule.append(chrom[start:end])
        return schedule

    def _fitness(self, chrom: List[str]) -> float:
        schedule = self._chromosome_to_schedule(chrom)
        penalty = self.evaluate_fn(schedule, self.inst, return_breakdown=False)
        return -float(penalty)

    def _tournament_select(self, population: List[List[str]], fitnesses: List[float], k: int = 3) -> List[str]:
        candidates = [random.randrange(len(population)) for _ in range(k)]
        best_idx = max(candidates, key=lambda i: fitnesses[i])
        return [g for g in population[best_idx]]

    def _crossover(self, parent1: List[str], parent2: List[str]) -> Tuple[List[str], List[str]]:
        point = random.randint(1, len(parent1) - 1)
        return parent1[:point] + parent2[point:], parent2[:point] + parent1[point:]

    def _mutate(self, chrom: List[str]) -> None:
        for i in range(len(chrom)):
            if random.random() < self.mutation_rate:
                chrom[i] = random.choice(self.all_gene_values)
