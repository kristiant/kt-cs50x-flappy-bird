"""
Simple Genetic Algorithm for Flappy Bird.
"""
import numpy as np
import random
from typing import Dict, Any, List
from deap import base, creator, tools
from .model import create_random_genome

# Setup DEAP
if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", np.ndarray, fitness=creator.FitnessMax)

class GeneticAlgorithm:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.ga_cfg = config['ga']
        
        self.pop_size = self.ga_cfg['population_size']
        self.elite_count = self.ga_cfg['elite_count']
        self.mutation_rate = self.ga_cfg['mutation_rate']
        self.mutation_strength = self.ga_cfg['mutation_strength']
        
        self.toolbox = base.Toolbox()
        self.toolbox.register("individual", self._create_ind)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register("select", tools.selTournament, tournsize=3)
        self.toolbox.register("mate", tools.cxTwoPoint)
        self.toolbox.register("mutate", self._mutate)
        
        self.population = []
        self.generation = 0
        self.best_genome = None
        self.best_fitness = 0.0
        
        self.init_population()

    def _create_ind(self):
        return creator.Individual(create_random_genome(self.config))

    def _mutate(self, ind):
        mask = np.random.random(len(ind)) < self.mutation_rate
        if np.any(mask):
            noise = np.random.normal(0, self.mutation_strength, np.sum(mask))
            ind[mask] += noise
        return ind,

    def init_population(self):
        self.population = self.toolbox.population(n=self.pop_size)
        # Convert to numpy arrays for easier handling
        self.population = [np.array(ind) for ind in self.population]

    def evolve(self, fitness_scores: List[float]):
        # Update fitness
        for ind, fit in zip(self.population, fitness_scores):
            ind = creator.Individual(ind) # Wrap for DEAP
            ind.fitness.values = (fit,)
            
            if fit > self.best_fitness:
                self.best_fitness = fit
                self.best_genome = np.array(ind).copy()

        # Sort by fitness
        pop_with_fit = list(zip(self.population, fitness_scores))
        pop_with_fit.sort(key=lambda x: x[1], reverse=True)
        sorted_pop = [x[0] for x in pop_with_fit]

        new_pop = []
        
        # Elitism
        for i in range(self.elite_count):
            new_pop.append(sorted_pop[i].copy())

        # Offspring
        while len(new_pop) < self.pop_size:
            parent1 = creator.Individual(random.choice(sorted_pop[:10]))
            parent2 = creator.Individual(random.choice(sorted_pop[:10]))
            
            child1, child2 = self.toolbox.mate(parent1, parent2)
            
            self.toolbox.mutate(child1)
            self.toolbox.mutate(child2)
            
            new_pop.append(np.array(child1))
            if len(new_pop) < self.pop_size:
                new_pop.append(np.array(child2))

        self.population = new_pop
        self.generation += 1
        
        print(f"Gen {self.generation} complete. Best Fitness: {self.best_fitness:.2f}")

    def get_population(self):
        return [ind.copy() for ind in self.population]
