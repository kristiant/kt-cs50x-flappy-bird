"""
Evolution experiment for Flappy Bird.
"""
import argparse
import numpy as np
from typing import Dict, Any
from .utils import load_config, save_genome
from .game import FlappyGame
from .ga import GeneticAlgorithm

class FlappyEvolution:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.ga = GeneticAlgorithm(config)
        self.game = FlappyGame(config)
        self.max_generations = config['ga']['max_generations']

    def run(self):
        # Create run directory
        import os
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        run_dir = f"data/runs/{timestamp}"
        os.makedirs(run_dir, exist_ok=True)
        print(f"Saving results to {run_dir}")

        for gen in range(self.max_generations):
            # 1. Get population
            genomes = self.ga.get_population()
            
            # 2. Run game
            self.game.reset_game()
            self.game.generation = gen + 1
            
            birds = []
            for i, genome in enumerate(genomes):
                birds.append(self.game.add_bird(genome, i))
            
            # Game loop (fast forward)
            while not self.game.game_over and self.game.running:
                # Use fixed timestep for training speed
                dt = 1.0 / 60.0 
                self.game.handle_input()
                self.game.update(dt)
                
                # Optional: Render every Nth frame or if user wants to watch
                self.game.draw()

            # 3. Collect fitness
            fitness_scores = [b.fitness for b in birds]
            
            # 4. Evolve
            self.ga.evolve(fitness_scores)
            
            # Save best
            if gen % 10 == 0 or gen == self.max_generations - 1:
                print(f"Gen {gen+1}: Best Fitness {self.ga.best_fitness:.2f}")
                if self.ga.best_genome is not None:
                    save_genome(self.ga.best_genome, f"{run_dir}/best_genome.npy")

        print(f"Evolution complete. Best genome saved to {run_dir}/best_genome.npy")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()
    
    try:
        cfg = load_config(args.config)
        evo = FlappyEvolution(cfg)
        evo.run()
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()