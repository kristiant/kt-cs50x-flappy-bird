"""
Replay a trained bird.
"""
import argparse
from .utils import load_config, load_genome
from .game import FlappyGame

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('genome', help='Path to genome .npy file')
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
        genome = load_genome(args.genome)
        
        game = FlappyGame(cfg)
        game.add_bird(genome)
        
        print("Replay started.")
        while game.running and not game.game_over:
            dt = game.clock.tick(60) / 1000.0
            game.handle_input()
            game.update(dt)
            game.draw()
            
        print("Replay finished.")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()