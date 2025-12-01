"""
Main game module for Neural-Network Flappy Bird.
"""
import pygame
import numpy as np
from typing import Dict, Any
from .utils import load_config
from .bird import Bird
from .pipes import PipeManager


class FlappyGame:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.d_cfg = config['display']
        
        pygame.init()
        self.screen = pygame.display.set_mode((self.d_cfg['width'], self.d_cfg['height']))
        pygame.display.set_caption(self.d_cfg['title'])
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 36)
        
        self.running = True
        self.paused = False
        self.game_over = False
        
        self.pipe_manager = PipeManager(config)
        self.birds = []
        self.generation = 1
        self.best_score = 0.0
        
        self.colors = {
            'bg': (135, 206, 235),
            'ground': (222, 216, 149),
            'text': (255, 255, 255)
        }

    def handle_input(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_SPACE:
                    # Manual flap for testing
                    for b in self.birds:
                        if not b.genome: b.flap()

    def add_bird(self, genome: np.ndarray = None, bird_id: int = 0) -> Bird:
        bird = Bird(self.config, genome, bird_id)
        self.birds.append(bird)
        return bird

    def reset_game(self) -> None:
        self.pipe_manager.reset()
        self.birds = []
        self.game_over = False

    def update(self, dt: float) -> None:
        if self.paused: return

        self.pipe_manager.update(dt)
        pipes = self.pipe_manager.get_pipes()
        
        alive_count = 0
        for bird in self.birds:
            if bird.alive:
                bird.update(dt, pipes)
                if bird.hit_pipe(pipes):
                    continue
                bird.check_pass(pipes)
                alive_count += 1
                self.best_score = max(self.best_score, bird.fitness)

        if alive_count == 0:
            self.game_over = True

    def draw(self) -> None:
        self.screen.fill(self.colors['bg'])
        
        # Ground
        h = self.d_cfg['height']
        pygame.draw.rect(self.screen, self.colors['ground'], (0, h-100, self.d_cfg['width'], 100))

        self.pipe_manager.draw(self.screen)
        
        for bird in self.birds:
            bird.draw(self.screen)

        # HUD
        texts = [
            f"Gen: {self.generation}",
            f"Alive: {sum(1 for b in self.birds if b.alive)}",
            f"Best: {self.best_score:.1f}"
        ]
        
        for i, text in enumerate(texts):
            surf = self.font.render(text, True, self.colors['text'])
            self.screen.blit(surf, (10, 10 + i * 30))

        pygame.display.flip()

    def run(self) -> None:
        while self.running:
            dt = self.clock.tick(60) / 1000.0
            self.handle_input()
            self.update(dt)
            self.draw()
        pygame.quit()

def main():
    try:
        cfg = load_config('config.yaml')
        game = FlappyGame(cfg)
        game.add_bird() # Manual bird
        print("Game started. Press SPACE to flap.")
        game.run()
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()