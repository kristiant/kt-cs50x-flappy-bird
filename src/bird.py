import pygame
import numpy as np
from typing import Dict, Any
from .utils import circle_rect_collision
from .model import NeuralNetwork
from .sensors import SensorProcessor


class Bird:
    def __init__(self, cfg: Dict[str, Any], genome: np.ndarray = None, bird_id: int = 0):
        self.cfg = cfg
        self.g_cfg = cfg['game']
        self.d_cfg = cfg['display']
        self.id = bird_id
        self.genome = genome

        self.brain = NeuralNetwork(cfg, genome) if genome is not None else None
        self.sensor = SensorProcessor(cfg)
        
        # Physics
        self.x = float(self.g_cfg['bird_x'])
        self.y = float(self.d_cfg['height'] // 2)
        self.vy = 0.0
        self.grav = float(self.g_cfg['gravity'])
        self.flap_v = float(self.g_cfg['flap_impulse'])
        self.radius = 15.0
        
        # State
        self.alive = True
        self.score = 0
        self.fitness = 0.0
        self.time_alive = 0.0
        
        # Visuals
        self.color = (255, 255, 0)
        self.ground = self.d_cfg['height'] - 100

    def flap(self) -> None:
        if self.alive:
            self.vy = self.flap_v

    def update(self, dt: float, pipes: list = None) -> None:
        if not self.alive:
            return

        # AI Control
        if self.brain and pipes:
            inputs = self.sensor.get_bird_inputs(self.x, self.y, self.vy, pipes)
            if self.brain.should_flap(inputs):
                self.flap()

        # Physics
        self.vy += self.grav
        self.y += self.vy
        self.time_alive += dt

        # Bounds check
        if self.y - self.radius <= 0: # Ceiling
            self.y = self.radius
            self.vy = 0
            self.die()
        elif self.y + self.radius >= self.ground: # Ground
            self.y = self.ground - self.radius
            self.die()

    def hit_pipe(self, pipes: list) -> bool:
        if not self.alive or not pipes:
            return False

        for p in pipes:
            # Simple AABB check first for optimization
            if (p['x'] < self.x + self.radius and 
                p['x'] + p['width'] > self.x - self.radius):
                
                # Check vertical collision
                if (self.y - self.radius < p['y'] or 
                    self.y + self.radius > p['y'] + p['gap']):
                    
                    # Precise circle collision
                    if (circle_rect_collision(self.x, self.y, self.radius, p['x'], 0, p['width'], p['y']) or
                        circle_rect_collision(self.x, self.y, self.radius, p['x'], p['y'] + p['gap'], p['width'], self.ground - (p['y'] + p['gap']))):
                        self.die()
                        return True
        return False

    def check_pass(self, pipes: list) -> bool:
        if not self.alive: return False
        
        for p in pipes:
            if p['x'] + p['width'] < self.x and not p.get(f'passed_{self.id}'):
                p[f'passed_{self.id}'] = True
                self.score += 1
                return True
        return False

    def die(self) -> None:
        self.alive = False
        # Simple fitness function: distance + score bonus
        self.fitness = self.time_alive + (self.score * 5.0)

    def draw(self, screen: pygame.Surface, alpha: int = 255) -> None:
        if not self.alive: return

        # Draw bird body
        color = (*self.color, alpha) if alpha < 255 else self.color
        if alpha < 255:
            s = pygame.Surface((int(self.radius*2), int(self.radius*2)), pygame.SRCALPHA)
            pygame.draw.circle(s, color, (self.radius, self.radius), self.radius)
            screen.blit(s, (self.x - self.radius, self.y - self.radius))
        else:
            pygame.draw.circle(screen, color, (int(self.x), int(self.y)), int(self.radius))
            pygame.draw.circle(screen, (0,0,0), (int(self.x), int(self.y)), int(self.radius), 2)

    def reset(self, genome: np.ndarray = None) -> None:
        if genome is not None:
            self.genome = genome
            self.brain = NeuralNetwork(self.cfg, genome)

        self.y = float(self.d_cfg['height'] // 2)
        self.vy = 0.0
        self.alive = True
        self.score = 0
        self.fitness = 0.0
        self.time_alive = 0.0