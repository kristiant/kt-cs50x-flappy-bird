"""
Pipe management for Flappy Bird.
"""
import pygame
import random
from typing import Dict, Any

class PipeManager:
    def __init__(self, config: Dict[str, Any]):
        self.cfg = config
        self.g_cfg = config['game']
        self.d_cfg = config['display']
        
        self.width = self.g_cfg['pipe_width']
        self.gap = self.g_cfg['pipe_gap']
        self.speed = self.g_cfg['pipe_speed']
        self.spawn_dist = self.g_cfg['pipe_spawn_distance']
        
        self.pipes = []
        self.last_x = self.d_cfg['width'] // 2
        
        self.min_y = 50
        self.max_y = self.d_cfg['height'] - 100 - self.gap - 50

    def reset(self):
        self.pipes = []
        self.last_x = self.d_cfg['width'] // 2

    def update(self, dt: float):
        # Move pipes
        for p in self.pipes:
            p['x'] -= self.speed

        # Remove old
        self.pipes = [p for p in self.pipes if p['x'] + self.width > -50]

        # Spawn new
        if not self.pipes or self.last_x - self.pipes[-1]['x'] >= self.spawn_dist:
            new_x = (self.pipes[-1]['x'] + self.spawn_dist) if self.pipes else self.d_cfg['width']
            self.spawn_pipe(new_x)

    def spawn_pipe(self, x):
        # Calculate valid range based on previous pipe
        if self.pipes:
            prev_y = self.pipes[-1]['y']
            max_change = 200 # Max pixels the gap can move up or down
            
            local_min = max(self.min_y, prev_y - max_change)
            local_max = min(self.max_y, prev_y + max_change)
            
            gap_y = random.uniform(local_min, local_max)
        else:
            gap_y = random.uniform(self.min_y, self.max_y)

        self.pipes.append({
            'x': x,
            'y': gap_y,
            'width': self.width,
            'gap': self.gap,
            'passed': False
        })
        self.last_x = x

    def get_pipes(self):
        return self.pipes

    def draw(self, screen: pygame.Surface):
        color = (0, 128, 0)
        outline = (0, 64, 0)
        
        for p in self.pipes:
            # Top pipe
            r1 = pygame.Rect(p['x'], 0, self.width, p['y'])
            pygame.draw.rect(screen, color, r1)
            pygame.draw.rect(screen, outline, r1, 3)
            
            # Bottom pipe
            bottom_y = p['y'] + self.gap
            r2 = pygame.Rect(p['x'], bottom_y, self.width, self.d_cfg['height'] - bottom_y - 100)
            pygame.draw.rect(screen, color, r2)
            pygame.draw.rect(screen, outline, r2, 3)