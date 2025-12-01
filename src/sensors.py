"""
Sensor processing for Flappy Bird.
"""
import numpy as np
from typing import List, Dict, Any

class SensorProcessor:
    def __init__(self, config: Dict[str, Any]):
        self.cfg = config
        self.d_cfg = config['display']
        self.h = self.d_cfg['height']

    def get_bird_inputs(self, x, y, vy, pipes):
        # Find next pipe
        next_pipe = None
        min_dist = float('inf')
        
        for p in pipes:
            dist = (p['x'] + p['width']) - x
            if dist > 0 and dist < min_dist:
                min_dist = dist
                next_pipe = p
        
        if next_pipe:
            # Normalize inputs
            dx = min_dist / self.d_cfg['width']
            gap_y = next_pipe['y'] + next_pipe['gap'] / 2
            dy = (gap_y - y) / self.h
            norm_y = y / self.h
            norm_vy = vy / 20.0 # Approx max velocity
            
            return np.array([dx, dy, norm_y, norm_vy], dtype=np.float32)
        
        # No pipe visible
        return np.array([1.0, 0.0, y/self.h, vy/20.0], dtype=np.float32)