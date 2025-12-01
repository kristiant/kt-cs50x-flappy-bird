"""
Utilities.
"""
import yaml
import numpy as np
from typing import Dict, Any

def load_config(path: str) -> Dict[str, Any]:
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def save_genome(genome: np.ndarray, path: str):
    np.save(path, genome)

def load_genome(path: str) -> np.ndarray:
    return np.load(path)

def circle_rect_collision(cx, cy, cr, rx, ry, rw, rh):
    closest_x = max(rx, min(cx, rx + rw))
    closest_y = max(ry, min(cy, ry + rh))
    
    dx = cx - closest_x
    dy = cy - closest_y
    
    return (dx * dx + dy * dy) < (cr * cr)