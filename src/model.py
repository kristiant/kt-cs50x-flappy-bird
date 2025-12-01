"""
Neural network for Flappy Bird.
"""
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any

class NeuralNetwork(nn.Module):
    def __init__(self, config: Dict[str, Any], genome: np.ndarray = None):
        super().__init__()
        self.cfg = config['network']
        
        self.l1 = nn.Linear(self.cfg['input_size'], self.cfg['hidden_size'])
        self.l2 = nn.Linear(self.cfg['hidden_size'], self.cfg['output_size'])
        self.act = nn.Tanh() # Activation
        
        if genome is not None:
            self.set_weights(genome)
        else:
            # Init weights
            nn.init.xavier_uniform_(self.l1.weight)
            nn.init.xavier_uniform_(self.l2.weight)

    def forward(self, x):
        x = self.act(self.l1(x))
        return self.l2(x)

    def predict(self, x: np.ndarray) -> float:
        with torch.no_grad():
            t = torch.FloatTensor(x)
            return self.forward(t).item()

    def should_flap(self, x: np.ndarray) -> bool:
        return self.predict(x) > 0.5

    def set_weights(self, genome: np.ndarray):
        with torch.no_grad():
            idx = 0
            
            # Layer 1
            w1_num = self.l1.weight.numel()
            self.l1.weight.data = torch.FloatTensor(genome[idx:idx+w1_num]).reshape(self.l1.weight.shape)
            idx += w1_num
            
            b1_num = self.l1.bias.numel()
            self.l1.bias.data = torch.FloatTensor(genome[idx:idx+b1_num])
            idx += b1_num
            
            # Layer 2
            w2_num = self.l2.weight.numel()
            self.l2.weight.data = torch.FloatTensor(genome[idx:idx+w2_num]).reshape(self.l2.weight.shape)
            idx += w2_num
            
            b2_num = self.l2.bias.numel()
            self.l2.bias.data = torch.FloatTensor(genome[idx:idx+b2_num])

def create_random_genome(config: Dict[str, Any]) -> np.ndarray:
    cfg = config['network']
    size = (cfg['input_size'] * cfg['hidden_size'] + 
            cfg['hidden_size'] + 
            cfg['hidden_size'] * cfg['output_size'] + 
            cfg['output_size'])
    return np.random.normal(0, 1, size).astype(np.float32)
