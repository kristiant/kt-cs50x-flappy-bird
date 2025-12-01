# Genetically Evolved Flappy Bird

#### Video Demo: https://youtu.be/2LydfAGDUkI

#### Description:

A Flappy Bird game where AI agents learn to play using a genetic algorithm - evolving neural network weights through a genetic algorithm rather than traditional gradient-based learning.

## What is Neuroevolution?

Unlike traditional machine learning that uses gradient descent to optimize neural networks, neuroevolution treats the network weights as a genome that evolves over generations:

- **Gradient Descent**: Calculates precise weight adjustments using calculus and error backpropagation
- **Neuroevolution**: Uses biological-inspired operations (selection, crossover, mutation) to evolve successful weight combinations

This approach works well for reinforcement learning tasks where you can't easily define gradients, like game playing.

## Features

- Population of 100 birds, each with its own neural network
- Fast-forward training simulation
- Save and replay the best performing models
- Fully configurable via YAML
- Simple, clean codebase for educational purposes

## Quick Start

```bash
# Setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run full training
python -m src.experiment

# Play manually (for testing)
python -m src.game

# Replay trained model
python -m src.replay data/runs/[timestamp]/best_genome.npy
```

## CLI Usage

### Training (src.experiment)

```bash
# Full training with default settings
python -m src.experiment

# Custom config file
python -m src.experiment --config my_config.yaml
```

### Replay (src.replay)

```bash
# Replay specific genome file
python -m src.replay data/runs/[timestamp]/best_genome.npy
```

### Manual Play (src.game)

```bash
# Play manually (for testing game mechanics)
python -m src.game
```

## How It Works

Each bird has a neural network with:

- **4 inputs**: horizontal distance to pipe, vertical distance to gap, bird height, bird velocity
- **6 hidden neurons** with Tanh activation
- **1 output**: flap decision (value > 0.5)

The genetic algorithm evolves these networks by:

1. **Selection**: Tournament selection picks the best performers
2. **Crossover**: Mixes weights from two parents
3. **Mutation**: Adds random noise to weights to explore new behaviors
4. **Elitism**: Carries over the absolute best birds to the next generation unchanged

## Architecture

- `src/game.py` - Main game loop and rendering
- `src/bird.py` - Bird physics and collision
- `src/pipes.py` - Pipe generation and movement
- `src/model.py` - Neural network implementation (PyTorch)
- `src/ga.py` - Genetic algorithm operations (DEAP)
- `src/experiment.py` - Training loop
- `src/replay.py` - Model replay system
- `src/sensors.py` - Input preprocessing
- `src/utils.py` - Utility functions

## Controls

- **ESC**: Quit
- **SPACE**: Flap (Manual Mode)

## Configuration

Edit `config.yaml` to customize:

- Population size and generations
- Neural network architecture (hidden size)
- Mutation rates and selection pressure
- Game physics parameters
