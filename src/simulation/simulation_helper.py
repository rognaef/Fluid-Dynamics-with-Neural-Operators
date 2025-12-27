import os
import numpy as np
from simulation import lattice_boltzmann_simulation

def generate_dataset(total_steps:int = 50000,
                     sample_every:int = 1) -> tuple:
    os.makedirs("data/train", exist_ok=True)
    os.makedirs("data/test", exist_ok=True)

    frames = []
    state = lattice_boltzmann_simulation.init_lbm_small(lattice_boltzmann_simulation.height, lattice_boltzmann_simulation.width)
    for step in range(total_steps):
        lattice_boltzmann_simulation.stream(state)
        lattice_boltzmann_simulation.collide(state)
        if (step % sample_every) == 0:
            frames.append(lattice_boltzmann_simulation.curl(state['ux'], state['uy']))
    frames = np.stack(frames)  # (T, H, W)
    print("Generated frames:", frames.shape)

    inputs = frames[:-1]; targets = frames[1:]
    split = int(0.70 * len(inputs))
    train_x = inputs[:split]; train_y = targets[:split]
    test_x = inputs[split:]; test_y = targets[split:]
    mean = train_x.mean(); std = train_x.std()
    train_x = (train_x - mean) / (std + 1e-8)
    train_y = (train_y - mean) / (std + 1e-8)
    test_x = (test_x - mean) / (std + 1e-8)
    test_y = (test_y - mean) / (std + 1e-8)

    # Save training data
    np.savez(
        "data/train/dataset.npz",
        x=train_x,
        y=train_y,
        mean=mean,
        std=std
    )
    # Save test data
    np.savez(
        "data/test/dataset.npz",
        x=test_x,
        y=test_y
    )

    print("Datasets saved to disk.")

def get_barrier_mask() -> list[list[bool]]:
    lbm_state = lattice_boltzmann_simulation.init_lbm_small(lattice_boltzmann_simulation.height, lattice_boltzmann_simulation.width)
    lbm_curl_history = []

    # Burn-in
    for _ in range(500):
        lattice_boltzmann_simulation.stream(lbm_state)
        lattice_boltzmann_simulation.collide(lbm_state)
    
    return lbm_state["barrier"]