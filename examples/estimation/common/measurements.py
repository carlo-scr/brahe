"""
Measurement simulation utilities for orbit estimation experiments.
"""

import numpy as np
import brahe as bh
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class TruthData:
    """Container for truth trajectory and simulated measurements."""
    epoch0: bh.Epoch
    x0_true: np.ndarray
    epochs: List[bh.Epoch]
    states_true: np.ndarray      # (n, 6) true states at each epoch
    measurements: np.ndarray      # (n, 6) noisy measurements
    measurement_noise: np.ndarray # (n, 6) actual noise added


def generate_truth_and_measurements(
    epoch0: bh.Epoch,
    x0_true: np.ndarray,
    duration: float,
    dt: float = 60.0,
    pos_noise_std: float = 0.0,
    vel_noise_std: float = 0.0,
    force_model: "bh.ForceModelConfig" = None,
    seed: Optional[int] = None,
) -> TruthData:
    """
    Generate truth trajectory and simulated measurements.
    
    Args:
        epoch0: Initial epoch
        x0_true: True initial state (6,) [x, y, z, vx, vy, vz] in ECI
        duration: Propagation duration in seconds
        dt: Measurement interval in seconds
        pos_noise_std: Position noise standard deviation (m), 1-sigma per axis
        vel_noise_std: Velocity noise standard deviation (m/s), 1-sigma per axis
        force_model: Force model config (default: two-body)
        seed: Random seed for reproducibility
        
    Returns:
        TruthData containing truth trajectory and measurements
    """
    if force_model is None:
        force_model = bh.ForceModelConfig.two_body()
    
    if seed is not None:
        np.random.seed(seed)
    
    # Create truth propagator
    prop = bh.NumericalOrbitPropagator(
        epoch0, x0_true,
        bh.NumericalPropagationConfig.default(),
        force_model,
        None,
    )
    
    # Generate measurement epochs
    n_obs = int(duration / dt) + 1
    epochs = [epoch0 + i * dt for i in range(n_obs)]
    
    # Propagate and collect truth states
    states_true = []
    for t in epochs:
        prop.propagate_to(t)
        states_true.append(prop.current_state().copy())
    
    states_true = np.array(states_true)
    
    # Generate measurement noise
    noise = np.zeros_like(states_true)
    if pos_noise_std > 0:
        noise[:, :3] = np.random.normal(0, pos_noise_std, (n_obs, 3))
    if vel_noise_std > 0:
        noise[:, 3:] = np.random.normal(0, vel_noise_std, (n_obs, 3))
    
    measurements = states_true + noise
    
    return TruthData(
        epoch0=epoch0,
        x0_true=x0_true,
        epochs=epochs,
        states_true=states_true,
        measurements=measurements,
        measurement_noise=noise,
    )


def generate_perturbed_initial_guess(
    x0_true: np.ndarray,
    pos_error: float = 1000.0,
    vel_error: float = 1.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a perturbed initial state guess for estimation.
    
    Args:
        x0_true: True initial state (6,)
        pos_error: Position perturbation magnitude (m)
        vel_error: Velocity perturbation magnitude (m/s)
        seed: Random seed for reproducibility
        
    Returns:
        Perturbed initial state guess (6,)
    """
    if seed is not None:
        np.random.seed(seed)
    
    perturbation = np.concatenate([
        np.random.randn(3) * pos_error / np.sqrt(3),  # Distribute error across axes
        np.random.randn(3) * vel_error / np.sqrt(3),
    ])
    
    return x0_true + perturbation


def compute_estimation_errors(
    truth: TruthData,
    estimated_states: List[np.ndarray],
    estimated_epochs: List[bh.Epoch],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute position and velocity errors over time.
    
    Args:
        truth: TruthData object
        estimated_states: List of estimated states
        estimated_epochs: List of estimation epochs
        
    Returns:
        Tuple of (position_errors, velocity_errors) in meters and m/s
    """
    pos_errors = []
    vel_errors = []
    
    for x_est, t_est in zip(estimated_states, estimated_epochs):
        # Find corresponding truth (simple nearest epoch matching)
        idx = min(range(len(truth.epochs)), 
                  key=lambda i: abs(float(truth.epochs[i] - t_est)))
        
        x_true = truth.states_true[idx]
        
        pos_errors.append(np.linalg.norm(x_est[:3] - x_true[:3]))
        vel_errors.append(np.linalg.norm(x_est[3:] - x_true[3:]))
    
    return np.array(pos_errors), np.array(vel_errors)
