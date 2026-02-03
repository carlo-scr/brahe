# /// script
# dependencies = ["brahe", "numpy", "matplotlib"]
# ///
"""
Step 5: Estimation with Interchangeable Dynamics Models

This script demonstrates:
- Using different dynamics models for truth simulation vs estimation
- How dynamics model mismatch affects estimation performance
- The interchangeability of ForceModelConfig in the estimation framework
- Comparison of BLS, EKF, and UKF estimators with different dynamics

Key insight: The dynamics model can be swapped independently for:
1. Truth trajectory generation
2. State estimation (BLS, EKF, UKF)
This allows studying the effect of model mismatch on estimation accuracy.
"""

import numpy as np
import matplotlib.pyplot as plt
import brahe as bh
from typing import List

# Add common utilities to path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from common.measurements import TruthData
from dataclasses import dataclass

# Initialize Brahe
bh.initialize_eop()
bh.initialize_sw()  # Needed for NRLMSISE-00 drag model

print("=" * 70)
print("INTERCHANGEABLE DYNAMICS MODELS DEMONSTRATION")
print("BLS, EKF, and UKF with Different Dynamics Models")
print("=" * 70)


# =============================================================================
# Estimation Result Container
# =============================================================================

@dataclass
class EstimationResult:
    """Container for estimation results."""
    x: np.ndarray           # Final state estimate
    P: np.ndarray           # Final covariance
    x_history: List[np.ndarray]  # State history
    iterations: int         # Number of iterations (BLS) or measurements processed

# =============================================================================
# Define Available Dynamics Models
# =============================================================================

def get_dynamics_models() -> dict:
    """
    Return a dictionary of available dynamics models.
    
    Each model can be used independently for truth simulation or estimation.
    This demonstrates the interchangeability of the dynamics.
    """
    return {
        # Simplest model - pure two-body (Keplerian)
        "two_body": bh.ForceModelConfig.two_body(),
        
        # J2 only - accounts for Earth's oblateness
        "j2_only": bh.ForceModelConfig(
            gravity=bh.GravityConfiguration.spherical_harmonic(degree=2, order=0),
        ),
        
        # Full gravity field (20x20)
        "gravity_20x20": bh.ForceModelConfig(
            gravity=bh.GravityConfiguration.spherical_harmonic(degree=20, order=20),
        ),
        
        # LEO default with full perturbations (gravity + drag + SRP + third-body)
        "leo_full": bh.ForceModelConfig.leo_default(),
        
        # Custom: gravity + drag only (no SRP)
        "gravity_drag": bh.ForceModelConfig(
            gravity=bh.GravityConfiguration.spherical_harmonic(degree=20, order=20),
            drag=bh.DragConfiguration(
                model=bh.AtmosphericModel.HARRIS_PRIESTER,
                area=bh.ParameterSource.parameter_index(1),  # drag_area
                cd=bh.ParameterSource.parameter_index(2),    # Cd
            ),
            mass=bh.ParameterSource.parameter_index(0),  # mass
        ),
        
        # Custom: gravity + third-body (Sun/Moon) only
        "gravity_thirdbody": bh.ForceModelConfig(
            gravity=bh.GravityConfiguration.spherical_harmonic(degree=20, order=20),
            third_body=bh.ThirdBodyConfiguration(
                ephemeris_source=bh.EphemerisSource.LowPrecision,
                bodies=[bh.ThirdBody.SUN, bh.ThirdBody.MOON],
            ),
        ),
    }


# =============================================================================
# Measurement Simulation Function
# =============================================================================

def generate_truth_and_measurements(
    epoch0: bh.Epoch,
    x0_true: np.ndarray,
    duration: float,
    dt: float = 60.0,
    pos_noise_std: float = 0.0,
    vel_noise_std: float = 0.0,
    force_model: "bh.ForceModelConfig" = None,
    params: np.ndarray = None,
    seed: int = None,
) -> TruthData:
    """
    Generate truth trajectory and simulated measurements with configurable dynamics.
    
    Args:
        epoch0: Initial epoch
        x0_true: True initial state (6,) [x, y, z, vx, vy, vz] in ECI
        duration: Propagation duration in seconds
        dt: Measurement interval in seconds
        pos_noise_std: Position noise standard deviation (m), 1-sigma per axis
        vel_noise_std: Velocity noise standard deviation (m/s), 1-sigma per axis
        force_model: Force model config - THIS IS INTERCHANGEABLE
        params: Spacecraft parameters [mass, drag_area, Cd, srp_area, Cr]
        seed: Random seed for reproducibility
        
    Returns:
        TruthData containing truth trajectory and measurements
    """
    if force_model is None:
        force_model = bh.ForceModelConfig.two_body()
    
    if seed is not None:
        np.random.seed(seed)
    
    # Create truth propagator with specified dynamics model
    prop = bh.NumericalOrbitPropagator(
        epoch0, x0_true,
        bh.NumericalPropagationConfig.default(),
        force_model,  # <-- Dynamics model is injected here
        params,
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


# =============================================================================
# Batch Least Squares with Configurable Dynamics
# =============================================================================

def batch_least_squares_estimate(
    x0_guess: np.ndarray,
    epochs: list,
    measurements: np.ndarray,
    epoch0: bh.Epoch,
    force_model: "bh.ForceModelConfig" = None,
    params: np.ndarray = None,
    max_iter: int = 10,
    tol: float = 1e-6,
) -> EstimationResult:
    """
    Batch least-squares orbit determination with configurable dynamics.
    
    Args:
        x0_guess: Initial state guess (6,)
        epochs: List of measurement epochs
        measurements: Array of ECI state measurements (n, 6)
        epoch0: Reference epoch for initial state
        force_model: Force model config - THIS IS INTERCHANGEABLE
        params: Spacecraft parameters for force model
        max_iter: Maximum iterations
        tol: Convergence tolerance
        
    Returns:
        EstimationResult with final state, covariance, and iteration history
    """
    if force_model is None:
        force_model = bh.ForceModelConfig.two_body()
    
    x0 = x0_guess.copy()
    x_history = [x0.copy()]
    
    W = np.eye(6)  # Measurement weight matrix
    
    for iteration in range(max_iter):
        # Create propagator with INTERCHANGEABLE dynamics model
        prop = bh.NumericalOrbitPropagator(
            epoch0, x0,
            bh.NumericalPropagationConfig.default().with_stm(),
            force_model,  # <-- Dynamics model is injected here
            params,
        )
        
        # Accumulate normal equations
        HTH = np.zeros((6, 6))
        HTy = np.zeros(6)
        
        for t, y_obs in zip(epochs, measurements):
            prop.propagate_to(t)
            y_pred = prop.current_state()
            residual = y_obs - y_pred
            
            H = prop.stm()  # State transition matrix as observation sensitivity
            
            HTH += H.T @ W @ H
            HTy += H.T @ W @ residual
        
        # Solve normal equations
        dx = np.linalg.solve(HTH, HTy)
        x0 = x0 + dx
        x_history.append(x0.copy())
        
        if np.linalg.norm(dx) < tol:
            break
    
    P = np.linalg.inv(HTH)
    
    return EstimationResult(
        x=x0,
        P=P,
        x_history=x_history,
        iterations=iteration + 1,
    )


# =============================================================================
# Extended Kalman Filter with Configurable Dynamics
# =============================================================================

def ekf_estimate(
    x0_guess: np.ndarray,
    P0: np.ndarray,
    epochs: list,
    measurements: np.ndarray,
    epoch0: bh.Epoch,
    R: np.ndarray,
    Q_per_sec: np.ndarray,
    force_model: "bh.ForceModelConfig" = None,
    params: np.ndarray = None,
) -> EstimationResult:
    """
    Extended Kalman Filter for orbit estimation with configurable dynamics.
    
    Args:
        x0_guess: Initial state estimate (6,)
        P0: Initial covariance (6, 6)
        epochs: List of measurement epochs
        measurements: Array of measurements (n, 6)
        epoch0: Initial epoch
        R: Measurement noise covariance (6, 6)
        Q_per_sec: Process noise intensity per second (6, 6)
        force_model: Force model config - THIS IS INTERCHANGEABLE
        params: Spacecraft parameters
        
    Returns:
        EstimationResult with state/covariance history
    """
    if force_model is None:
        force_model = bh.ForceModelConfig.two_body()
    
    x = x0_guess.copy()
    P = P0.copy()
    
    x_history = [x.copy()]
    t_prev = epoch0
    
    for t, y in zip(epochs, measurements):
        dt = float(t - t_prev)
        
        # --- Predict step ---
        if dt > 1e-6:  # Only propagate if meaningful time step
            prop = bh.NumericalOrbitPropagator(
                t_prev, x,
                bh.NumericalPropagationConfig.default().with_stm(),
                force_model,  # <-- INTERCHANGEABLE dynamics model
                params,
            )
            prop.propagate_to(t)
            
            x = prop.current_state()
            Phi = prop.stm()
            
            # Propagate covariance
            Q = Q_per_sec * dt
            P = Phi @ P @ Phi.T + Q
        
        # --- Update step ---
        y_pred = x  # Full state observation
        innovation = y - y_pred
        
        H = np.eye(6)  # Observation matrix
        S = H @ P @ H.T + R  # Innovation covariance
        K = P @ H.T @ np.linalg.inv(S)  # Kalman gain
        
        # State update
        x = x + K @ innovation
        
        # Covariance update (Joseph form for stability)
        I_KH = np.eye(6) - K @ H
        P = I_KH @ P @ I_KH.T + K @ R @ K.T
        
        # Store history
        x_history.append(x.copy())
        t_prev = t
    
    return EstimationResult(
        x=x,
        P=P,
        x_history=x_history,
        iterations=len(epochs),
    )


# =============================================================================
# Unscented Kalman Filter with Configurable Dynamics
# =============================================================================

def _sigma_points(x: np.ndarray, P: np.ndarray, alpha: float, beta: float, kappa: float):
    """Generate sigma points and weights for UKF."""
    n = len(x)
    lambda_ = alpha**2 * (n + kappa) - n
    
    # Compute matrix square root
    try:
        sqrt_P = np.linalg.cholesky((n + lambda_) * P)
    except np.linalg.LinAlgError:
        # If Cholesky fails, use eigendecomposition
        eigvals, eigvecs = np.linalg.eigh((n + lambda_) * P)
        eigvals = np.maximum(eigvals, 1e-10)  # Ensure positive
        sqrt_P = eigvecs @ np.diag(np.sqrt(eigvals))
    
    # Sigma points: 2n + 1 points
    sigmas = np.zeros((2*n + 1, n))
    sigmas[0] = x
    for i in range(n):
        sigmas[i + 1] = x + sqrt_P[:, i]
        sigmas[n + i + 1] = x - sqrt_P[:, i]
    
    # Weights
    Wm = np.full(2*n + 1, 1 / (2 * (n + lambda_)))
    Wc = Wm.copy()
    Wm[0] = lambda_ / (n + lambda_)
    Wc[0] = lambda_ / (n + lambda_) + (1 - alpha**2 + beta)
    
    return sigmas, Wm, Wc


def ukf_estimate(
    x0_guess: np.ndarray,
    P0: np.ndarray,
    epochs: list,
    measurements: np.ndarray,
    epoch0: bh.Epoch,
    R: np.ndarray,
    Q_per_sec: np.ndarray,
    force_model: "bh.ForceModelConfig" = None,
    params: np.ndarray = None,
    alpha: float = 1e-3,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> EstimationResult:
    """
    Unscented Kalman Filter for orbit estimation with configurable dynamics.
    
    Args:
        x0_guess: Initial state estimate (6,)
        P0: Initial covariance (6, 6)
        epochs: List of measurement epochs
        measurements: Array of measurements (n, 6)
        epoch0: Initial epoch
        R: Measurement noise covariance (6, 6)
        Q_per_sec: Process noise intensity per second (6, 6)
        force_model: Force model config - THIS IS INTERCHANGEABLE
        params: Spacecraft parameters
        alpha, beta, kappa: UKF tuning parameters
        
    Returns:
        EstimationResult with state/covariance history
    """
    if force_model is None:
        force_model = bh.ForceModelConfig.two_body()
    
    n = len(x0_guess)
    x = x0_guess.copy()
    P = P0.copy()
    
    x_history = [x.copy()]
    t_prev = epoch0
    
    for t, y in zip(epochs, measurements):
        dt = float(t - t_prev)
        
        # --- Predict step ---
        if dt > 1e-6:  # Only propagate if meaningful time step
            # Generate sigma points
            sigmas, Wm, Wc = _sigma_points(x, P, alpha, beta, kappa)
            
            # Propagate each sigma point through INTERCHANGEABLE dynamics
            sigmas_pred = np.zeros_like(sigmas)
            for i, sigma in enumerate(sigmas):
                prop = bh.NumericalOrbitPropagator(
                    t_prev, sigma,
                    bh.NumericalPropagationConfig.default(),
                    force_model,  # <-- INTERCHANGEABLE dynamics model
                    params,
                )
                prop.propagate_to(t)
                sigmas_pred[i] = prop.current_state()
            
            # Recover predicted mean and covariance
            x = np.sum(Wm[:, None] * sigmas_pred, axis=0)
            P = np.zeros((n, n))
            for i in range(2*n + 1):
                diff = sigmas_pred[i] - x
                P += Wc[i] * np.outer(diff, diff)
            P += Q_per_sec * dt
        
        # --- Update step ---
        # Generate new sigma points for measurement update
        sigmas, Wm, Wc = _sigma_points(x, P, alpha, beta, kappa)
        
        # Transform sigma points through measurement model (identity for full state)
        sigmas_y = sigmas  # h(x) = x for full state observation
        
        # Predicted measurement mean
        y_pred = np.sum(Wm[:, None] * sigmas_y, axis=0)
        
        # Innovation covariance
        Pyy = R.copy()
        for i in range(2*n + 1):
            diff = sigmas_y[i] - y_pred
            Pyy += Wc[i] * np.outer(diff, diff)
        
        # Cross-covariance
        Pxy = np.zeros((n, n))
        for i in range(2*n + 1):
            diff_x = sigmas[i] - x
            diff_y = sigmas_y[i] - y_pred
            Pxy += Wc[i] * np.outer(diff_x, diff_y)
        
        # Kalman gain
        K = Pxy @ np.linalg.inv(Pyy)
        
        # Update
        innovation = y - y_pred
        x = x + K @ innovation
        P = P - K @ Pyy @ K.T
        
        # Store history
        x_history.append(x.copy())
        t_prev = t
    
    return EstimationResult(
        x=x,
        P=P,
        x_history=x_history,
        iterations=len(epochs),
    )


# =============================================================================
# Scenario Setup
# =============================================================================

# Initial conditions
epoch0 = bh.Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, bh.TimeSystem.UTC)

# LEO orbit: 500 km altitude, 45° inclination
oe_true = np.array([
    bh.R_EARTH + 500e3,  # a: semi-major axis (m)
    0.01,                # e: eccentricity
    45.0,                # i: inclination (deg)
    15.0,                # Ω: RAAN (deg)
    30.0,                # ω: argument of perigee (deg)
    0.0,                 # M: mean anomaly (deg)
])

x0_true = bh.state_koe_to_eci(oe_true, bh.AngleFormat.DEGREES)
orbital_period = bh.orbital_period(oe_true[0])

# Spacecraft parameters: [mass, drag_area, Cd, srp_area, Cr]
spacecraft_params = np.array([500.0, 2.0, 2.2, 2.0, 1.3])

print(f"\nInitial Epoch: {epoch0}")
print(f"Orbital Period: {orbital_period/60:.2f} minutes")
print(f"\nTrue Initial State (ECI):")
print(f"  Position: [{x0_true[0]/1e3:.3f}, {x0_true[1]/1e3:.3f}, {x0_true[2]/1e3:.3f}] km")
print(f"  Velocity: [{x0_true[3]:.3f}, {x0_true[4]:.3f}, {x0_true[5]:.3f}] m/s")

# =============================================================================
# Experiment: Effect of Dynamics Model Mismatch
# =============================================================================

print(f"\n{'='*70}")
print("EXPERIMENT: DYNAMICS MODEL MISMATCH WITH BLS, EKF, AND UKF")
print(f"{'='*70}")
print("""
This experiment demonstrates how the dynamics model can be independently
configured for truth simulation and estimation across different estimators.

Setup:
- Truth is generated using high-fidelity LEO model (gravity + drag + SRP)
- Estimation uses various simplified models
- Measurements: 10m position noise, 1cm/s velocity noise
- Estimators: Batch Least Squares, Extended Kalman Filter, Unscented Kalman Filter

We expect estimation error to increase when the estimator's dynamics
model differs from the truth model.
""")

# Available dynamics models
dynamics_models = get_dynamics_models()

# Generate truth trajectory with high-fidelity model
TRUTH_MODEL = "leo_full"
print(f"Truth model: {TRUTH_MODEL}")
print(f"Duration: {orbital_period/60:.1f} minutes (1 orbit)")
print(f"Measurement interval: 60 seconds")

truth = generate_truth_and_measurements(
    epoch0, x0_true,
    duration=orbital_period,
    dt=60.0,
    pos_noise_std=10.0,  # 10m position noise
    vel_noise_std=0.01,  # 1 cm/s velocity noise
    force_model=dynamics_models[TRUTH_MODEL],
    params=spacecraft_params,
    seed=42,
)

# Create perturbed initial guess
np.random.seed(123)
x0_guess = x0_true + np.concatenate([
    np.random.randn(3) * 1000.0 / np.sqrt(3),  # 1 km position error
    np.random.randn(3) * 1.0 / np.sqrt(3),     # 1 m/s velocity error
])

initial_pos_error = np.linalg.norm(x0_guess[:3] - x0_true[:3])
initial_vel_error = np.linalg.norm(x0_guess[3:] - x0_true[3:])
print(f"\nInitial guess errors:")
print(f"  Position: {initial_pos_error:.1f} m")
print(f"  Velocity: {initial_vel_error:.3f} m/s")

# Filter tuning parameters
P0 = np.diag([1000**2, 1000**2, 1000**2, 1**2, 1**2, 1**2])  # Initial covariance
R = np.diag([10**2, 10**2, 10**2, 0.01**2, 0.01**2, 0.01**2])  # Measurement noise
Q_per_sec = np.diag([1e-6]*3 + [1e-10]*3)  # Process noise

# Test estimation with different dynamics models
ESTIMATION_MODELS = ["two_body", "j2_only", "gravity_20x20", "leo_full"]
ESTIMATORS = ["BLS", "EKF", "UKF"]

results = {est: {} for est in ESTIMATORS}

print(f"\n{'='*70}")
print("Running estimations...")
print(f"{'='*70}")

for model_name in ESTIMATION_MODELS:
    force_model = dynamics_models[model_name]
    
    # Need params for models that use drag
    params = spacecraft_params if "drag" in model_name or model_name == "leo_full" else None
    
    print(f"\nDynamics model: {model_name}")
    
    # --- Batch Least Squares ---
    # BLS estimates initial state (epoch0)
    bls_result = batch_least_squares_estimate(
        x0_guess, truth.epochs, truth.measurements, epoch0,
        force_model=force_model,
        params=params,
        max_iter=15,
        tol=1e-8,
    )
    results["BLS"][model_name] = {
        "result": bls_result,
        "pos_error": np.linalg.norm(bls_result.x[:3] - x0_true[:3]),
        "vel_error": np.linalg.norm(bls_result.x[3:] - x0_true[3:]),
    }
    print(f"  BLS: pos_err = {results['BLS'][model_name]['pos_error']:.3f} m")
    
    # --- Extended Kalman Filter ---
    # EKF estimates state at final measurement epoch
    ekf_result = ekf_estimate(
        x0_guess, P0, truth.epochs, truth.measurements, epoch0,
        R=R, Q_per_sec=Q_per_sec,
        force_model=force_model,
        params=params,
    )
    # Compare to truth at final epoch
    final_true_state = truth.states_true[-1]
    results["EKF"][model_name] = {
        "result": ekf_result,
        "pos_error": np.linalg.norm(ekf_result.x[:3] - final_true_state[:3]),
        "vel_error": np.linalg.norm(ekf_result.x[3:] - final_true_state[3:]),
    }
    print(f"  EKF: pos_err = {results['EKF'][model_name]['pos_error']:.3f} m")
    
    # --- Unscented Kalman Filter ---
    # UKF estimates state at final measurement epoch
    ukf_result = ukf_estimate(
        x0_guess, P0, truth.epochs, truth.measurements, epoch0,
        R=R, Q_per_sec=Q_per_sec,
        force_model=force_model,
        params=params,
    )
    results["UKF"][model_name] = {
        "result": ukf_result,
        "pos_error": np.linalg.norm(ukf_result.x[:3] - final_true_state[:3]),
        "vel_error": np.linalg.norm(ukf_result.x[3:] - final_true_state[3:]),
    }
    print(f"  UKF: pos_err = {results['UKF'][model_name]['pos_error']:.3f} m")

# =============================================================================
# Results Summary Table
# =============================================================================

print(f"\n{'='*70}")
print("RESULTS SUMMARY: POSITION ERROR (m)")
print(f"{'='*70}")
print(f"{'Dynamics Model':<18}", end="")
for est in ESTIMATORS:
    print(f"{est:>12}", end="")
print()
print("-" * 54)

for model_name in ESTIMATION_MODELS:
    print(f"{model_name:<18}", end="")
    for est in ESTIMATORS:
        print(f"{results[est][model_name]['pos_error']:>12.3f}", end="")
    print()

print(f"\n{'='*70}")
print("RESULTS SUMMARY: VELOCITY ERROR (m/s)")
print(f"{'='*70}")
print(f"{'Dynamics Model':<18}", end="")
for est in ESTIMATORS:
    print(f"{est:>12}", end="")
print()
print("-" * 54)

for model_name in ESTIMATION_MODELS:
    print(f"{model_name:<18}", end="")
    for est in ESTIMATORS:
        print(f"{results[est][model_name]['vel_error']:>12.6f}", end="")
    print()

# =============================================================================
# Visualize Results
# =============================================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Position error comparison by estimator
ax = axes[0, 0]
x_pos = np.arange(len(ESTIMATION_MODELS))
width = 0.25
colors = {'BLS': 'steelblue', 'EKF': 'darkorange', 'UKF': 'green'}

for i, est in enumerate(ESTIMATORS):
    pos_errors = [results[est][m]["pos_error"] for m in ESTIMATION_MODELS]
    bars = ax.bar(x_pos + i*width, pos_errors, width, label=est, color=colors[est], edgecolor='black')

ax.set_ylabel("Position Error (m)")
ax.set_title("Final Position Error: Estimator × Dynamics Model")
ax.set_xticks(x_pos + width)
ax.set_xticklabels(ESTIMATION_MODELS, rotation=45, ha='right')
ax.axhline(y=10.0, color='red', linestyle='--', alpha=0.7, label='Meas. noise (10m)')
ax.legend()
ax.set_yscale('log')
ax.grid(True, alpha=0.3, axis='y')

# Plot 2: Velocity error comparison by estimator
ax = axes[0, 1]
for i, est in enumerate(ESTIMATORS):
    vel_errors = [results[est][m]["vel_error"] for m in ESTIMATION_MODELS]
    bars = ax.bar(x_pos + i*width, vel_errors, width, label=est, color=colors[est], edgecolor='black')

ax.set_ylabel("Velocity Error (m/s)")
ax.set_title("Final Velocity Error: Estimator × Dynamics Model")
ax.set_xticks(x_pos + width)
ax.set_xticklabels(ESTIMATION_MODELS, rotation=45, ha='right')
ax.axhline(y=0.01, color='red', linestyle='--', alpha=0.7, label='Meas. noise (1 cm/s)')
ax.legend()
ax.set_yscale('log')
ax.grid(True, alpha=0.3, axis='y')

# Plot 3: BLS tracking error over measurement arc (leo_full dynamics)
ax = axes[1, 0]
model_to_show = "leo_full"
force_model = dynamics_models[model_to_show]
params = spacecraft_params if "drag" in model_to_show or model_to_show == "leo_full" else None

# BLS: Propagate final estimate forward and compare to truth at each epoch
bls_result = results["BLS"][model_to_show]["result"]
x0_bls_final = bls_result.x
prop_bls = bh.NumericalOrbitPropagator(
    epoch0, x0_bls_final,
    bh.NumericalPropagationConfig.default(),
    force_model,
    params,
)
bls_tracking_err = []
for i, t in enumerate(truth.epochs):
    prop_bls.propagate_to(t)
    x_bls = prop_bls.current_state()
    err = np.linalg.norm(x_bls[:3] - truth.states_true[i][:3])
    bls_tracking_err.append(err)

# Plot BLS tracking error
epoch_indices = list(range(len(bls_tracking_err)))
ax.semilogy(epoch_indices, bls_tracking_err, 'o-', color=colors['BLS'], 
            label='BLS estimate', markersize=4, linewidth=1.5, alpha=0.8)

# Show measurement noise floor
ax.axhline(y=10.0, color='red', linestyle='--', alpha=0.5, linewidth=1.5, label='Measurement noise (10m)')

ax.set_xlabel("Measurement Index")
ax.set_ylabel("Position Tracking Error (m)")
ax.set_title(f"BLS Tracking Error (dynamics: {model_to_show})")
ax.legend(loc='best', fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_ylim([1, 1e4])

# Plot 4: Truth trajectory and measurement points
ax = axes[1, 1]
ax.plot(truth.states_true[:, 0]/1e3, truth.states_true[:, 1]/1e3, 
        'b-', lw=2, label='Truth trajectory')
ax.scatter(truth.measurements[:, 0]/1e3, truth.measurements[:, 1]/1e3, 
           c='red', s=15, alpha=0.6, label='Measurements (10m noise)')
ax.scatter([truth.states_true[0, 0]/1e3], [truth.states_true[0, 1]/1e3], 
           c='green', s=100, marker='*', zorder=5, label='Initial position')
ax.set_xlabel("X (km)")
ax.set_ylabel("Y (km)")
ax.set_title("Orbit Ground Track (ECI X-Y Plane)")
ax.legend()
ax.axis('equal')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(Path(__file__).parent / "output_05_dynamics_mismatch.png", dpi=150)
print(f"\nFigure saved to: output_05_dynamics_mismatch.png")

# =============================================================================
# Analysis Summary
# =============================================================================

print(f"\n{'='*70}")
print("ANALYSIS SUMMARY")
print(f"{'='*70}")

# Find best performing combinations
best_overall = None
best_error = float('inf')
for est in ESTIMATORS:
    for model in ESTIMATION_MODELS:
        err = results[est][model]["pos_error"]
        if err < best_error:
            best_error = err
            best_overall = (est, model)

print(f"""
Key Observations:

1. DYNAMICS MODEL INTERCHANGEABILITY:
   - The ForceModelConfig can be swapped independently for all three estimators
   - BLS, EKF, and UKF all use the same `force_model` parameter interface
   - This enables systematic study of model mismatch effects

2. ESTIMATOR COMPARISON:
   - BLS: Batch method, refines initial state using all measurements at once
   - EKF: Sequential, linearizes about current estimate (uses STM)
   - UKF: Sequential, captures nonlinearity via sigma point propagation

3. BEST RESULT:
   - Estimator: {best_overall[0]}, Dynamics: {best_overall[1]}
   - Position error: {best_error:.3f} m
   
4. MODEL MISMATCH EFFECTS:
   - Using truth model ({TRUTH_MODEL}) generally gives best results
   - Simpler models (two-body) introduce systematic bias
   - Process noise in EKF/UKF can compensate for some model mismatch

5. PRACTICAL IMPLICATIONS:
   - For batch OD: match filter dynamics to best available model
   - For real-time: EKF/UKF with process noise can handle uncertainty
   - The interchangeable dynamics allows sensitivity analysis
""")

print("\n" + "="*70)
print("DEMONSTRATION COMPLETE")
print("="*70)

plt.show()
