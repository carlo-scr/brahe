# /// script
# dependencies = ["brahe", "numpy", "matplotlib"]
# ///
"""
Step 6: SGP4-Based Estimation with ECEF Measurements

This script demonstrates:
- Propagating truth trajectory in ECI using numerical integration
- Simulating measurements as ECEF states with Gaussian noise
- Using SGP4 dynamics model for estimation via Batch Least Squares
- Estimating mean Keplerian element initial conditions

Key concept: SGP4/TLE-based propagation uses mean Keplerian elements,
not osculating elements. This example shows how to fit mean elements
from noisy ECEF position measurements.

Workflow:
1. Define truth initial conditions (ECI state)
2. Propagate truth with high-fidelity dynamics
3. Generate ECEF measurements with position noise
4. Use BLS with SGP4 dynamics to estimate mean Keplerian elements
5. Compare estimated vs true mean elements
"""

import numpy as np
import matplotlib.pyplot as plt
import brahe as bh
from brahe.plots import plot_groundtrack, plot_trajectory_3d
from typing import List, Tuple
from dataclasses import dataclass
from pathlib import Path

# Initialize Brahe
bh.initialize_eop()

print("=" * 70)
print("SGP4-BASED ESTIMATION WITH ECEF MEASUREMENTS")
print("Estimating Mean Keplerian Elements from Noisy ECEF Observations")
print("=" * 70)


# =============================================================================
# Data Containers
# =============================================================================

@dataclass
class TruthData:
    """Container for truth trajectory and measurements."""
    epoch0: bh.Epoch               # Initial epoch
    x0_true_eci: np.ndarray        # True initial ECI state
    x0_true_koe_mean: np.ndarray   # True initial mean Keplerian elements
    epochs: List[bh.Epoch]         # Measurement epochs
    states_true_eci: np.ndarray    # Truth ECI states (n, 6)
    states_true_ecef: np.ndarray   # Truth ECEF states (n, 6)
    measurements_ecef: np.ndarray  # Noisy ECEF measurements (n, 6)


@dataclass
class EstimationResult:
    """Container for estimation results."""
    koe_mean_estimated: np.ndarray   # Estimated mean Keplerian elements
    koe_mean_history: List[np.ndarray]  # History of element estimates
    residuals_final: np.ndarray      # Final residuals in ECEF
    iterations: int                   # Number of iterations
    converged: bool                   # Whether BLS converged


# =============================================================================
# Mean Motion Calculation
# =============================================================================

def sma_to_mean_motion(sma: float) -> float:
    """
    Convert semi-major axis to mean motion in revolutions per day.
    
    Args:
        sma: Semi-major axis in meters
        
    Returns:
        Mean motion in revolutions per day
    """
    mu = bh.constants.GM_EARTH  # m^3/s^2
    n_rad_s = np.sqrt(mu / sma**3)  # rad/s
    n_rev_day = n_rad_s * 86400.0 / (2.0 * np.pi)  # rev/day
    return n_rev_day


def mean_motion_to_sma(n_rev_day: float) -> float:
    """
    Convert mean motion to semi-major axis.
    
    Args:
        n_rev_day: Mean motion in revolutions per day
        
    Returns:
        Semi-major axis in meters
    """
    mu = bh.constants.GM_EARTH  # m^3/s^2
    n_rad_s = n_rev_day * 2.0 * np.pi / 86400.0  # rad/s
    sma = (mu / n_rad_s**2)**(1.0/3.0)  # m
    return sma


# =============================================================================
# Truth Simulation
# =============================================================================

def generate_truth_and_measurements(
    epoch0: bh.Epoch,
    koe_mean_true: np.ndarray,
    duration: float,
    dt: float = 60.0,
    pos_noise_std: float = 10.0,
    seed: int = None,
) -> TruthData:
    """
    Generate truth trajectory and ECEF measurements with Gaussian noise.
    
    Args:
        epoch0: Initial epoch
        koe_mean_true: True mean Keplerian elements [a, e, i, RAAN, argp, M] 
                       (angles in degrees)
        duration: Propagation duration in seconds
        dt: Measurement interval in seconds
        pos_noise_std: Position noise standard deviation (m), 1-sigma per axis
        seed: Random seed for reproducibility
        
    Returns:
        TruthData containing truth trajectory and ECEF measurements
    """
    if seed is not None:
        np.random.seed(seed)
    
    print(f"\n[Truth Generation]")
    print(f"  Initial mean elements (a, e, i, RAAN, argp, M):")
    print(f"    a = {koe_mean_true[0]/1e3:.3f} km")
    print(f"    e = {koe_mean_true[1]:.6f}")
    print(f"    i = {koe_mean_true[2]:.4f} deg")
    print(f"    RAAN = {koe_mean_true[3]:.4f} deg")
    print(f"    argp = {koe_mean_true[4]:.4f} deg")
    print(f"    M = {koe_mean_true[5]:.4f} deg")
    
    # Convert mean elements to osculating for numerical propagation
    koe_osc = bh.state_koe_mean_to_osc(koe_mean_true, bh.AngleFormat.DEGREES)
    
    # Convert osculating Keplerian to ECI
    x0_true_eci = bh.state_koe_to_eci(koe_osc, bh.AngleFormat.DEGREES)
    
    print(f"\n  Initial ECI state (from osculating elements):")
    print(f"    Position: [{x0_true_eci[0]/1e3:.3f}, {x0_true_eci[1]/1e3:.3f}, {x0_true_eci[2]/1e3:.3f}] km")
    print(f"    Velocity: [{x0_true_eci[3]:.3f}, {x0_true_eci[4]:.3f}, {x0_true_eci[5]:.3f}] m/s")
    
    # Create high-fidelity truth propagator (J2 + higher-order terms)
    force_model = bh.ForceModelConfig(
        gravity=bh.GravityConfiguration.spherical_harmonic(degree=8, order=8),
    )
    
    prop = bh.NumericalOrbitPropagator(
        epoch0, x0_true_eci,
        bh.NumericalPropagationConfig.default(),
        force_model,
        None,  # No spacecraft params needed for gravity-only
    )
    
    # Generate measurement epochs
    n_obs = int(duration / dt) + 1
    epochs = [epoch0 + i * dt for i in range(n_obs)]
    
    print(f"\n  Generating {n_obs} observations over {duration/3600:.2f} hours")
    print(f"  Measurement interval: {dt} seconds")
    print(f"  Position noise (1-sigma per axis): {pos_noise_std} m")
    
    # Propagate and collect truth states
    states_true_eci = []
    states_true_ecef = []
    
    for t in epochs:
        prop.propagate_to(t)
        state_eci = prop.current_state().copy()
        states_true_eci.append(state_eci)
        
        # Convert ECI to ECEF at this epoch
        state_ecef = bh.state_eci_to_ecef(t, state_eci)
        states_true_ecef.append(state_ecef)
    
    states_true_eci = np.array(states_true_eci)
    states_true_ecef = np.array(states_true_ecef)
    
    # Generate measurement noise (position only)
    noise = np.zeros_like(states_true_ecef)
    noise[:, :3] = np.random.normal(0, pos_noise_std, (n_obs, 3))
    
    measurements_ecef = states_true_ecef + noise
    
    return TruthData(
        epoch0=epoch0,
        x0_true_eci=x0_true_eci,
        x0_true_koe_mean=koe_mean_true,
        epochs=epochs,
        states_true_eci=states_true_eci,
        states_true_ecef=states_true_ecef,
        measurements_ecef=measurements_ecef,
    )


# =============================================================================
# SGP4-Based Batch Least Squares
# =============================================================================

def sgp4_batch_least_squares(
    koe_mean_guess: np.ndarray,
    epochs: List[bh.Epoch],
    measurements_ecef: np.ndarray,
    epoch0: bh.Epoch,
    max_iter: int = 15,
    tol: float = 1e-8,
    position_only: bool = True,
) -> EstimationResult:
    """
    Batch least-squares estimation using SGP4 dynamics.
    
    Estimates mean Keplerian elements from ECEF position measurements.
    Uses an optimized approach: propagators are created once per element
    perturbation, then all epochs are evaluated together.
    
    Args:
        koe_mean_guess: Initial guess for mean Keplerian elements 
                        [a, e, i, RAAN, argp, M] (angles in degrees)
        epochs: List of measurement epochs
        measurements_ecef: Array of ECEF state measurements (n, 6)
        epoch0: Reference epoch for initial state (TLE epoch)
        max_iter: Maximum iterations
        tol: Convergence tolerance on element corrections
        position_only: If True, only use position measurements (ignore velocity)
        
    Returns:
        EstimationResult with estimated mean Keplerian elements
    """
    print(f"\n[SGP4 Batch Least Squares]")
    print(f"  Initial guess (a, e, i, RAAN, argp, M):")
    print(f"    a = {koe_mean_guess[0]/1e3:.3f} km")
    print(f"    e = {koe_mean_guess[1]:.6f}")
    print(f"    i = {koe_mean_guess[2]:.4f} deg")
    print(f"    RAAN = {koe_mean_guess[3]:.4f} deg")
    print(f"    argp = {koe_mean_guess[4]:.4f} deg")
    print(f"    M = {koe_mean_guess[5]:.4f} deg")
    
    koe = koe_mean_guess.copy()
    koe_history = [koe.copy()]
    
    # Measurement dimension
    m_dim = 3 if position_only else 6
    n_obs = len(epochs)
    
    # State scaling for numerical stability
    scale = np.array([1e3, 1.0, 1.0, 1.0, 1.0, 1.0])
    
    # Finite difference step sizes for Jacobian
    # [a(m), e, i(deg), RAAN(deg), argp(deg), M(deg)]
    delta = np.array([100.0, 1e-5, 0.01, 0.01, 0.01, 0.01])
    
    # Weight matrix (position observations)
    W = np.eye(m_dim)
    
    converged = False
    
    print(f"  Processing {n_obs} observations...")
    
    for iteration in range(max_iter):
        # Create nominal SGP4 propagator
        try:
            line1, line2 = bh.keplerian_elements_to_tle(epoch0, koe, "99999")
            prop_nom = bh.SGPPropagator.from_tle(line1, line2, 60.0)
        except Exception as e:
            print(f"  Error creating SGP4 propagator: {e}")
            break
        
        # Compute nominal predictions at all epochs
        y_pred_nom = np.zeros((n_obs, 6))
        for i, t in enumerate(epochs):
            try:
                y_pred_nom[i] = prop_nom.state_ecef(t)
            except Exception:
                pass
        
        # Compute perturbed predictions for Jacobian (only 6 propagators needed!)
        y_pred_plus = np.zeros((6, n_obs, 6))  # [element, obs, state]
        
        for j in range(6):
            koe_pert = koe.copy()
            koe_pert[j] += delta[j]
            
            try:
                line1_p, line2_p = bh.keplerian_elements_to_tle(epoch0, koe_pert, "99999")
                prop_pert = bh.SGPPropagator.from_tle(line1_p, line2_p, 60.0)
                
                for i, t in enumerate(epochs):
                    try:
                        y_pred_plus[j, i] = prop_pert.state_ecef(t)
                    except Exception:
                        y_pred_plus[j, i] = y_pred_nom[i]  # Fallback
            except Exception:
                y_pred_plus[j] = y_pred_nom  # Fallback
        
        # Accumulate normal equations
        HTH = np.zeros((6, 6))
        HTy = np.zeros(6)
        total_residual_norm = 0.0
        
        for i in range(n_obs):
            y_obs = measurements_ecef[i]
            y_nom = y_pred_nom[i]
            
            # Residual
            if position_only:
                residual = y_obs[:3] - y_nom[:3]
            else:
                residual = y_obs - y_nom
            
            total_residual_norm += np.linalg.norm(residual[:3])
            
            # Compute Jacobian row from precomputed perturbations (forward difference)
            H = np.zeros((m_dim, 6))
            for j in range(6):
                if position_only:
                    H[:, j] = (y_pred_plus[j, i, :3] - y_nom[:3]) / delta[j]
                else:
                    H[:, j] = (y_pred_plus[j, i] - y_nom) / delta[j]
            
            # Accumulate normal equations
            HTH += H.T @ W @ H
            HTy += H.T @ W @ residual
        
        # Solve normal equations with regularization
        try:
            reg = 1e-10 * np.diag(np.diag(HTH) + 1e-10)
            dx = np.linalg.solve(HTH + reg, HTy)
        except np.linalg.LinAlgError:
            print(f"  Iteration {iteration + 1}: Singular matrix, stopping")
            break
        
        # Apply corrections
        koe = koe + dx
        
        # Ensure angles are wrapped appropriately
        for idx in [2, 3, 4, 5]:  # i, RAAN, argp, M
            while koe[idx] < 0:
                koe[idx] += 360.0
            while koe[idx] >= 360.0:
                koe[idx] -= 360.0
        
        # Ensure eccentricity stays valid
        koe[1] = max(1e-7, min(koe[1], 0.99))
        
        koe_history.append(koe.copy())
        
        avg_residual = total_residual_norm / n_obs
        correction_norm = np.linalg.norm(dx * scale)
        
        print(f"  Iteration {iteration + 1}: avg pos residual = {avg_residual:.2f} m, "
              f"|dx| = {correction_norm:.2e}")
        
        if correction_norm < tol:
            converged = True
            print(f"  Converged after {iteration + 1} iterations")
            break
    
    # Compute final residuals
    try:
        line1, line2 = bh.keplerian_elements_to_tle(epoch0, koe, "99999")
        prop = bh.SGPPropagator.from_tle(line1, line2, 60.0)
        
        residuals = np.zeros((n_obs, 6))
        for i, t in enumerate(epochs):
            y_pred = prop.state_ecef(t)
            residuals[i] = measurements_ecef[i] - y_pred
    except Exception:
        residuals = np.zeros_like(measurements_ecef)
    
    return EstimationResult(
        koe_mean_estimated=koe,
        koe_mean_history=koe_history,
        residuals_final=residuals,
        iterations=iteration + 1,
        converged=converged,
    )


# =============================================================================
# SGP4-Based Extended Kalman Filter
# =============================================================================

def _sgp4_predict_ecef(koe: np.ndarray, epoch0: bh.Epoch, target_epoch: bh.Epoch) -> np.ndarray:
    """
    Predict ECEF state at target epoch using SGP4 with given mean elements.
    
    Args:
        koe: Mean Keplerian elements [a, e, i, RAAN, argp, M] (angles in degrees)
        epoch0: TLE epoch
        target_epoch: Epoch at which to compute state
        
    Returns:
        ECEF state (6,) or None if propagation fails
    """
    # Validate elements before attempting propagation
    if koe[0] < 6.5e6 or koe[0] > 50e6:  # SMA out of reasonable LEO-GEO range
        return None
    if koe[1] < 0 or koe[1] >= 1.0:  # Invalid eccentricity
        return None
    if koe[2] < 0 or koe[2] > 180:  # Invalid inclination
        return None
    
    try:
        line1, line2 = bh.keplerian_elements_to_tle(epoch0, koe, "99999")
        prop = bh.SGPPropagator.from_tle(line1, line2, 60.0)
        return prop.state_ecef(target_epoch)
    except Exception:
        return None


def _compute_jacobian_numerical(
    koe: np.ndarray,
    epoch0: bh.Epoch,
    target_epoch: bh.Epoch,
    m_dim: int = 3,
) -> np.ndarray:
    """
    Compute measurement Jacobian H = d(y_ecef)/d(koe) numerically.
    
    Args:
        koe: Current mean Keplerian elements
        epoch0: TLE epoch
        target_epoch: Measurement epoch
        m_dim: Measurement dimension (3 for position only, 6 for full state)
        
    Returns:
        Jacobian matrix (m_dim, 6) or None if nominal prediction fails
    """
    delta = np.array([100.0, 1e-5, 0.01, 0.01, 0.01, 0.01])
    
    y_nom = _sgp4_predict_ecef(koe, epoch0, target_epoch)
    if y_nom is None:
        return None
    
    H = np.zeros((m_dim, 6))
    
    for j in range(6):
        koe_pert = koe.copy()
        koe_pert[j] += delta[j]
        y_pert = _sgp4_predict_ecef(koe_pert, epoch0, target_epoch)
        
        if y_pert is None:
            continue  # Keep zero for this column
        
        if m_dim == 3:
            H[:, j] = (y_pert[:3] - y_nom[:3]) / delta[j]
        else:
            H[:, j] = (y_pert - y_nom) / delta[j]
    
    return H


def _wrap_koe_angles(koe: np.ndarray) -> np.ndarray:
    """Wrap Keplerian element angles to [0, 360) and clamp eccentricity."""
    koe = koe.copy()
    for idx in [2, 3, 4, 5]:  # i, RAAN, argp, M
        while koe[idx] < 0:
            koe[idx] += 360.0
        while koe[idx] >= 360.0:
            koe[idx] -= 360.0
    koe[1] = max(1e-7, min(koe[1], 0.99))
    return koe


def sgp4_ekf_estimate(
    koe_mean_guess: np.ndarray,
    epochs: List[bh.Epoch],
    measurements_ecef: np.ndarray,
    epoch0: bh.Epoch,
    P0: np.ndarray = None,
    Q: np.ndarray = None,
    R: np.ndarray = None,
    position_only: bool = True,
) -> EstimationResult:
    """
    Extended Kalman Filter estimation using SGP4 dynamics.
    
    Since SGP4 doesn't provide STM, we use numerical differentiation for
    state transition and measurement Jacobians.
    
    Note: For mean element estimation, we assume the state (mean elements)
    doesn't change over time (no process noise in classical sense). The
    filter updates the initial mean elements based on sequential measurements.
    
    Args:
        koe_mean_guess: Initial guess for mean Keplerian elements
        epochs: List of measurement epochs
        measurements_ecef: Array of ECEF measurements (n, 6)
        epoch0: TLE epoch (initial state epoch)
        P0: Initial covariance (6x6), default provides reasonable values
        Q: Process noise covariance (6x6), default is small
        R: Measurement noise covariance, default is 10m position
        position_only: If True, only use position measurements
        
    Returns:
        EstimationResult with estimated mean Keplerian elements
    """
    print(f"\n[SGP4 Extended Kalman Filter]")
    print(f"  Processing {len(epochs)} measurements sequentially...")
    
    n_obs = len(epochs)
    m_dim = 3 if position_only else 6
    
    # Initialize state and covariance
    x = koe_mean_guess.copy()
    
    if P0 is None:
        # Default initial covariance
        # [a(m)^2, e^2, i(deg)^2, RAAN(deg)^2, argp(deg)^2, M(deg)^2]
        P0 = np.diag([1e6, 1e-6, 0.1, 0.1, 1.0, 1.0])
    P = P0.copy()
    
    if Q is None:
        # Small process noise (mean elements are relatively constant)
        Q = np.diag([1.0, 1e-10, 1e-6, 1e-6, 1e-4, 1e-4])
    
    if R is None:
        # Measurement noise covariance (position in meters)
        R = np.eye(m_dim) * 100.0  # 10m std -> 100 m^2 variance
    
    x_history = [x.copy()]
    
    for i, (t, y_obs) in enumerate(zip(epochs, measurements_ecef)):
        # Predict: For mean element estimation, state doesn't propagate
        # (we're estimating constant initial conditions)
        # Just add small process noise
        P = P + Q
        
        # Measurement prediction
        y_pred = _sgp4_predict_ecef(x, epoch0, t)
        
        if y_pred is None:
            continue  # Skip if propagation failed
        
        # Measurement Jacobian
        H = _compute_jacobian_numerical(x, epoch0, t, m_dim)
        
        if H is None:
            continue  # Skip if Jacobian computation failed
        
        # Innovation
        if position_only:
            y = y_obs[:3] - y_pred[:3]
        else:
            y = y_obs - y_pred
        
        # Kalman gain
        S = H @ P @ H.T + R
        try:
            K = P @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            continue
        
        # Update
        x = x + K @ y
        x = _wrap_koe_angles(x)
        P = (np.eye(6) - K @ H) @ P
        
        # Ensure P stays symmetric positive definite
        P = 0.5 * (P + P.T)
        
        if (i + 1) % 60 == 0:
            print(f"    Processed {i + 1}/{n_obs} measurements")
    
    x_history.append(x.copy())
    
    # Compute final residuals
    residuals = np.zeros((n_obs, 6))
    try:
        line1, line2 = bh.keplerian_elements_to_tle(epoch0, x, "99999")
        prop = bh.SGPPropagator.from_tle(line1, line2, 60.0)
        for i, t in enumerate(epochs):
            y_pred = prop.state_ecef(t)
            residuals[i] = measurements_ecef[i] - y_pred
    except Exception:
        pass
    
    print(f"  EKF complete.")
    
    return EstimationResult(
        koe_mean_estimated=x,
        koe_mean_history=x_history,
        residuals_final=residuals,
        iterations=n_obs,
        converged=True,
    )


# =============================================================================
# SGP4-Based Unscented Kalman Filter
# =============================================================================



# =============================================================================
# Analysis and Visualization
# =============================================================================

def analyze_results(
    truth: TruthData,
    result: EstimationResult,
    estimator_name: str = "Estimator",
) -> None:
    """Analyze and print estimation results."""
    
    print("\n" + "=" * 70)
    print(f"ESTIMATION RESULTS - {estimator_name}")
    print("=" * 70)
    
    koe_true = truth.x0_true_koe_mean
    koe_est = result.koe_mean_estimated
    
    print("\n  Element         True            Estimated       Error")
    print("  " + "-" * 60)
    
    element_names = ["a (km)", "e (-)", "i (deg)", "RAAN (deg)", "argp (deg)", "M (deg)"]
    units = [1e3, 1.0, 1.0, 1.0, 1.0, 1.0]  # Scale for display
    
    for i, (name, scale) in enumerate(zip(element_names, units)):
        true_val = koe_true[i] / scale if i == 0 else koe_true[i]
        est_val = koe_est[i] / scale if i == 0 else koe_est[i]
        error = est_val - true_val
        
        # Handle angle wrapping for error
        if i >= 2:  # Angles
            if error > 180:
                error -= 360
            elif error < -180:
                error += 360
        
        error_unit = "km" if i == 0 else ("" if i == 1 else "deg")
        print(f"  {name:12s}  {true_val:14.6f}  {est_val:14.6f}  {error:+10.6f} {error_unit}")
    
    # Argument of latitude (important for near-circular orbits)
    u_true = (koe_true[4] + koe_true[5]) % 360.0
    u_est = (koe_est[4] + koe_est[5]) % 360.0
    u_error = u_est - u_true
    if u_error > 180:
        u_error -= 360
    elif u_error < -180:
        u_error += 360
    
    print("  " + "-" * 60)
    print(f"  {'u=ω+M (deg)':12s}  {u_true:14.6f}  {u_est:14.6f}  {u_error:+10.6f} deg")
    print("  (Argument of latitude - well-defined for circular orbits)")
    
    # Position error statistics
    pos_residuals = result.residuals_final[:, :3]
    rms_pos = np.sqrt(np.mean(pos_residuals**2, axis=0))
    
    print(f"\n  RMS Position Residuals:")
    print(f"    X: {rms_pos[0]:.2f} m")
    print(f"    Y: {rms_pos[1]:.2f} m")
    print(f"    Z: {rms_pos[2]:.2f} m")
    print(f"    3D: {np.linalg.norm(rms_pos):.2f} m")
    
    print(f"\n  Converged: {result.converged}, Iterations/Measurements: {result.iterations}")


def plot_results(
    truth: TruthData,
    result: EstimationResult,
    title: str = "SGP4 Estimation Results",
) -> plt.Figure:
    """Create visualization of estimation results."""
    
    fig = plt.figure(figsize=(15, 10))
    
    # Time axis (hours from epoch)
    times = np.array([(t - truth.epoch0) / 3600.0 for t in truth.epochs])
    
    # Plot 1: Position residuals
    ax1 = fig.add_subplot(2, 2, 1)
    residuals_pos = result.residuals_final[:, :3] / 1e3  # km
    ax1.plot(times, residuals_pos[:, 0], 'r-', label='X', alpha=0.7)
    ax1.plot(times, residuals_pos[:, 1], 'g-', label='Y', alpha=0.7)
    ax1.plot(times, residuals_pos[:, 2], 'b-', label='Z', alpha=0.7)
    ax1.set_xlabel('Time (hours)')
    ax1.set_ylabel('Position Residual (km)')
    ax1.set_title('ECEF Position Residuals')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: 3D position residual magnitude
    ax2 = fig.add_subplot(2, 2, 2)
    pos_residual_mag = np.linalg.norm(result.residuals_final[:, :3], axis=1)
    ax2.plot(times, pos_residual_mag, 'k-', alpha=0.7)
    ax2.axhline(y=np.mean(pos_residual_mag), color='r', linestyle='--', 
                label=f'Mean: {np.mean(pos_residual_mag):.1f} m')
    ax2.set_xlabel('Time (hours)')
    ax2.set_ylabel('Position Residual (m)')
    ax2.set_title('3D Position Residual Magnitude')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Element convergence history
    ax3 = fig.add_subplot(2, 2, 3)
    history = np.array(result.koe_mean_history)
    iterations = np.arange(len(history))
    
    # Normalize elements for visualization
    true_koe = truth.x0_true_koe_mean
    for i, (label, color) in enumerate(zip(['a', 'e', 'i', 'Ω', 'ω', 'M'], 
                                            ['r', 'g', 'b', 'c', 'm', 'y'])):
        if i == 0:
            normalized = (history[:, i] - true_koe[i]) / 1e3  # km
            ax3.plot(iterations, normalized, f'{color}-o', label=f'Δ{label} (km)', 
                     markersize=4, alpha=0.7)
        elif i == 1:
            normalized = (history[:, i] - true_koe[i]) * 1e4
            ax3.plot(iterations, normalized, f'{color}-o', label=f'Δ{label} (×1e-4)', 
                     markersize=4, alpha=0.7)
        else:
            normalized = history[:, i] - true_koe[i]
            ax3.plot(iterations, normalized, f'{color}-o', label=f'Δ{label} (deg)', 
                     markersize=4, alpha=0.7)
    
    ax3.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Iteration')
    ax3.set_ylabel('Element Error')
    ax3.set_title('Mean Element Convergence')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Ground track using Brahe's plotting (simple version for subplot)
    ax4 = fig.add_subplot(2, 2, 4)
    
    # Convert ECEF to geodetic for ground track
    lats_true = []
    lons_true = []
    for ecef_state in truth.states_true_ecef:
        lon, lat, alt = bh.position_ecef_to_geodetic(ecef_state[:3], bh.AngleFormat.DEGREES)
        lats_true.append(lat)
        lons_true.append(lon)
    
    lats_meas = []
    lons_meas = []
    for ecef_meas in truth.measurements_ecef:
        lon, lat, alt = bh.position_ecef_to_geodetic(ecef_meas[:3], bh.AngleFormat.DEGREES)
        lats_meas.append(lat)
        lons_meas.append(lon)
    
    ax4.scatter(lons_meas, lats_meas, c='r', s=10, alpha=0.5, label='Measurements')
    ax4.plot(lons_true, lats_true, 'b-', linewidth=1, alpha=0.7, label='Truth')
    ax4.set_xlabel('Longitude (deg)')
    ax4.set_ylabel('Latitude (deg)')
    ax4.set_title('Ground Track')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim(-180, 180)
    ax4.set_ylim(-90, 90)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig


def plot_groundtrack_standalone(truth: TruthData, title: str = "Ground Track") -> object:
    """
    Create standalone ground track visualization using Brahe's plot_groundtrack.
    
    This uses the full-featured Brahe groundtrack plotting with cartopy basemap.
    
    Args:
        truth: TruthData containing trajectory information
        title: Plot title
        
    Returns:
        matplotlib figure object
    """
    # Convert ECI states to lat/lon for groundtrack plotting
    # plot_groundtrack expects numpy array with [lat, lon] columns when passing raw arrays
    lats = []
    lons = []
    for i, state_eci in enumerate(truth.states_true_eci):
        epoch = truth.epochs[i]
        # Convert ECI to ECEF
        state_ecef = bh.state_eci_to_ecef(epoch, state_eci)
        # Convert ECEF position to geodetic (returns [lon, lat, alt] in radians)
        lon, lat, alt = bh.position_ecef_to_geodetic(state_ecef[:3], bh.AngleFormat.RADIANS)
        lats.append(lat)
        lons.append(lon)
    
    # Create array with [lat, lon] columns (in radians - will be auto-converted)
    trajectory_latlon = np.column_stack([lats, lons])
    
    fig = plot_groundtrack(
        trajectories=[{
            "trajectory": trajectory_latlon,
            "color": "blue",
            "line_width": 2.0,
        }],
        basemap="natural_earth",
        show_borders=True,
        show_coastlines=True,
        show_grid=True,
        backend="matplotlib",
    )
    
    return fig


def plot_trajectory_3d_standalone(
    truth: TruthData, 
    title: str = "3D Orbit Trajectory (ECI Frame)",
    earth_texture: str = "natural_earth_50m",
    estimated_results: dict = None,
) -> object:
    """
    Create standalone 3D trajectory visualization with Earth texture.
    
    Args:
        truth: TruthData containing trajectory information
        title: Plot title
        earth_texture: Texture for Earth sphere. Options:
            - 'simple': Solid blue sphere (fast)
            - 'blue_marble': NASA Blue Marble texture (packaged with brahe)
            - 'natural_earth_50m': Natural Earth 50m (auto-downloads ~20MB)
        estimated_results: Dict of {name: EstimationResult} to plot estimated orbits
        
    Returns:
        Plotly figure object
    """
    import plotly.graph_objects as go
    from brahe.plots.texture_utils import load_earth_texture
    
    # Extract truth ECI positions and convert to km
    pos_x_truth = truth.states_true_eci[:, 0] / 1e3
    pos_y_truth = truth.states_true_eci[:, 1] / 1e3
    pos_z_truth = truth.states_true_eci[:, 2] / 1e3
    
    R_earth_km = bh.constants.R_EARTH / 1e3
    
    fig = go.Figure()
    
    # Load texture image
    print(f"  Loading Earth texture: {earth_texture}...")
    texture_img = load_earth_texture(earth_texture)
    print(f"  Texture loaded: {texture_img is not None}, type: {type(texture_img)}")
    
    if texture_img is None:
        # Simple solid sphere using Surface (faster for untextured)
        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 50)
        x_earth = R_earth_km * np.outer(np.cos(u), np.sin(v))
        y_earth = R_earth_km * np.outer(np.sin(u), np.sin(v))
        z_earth = R_earth_km * np.outer(np.ones(np.size(u)), np.cos(v))
        
        fig.add_trace(go.Surface(
            x=x_earth, y=y_earth, z=z_earth,
            colorscale='Blues',
            showscale=False,
            opacity=0.7,
            name='Earth',
            hoverinfo='skip',
        ))
    else:
        # Textured sphere using Mesh3d with facecolor (proper texture mapping)
        n_lon, n_lat = 360, 180  # Good resolution for texture
        
        # Generate sphere vertices
        lons = np.linspace(0, 2 * np.pi, n_lon)
        lats = np.linspace(0, np.pi, n_lat)
        
        vertices = []
        for lat in lats:
            for lon in lons:
                x = R_earth_km * np.sin(lat) * np.cos(lon)
                y = R_earth_km * np.sin(lat) * np.sin(lon)
                z = R_earth_km * np.cos(lat)
                vertices.append([x, y, z])
        
        vertices = np.array(vertices)
        x_verts, y_verts, z_verts = vertices[:, 0], vertices[:, 1], vertices[:, 2]
        
        # Generate triangular faces
        faces = []
        for i in range(n_lat - 1):
            for j in range(n_lon - 1):
                v0 = i * n_lon + j
                v1 = i * n_lon + (j + 1)
                v2 = (i + 1) * n_lon + j
                v3 = (i + 1) * n_lon + (j + 1)
                faces.append([v0, v1, v2])
                faces.append([v1, v3, v2])
        
        faces = np.array(faces)
        i_faces, j_faces, k_faces = faces[:, 0], faces[:, 1], faces[:, 2]
        
        # Map texture to face colors
        img_array = np.array(texture_img)
        img_height, img_width = img_array.shape[:2]
        
        face_colors = []
        for face in faces:
            avg_x = np.mean(vertices[face, 0])
            avg_y = np.mean(vertices[face, 1])
            avg_z = np.mean(vertices[face, 2])
            
            r = np.sqrt(avg_x**2 + avg_y**2 + avg_z**2)
            if r > 0:
                lat = np.arccos(avg_z / r)
                lon = np.arctan2(avg_y, avg_x)
            else:
                lat, lon = 0, 0
            
            u_coord = (lon % (2 * np.pi)) / (2 * np.pi)
            v_coord = lat / np.pi
            
            tex_x = int(u_coord * (img_width - 1))
            tex_y = int(v_coord * (img_height - 1))
            
            rgb = img_array[tex_y, tex_x, :3]
            face_colors.append(f"rgb({rgb[0]},{rgb[1]},{rgb[2]})")
        
        fig.add_trace(go.Mesh3d(
            x=x_verts, y=y_verts, z=z_verts,
            i=i_faces, j=j_faces, k=k_faces,
            facecolor=face_colors,
            showscale=False,
            name='Earth',
            hoverinfo='skip',
            lighting=dict(ambient=0.6, diffuse=0.8, specular=0.2, roughness=0.8),
            lightposition=dict(x=10000, y=10000, z=10000),
        ))
    
    # Time for trajectory info
    times_hours = np.array([(t - truth.epoch0) / 3600.0 for t in truth.epochs])
    
    # Plot truth trajectory (white, solid line)
    fig.add_trace(go.Scatter3d(
        x=pos_x_truth, y=pos_y_truth, z=pos_z_truth,
        mode='lines',
        line=dict(color='white', width=5),
        name='Truth (High-Fidelity)',
        hovertemplate='<b>Truth</b><br>X: %{x:.1f} km<br>Y: %{y:.1f} km<br>Z: %{z:.1f} km<extra></extra>',
    ))
    
    # Plot estimated trajectories if provided
    if estimated_results:
        colors = {'BLS': 'cyan', 'EKF': 'yellow', 'UKF': 'magenta'}
        
        for name, result in estimated_results.items():
            color = colors.get(name, 'orange')
            koe_est = result.koe_mean_estimated
            
            # Create SGP4 propagator from estimated mean elements
            try:
                line1, line2 = bh.keplerian_elements_to_tle(truth.epoch0, koe_est, "99999")
                prop = bh.SGPPropagator.from_tle(line1, line2, 60.0)
                
                # Propagate at same epochs as truth
                states_est_eci = []
                for t in truth.epochs:
                    state_ecef = prop.state_ecef(t)
                    state_eci = bh.state_ecef_to_eci(t, state_ecef)
                    states_est_eci.append(state_eci)
                
                states_est_eci = np.array(states_est_eci)
                pos_x_est = states_est_eci[:, 0] / 1e3
                pos_y_est = states_est_eci[:, 1] / 1e3
                pos_z_est = states_est_eci[:, 2] / 1e3
                
                fig.add_trace(go.Scatter3d(
                    x=pos_x_est, y=pos_y_est, z=pos_z_est,
                    mode='lines',
                    line=dict(color=color, width=3, dash='dash'),
                    name=f'{name} Estimated (SGP4)',
                    hovertemplate=f'<b>{name}</b><br>X: %{{x:.1f}} km<br>Y: %{{y:.1f}} km<br>Z: %{{z:.1f}} km<extra></extra>',
                ))
            except Exception as e:
                print(f"  Warning: Could not plot {name} trajectory: {e}")
    
    # Mark initial position (truth)
    fig.add_trace(go.Scatter3d(
        x=[pos_x_truth[0]], y=[pos_y_truth[0]], z=[pos_z_truth[0]],
        mode='markers',
        marker=dict(size=8, color='lime', symbol='diamond'),
        name='Initial Position (t=0)',
    ))
    
    # Mark final position (truth)
    fig.add_trace(go.Scatter3d(
        x=[pos_x_truth[-1]], y=[pos_y_truth[-1]], z=[pos_z_truth[-1]],
        mode='markers',
        marker=dict(size=8, color='red', symbol='square'),
        name=f'Final Position (t={times_hours[-1]:.1f}h)',
    ))
    
    # Calculate orbit altitude for info
    r_mag = np.sqrt(pos_x_truth**2 + pos_y_truth**2 + pos_z_truth**2)
    alt_km = r_mag - R_earth_km
    
    # Set layout
    max_range = max(r_mag.max(), R_earth_km) * 1.2
    
    # Build subtitle with estimator info
    subtitle = f'Altitude: {alt_km.mean():.0f} km | Duration: {times_hours[-1]:.1f} hours'
    if estimated_results:
        subtitle += f' | Comparing: Truth vs {", ".join(estimated_results.keys())}'
    
    fig.update_layout(
        title=dict(
            text=f'{title}<br><sub>{subtitle}</sub>',
            x=0.5,
            font=dict(size=16),
        ),
        scene=dict(
            xaxis=dict(title='X (km)', range=[-max_range, max_range]),
            yaxis=dict(title='Y (km)', range=[-max_range, max_range]),
            zaxis=dict(title='Z (km)', range=[-max_range, max_range]),
            aspectmode='cube',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.0),
            ),
            bgcolor='black',
        ),
        showlegend=True,
        legend=dict(x=0.02, y=0.98, bgcolor='rgba(0,0,0,0.5)', font=dict(color='white')),
        margin=dict(l=0, r=0, t=80, b=0),
        paper_bgcolor='black',
    )
    
    return fig


def plot_comparison(
    truth: TruthData,
    results: dict,
) -> plt.Figure:
    """Create comparison visualization of all estimators."""
    
    fig = plt.figure(figsize=(16, 10))
    
    # Time axis (hours from epoch)
    times = np.array([(t - truth.epoch0) / 3600.0 for t in truth.epochs])
    koe_true = truth.x0_true_koe_mean
    
    colors = {'BLS': 'blue', 'EKF': 'green', 'UKF': 'red'}
    
    # Plot 1: 3D Position Residual Comparison
    ax1 = fig.add_subplot(2, 2, 1)
    for name, result in results.items():
        pos_residual_mag = np.linalg.norm(result.residuals_final[:, :3], axis=1)
        ax1.plot(times, pos_residual_mag, color=colors[name], alpha=0.7, 
                 label=f'{name} (mean: {np.mean(pos_residual_mag):.0f} m)')
    ax1.set_xlabel('Time (hours)')
    ax1.set_ylabel('Position Residual (m)')
    ax1.set_title('3D Position Residual Magnitude')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Plot 2: Element Errors Bar Chart
    ax2 = fig.add_subplot(2, 2, 2)
    
    element_names = ['SMA\n(m)', 'Ecc\n(×1e4)', 'Inc\n(deg)', 'RAAN\n(deg)', 'u=ω+M\n(deg)']
    x_pos = np.arange(len(element_names))
    width = 0.25
    
    for idx, (name, result) in enumerate(results.items()):
        koe_est = result.koe_mean_estimated
        errors = [
            abs(koe_est[0] - koe_true[0]),  # SMA in m
            abs(koe_est[1] - koe_true[1]) * 1e4,  # Ecc scaled
            abs(koe_est[2] - koe_true[2]),  # Inc in deg
            abs(koe_est[3] - koe_true[3]),  # RAAN in deg
        ]
        # Argument of latitude
        u_true = (koe_true[4] + koe_true[5]) % 360.0
        u_est = (koe_est[4] + koe_est[5]) % 360.0
        u_err = u_est - u_true
        if u_err > 180:
            u_err -= 360
        elif u_err < -180:
            u_err += 360
        errors.append(abs(u_err))
        
        ax2.bar(x_pos + idx * width, errors, width, label=name, color=colors[name], alpha=0.7)
    
    ax2.set_xlabel('Element')
    ax2.set_ylabel('Absolute Error')
    ax2.set_title('Element Estimation Errors')
    ax2.set_xticks(x_pos + width)
    ax2.set_xticklabels(element_names)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Plot 3: RMS Position Error Summary
    ax3 = fig.add_subplot(2, 2, 3)
    
    estimator_names = list(results.keys())
    rms_x = []
    rms_y = []
    rms_z = []
    rms_3d = []
    
    for name in estimator_names:
        result = results[name]
        pos_res = result.residuals_final[:, :3]
        rms_x.append(np.sqrt(np.mean(pos_res[:, 0]**2)))
        rms_y.append(np.sqrt(np.mean(pos_res[:, 1]**2)))
        rms_z.append(np.sqrt(np.mean(pos_res[:, 2]**2)))
        rms_3d.append(np.sqrt(np.mean(pos_res**2)))
    
    x_pos = np.arange(len(estimator_names))
    width = 0.2
    
    ax3.bar(x_pos - 1.5*width, rms_x, width, label='X', color='red', alpha=0.7)
    ax3.bar(x_pos - 0.5*width, rms_y, width, label='Y', color='green', alpha=0.7)
    ax3.bar(x_pos + 0.5*width, rms_z, width, label='Z', color='blue', alpha=0.7)
    ax3.bar(x_pos + 1.5*width, rms_3d, width, label='3D', color='black', alpha=0.7)
    
    ax3.set_xlabel('Estimator')
    ax3.set_ylabel('RMS Position Residual (m)')
    ax3.set_title('RMS Position Residuals by Component')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(estimator_names)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Residual histogram comparison
    ax4 = fig.add_subplot(2, 2, 4)
    
    for name, result in results.items():
        pos_residual_mag = np.linalg.norm(result.residuals_final[:, :3], axis=1)
        # Clip for visualization if UKF diverged
        pos_residual_mag = np.clip(pos_residual_mag, 0, 5000)
        ax4.hist(pos_residual_mag, bins=30, alpha=0.5, label=name, color=colors[name])
    
    ax4.set_xlabel('Position Residual Magnitude (m)')
    ax4.set_ylabel('Count')
    ax4.set_title('Position Residual Distribution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle('SGP4 Estimator Comparison: BLS vs EKF', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig


# =============================================================================
# Main Demonstration
# =============================================================================

def main():
    """Main demonstration of SGP4-based estimation with ECEF measurements."""
    
    # Define initial epoch
    epoch0 = bh.Epoch.from_datetime(2025, 6, 15, 12, 0, 0.0, 0, bh.TimeSystem.UTC)
    
    # Define true mean Keplerian elements for a LEO satellite
    # [a(m), e, i(deg), RAAN(deg), argp(deg), M(deg)]
    koe_mean_true = np.array([
        bh.constants.R_EARTH + 550e3,  # 550 km altitude
        0.001,                          # Near-circular
        53.0,                           # ISS-like inclination
        45.0,                           # RAAN
        30.0,                           # Argument of perigee
        0.0,                            # Mean anomaly at epoch
    ])
    
    # Generate truth trajectory and ECEF measurements
    # Using moderate position noise (10m per axis)
    truth = generate_truth_and_measurements(
        epoch0=epoch0,
        koe_mean_true=koe_mean_true,
        duration=6.0 * 3600.0,  # 6 hours (approximately 4 orbits)
        dt=60.0,                # 1-minute measurements
        pos_noise_std=10.0,     # 10m position noise per axis
        seed=42,
    )
    
    # Create initial guess with some offset from truth
    koe_mean_guess = koe_mean_true.copy()
    koe_mean_guess[0] += 1000.0     # 1 km offset in SMA
    koe_mean_guess[2] += 0.05       # 0.05 deg offset in inclination
    koe_mean_guess[3] += 0.1        # 0.1 deg offset in RAAN
    koe_mean_guess[5] += 0.5        # 0.5 deg offset in mean anomaly
    
    # Run SGP4-based batch least squares
    print("\n" + "=" * 70)
    print("RUNNING BATCH LEAST SQUARES")
    print("=" * 70)
    result_bls = sgp4_batch_least_squares(
        koe_mean_guess=koe_mean_guess,
        epochs=truth.epochs,
        measurements_ecef=truth.measurements_ecef,
        epoch0=epoch0,
        max_iter=15,
        tol=1e-8,
        position_only=True,
    )
    analyze_results(truth, result_bls, "Batch Least Squares")
    
    # Run SGP4-based EKF
    print("\n" + "=" * 70)
    print("RUNNING EXTENDED KALMAN FILTER")
    print("=" * 70)
    result_ekf = sgp4_ekf_estimate(
        koe_mean_guess=koe_mean_guess,
        epochs=truth.epochs,
        measurements_ecef=truth.measurements_ecef,
        epoch0=epoch0,
        position_only=True,
    )
    analyze_results(truth, result_ekf, "Extended Kalman Filter")
    
    # UKF: Note that UKF with SGP4 is computationally expensive because
    # it requires creating TLE and propagators for ~13 sigma points per measurement.
    # For demonstration with BLS + EKF only:
    result_ukf = None
    print("\n" + "=" * 70)
    print("NOTE: UKF skipped for SGP4 estimation")
    print("=" * 70)
    print("UKF with SGP4 dynamics is computationally prohibitive (~13 TLE creations")
    print("per measurement). Use BLS or EKF for mean element estimation.")
    print("For UKF, consider NumericalOrbitPropagator (see example 04_ukf.py).")
    
    # Summary comparison
    print("\n" + "=" * 70)
    print("ESTIMATOR COMPARISON SUMMARY (BLS vs EKF)")
    print("=" * 70)
    
    koe_true = truth.x0_true_koe_mean
    u_true = (koe_true[4] + koe_true[5]) % 360.0
    
    print("\n  Estimator       SMA Err (m)   Inc Err (deg)   u Err (deg)   RMS Pos (m)")
    print("  " + "-" * 72)
    
    for name, result in [("BLS", result_bls), ("EKF", result_ekf)]:
        koe_est = result.koe_mean_estimated
        sma_err = abs(koe_est[0] - koe_true[0])
        inc_err = abs(koe_est[2] - koe_true[2])
        u_est = (koe_est[4] + koe_est[5]) % 360.0
        u_err = u_est - u_true
        if u_err > 180:
            u_err -= 360
        elif u_err < -180:
            u_err += 360
        rms_pos = np.sqrt(np.mean(result.residuals_final[:, :3]**2))
        
        print(f"  {name:14s}  {sma_err:12.1f}  {inc_err:14.6f}  {abs(u_err):12.6f}  {rms_pos:12.1f}")
    
    # Collect results for plotting (only valid estimators)
    all_results = {"BLS": result_bls, "EKF": result_ekf}
    
    # Create comparison visualization
    fig_compare = plot_comparison(truth, all_results)
    output_path_compare = Path(__file__).parent / "output_06_sgp4_comparison.png"
    plt.savefig(output_path_compare, dpi=150, bbox_inches='tight')
    print(f"\n  Comparison figure saved to: {output_path_compare}")
    
    # Create BLS detailed visualization
    fig = plot_results(truth, result_bls, "SGP4 BLS Estimation Results")
    output_path = Path(__file__).parent / "output_06_sgp4_ecef.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  BLS detail figure saved to: {output_path}")
    
    # Create standalone ground track using Brahe's plotting (with cartopy basemap)
    try:
        fig_groundtrack = plot_groundtrack_standalone(truth, "Truth Ground Track")
        output_path_gt = Path(__file__).parent / "output_06_groundtrack.png"
        plt.savefig(output_path_gt, dpi=150, bbox_inches='tight')
        print(f"  Ground track figure saved to: {output_path_gt}")
    except Exception as e:
        print(f"  Note: Could not create cartopy ground track plot: {e}")
    
    # Create standalone 3D trajectory with Earth texture (interactive plotly)
    # Shows Truth vs BLS vs EKF orbits
    try:
        fig_3d = plot_trajectory_3d_standalone(
            truth, 
            title="Orbit Comparison: Truth vs Estimated (ECI Frame)", 
            earth_texture="natural_earth_50m",
            estimated_results=all_results,
        )
        output_path_3d = Path(__file__).parent / "output_06_trajectory_3d.html"
        fig_3d.write_html(str(output_path_3d))
        print(f"  3D trajectory (interactive) saved to: {output_path_3d}")
        
        # Show the interactive plotly figure in browser
        fig_3d.show()
    except Exception as e:
        print(f"  Note: Could not create 3D trajectory plot: {e}")
    
    plt.show()
    
    return truth, all_results


# =============================================================================
# Sensitivity Study: Different Noise Levels
# =============================================================================

def noise_sensitivity_study():
    """Study how estimation performance varies with measurement noise level."""
    
    print("\n" + "=" * 70)
    print("NOISE SENSITIVITY STUDY")
    print("=" * 70)
    
    # Define initial conditions
    epoch0 = bh.Epoch.from_datetime(2025, 6, 15, 12, 0, 0.0, 0, bh.TimeSystem.UTC)
    
    koe_mean_true = np.array([
        bh.constants.R_EARTH + 550e3,
        0.001,
        53.0,
        45.0,
        30.0,
        0.0,
    ])
    
    noise_levels = [1.0, 5.0, 10.0, 50.0, 100.0]  # meters
    sma_errors = []
    inc_errors = []
    
    for noise in noise_levels:
        print(f"\n--- Noise level: {noise} m ---")
        
        truth = generate_truth_and_measurements(
            epoch0=epoch0,
            koe_mean_true=koe_mean_true,
            duration=6.0 * 3600.0,
            dt=60.0,
            pos_noise_std=noise,
            seed=42,
        )
        
        koe_mean_guess = koe_mean_true.copy()
        koe_mean_guess[0] += 1000.0
        koe_mean_guess[2] += 0.05
        
        result = sgp4_batch_least_squares(
            koe_mean_guess=koe_mean_guess,
            epochs=truth.epochs,
            measurements_ecef=truth.measurements_ecef,
            epoch0=epoch0,
            max_iter=15,
            tol=1e-8,
        )
        
        sma_error = abs(result.koe_mean_estimated[0] - koe_mean_true[0])
        inc_error = abs(result.koe_mean_estimated[2] - koe_mean_true[2])
        
        sma_errors.append(sma_error)
        inc_errors.append(inc_error)
        
        print(f"  SMA error: {sma_error:.2f} m")
        print(f"  Inc error: {inc_error:.6f} deg")
    
    # Plot sensitivity results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.loglog(noise_levels, sma_errors, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Position Noise (m, 1-sigma)')
    ax1.set_ylabel('SMA Estimation Error (m)')
    ax1.set_title('Semi-Major Axis Error vs Noise Level')
    ax1.grid(True, alpha=0.3, which='both')
    
    ax2.loglog(noise_levels, inc_errors, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('Position Noise (m, 1-sigma)')
    ax2.set_ylabel('Inclination Error (deg)')
    ax2.set_title('Inclination Error vs Noise Level')
    ax2.grid(True, alpha=0.3, which='both')
    
    plt.suptitle('SGP4 Estimation Sensitivity to Measurement Noise', 
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    output_path = Path(__file__).parent / "output_06_noise_sensitivity.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n  Sensitivity plot saved to: {output_path}")
    plt.show()


# =============================================================================
# Run Demonstrations
# =============================================================================

if __name__ == "__main__":
    # Main demonstration
    truth, result = main()
    
    # Optional: Run noise sensitivity study
    # Uncomment the line below to run the sensitivity analysis
    # noise_sensitivity_study()
