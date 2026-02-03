"""
Reusable estimator implementations for orbit determination.
"""

import numpy as np
import brahe as bh
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class EstimationResult:
    """Container for estimation results."""
    x: np.ndarray           # Final state estimate
    P: np.ndarray           # Final covariance
    x_history: List[np.ndarray]  # State history
    P_history: List[np.ndarray]  # Covariance history
    epochs: List[bh.Epoch]  # Epoch history
    residuals: Optional[List[np.ndarray]] = None


def batch_least_squares(
    x0_guess: np.ndarray,
    epochs: List[bh.Epoch],
    measurements: np.ndarray,
    epoch0: bh.Epoch,
    force_model: "bh.ForceModelConfig" = None,
    max_iter: int = 10,
    tol: float = 1e-6,
    W: np.ndarray = None,
) -> EstimationResult:
    """
    Batch least-squares orbit determination.
    
    Minimizes J = sum_i (y_i - h(x_i))^T W (y_i - h(x_i))
    
    Args:
        x0_guess: Initial state guess (6,)
        epochs: List of measurement epochs
        measurements: Array of ECI state measurements (n, 6)
        epoch0: Reference epoch for initial state
        force_model: Force model config (default: two-body)
        max_iter: Maximum iterations
        tol: Convergence tolerance (norm of state correction)
        W: Measurement weight matrix (6, 6), default identity
        
    Returns:
        EstimationResult with final estimate and covariance
    """
    if force_model is None:
        force_model = bh.ForceModelConfig.two_body()
    
    if W is None:
        W = np.eye(6)
    
    x0 = x0_guess.copy()
    x_history = [x0.copy()]
    
    for iteration in range(max_iter):
        # Create propagator with STM
        prop = bh.NumericalOrbitPropagator(
            epoch0, x0,
            bh.NumericalPropagationConfig.default().with_stm(),
            force_model,
            None,
        )
        
        # Accumulate normal equations: (H^T W H) dx = H^T W dy
        HTH = np.zeros((6, 6))  # Information matrix
        HTy = np.zeros(6)       # Information vector
        residuals = []
        
        for t, y_obs in zip(epochs, measurements):
            prop.propagate_to(t)
            y_pred = prop.current_state()
            residual = y_obs - y_pred
            residuals.append(residual)
            
            # STM maps initial state to current
            Phi = prop.stm()
            
            # For full state observations, H = Phi
            H = Phi
            
            HTH += H.T @ W @ H
            HTy += H.T @ W @ residual
        
        # Solve normal equations
        dx = np.linalg.solve(HTH, HTy)
        x0 = x0 + dx
        x_history.append(x0.copy())
        
        dx_norm = np.linalg.norm(dx)
        print(f"  Batch iter {iteration+1}: ||dx|| = {dx_norm:.6e}")
        
        if dx_norm < tol:
            print("  Converged!")
            break
    
    # Covariance = (H^T W H)^-1
    P = np.linalg.inv(HTH)
    
    return EstimationResult(
        x=x0,
        P=P,
        x_history=x_history,
        P_history=[P],  # Only final covariance for batch
        epochs=[epoch0],
        residuals=residuals,
    )


def ekf(
    x0: np.ndarray,
    P0: np.ndarray,
    epochs: List[bh.Epoch],
    measurements: np.ndarray,
    epoch0: bh.Epoch,
    R: np.ndarray = None,
    Q_per_sec: np.ndarray = None,
    force_model: "bh.ForceModelConfig" = None,
) -> EstimationResult:
    """
    Extended Kalman Filter for orbit estimation.
    
    Args:
        x0: Initial state estimate (6,)
        P0: Initial covariance (6, 6)
        epochs: List of measurement epochs
        measurements: Array of measurements (n, 6)
        epoch0: Initial epoch
        R: Measurement noise covariance (6, 6)
        Q_per_sec: Process noise intensity per second (6, 6)
        force_model: Force model config (default: two-body)
        
    Returns:
        EstimationResult with state/covariance history
    """
    if force_model is None:
        force_model = bh.ForceModelConfig.two_body()
    
    if R is None:
        # Default: 10m position, 0.1 m/s velocity (1-sigma)
        R = np.diag([100, 100, 100, 0.01, 0.01, 0.01])
    
    if Q_per_sec is None:
        # Small process noise
        Q_per_sec = np.diag([1e-6]*3 + [1e-10]*3)
    
    x = x0.copy()
    P = P0.copy()
    
    x_history = [x.copy()]
    P_history = [P.copy()]
    epoch_history = [epoch0]
    residuals = []
    
    t_prev = epoch0
    
    for t, y in zip(epochs, measurements):
        dt = float(t - t_prev)
        
        # --- Predict step ---
        if dt > 0:
            prop = bh.NumericalOrbitPropagator(
                t_prev, x,
                bh.NumericalPropagationConfig.default().with_stm(),
                force_model,
                None,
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
        residuals.append(innovation.copy())
        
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
        P_history.append(P.copy())
        epoch_history.append(t)
        
        t_prev = t
    
    return EstimationResult(
        x=x,
        P=P,
        x_history=x_history,
        P_history=P_history,
        epochs=epoch_history,
        residuals=residuals,
    )


def ukf(
    x0: np.ndarray,
    P0: np.ndarray,
    epochs: List[bh.Epoch],
    measurements: np.ndarray,
    epoch0: bh.Epoch,
    R: np.ndarray = None,
    Q_per_sec: np.ndarray = None,
    force_model: "bh.ForceModelConfig" = None,
    alpha: float = 1e-3,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> EstimationResult:
    """
    Unscented Kalman Filter for orbit estimation.
    
    Args:
        x0: Initial state estimate (6,)
        P0: Initial covariance (6, 6)
        epochs: List of measurement epochs
        measurements: Array of measurements (n, 6)
        epoch0: Initial epoch
        R: Measurement noise covariance (6, 6)
        Q_per_sec: Process noise intensity per second (6, 6)
        force_model: Force model config (default: two-body)
        alpha, beta, kappa: UKF tuning parameters
        
    Returns:
        EstimationResult with state/covariance history
    """
    if force_model is None:
        force_model = bh.ForceModelConfig.two_body()
    
    if R is None:
        R = np.diag([100, 100, 100, 0.01, 0.01, 0.01])
    
    if Q_per_sec is None:
        Q_per_sec = np.diag([1e-6]*3 + [1e-10]*3)
    
    n = len(x0)
    x = x0.copy()
    P = P0.copy()
    
    x_history = [x.copy()]
    P_history = [P.copy()]
    epoch_history = [epoch0]
    residuals = []
    
    t_prev = epoch0
    
    for t, y in zip(epochs, measurements):
        dt = float(t - t_prev)
        
        # --- Predict step ---
        if dt > 0:
            # Generate sigma points
            sigmas, Wm, Wc = _sigma_points(x, P, alpha, beta, kappa)
            
            # Propagate each sigma point
            sigmas_pred = np.zeros_like(sigmas)
            for i, sigma in enumerate(sigmas):
                prop = bh.NumericalOrbitPropagator(
                    t_prev, sigma,
                    bh.NumericalPropagationConfig.default(),
                    force_model,
                    None,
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
        residuals.append(innovation.copy())
        x = x + K @ innovation
        P = P - K @ Pyy @ K.T
        
        # Store history
        x_history.append(x.copy())
        P_history.append(P.copy())
        epoch_history.append(t)
        
        t_prev = t
    
    return EstimationResult(
        x=x,
        P=P,
        x_history=x_history,
        P_history=P_history,
        epochs=epoch_history,
        residuals=residuals,
    )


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
