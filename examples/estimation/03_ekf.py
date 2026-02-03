# /// script
# dependencies = ["brahe", "numpy", "matplotlib"]
# ///
"""
Step 3: Extended Kalman Filter (EKF) for Orbit Estimation.

This script demonstrates:
- Sequential state estimation using EKF
- Covariance evolution over time
- Comparison with batch least squares
"""

import numpy as np
import matplotlib.pyplot as plt
import brahe as bh

# Add common utilities to path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from common.measurements import (
    generate_truth_and_measurements,
    generate_perturbed_initial_guess,
    compute_estimation_errors,
)
from common.estimators import ekf, batch_least_squares

# Initialize Brahe
bh.initialize_eop()

print("=" * 60)
print("STEP 3: Extended Kalman Filter (EKF)")
print("=" * 60)

# === Setup truth trajectory ===
epoch0 = bh.Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, bh.TimeSystem.UTC)

oe_true = np.array([bh.R_EARTH + 500e3, 0.001, 45.0, 15.0, 30.0, 0.0])
x0_true = bh.state_koe_to_eci(oe_true, bh.AngleFormat.DEGREES)
orbital_period = bh.orbital_period(oe_true[0])

# Generate noisy measurements
truth = generate_truth_and_measurements(
    epoch0, x0_true,
    duration=orbital_period,
    dt=60.0,
    pos_noise_std=10.0,   # 10 m position noise
    vel_noise_std=0.01,   # 0.01 m/s velocity noise
    seed=42,
)

print(f"\nGenerated {len(truth.epochs)} measurements over {orbital_period/60:.1f} minutes")
print(f"Measurement noise: 10 m position, 0.01 m/s velocity")

# === Create perturbed initial guess ===
x0_guess = generate_perturbed_initial_guess(x0_true, pos_error=1000.0, vel_error=1.0, seed=123)

initial_pos_error = np.linalg.norm(x0_guess[:3] - x0_true[:3])
initial_vel_error = np.linalg.norm(x0_guess[3:] - x0_true[3:])

print(f"\nInitial guess errors:")
print(f"  Position: {initial_pos_error:.1f} m")
print(f"  Velocity: {initial_vel_error:.3f} m/s")

# === Initial covariance (reflects our uncertainty in the initial guess) ===
P0 = np.diag([
    1e6, 1e6, 1e6,        # Position variance (1 km 1-sigma)
    10.0, 10.0, 10.0,     # Velocity variance (~3 m/s 1-sigma)
])

# Measurement noise covariance (should match actual noise)
R = np.diag([100, 100, 100, 0.0001, 0.0001, 0.0001])  # 10m pos, 0.01 m/s vel

# Process noise (model uncertainty - tune this!)
Q_per_sec = np.diag([1e-8]*3 + [1e-12]*3)  # Very small for two-body

# === Run EKF ===
print(f"\n{'='*60}")
print("Running Extended Kalman Filter...")
print(f"{'='*60}")

result_ekf = ekf(
    x0=x0_guess,
    P0=P0,
    epochs=truth.epochs,
    measurements=truth.measurements,
    epoch0=epoch0,
    R=R,
    Q_per_sec=Q_per_sec,
)

# === Also run Batch LS for comparison ===
print("\nRunning Batch LS for comparison...")
result_batch = batch_least_squares(
    x0_guess=x0_guess,
    epochs=truth.epochs,
    measurements=truth.measurements,
    epoch0=epoch0,
    max_iter=10,
    tol=1e-8,
)

# === Analyze results ===
# Compute errors over time for EKF
pos_errors_ekf, vel_errors_ekf = compute_estimation_errors(
    truth, result_ekf.x_history, result_ekf.epochs
)

print(f"\n{'='*60}")
print("RESULTS")
print(f"{'='*60}")

final_pos_error_ekf = np.linalg.norm(result_ekf.x[:3] - x0_true[:3])
final_vel_error_ekf = np.linalg.norm(result_ekf.x[3:] - x0_true[3:])
final_pos_error_batch = np.linalg.norm(result_batch.x[:3] - x0_true[:3])
final_vel_error_batch = np.linalg.norm(result_batch.x[3:] - x0_true[3:])

print(f"\nFinal Position Error:")
print(f"  EKF:      {final_pos_error_ekf:.3f} m")
print(f"  Batch LS: {final_pos_error_batch:.3f} m")

print(f"\nFinal Velocity Error:")
print(f"  EKF:      {final_vel_error_ekf:.6f} m/s")
print(f"  Batch LS: {final_vel_error_batch:.6f} m/s")

# Final covariance
pos_sigma_ekf = np.sqrt(np.diag(result_ekf.P)[:3])
print(f"\nEKF Final 1-sigma Position Uncertainty:")
print(f"  [{pos_sigma_ekf[0]:.3f}, {pos_sigma_ekf[1]:.3f}, {pos_sigma_ekf[2]:.3f}] m")

# === Visualize ===
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Position error evolution
ax = axes[0, 0]
t_minutes = np.arange(len(pos_errors_ekf))  # Already in measurement indices
ax.semilogy(t_minutes, pos_errors_ekf, 'b-', linewidth=2, label='EKF')
ax.axhline(final_pos_error_batch, color='r', linestyle='--', label='Batch LS (final)')
ax.axhline(initial_pos_error, color='gray', linestyle=':', label='Initial guess')
ax.set_xlabel('Measurement Number')
ax.set_ylabel('Position Error (m)')
ax.set_title('Position Error Convergence')
ax.legend()
ax.grid(True, alpha=0.3)

# Velocity error evolution
ax = axes[0, 1]
ax.semilogy(t_minutes, vel_errors_ekf, 'b-', linewidth=2, label='EKF')
ax.axhline(final_vel_error_batch, color='r', linestyle='--', label='Batch LS (final)')
ax.axhline(initial_vel_error, color='gray', linestyle=':', label='Initial guess')
ax.set_xlabel('Measurement Number')
ax.set_ylabel('Velocity Error (m/s)')
ax.set_title('Velocity Error Convergence')
ax.legend()
ax.grid(True, alpha=0.3)

# Covariance evolution (position)
ax = axes[1, 0]
pos_sigmas = np.array([np.sqrt(np.diag(P)[:3]) for P in result_ekf.P_history])
ax.semilogy(range(len(pos_sigmas)), pos_sigmas[:, 0], 'b-', label='σ_x')
ax.semilogy(range(len(pos_sigmas)), pos_sigmas[:, 1], 'g-', label='σ_y')
ax.semilogy(range(len(pos_sigmas)), pos_sigmas[:, 2], 'r-', label='σ_z')
ax.set_xlabel('Measurement Number')
ax.set_ylabel('Position 1-σ (m)')
ax.set_title('Position Covariance Evolution')
ax.legend()
ax.grid(True, alpha=0.3)

# Innovation (measurement residual) analysis
ax = axes[1, 1]
residuals = np.array(result_ekf.residuals)
pos_residuals = np.linalg.norm(residuals[:, :3], axis=1)
ax.plot(range(len(pos_residuals)), pos_residuals, 'b-', alpha=0.7)
ax.axhline(10*np.sqrt(3), color='r', linestyle='--', 
           label=f'Expected (3σ): {10*np.sqrt(3):.1f} m')
ax.set_xlabel('Measurement Number')
ax.set_ylabel('Position Innovation (m)')
ax.set_title('EKF Innovations (should be ~noise level)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(Path(__file__).parent / 'output_03_ekf.png', dpi=150)
plt.show()

print(f"\nPlot saved to: output_03_ekf.png")

