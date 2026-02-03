# /// script
# dependencies = ["brahe", "numpy", "matplotlib"]
# ///
"""
Step 4: Unscented Kalman Filter (UKF) for Orbit Estimation.

This script demonstrates:
- UKF for handling nonlinear dynamics
- Comparison of EKF vs UKF performance
- Effect of initial uncertainty on filter performance
"""

import numpy as np
import matplotlib.pyplot as plt
import brahe as bh
import time

# Add common utilities to path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from common.measurements import (
    generate_truth_and_measurements,
    generate_perturbed_initial_guess,
    compute_estimation_errors,
)
from common.estimators import ekf, ukf

# Initialize Brahe
bh.initialize_eop()

print("=" * 60)
print("STEP 4: Unscented Kalman Filter (UKF)")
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
    pos_noise_std=10.0,
    vel_noise_std=0.01,
    seed=42,
)

print(f"\nGenerated {len(truth.epochs)} measurements")

# === Create perturbed initial guess (larger error to stress-test filters) ===
x0_guess = generate_perturbed_initial_guess(
    x0_true, 
    pos_error=5000.0,   # 5 km - larger error!
    vel_error=5.0,      # 5 m/s - larger error!
    seed=123
)

initial_pos_error = np.linalg.norm(x0_guess[:3] - x0_true[:3])
initial_vel_error = np.linalg.norm(x0_guess[3:] - x0_true[3:])

print(f"\nInitial guess errors (LARGE for stress test):")
print(f"  Position: {initial_pos_error:.1f} m ({initial_pos_error/1000:.1f} km)")
print(f"  Velocity: {initial_vel_error:.3f} m/s")

# === Filter parameters ===
P0 = np.diag([
    25e6, 25e6, 25e6,      # 5 km 1-sigma
    25.0, 25.0, 25.0,      # 5 m/s 1-sigma
])

R = np.diag([100, 100, 100, 0.0001, 0.0001, 0.0001])
Q_per_sec = np.diag([1e-8]*3 + [1e-12]*3)

# === Run both filters ===
print(f"\n{'='*60}")
print("Running EKF...")
t0 = time.time()
result_ekf = ekf(x0_guess, P0, truth.epochs, truth.measurements, epoch0, R, Q_per_sec)
ekf_time = time.time() - t0
print(f"  EKF completed in {ekf_time:.2f} seconds")

print("\nRunning UKF...")
t0 = time.time()
result_ukf = ukf(x0_guess, P0, truth.epochs, truth.measurements, epoch0, R, Q_per_sec)
ukf_time = time.time() - t0
print(f"  UKF completed in {ukf_time:.2f} seconds")

# === Compute errors ===
pos_errors_ekf, vel_errors_ekf = compute_estimation_errors(
    truth, result_ekf.x_history, result_ekf.epochs
)
pos_errors_ukf, vel_errors_ukf = compute_estimation_errors(
    truth, result_ukf.x_history, result_ukf.epochs
)

# === Results ===
print(f"\n{'='*60}")
print("RESULTS COMPARISON")
print(f"{'='*60}")

print(f"\n{'Metric':<25} {'EKF':>15} {'UKF':>15}")
print("-" * 55)
print(f"{'Final Position Error (m)':<25} {pos_errors_ekf[-1]:>15.3f} {pos_errors_ukf[-1]:>15.3f}")
print(f"{'Final Velocity Error (m/s)':<25} {vel_errors_ekf[-1]:>15.6f} {vel_errors_ukf[-1]:>15.6f}")
print(f"{'Computation Time (s)':<25} {ekf_time:>15.2f} {ukf_time:>15.2f}")

# Convergence speed (measurements to reach <100m error)
conv_ekf = np.where(pos_errors_ekf < 100)[0]
conv_ukf = np.where(pos_errors_ukf < 100)[0]
conv_ekf = conv_ekf[0] if len(conv_ekf) > 0 else len(pos_errors_ekf)
conv_ukf = conv_ukf[0] if len(conv_ukf) > 0 else len(pos_errors_ukf)
print(f"{'Meas. to <100m error':<25} {conv_ekf:>15d} {conv_ukf:>15d}")

# === Visualize ===
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Position error comparison
ax = axes[0, 0]
ax.semilogy(range(len(pos_errors_ekf)), pos_errors_ekf, 'b-', linewidth=2, label='EKF')
ax.semilogy(range(len(pos_errors_ukf)), pos_errors_ukf, 'r--', linewidth=2, label='UKF')
ax.axhline(initial_pos_error, color='gray', linestyle=':', alpha=0.5, label='Initial')
ax.set_xlabel('Measurement Number')
ax.set_ylabel('Position Error (m)')
ax.set_title('Position Error: EKF vs UKF')
ax.legend()
ax.grid(True, alpha=0.3)

# Velocity error comparison
ax = axes[0, 1]
ax.semilogy(range(len(vel_errors_ekf)), vel_errors_ekf, 'b-', linewidth=2, label='EKF')
ax.semilogy(range(len(vel_errors_ukf)), vel_errors_ukf, 'r--', linewidth=2, label='UKF')
ax.axhline(initial_vel_error, color='gray', linestyle=':', alpha=0.5, label='Initial')
ax.set_xlabel('Measurement Number')
ax.set_ylabel('Velocity Error (m/s)')
ax.set_title('Velocity Error: EKF vs UKF')
ax.legend()
ax.grid(True, alpha=0.3)

# Covariance comparison
ax = axes[1, 0]
pos_sigma_ekf = np.array([np.sqrt(np.trace(P[:3, :3])) for P in result_ekf.P_history])
pos_sigma_ukf = np.array([np.sqrt(np.trace(P[:3, :3])) for P in result_ukf.P_history])
ax.semilogy(range(len(pos_sigma_ekf)), pos_sigma_ekf, 'b-', linewidth=2, label='EKF')
ax.semilogy(range(len(pos_sigma_ukf)), pos_sigma_ukf, 'r--', linewidth=2, label='UKF')
ax.set_xlabel('Measurement Number')
ax.set_ylabel('Position Uncertainty (RSS, m)')
ax.set_title('Covariance Evolution')
ax.legend()
ax.grid(True, alpha=0.3)

# Innovation comparison
ax = axes[1, 1]
innov_ekf = np.linalg.norm(np.array(result_ekf.residuals)[:, :3], axis=1)
innov_ukf = np.linalg.norm(np.array(result_ukf.residuals)[:, :3], axis=1)
ax.plot(range(len(innov_ekf)), innov_ekf, 'b-', alpha=0.7, label='EKF')
ax.plot(range(len(innov_ukf)), innov_ukf, 'r--', alpha=0.7, label='UKF')
ax.axhline(10*np.sqrt(3), color='k', linestyle=':', label='Expected')
ax.set_xlabel('Measurement Number')
ax.set_ylabel('Position Innovation (m)')
ax.set_title('Innovation Magnitude')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(Path(__file__).parent / 'output_04_ukf.png', dpi=150)
plt.show()

print(f"\nPlot saved to: output_04_ukf.png")

