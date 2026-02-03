# /// script
# dependencies = ["brahe", "numpy", "matplotlib"]
# ///
"""
Step 2: Batch Least Squares Orbit Determination.

This script demonstrates:
- Setting up a batch least squares estimator
- Estimating initial state from measurements
- Analyzing convergence and estimation accuracy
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
from common.estimators import batch_least_squares

# Initialize Brahe
bh.initialize_eop()

print("=" * 60)
print("STEP 2: Batch Least Squares Estimation")
print("=" * 60)

# === Setup truth trajectory ===
epoch0 = bh.Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, bh.TimeSystem.UTC)

oe_true = np.array([bh.R_EARTH + 500e3, 0.001, 45.0, 15.0, 30.0, 0.0])
x0_true = bh.state_koe_to_eci(oe_true, bh.AngleFormat.DEGREES)
orbital_period = bh.orbital_period(oe_true[0])

# Generate measurements (try both perfect and noisy)
USE_NOISY_MEASUREMENTS = False  # Toggle this to experiment!

if USE_NOISY_MEASUREMENTS:
    truth = generate_truth_and_measurements(
        epoch0, x0_true,
        duration=orbital_period,
        dt=60.0,
        pos_noise_std=10.0,
        vel_noise_std=0.01,
        seed=42,
    )
    print("\nUsing NOISY measurements (10m pos, 0.01 m/s vel)")
else:
    truth = generate_truth_and_measurements(
        epoch0, x0_true,
        duration=orbital_period,
        dt=60.0,
        pos_noise_std=0.0,
        vel_noise_std=0.0,
        seed=42,
    )
    print("\nUsing PERFECT measurements (no noise)")

# === Create perturbed initial guess ===
x0_guess = generate_perturbed_initial_guess(
    x0_true,
    pos_error=1000.0,  # 1 km position error
    vel_error=1.0,     # 1 m/s velocity error
    seed=123,
)

initial_pos_error = np.linalg.norm(x0_guess[:3] - x0_true[:3])
initial_vel_error = np.linalg.norm(x0_guess[3:] - x0_true[3:])

print(f"\nInitial guess errors:")
print(f"  Position: {initial_pos_error:.1f} m")
print(f"  Velocity: {initial_vel_error:.3f} m/s")

# === Run Batch Least Squares ===
print(f"\n{'='*60}")
print("Running Batch Least Squares...")
print(f"{'='*60}")

result = batch_least_squares(
    x0_guess=x0_guess,
    epochs=truth.epochs,
    measurements=truth.measurements,
    epoch0=epoch0,
    max_iter=10,
    tol=1e-8,
)

# === Analyze results ===
final_pos_error = np.linalg.norm(result.x[:3] - x0_true[:3])
final_vel_error = np.linalg.norm(result.x[3:] - x0_true[3:])

print(f"\n{'='*60}")
print("RESULTS")
print(f"{'='*60}")
print(f"\nFinal estimation errors:")
print(f"  Position: {final_pos_error:.6f} m")
print(f"  Velocity: {final_vel_error:.9f} m/s")

print(f"\nImprovement:")
print(f"  Position: {initial_pos_error/final_pos_error:.1f}x better")
print(f"  Velocity: {initial_vel_error/final_vel_error:.1f}x better")

# Covariance analysis
pos_sigma = np.sqrt(np.diag(result.P)[:3])
vel_sigma = np.sqrt(np.diag(result.P)[3:])
print(f"\nEstimated 1-sigma uncertainties (from covariance):")
print(f"  Position: [{pos_sigma[0]:.3e}, {pos_sigma[1]:.3e}, {pos_sigma[2]:.3e}] m")
print(f"  Velocity: [{vel_sigma[0]:.3e}, {vel_sigma[1]:.3e}, {vel_sigma[2]:.3e}] m/s")

# === Visualize convergence ===
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Convergence: position error
ax = axes[0, 0]
pos_errors = [np.linalg.norm(x[:3] - x0_true[:3]) for x in result.x_history]
ax.semilogy(range(len(pos_errors)), pos_errors, 'bo-', markersize=8)
ax.set_xlabel('Iteration')
ax.set_ylabel('Position Error (m)')
ax.set_title('Batch LS Convergence: Position')
ax.grid(True, alpha=0.3)

# Convergence: velocity error
ax = axes[0, 1]
vel_errors = [np.linalg.norm(x[3:] - x0_true[3:]) for x in result.x_history]
ax.semilogy(range(len(vel_errors)), vel_errors, 'ro-', markersize=8)
ax.set_xlabel('Iteration')
ax.set_ylabel('Velocity Error (m/s)')
ax.set_title('Batch LS Convergence: Velocity')
ax.grid(True, alpha=0.3)

# Post-fit residuals (combined position)
ax = axes[1, 0]
residuals = np.array(result.residuals)
t_minutes = np.arange(len(residuals)) * 60 / 60
ax.plot(t_minutes, residuals[:, 0], 'b-', alpha=0.7, label='X')
ax.plot(t_minutes, residuals[:, 1], 'g-', alpha=0.7, label='Y')
ax.plot(t_minutes, residuals[:, 2], 'r-', alpha=0.7, label='Z')
ax.set_xlabel('Time (minutes)')
ax.set_ylabel('Position Residual (m)')
ax.set_title('Post-Fit Position Residuals')
ax.legend()
ax.grid(True, alpha=0.3)

# Residual histogram
ax = axes[1, 1]
pos_residuals = np.linalg.norm(residuals[:, :3], axis=1)
ax.hist(pos_residuals, bins=20, edgecolor='black', alpha=0.7)
ax.axvline(np.mean(pos_residuals), color='r', linestyle='--', 
           label=f'Mean: {np.mean(pos_residuals):.2f} m')
ax.set_xlabel('Position Residual Magnitude (m)')
ax.set_ylabel('Count')
ax.set_title('Residual Distribution')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(Path(__file__).parent / 'output_02_batch_ls.png', dpi=150)

# === New: 2x3 Residual Plot with 3-sigma Covariance Bounds ===
# This shows the estimation error (estimated - truth) at each epoch
# with propagated covariance bounds

print("\nGenerating residual plot with covariance bounds...")

# Propagate estimated state and covariance to all measurement epochs
# and compute errors relative to truth

# Create propagator from estimated initial state with STM
force_model = bh.ForceModelConfig.two_body()
prop_est = bh.NumericalOrbitPropagator(
    epoch0, result.x,
    bh.NumericalPropagationConfig.default().with_stm(),
    force_model,
    None,
)

# Also propagate truth for comparison
prop_truth = bh.NumericalOrbitPropagator(
    epoch0, x0_true,
    bh.NumericalPropagationConfig.default(),
    force_model,
    None,
)

# Collect estimation errors and propagated covariance at each epoch
errors = []  # (estimated - truth) at each epoch
sigmas_3 = []  # 3-sigma bounds at each epoch

P0_est = result.P  # Initial covariance

for t in truth.epochs:
    # Propagate estimated state
    prop_est.propagate_to(t)
    x_est = prop_est.current_state()
    Phi = prop_est.stm()  # STM from epoch0 to t
    
    # Propagate truth
    prop_truth.propagate_to(t)
    x_truth = prop_truth.current_state()
    
    # Estimation error at this epoch
    error = x_est - x_truth
    errors.append(error)
    
    # Propagate covariance: P(t) = Phi * P0 * Phi^T
    P_t = Phi @ P0_est @ Phi.T
    sigma_t = np.sqrt(np.diag(P_t))
    sigmas_3.append(3 * sigma_t)

errors = np.array(errors)
sigmas_3 = np.array(sigmas_3)
t_minutes = np.array([(t - epoch0) / 60.0 for t in truth.epochs])

# Create 2x3 figure: Row 1 = Position (X,Y,Z), Row 2 = Velocity (Vx,Vy,Vz)
fig2, axes2 = plt.subplots(2, 3, figsize=(15, 8))

labels = ['X', 'Y', 'Z', 'Vx', 'Vy', 'Vz']
units = ['m', 'm', 'm', 'm/s', 'm/s', 'm/s']
colors = ['tab:blue', 'tab:green', 'tab:red', 'tab:blue', 'tab:green', 'tab:red']

for i in range(6):
    row = 0 if i < 3 else 1
    col = i % 3
    ax = axes2[row, col]
    
    # Plot error
    ax.plot(t_minutes, errors[:, i], color=colors[i], linewidth=1.5, label='Error')
    
    # Plot 3-sigma bounds
    ax.fill_between(t_minutes, -sigmas_3[:, i], sigmas_3[:, i], 
                    color=colors[i], alpha=0.2, label='±3σ bound')
    ax.plot(t_minutes, sigmas_3[:, i], color=colors[i], linestyle='--', 
            linewidth=0.8, alpha=0.7)
    ax.plot(t_minutes, -sigmas_3[:, i], color=colors[i], linestyle='--', 
            linewidth=0.8, alpha=0.7)
    
    ax.axhline(0, color='black', linewidth=0.5, alpha=0.5)
    ax.set_xlabel('Time (minutes)')
    ax.set_ylabel(f'{labels[i]} Error ({units[i]})')
    ax.set_title(f'{labels[i]} Estimation Error with 3σ Bounds')
    ax.grid(True, alpha=0.3)
    
    if i == 0 or i == 3:
        ax.legend(loc='upper right', fontsize=8)

# Add overall title
fig2.suptitle('Post-Fit Estimation Errors with Propagated 3σ Covariance Bounds\n'
              '(Error should remain within bounds for consistent estimation)', 
              fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(Path(__file__).parent / 'output_02_residuals_with_covariance.png', dpi=150)
plt.show()

print(f"\nPlots saved to:")
print(f"  - output_02_batch_ls.png")
print(f"  - output_02_residuals_with_covariance.png")

