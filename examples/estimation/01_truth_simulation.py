# /// script
# dependencies = ["brahe", "numpy", "matplotlib"]
# ///
"""
Step 1: Generate truth trajectory and simulated ECI measurements.

This script demonstrates:
- Setting up an initial orbital state in ECI (Earth-Centered Inertial)
- Propagating the truth trajectory using two-body dynamics
- Generating simulated measurements with Gaussian noise (1m and 10m cases)
"""

import numpy as np
import matplotlib.pyplot as plt
import brahe as bh

# Add common utilities to path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from common.measurements import generate_truth_and_measurements

# Initialize Brahe
bh.initialize_eop()

print("=" * 60)
print("STEP 1: Truth Trajectory & ECI Measurement Simulation")
print("=" * 60)

# === Define initial conditions in ECI ===
epoch0 = bh.Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, bh.TimeSystem.UTC)

# LEO orbit: 500 km altitude, 45° inclination
oe_true = np.array([
    bh.R_EARTH + 500e3,  # a: semi-major axis (m)
    0.01,               # e: eccentricity
    45.0,                # i: inclination (deg)
    15.0,                # Ω: RAAN (deg)
    30.0,                # ω: argument of perigee (deg)
    0.0,                 # M: mean anomaly (deg)
])

# Convert orbital elements to ECI state vector [x, y, z, vx, vy, vz]
x0_true = bh.state_koe_to_eci(oe_true, bh.AngleFormat.DEGREES)
orbital_period = bh.orbital_period(oe_true[0])

print(f"\nInitial Epoch: {epoch0}")
print(f"Orbital Period: {orbital_period/60:.2f} minutes")
print(f"\nOrbital Elements:")
print(f"  a = {oe_true[0]/1e3:.1f} km")
print(f"  e = {oe_true[1]:.4f}")
print(f"  i = {oe_true[2]:.1f}°")
print(f"\nInitial ECI State Vector:")
print(f"  Position: [{x0_true[0]/1e3:.3f}, {x0_true[1]/1e3:.3f}, {x0_true[2]/1e3:.3f}] km")
print(f"  Velocity: [{x0_true[3]:.3f}, {x0_true[4]:.3f}, {x0_true[5]:.3f}] m/s")

# === Generate truth and measurements with different noise levels ===

# Case 1: 1m position noise (high-precision measurements, e.g., carrier-phase GPS)
truth_1m = generate_truth_and_measurements(
    epoch0, x0_true,
    duration=orbital_period,
    dt=180.0,
    pos_noise_std=1.0,    # 1 m position noise (1-sigma per axis)
    vel_noise_std=0.001,  # 1 mm/s velocity noise (1-sigma per axis)
    seed=42,
)

# Case 2: 10m position noise (typical GPS-like accuracy)
truth_10m = generate_truth_and_measurements(
    epoch0, x0_true,
    duration=orbital_period,
    dt=180.0,
    pos_noise_std=10.0,   # 10 m position noise (1-sigma per axis)
    vel_noise_std=0.01,   # 1 cm/s velocity noise (1-sigma per axis)
    seed=42,
)

print(f"\n{'='*60}")
print("MEASUREMENT SIMULATION SUMMARY")
print(f"{'='*60}")
print(f"Duration: {orbital_period/60:.1f} minutes (1 orbit)")
print(f"Measurement interval: 60 seconds")
print(f"Number of measurements: {len(truth_1m.epochs)}")
print(f"\nNoise Cases (Gaussian, 1-sigma per axis):")
print(f"  Case 1 (High precision): σ_pos = 1 m,  σ_vel = 1 mm/s")
print(f"  Case 2 (GPS-like):       σ_pos = 10 m, σ_vel = 1 cm/s")

# === Compute actual noise statistics ===
print(f"\n{'='*60}")
print("ACTUAL NOISE STATISTICS (from generated data)")
print(f"{'='*60}")

for name, truth in [("1m noise", truth_1m), ("10m noise", truth_10m)]:
    pos_errors = truth.measurements[:, :3] - truth.states_true[:, :3]
    vel_errors = truth.measurements[:, 3:] - truth.states_true[:, 3:]
    
    pos_rms = np.sqrt(np.mean(pos_errors**2, axis=0))
    vel_rms = np.sqrt(np.mean(vel_errors**2, axis=0))
    pos_3d_rms = np.sqrt(np.mean(np.sum(pos_errors**2, axis=1)))
    
    print(f"\n{name}:")
    print(f"  Position RMS (x,y,z): [{pos_rms[0]:.2f}, {pos_rms[1]:.2f}, {pos_rms[2]:.2f}] m")
    print(f"  Position 3D RMS:      {pos_3d_rms:.2f} m")
    print(f"  Velocity RMS (x,y,z): [{vel_rms[0]*1000:.2f}, {vel_rms[1]*1000:.2f}, {vel_rms[2]*1000:.2f}] mm/s")

# === Visualize ===
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

t_minutes_1m = np.arange(len(truth_1m.epochs))    # Measurement indices for 1m case
t_minutes_10m = np.arange(len(truth_10m.epochs))  # Measurement indices for 10m case

# Row 1: 1m noise case
ax = axes[0, 0]
ax.plot(truth_1m.states_true[:, 0]/1e3, truth_1m.states_true[:, 1]/1e3, 'b-', lw=2, label='Truth')
ax.scatter(truth_1m.measurements[:, 0]/1e3, truth_1m.measurements[:, 1]/1e3, 
           c='r', s=15, alpha=0.5, label='Measurements')
ax.set_xlabel('X (km)')
ax.set_ylabel('Y (km)')
ax.set_title('1m Noise: Orbit (X-Y Plane)')
ax.legend()
ax.axis('equal')
ax.grid(True, alpha=0.3)

ax = axes[0, 1]
pos_errors_1m = np.linalg.norm(truth_1m.measurement_noise[:, :3], axis=1)
ax.plot(t_minutes_1m, pos_errors_1m, 'b-', alpha=0.7)
ax.axhline(y=1*np.sqrt(3), color='r', linestyle='--', label=f'Expected 3D: {np.sqrt(3):.2f} m')
ax.set_xlabel('Measurement #')
ax.set_ylabel('Position Error (m)')
ax.set_title('1m Noise: Position Error Magnitude')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_ylim([0, 5])

ax = axes[0, 2]
ax.hist(pos_errors_1m, bins=20, edgecolor='black', alpha=0.7, density=True)
ax.axvline(np.mean(pos_errors_1m), color='r', linestyle='--', label=f'Mean: {np.mean(pos_errors_1m):.2f} m')
ax.set_xlabel('Position Error (m)')
ax.set_ylabel('Density')
ax.set_title('1m Noise: Error Distribution')
ax.legend()
ax.grid(True, alpha=0.3)

# Row 2: 10m noise case
ax = axes[1, 0]
ax.plot(truth_10m.states_true[:, 0]/1e3, truth_10m.states_true[:, 1]/1e3, 'b-', lw=2, label='Truth')
ax.scatter(truth_10m.measurements[:, 0]/1e3, truth_10m.measurements[:, 1]/1e3, 
           c='r', s=15, alpha=0.5, label='Measurements')
ax.set_xlabel('X (km)')
ax.set_ylabel('Y (km)')
ax.set_title('10m Noise: Orbit (X-Y Plane)')
ax.legend()
ax.axis('equal')
ax.grid(True, alpha=0.3)

ax = axes[1, 1]
pos_errors_10m = np.linalg.norm(truth_10m.measurement_noise[:, :3], axis=1)
ax.plot(t_minutes_10m, pos_errors_10m, 'b-', alpha=0.7)
ax.axhline(y=10*np.sqrt(3), color='r', linestyle='--', label=f'Expected 3D: {10*np.sqrt(3):.1f} m')
ax.set_xlabel('Measurement #')
ax.set_ylabel('Position Error (m)')
ax.set_title('10m Noise: Position Error Magnitude')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_ylim([0, 50])

ax = axes[1, 2]
ax.hist(pos_errors_10m, bins=20, edgecolor='black', alpha=0.7, density=True)
ax.axvline(np.mean(pos_errors_10m), color='r', linestyle='--', label=f'Mean: {np.mean(pos_errors_10m):.1f} m')
ax.set_xlabel('Position Error (m)')
ax.set_ylabel('Density')
ax.set_title('10m Noise: Error Distribution')
ax.legend()
ax.grid(True, alpha=0.3)

plt.suptitle('ECI State Measurements with Gaussian Noise', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(Path(__file__).parent / 'output_01_truth.png', dpi=150)
plt.show()

print(f"\n{'='*60}")
print(f"Plot saved to: output_01_truth.png")


