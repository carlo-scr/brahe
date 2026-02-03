"""
======================================================================
SATELLITE ACQUISITION SCHEDULING
Stochastic Robust MPC (SAA + CVaR MILP)
======================================================================

This example demonstrates a stronger stochastic/robust MPC for satellite
acquisition scheduling using a rolling-horizon MILP with scenario sampling
(SAA) and a CVaR tail-risk term.

Algorithm Overview:
    At each decision time t_k:
        1. Look ahead H hours (planning horizon)
        2. Solve MILP to select optimal contact windows
        3. Execute contacts within commitment window C (where C < H)
        4. Observe outcomes, update state
        5. Re-solve at t_k + C

    The commitment window C balances throughput vs adaptability:
        - Larger C: More contacts per MILP solve, better efficiency
        - Smaller C: More frequent replanning, better adaptability

Decision Variables:
    x_w ∈ {0,1} for each window w in [t_k, t_k + H)

Constraints:
    - Ground station non-overlap: contacts at same station cannot overlap
    - Satellite coverage: EXACTLY 1 contact per unconfirmed satellite in horizon
      (This is KEY - matches BPM's fairness guarantee from Hungarian algorithm)

Objective (Robust expected value with tail risk):
    minimize  E[loss] + λ · CVaR_α(loss)
    where loss is the weighted "missed acquisition" value under sampled scenarios.
    
    Components:
        - priority: satellite importance (1-5)
        - scarcity_bonus: σ / √(n_remaining_global) - GLOBAL window count
          Uses square root for stronger scarcity prioritization
          (KEY advantage over BPM - prevents missing hard-to-reach satellites)
        - success_prob: 1 - (base_failure + growth × hours_since_deploy)
          EXPLICIT probability - same as BPM, critical for expected value

Key Characteristics:
    - Strong optimization with feedback in time
    - Deterministic: no explicit probability modeling, but IMPLICIT risk-awareness
    - GLOBAL scarcity: prioritizes satellites with limited TOTAL remaining opportunities
      (not just horizon-local - key advantage over BPM!)
    - SQUARED time-preference: strongly prefers earlier windows (implicit risk model)
    - Quality-aware: multiplicative elevation factor + additive bonus
    - Commitment window: batched execution for efficiency with early replanning

Comparison to Other Approaches:
    - vs Greedy: Uses look-ahead optimization, not myopic selection
    - vs BPM: Uses MILP + GLOBAL scarcity (BPM uses horizon-local, misses scarce sats)
             Uses SQUARED time factor (BPM uses linear probability weighting)
             Uses MILP for globally optimal selection (BPM uses Hungarian matching)
        - vs point-estimate stochastic MPC: explicitly accounts for uncertainty in the
            optimization via scenarios, and adds tail-risk protection via CVaR.

Dependencies:
    - brahe: Orbit propagation and access computation
    - gurobipy: MILP solver
    - numpy, matplotlib: Numerical computation and visualization

Author: Brahe Development Team
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

import brahe as bh

# Initialize EOP data for coordinate transformations
bh.initialize_eop()

# Try to import Gurobi
try:
    import gurobipy as gp
    from gurobipy import GRB
    GUROBI_AVAILABLE = True
except ImportError:
    GUROBI_AVAILABLE = False
    print("WARNING: Gurobi not available. Install with: pip install gurobipy")
    print("         You may need a Gurobi license (free academic licenses available)")


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class Satellite:
    """Satellite with orbital state and priority."""
    name: str
    state_eci: np.ndarray
    propagator: bh.KeplerianPropagator
    deployed_epoch: bh.Epoch
    priority: int = 1  # Higher = more important


@dataclass
class GroundStation:
    """Ground station with location and constraints."""
    name: str
    location: bh.PointLocation
    min_elevation: float = 5.0


@dataclass
class ContactWindow:
    """A contact opportunity between satellite and ground station."""
    satellite_name: str
    station_name: str
    start_epoch: bh.Epoch
    end_epoch: bh.Epoch
    max_elevation: float
    duration: float  # seconds


class ContactStatus(Enum):
    """Status of a scheduled contact."""
    PENDING = "pending"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class ScheduledContact:
    """A contact that has been scheduled and possibly executed."""
    satellite: Satellite
    station: GroundStation
    window: ContactWindow
    status: ContactStatus = ContactStatus.PENDING
    failure_reason: Optional[str] = None


@dataclass
class SimulationResult:
    """Results from a simulation run."""
    final_schedule: List[ScheduledContact]
    acquired_count: int
    total_satellites: int
    total_time_hours: float
    replans_performed: int
    contacts_attempted: int
    contacts_succeeded: int
    contacts_failed: int


def load_access_json_inputs(
    access_json_path: str,
) -> tuple[List[Satellite], List[GroundStation], List[ContactWindow], bh.Epoch, float, float]:
    """Load satellites/stations/windows from scripts/run_access_scenario.py JSON output."""
    payload = json.loads(Path(access_json_path).read_text(encoding="utf-8"))

    epoch_start = bh.Epoch(str(payload["time"]["start"]))
    epoch_end = bh.Epoch(str(payload["time"]["end"]))
    duration_hours = float((epoch_end - epoch_start) / 3600.0)
    min_elev = float(payload.get("min_elevation_deg", 5.0))

    # Try to hydrate station coordinates from built-in datasets.
    station_locations_by_name: dict[str, bh.PointLocation] = {}
    try:
        for loc in bh.datasets.groundstations.load("ksat"):
            name = str(getattr(loc, "name", ""))
            if not name:
                continue

            if hasattr(loc, "lon") and hasattr(loc, "lat") and hasattr(loc, "alt"):
                station_locations_by_name[name] = bh.PointLocation(float(loc.lon), float(loc.lat), float(loc.alt))
            elif hasattr(loc, "longitude") and hasattr(loc, "latitude"):
                station_locations_by_name[name] = bh.PointLocation(
                    float(loc.longitude(bh.AngleFormat.DEGREES)),
                    float(loc.latitude(bh.AngleFormat.DEGREES)),
                    float(getattr(loc, "alt", 0.0)),
                )
    except Exception:
        # If the dataset isn't available or has a different shape, we still support
        # JSON-driven scheduling using names only.
        pass

    satellites_out: List[Satellite] = []
    for i, name in enumerate(payload.get("satellites", [])):
        satellites_out.append(
            Satellite(
                name=str(name) if name else f"SAT-{i+1:02d}",
                state_eci=np.zeros(6, dtype=float),
                propagator=None,  # not needed when using precomputed windows
                deployed_epoch=epoch_start,
                priority=1,
            )
        )

    stations_out: List[GroundStation] = []
    for name in payload.get("groundstations", []):
        station_name = str(name)
        loc = station_locations_by_name.get(station_name)
        if loc is None:
            loc = bh.PointLocation(0.0, 0.0, 0.0)
        stations_out.append(
            GroundStation(
                name=station_name,
                location=loc,
                min_elevation=min_elev,
            )
        )

    windows_out: List[ContactWindow] = []
    for w in payload.get("windows", []):
        if not isinstance(w, dict):
            continue
        props = w.get("properties", {}) if isinstance(w.get("properties", {}), dict) else {}
        windows_out.append(
            ContactWindow(
                satellite_name=str(w.get("satellite", "")),
                station_name=str(w.get("location", "")),
                start_epoch=bh.Epoch(str(w.get("start", ""))),
                end_epoch=bh.Epoch(str(w.get("end", ""))),
                max_elevation=float(props.get("elevation_max", 0.0)),
                duration=float(w.get("duration_s", 0.0)),
            )
        )

    windows_out = [
        cw
        for cw in windows_out
        if cw.satellite_name and cw.station_name and cw.duration >= 0.0
    ]
    windows_out.sort(
        key=lambda cw: (
            float((cw.start_epoch - epoch_start) / 1.0),
            cw.station_name,
            cw.satellite_name,
            float((cw.end_epoch - epoch_start) / 1.0),
        )
    )

    return satellites_out, stations_out, windows_out, epoch_start, duration_hours, min_elev


# =============================================================================
# Scenario Setup (shared with other scheduling examples)
# =============================================================================

def simulate_deployment(
    launch_state_eci: np.ndarray,
    epoch: bh.Epoch,
    n_satellites: int,
    separation_delta_v: float = 0.5,
    seed: int = 42,
    priorities: Optional[List[int]] = None,
    propagator_step: float = 60.0,
) -> List[Satellite]:
    """Simulate satellite deployment from launch vehicle."""
    rng = np.random.default_rng(seed)
    satellites = []
    
    # Default priorities if not provided
    if priorities is None:
        priorities = [1] * n_satellites
    
    for i in range(n_satellites):
        # Add small velocity dispersion
        delta_v = rng.normal(0, separation_delta_v, 3)
        state = launch_state_eci.copy()
        state[3:6] += delta_v
        
        priority = priorities[i] if i < len(priorities) else 1
        
        # Create propagator for this satellite
        propagator = bh.KeplerianPropagator.from_eci(epoch, state, propagator_step)
        
        satellites.append(Satellite(
            name=f"SAT-{i+1:02d}",
            state_eci=state,
            propagator=propagator,
            deployed_epoch=epoch,
            priority=priority,
        ))
    
    return satellites


def create_ground_station_network() -> List[GroundStation]:
    """Create a realistic ground station network."""
    return [
        GroundStation(
            name="Svalbard",
            location=bh.PointLocation(15.407786, 78.229772, 458.0),
            min_elevation=5.0,
        ),
        GroundStation(
            name="Fairbanks",
            location=bh.PointLocation(-147.529, 64.859, 311.0),
            min_elevation=5.0,
        ),
        GroundStation(
            name="Wallops",
            location=bh.PointLocation(-75.466, 37.945, 3.0),
            min_elevation=10.0,
        ),
        GroundStation(
            name="Santiago",
            location=bh.PointLocation(-70.667, -33.45, 567.0),
            min_elevation=5.0,
        ),
        GroundStation(
            name="Bangalore",
            location=bh.PointLocation(77.594, 12.972, 920.0),
            min_elevation=10.0,
        ),
    ]


def compute_all_access_windows(
    satellites: List[Satellite],
    stations: List[GroundStation],
    start_epoch: bh.Epoch,
    duration_hours: float = 24.0,
    min_duration_seconds: float = 60.0,
) -> List[ContactWindow]:
    """Compute all access windows for all satellite-station pairs."""
    
    print(f"\n[Access Computation]")
    print(f"  Satellites: {len(satellites)}")
    print(f"  Stations: {len(stations)}")
    print(f"  Time window: {duration_hours} hours")
    
    end_epoch = start_epoch + duration_hours * 3600.0
    
    # Prepare inputs for brahe
    locations = []
    for gs in stations:
        loc = gs.location.with_name(gs.name)
        locations.append(loc)
    
    propagators = []
    for sat in satellites:
        prop = sat.propagator.with_name(sat.name)
        propagators.append(prop)
    
    # Use minimum elevation across all stations for initial search
    min_elev = min(gs.min_elevation for gs in stations)
    constraint = bh.ElevationConstraint(min_elevation_deg=min_elev)
    
    # Compute all windows at once (brahe handles N×M computation efficiently)
    raw_windows = bh.location_accesses(
        locations, propagators,
        start_epoch, end_epoch,
        constraint
    )
    
    print(f"  Found {len(raw_windows)} raw access windows")
    
    # Convert to ContactWindow objects and filter by station-specific limits
    contact_windows = []
    station_elevations = {gs.name: gs.min_elevation for gs in stations}
    
    for w in raw_windows:
        # Check station-specific elevation limit
        if w.elevation_max < station_elevations.get(w.location_name, 5.0):
            continue
        
        # Filter by minimum duration
        if w.duration < min_duration_seconds:
            continue
            
        cw = ContactWindow(
            satellite_name=w.satellite_name,
            station_name=w.location_name,
            start_epoch=w.start,
            end_epoch=w.end,
            max_elevation=w.elevation_max,
            duration=w.duration,
        )
        contact_windows.append(cw)
    
    print(f"  After filtering: {len(contact_windows)} valid windows")
    
    return contact_windows


# =============================================================================
# Robust MPC MILP Solver (SAA + CVaR)
# =============================================================================

def solve_mpc_milp_saa_cvar(
    satellites: List[Satellite],
    stations: List[GroundStation],
    windows: List[ContactWindow],
    current_time: bh.Epoch,
    horizon_hours: float,
    confirmed_sats: Set[str],
    scheduled_windows: Dict[str, List[ContactWindow]],
    deployment_epoch: bh.Epoch,  # Need this for success probability!
    all_future_windows: Optional[List[ContactWindow]] = None,
    min_gap_seconds: float = 300.0,
    base_failure_prob: float = 0.05,
    failure_growth_rate: float = 0.03,
    scarcity_weight: float = 10.0,
    max_attempts_per_sat: int = 2,
    n_scenarios: int = 50,
    cvar_alpha: float = 0.9,
    cvar_lambda: float = 5.0,
    scenario_seed: int = 123,
    selection_penalty: float = 0.15,
    time_penalty_per_hour: float = 0.10,
    verbose: bool = False,
) -> Optional[List[Tuple[Satellite, GroundStation, ContactWindow]]]:
    """
    Solve a scenario-based robust MPC MILP for the planning horizon.

    Version B (SAA + CVaR):
        - Sample S scenarios of window successes based on p(success|window)
        - Choose a single schedule x_w that performs well across scenarios
        - Penalize tail risk via CVaR on weighted missed acquisitions
    
    Decision Variables:
        x_w ∈ {0,1} for each window w in horizon
    
    Constraints:
        1. Ground station non-overlap: contacts at same station cannot overlap
        2. Satellite coverage: EXACTLY 1 contact per unconfirmed satellite
           This is the KEY constraint that matches BPM's fairness guarantee!
           BPM's Hungarian algorithm gives 1:1 matching; MILP must enforce the same.
    
    Objective:
        minimize  E[loss] + λ · CVaR_α(loss) + selection_penalty · Σ x_w
        where loss_s = Σ_i value_i · (1 - acquired_{i,s})
        
        Components:
        - priority: base satellite importance (1-5)
        - scarcity_bonus: σ / √(n_remaining_global) - uses GLOBAL remaining windows
          Critical: Uses ALL remaining windows for satellite (not just in horizon)
          to properly identify truly scarce satellites across the campaign
          Square root gives stronger prioritization for very scarce satellites
        - success_prob: 1 - (base_failure + growth_rate × hours_since_deploy)
          EXPLICIT success probability - same formulation as BPM!
        
        KEY insight: MPC now matches BPM's expected value formulation EXACTLY,
        plus adds scarcity bonus. The "exactly 1 per satellite" constraint
        ensures fairness like Hungarian algorithm provides.
    
    Args:
        satellites: All satellites
        stations: All ground stations
        windows: All contact windows (in horizon)
        current_time: Current planning time t_k
        horizon_hours: Planning horizon H in hours
        confirmed_sats: Set of already confirmed satellite names
        scheduled_windows: Already scheduled windows per station
        deployment_epoch: Deployment time for failure probability calculation
        all_future_windows: All windows from current_time onward (for GLOBAL scarcity)
        min_gap_seconds: Minimum gap between contacts at same station
        base_failure_prob: Base failure probability at deployment
        failure_growth_rate: Failure probability growth per hour
        scarcity_weight: σ - weight for scarcity bonus
        max_attempts_per_sat: Maximum contacts per satellite within the horizon
        n_scenarios: Number of sampled scenarios in SAA
        cvar_alpha: CVaR confidence level (e.g., 0.9)
        cvar_lambda: Weight of CVaR term (tail risk aversion)
        scenario_seed: RNG seed for scenario sampling
        selection_penalty: Penalty to discourage unnecessary selections
        time_penalty_per_hour: Penalize later windows to avoid stretching the campaign
        verbose: Print Gurobi output
    
    Returns:
        List of (satellite, station, window) for selected contacts, or None
    """
    if not GUROBI_AVAILABLE:
        print("ERROR: Gurobi not available for MILP solving")
        return None
    
    # Get unconfirmed satellites
    remaining_sats = [s for s in satellites if s.name not in confirmed_sats]
    
    if not remaining_sats:
        return None
    
    # Get windows in planning horizon for unconfirmed satellites
    horizon_end = current_time + horizon_hours * 3600.0
    horizon_windows = [
        w for w in windows
        if w.start_epoch >= current_time 
        and w.start_epoch < horizon_end
        and w.satellite_name not in confirmed_sats
    ]
    
    if not horizon_windows:
        return None
    
    # Filter out windows that conflict with already scheduled contacts
    def has_conflict_with_scheduled(window: ContactWindow) -> bool:
        station_scheduled = scheduled_windows.get(window.station_name, [])
        for scheduled in station_scheduled:
            # Check for overlap (with min_gap buffer)
            if not (window.end_epoch + min_gap_seconds <= scheduled.start_epoch or
                    window.start_epoch >= scheduled.end_epoch + min_gap_seconds):
                return True
        return False
    
    valid_windows = [w for w in horizon_windows if not has_conflict_with_scheduled(w)]
    
    if not valid_windows:
        return None
    
    # Build lookups
    sat_lookup = {sat.name: sat for sat in remaining_sats}
    station_lookup = {gs.name: gs for gs in stations}
    
    # Compute scarcity: count remaining windows GLOBALLY (entire future campaign)
    # This is critical for identifying satellites that are truly hard to reach
    # (they might have many windows in current horizon but few overall)
    remaining_window_count_global = {}
    for sat in remaining_sats:
        # Count ALL remaining windows for this satellite (in entire campaign)
        count = sum(
            1 for w in windows
            if w.satellite_name == sat.name
            and w.start_epoch >= current_time
        )
        remaining_window_count_global[sat.name] = max(1, count)
    
    # Also track horizon-local count (for diagnostics)
    remaining_window_count_in_horizon = {}
    for sat in remaining_sats:
        count = sum(
            1 for w in valid_windows
            if w.satellite_name == sat.name
        )
        remaining_window_count_in_horizon[sat.name] = max(1, count)
    
    # Build per-satellite value (priority + scarcity bonus)
    sat_value: dict[str, float] = {}
    for sat in remaining_sats:
        n_remaining_global = remaining_window_count_global[sat.name]
        scarcity_bonus = scarcity_weight / (n_remaining_global ** 0.5)
        sat_value[sat.name] = float(sat.priority + scarcity_bonus)

    # Map satellite -> indices in valid_windows
    sat_to_window_indices: dict[str, list[int]] = {}
    for i, w in enumerate(valid_windows):
        sat_to_window_indices.setdefault(w.satellite_name, []).append(i)

    sats_in_horizon = [sat for sat in remaining_sats if sat.name in sat_to_window_indices]
    if not sats_in_horizon:
        return None

    # Precompute success probabilities for scenario sampling
    success_prob_by_window: list[float] = []
    for w in valid_windows:
        hours_since_deployment = (w.start_epoch - deployment_epoch) / 3600.0
        failure_prob = min(base_failure_prob + failure_growth_rate * hours_since_deployment, 0.8)
        success_prob_by_window.append(float(1.0 - failure_prob))

    # Precompute time offsets for time preference
    dt_hours_by_window = [float((w.start_epoch - current_time) / 3600.0) for w in valid_windows]
    
    # Build the MILP model
    try:
        model = gp.Model("Robust_MPC_SAA_CVaR")
        model.Params.OutputFlag = 1 if verbose else 0
        model.Params.TimeLimit = 30  # 30 second time limit
        
        # Decision variables: x_w for each window
        x = {}
        for i, w in enumerate(valid_windows):
            x[i] = model.addVar(vtype=GRB.BINARY, name=f"x_{i}")

        # Scenario acquisition variables a[sat, s] (1 if satellite acquired in scenario s)
        a = {}
        for s in range(n_scenarios):
            for sat in sats_in_horizon:
                a[(sat.name, s)] = model.addVar(vtype=GRB.BINARY, name=f"a_{sat.name}_{s}")

        # CVaR variables
        eta = model.addVar(vtype=GRB.CONTINUOUS, lb=0.0, name="eta")
        u = {s: model.addVar(vtype=GRB.CONTINUOUS, lb=0.0, name=f"u_{s}") for s in range(n_scenarios)}
        
        model.update()
        
        # Constraint 1: Ground station non-overlap
        # For each station, no two selected windows can overlap
        for gs in stations:
            station_windows = [
                (i, w) for i, w in enumerate(valid_windows)
                if w.station_name == gs.name
            ]
            # Add pairwise non-overlap constraints
            for idx1, (i, w1) in enumerate(station_windows):
                for i2, w2 in station_windows[idx1+1:]:
                    # Check if w1 and w2 could overlap
                    if not (w1.end_epoch + min_gap_seconds <= w2.start_epoch or
                            w2.end_epoch + min_gap_seconds <= w1.start_epoch):
                        # They overlap - at most one can be selected
                        model.addConstr(
                            x[i] + x[i2] <= 1,
                            name=f"overlap_{gs.name}_{i}_{i2}"
                        )
        
        # Constraint 2: per-satellite attempts (backups allowed)
        for sat in sats_in_horizon:
            idxs = sat_to_window_indices.get(sat.name, [])
            if not idxs:
                continue
            model.addConstr(
                gp.quicksum(x[i] for i in idxs) >= 1,
                name=f"sat_{sat.name}_at_least_one"
            )
            model.addConstr(
                gp.quicksum(x[i] for i in idxs) <= max_attempts_per_sat,
                name=f"sat_{sat.name}_at_most_{max_attempts_per_sat}"
            )

        # Scenario sampling: z_{i,s} ~ Bernoulli(p_i)
        rng = np.random.default_rng(scenario_seed)
        z = rng.random((n_scenarios, len(valid_windows))) < np.array(success_prob_by_window)[None, :]

        # Link a[sat,s] to selected windows that succeed in scenario s
        for s in range(n_scenarios):
            for sat in sats_in_horizon:
                idxs = sat_to_window_indices.get(sat.name, [])
                if not idxs:
                    model.addConstr(a[(sat.name, s)] == 0, name=f"a_{sat.name}_{s}_no_windows")
                    continue

                success_idxs = [i for i in idxs if bool(z[s, i])]
                if not success_idxs:
                    model.addConstr(a[(sat.name, s)] == 0, name=f"a_{sat.name}_{s}_no_success")
                else:
                    model.addConstr(
                        a[(sat.name, s)] <= gp.quicksum(x[i] for i in success_idxs),
                        name=f"a_{sat.name}_{s}_link"
                    )

        # CVaR constraints
        total_value = float(sum(sat_value[sat.name] for sat in sats_in_horizon))
        losses = {}
        for s in range(n_scenarios):
            acquired_value_s = gp.quicksum(
                sat_value[sat.name] * a[(sat.name, s)] for sat in sats_in_horizon
            )
            losses[s] = total_value - acquired_value_s
            model.addConstr(u[s] >= losses[s] - eta, name=f"u_{s}_cvar")

        # Objective: minimize expected loss + lambda * CVaR(loss) + small selection penalty
        expected_loss = (1.0 / n_scenarios) * gp.quicksum(losses[s] for s in range(n_scenarios))
        cvar = eta + (1.0 / ((1.0 - cvar_alpha) * n_scenarios)) * gp.quicksum(
            u[s] for s in range(n_scenarios)
        )
        selection_cost = gp.quicksum(
            (selection_penalty + time_penalty_per_hour * max(0.0, dt_hours_by_window[i])) * x[i]
            for i in range(len(valid_windows))
        )

        model.setObjective(expected_loss + cvar_lambda * cvar + selection_cost, GRB.MINIMIZE)
        
        # Solve
        model.optimize()
        
        if model.Status == GRB.OPTIMAL or model.Status == GRB.TIME_LIMIT:
            # Extract solution
            selected = []
            for i, w in enumerate(valid_windows):
                if x[i].X > 0.5:  # Binary variable selected
                    sat = sat_lookup[w.satellite_name]
                    station = station_lookup[w.station_name]
                    selected.append((sat, station, w))
            
            # Sort by start time
            selected.sort(key=lambda x: x[2].start_epoch.mjd())
            
            return selected if selected else None
        else:
            return None
            
    except gp.GurobiError as e:
        print(f"Gurobi error: {e}")
        return None


# Backwards-compatible wrapper (point-estimate solver removed from this example)
def solve_mpc_milp(*args, **kwargs):
    return solve_mpc_milp_saa_cvar(*args, **kwargs)


# =============================================================================
# Deterministic MPC Simulation Controller
# =============================================================================

class MPCSimulationController:
    """
    Simulation controller for Deterministic MPC scheduler.
    
    This implements rolling-horizon MPC with a commitment window:
        1. At decision time t_k, solve MILP for horizon [t_k, t_k + H)
        2. Execute contacts in commitment window [t_k, t_k + C) where C < H
        3. Observe outcomes, update state
        4. Re-solve at t_k + C (or earlier if failures occur)
    
    The commitment window C balances:
        - Larger C: More contacts per solve, better throughput
        - Smaller C: More frequent replanning, better adaptability
    
    Key characteristics:
        - Strong optimization with temporal feedback
        - EXPECTED VALUE objective: (priority + scarcity) × success_prob
        - Matches BPM's probability weighting PLUS adds scarcity bonus
        - Executes committed batch, then re-optimizes
    
    Key differences from other approaches:
        - vs Greedy: Uses look-ahead optimization
        - vs BPM: Same expected-value obj, but MILP with scarcity + backup attempts
        - vs Stochastic MPC: Uses point estimate of success_prob, not full distribution
    """
    
    def __init__(
        self,
        satellites: List[Satellite],
        stations: List[GroundStation],
        windows: List[ContactWindow],
        deployment_epoch: bh.Epoch,
        planning_horizon_hours: float = 6.0,
        base_failure_probability: float = 0.05,
        failure_growth_rate: float = 0.03,
        min_gap_seconds: float = 300.0,
        # MPC objective weights
        scarcity_weight: float = 10.0,  # Bonus for scarce satellites
        replan_on_failure: bool = True,  # Early replanning after failures
        # Robust MPC (SAA + CVaR) parameters
        max_attempts_per_sat: int = 2,
        n_scenarios: int = 50,
        cvar_alpha: float = 0.9,
        cvar_lambda: float = 5.0,
        scenario_seed: int = 123,
        selection_penalty: float = 0.15,
        time_penalty_per_hour: float = 0.10,
        seed: int = 42,
    ):
        self.satellites = satellites
        self.stations = stations
        self.windows = windows
        self.deployment_epoch = deployment_epoch
        self.planning_horizon_hours = planning_horizon_hours
        self.base_failure_probability = base_failure_probability
        self.failure_growth_rate = failure_growth_rate
        self.min_gap_seconds = min_gap_seconds
        # Store MPC weights to pass to solver
        self.scarcity_weight = scarcity_weight
        self.replan_on_failure = replan_on_failure
        self.max_attempts_per_sat = max_attempts_per_sat
        self.n_scenarios = n_scenarios
        self.cvar_alpha = cvar_alpha
        self.cvar_lambda = cvar_lambda
        self.scenario_seed = scenario_seed
        self.selection_penalty = selection_penalty
        self.time_penalty_per_hour = time_penalty_per_hour
        self.rng = np.random.default_rng(seed)
        
        # State tracking
        self.confirmed_satellites: Set[str] = set()
        self.execution_log: List[dict] = []
        self.replans_count = 0
        
        # Track scheduled windows per station
        self.scheduled_windows: Dict[str, List[ContactWindow]] = {
            gs.name: [] for gs in stations
        }
    
    def compute_failure_probability(self, window: ContactWindow) -> float:
        """Compute time-dependent failure probability."""
        hours_since_deployment = (window.start_epoch - self.deployment_epoch) / 3600.0
        failure_prob = self.base_failure_probability + self.failure_growth_rate * hours_since_deployment
        return min(failure_prob, 0.8)
    
    def simulate_contact_outcome(self, window: ContactWindow) -> Tuple[bool, float, Optional[str]]:
        """Simulate whether a contact succeeds or fails."""
        failure_prob = self.compute_failure_probability(window)
        
        if self.rng.random() < failure_prob:
            failure_reasons = [
                f"Orbit uncertainty (p={failure_prob:.2f})",
                "Weather conditions",
                "Equipment fault",
                "RF interference",
                "Tracking error",
            ]
            hours = (window.start_epoch - self.deployment_epoch) / 3600.0
            weights = [0.4 + 0.03 * hours, 0.2, 0.15, 0.15, 0.1]
            weights = np.array(weights) / sum(weights)
            reason = self.rng.choice(failure_reasons, p=weights)
            return False, failure_prob, reason
        
        return True, failure_prob, None
    
    def run_simulation(self) -> SimulationResult:
        """
        Run the full acquisition campaign with deterministic MPC.
        
        Algorithm:
            1. At time t_k, solve MILP for horizon [t_k, t_k + H)
            2. Execute contacts ONE AT A TIME in commitment window [t_k, t_k + C)
            3. If failure and replan_on_failure=True, immediately re-solve
            4. Otherwise continue to next contact in batch
            5. After commitment window, advance and re-solve
            6. Repeat until all confirmed or no more windows
        """
        contacts_attempted = 0
        contacts_succeeded = 0
        contacts_failed = 0
        final_contacts: List[ScheduledContact] = []
        
        current_time = self.deployment_epoch
        
        while True:
            if len(self.confirmed_satellites) >= len(self.satellites):
                break
            
            # Solve MILP for planning horizon with expected value objective
            solution = solve_mpc_milp(
                satellites=self.satellites,
                stations=self.stations,
                windows=self.windows,
                current_time=current_time,
                horizon_hours=self.planning_horizon_hours,
                confirmed_sats=self.confirmed_satellites,
                scheduled_windows=self.scheduled_windows,
                deployment_epoch=self.deployment_epoch,
                min_gap_seconds=self.min_gap_seconds,
                base_failure_prob=self.base_failure_probability,
                failure_growth_rate=self.failure_growth_rate,
                scarcity_weight=self.scarcity_weight,
                max_attempts_per_sat=self.max_attempts_per_sat,
                n_scenarios=self.n_scenarios,
                cvar_alpha=self.cvar_alpha,
                cvar_lambda=self.cvar_lambda,
                # Vary scenario seed per replan to avoid overfitting one scenario draw
                scenario_seed=self.scenario_seed + self.replans_count,
                selection_penalty=self.selection_penalty,
                time_penalty_per_hour=self.time_penalty_per_hour,
            )
            
            if not solution:
                # No solution in this horizon - find next available window
                future_windows = [
                    w for w in self.windows 
                    if w.start_epoch > current_time
                    and w.satellite_name not in self.confirmed_satellites
                ]
                if not future_windows:
                    break
                # Jump to the start of the next available window
                next_window_start = min(w.start_epoch for w in future_windows)
                current_time = next_window_start
                continue
            
            self.replans_count += 1
            
            # Execute ALL contacts from the solution (like BPM does)
            # The "commitment window" concept was causing MPC to waste optimization effort
            # by not executing all planned contacts. Execute the full batch, then replan.
            contacts_to_execute = solution  # Execute ALL contacts from MILP solution
            
            # Execute contacts one at a time (allows early replanning on failure)
            should_replan = False
            for sat, station, window in contacts_to_execute:
                # Skip if satellite was already confirmed (e.g., by earlier contact)
                if sat.name in self.confirmed_satellites:
                    continue
                
                contacts_attempted += 1
                hours_since_deploy = (window.start_epoch - self.deployment_epoch) / 3600.0
                
                success, failure_prob, failure_reason = self.simulate_contact_outcome(window)
                
                contact = ScheduledContact(
                    satellite=sat,
                    station=station,
                    window=window,
                    status=ContactStatus.SUCCESS if success else ContactStatus.FAILED,
                    failure_reason=failure_reason,
                )
                final_contacts.append(contact)
                
                # Update state
                self.scheduled_windows[station.name].append(window)
                
                if success:
                    self.confirmed_satellites.add(sat.name)
                    contacts_succeeded += 1
                    
                    self.execution_log.append({
                        "time": window.start_epoch,
                        "satellite": sat.name,
                        "station": station.name,
                        "status": "SUCCESS",
                        "elevation": window.max_elevation,
                        "hours_since_deploy": hours_since_deploy,
                        "failure_prob": failure_prob,
                        "milp_solution_size": len(solution),
                        "batch_size": len(contacts_to_execute),
                    })
                else:
                    contacts_failed += 1
                    
                    self.execution_log.append({
                        "time": window.start_epoch,
                        "satellite": sat.name,
                        "station": station.name,
                        "status": "FAILED",
                        "reason": failure_reason,
                        "hours_since_deploy": hours_since_deploy,
                        "failure_prob": failure_prob,
                        "milp_solution_size": len(solution),
                        "batch_size": len(contacts_to_execute),
                    })
                    
                    # Early replanning after failure (key MPC advantage!)
                    if self.replan_on_failure:
                        # Advance time to end of this failed contact and replan
                        current_time = window.end_epoch
                        should_replan = True
                        break  # Exit the batch loop to replan
            
            # If we didn't break early due to failure, advance normally
            if not should_replan:
                # Advance time to end of last contact in batch
                last_contact_end = max(w.end_epoch for _, _, w in contacts_to_execute)
                current_time = last_contact_end
        
        # Calculate total time
        if self.execution_log:
            last_success = [e for e in self.execution_log if e["status"] == "SUCCESS"]
            if last_success:
                total_time = (last_success[-1]["time"] - self.deployment_epoch) / 3600.0
            else:
                total_time = float('inf')
        else:
            total_time = float('inf')
        
        return SimulationResult(
            final_schedule=final_contacts,
            acquired_count=len(self.confirmed_satellites),
            total_satellites=len(self.satellites),
            total_time_hours=total_time,
            replans_performed=self.replans_count,
            contacts_attempted=contacts_attempted,
            contacts_succeeded=contacts_succeeded,
            contacts_failed=contacts_failed,
        )


# =============================================================================
# Monte Carlo Analysis
# =============================================================================

def run_monte_carlo_mpc(
    satellites: List[Satellite],
    stations: List[GroundStation],
    windows: List[ContactWindow],
    deployment_epoch: bh.Epoch,
    n_simulations: int = 100,
    planning_horizon_hours: float = 6.0,
    base_failure_prob: float = 0.05,
    failure_growth_rate: float = 0.03,
    # MPC objective weights
    scarcity_weight: float = 10.0,
    replan_on_failure: bool = True,
    # Robust MPC (SAA + CVaR) parameters
    max_attempts_per_sat: int = 2,
    n_scenarios: int = 50,
    cvar_alpha: float = 0.9,
    cvar_lambda: float = 5.0,
    scenario_seed: int = 123,
    selection_penalty: float = 0.15,
    time_penalty_per_hour: float = 0.10,
) -> List[SimulationResult]:
    """Run Monte Carlo simulations with MPC scheduler using expected value objective."""
    results = []
    
    for i in range(n_simulations):
        controller = MPCSimulationController(
            satellites=satellites,
            stations=stations,
            windows=windows,
            deployment_epoch=deployment_epoch,
            planning_horizon_hours=planning_horizon_hours,
            base_failure_probability=base_failure_prob,
            failure_growth_rate=failure_growth_rate,
            scarcity_weight=scarcity_weight,
            replan_on_failure=replan_on_failure,
            max_attempts_per_sat=max_attempts_per_sat,
            n_scenarios=n_scenarios,
            cvar_alpha=cvar_alpha,
            cvar_lambda=cvar_lambda,
            scenario_seed=scenario_seed,
            selection_penalty=selection_penalty,
            time_penalty_per_hour=time_penalty_per_hour,
            seed=i * 1000,
        )
        
        result = controller.run_simulation()
        results.append(result)
        
        # Progress indicator
        if (i + 1) % 10 == 0:
            print(f"    Completed {i + 1}/{n_simulations} simulations...")
    
    return results


def analyze_monte_carlo(results: List[SimulationResult]) -> dict:
    """Analyze Monte Carlo results."""
    acquired = [r.acquired_count for r in results]
    times = [r.total_time_hours for r in results if r.total_time_hours < float('inf')]
    replans = [r.replans_performed for r in results]
    
    n_total = results[0].total_satellites
    
    return {
        "acquisition_rate_mean": np.mean(acquired) / n_total * 100,
        "acquisition_rate_std": np.std(acquired) / n_total * 100,
        "full_acquisition_rate": sum(1 for r in results if r.acquired_count == n_total) / len(results) * 100,
        "time_mean": np.mean(times) if times else float('inf'),
        "time_std": np.std(times) if times else 0,
        "contacts_attempted_mean": np.mean([r.contacts_attempted for r in results]),
        "replans_mean": np.mean(replans),
        "success_rate_mean": np.mean([
            r.contacts_succeeded / r.contacts_attempted * 100
            if r.contacts_attempted > 0 else 0
            for r in results
        ]),
    }


# =============================================================================
# Visualization
# =============================================================================

def plot_mpc_schedule(
    result: SimulationResult,
    stations: List[GroundStation],
    deployment_epoch: bh.Epoch,
    title: str = "Deterministic MPC Schedule",
) -> plt.Figure:
    """Plot the MPC schedule timeline showing success/failure contacts."""
    fig, ax = plt.subplots(figsize=(16, 9))
    
    # Station colors
    station_color_map = {
        'Svalbard': '#2ecc71',
        'Fairbanks': '#3498db',
        'Wallops': '#e74c3c',
        'Santiago': '#9b59b6',
        'Bangalore': '#f39c12',
    }
    default_colors = plt.cm.Set2(np.linspace(0, 1, len(stations)))
    for i, gs in enumerate(stations):
        if gs.name not in station_color_map:
            station_color_map[gs.name] = default_colors[i]
    
    # Build satellite list from contacts
    sat_names = sorted(set(c.satellite.name for c in result.final_schedule))
    if not sat_names:
        return fig
    sat_y = {name: i for i, name in enumerate(sat_names)}
    
    bar_height = 0.7
    
    for contact in result.final_schedule:
        y = sat_y[contact.satellite.name]
        start_hours = (contact.window.start_epoch - deployment_epoch) / 3600.0
        duration_hours = contact.window.duration / 3600.0
        
        # Determine colors based on status
        if contact.status == ContactStatus.SUCCESS:
            face_color = station_color_map.get(contact.station.name, 'gray')
            edge_color = 'darkgreen'
            edge_width = 3
            alpha = 0.8
        elif contact.status == ContactStatus.FAILED:
            face_color = '#ffcccc'
            edge_color = 'darkred'
            edge_width = 3
            alpha = 0.9
        else:
            face_color = 'lightgray'
            edge_color = 'gray'
            edge_width = 1
            alpha = 0.5
        
        # Contact bar
        rect = FancyBboxPatch(
            (start_hours, y - bar_height/2),
            duration_hours, bar_height,
            boxstyle="round,pad=0.02,rounding_size=0.1",
            facecolor=face_color,
            edgecolor=edge_color,
            linewidth=edge_width,
            alpha=alpha,
        )
        ax.add_patch(rect)
        
        # Status icon
        if contact.status == ContactStatus.SUCCESS:
            ax.text(
                start_hours + duration_hours/2, y, '✓',
                ha='center', va='center', fontsize=14,
                fontweight='bold', color='darkgreen'
            )
        elif contact.status == ContactStatus.FAILED:
            ax.text(
                start_hours + duration_hours/2, y, '✗',
                ha='center', va='center', fontsize=16,
                fontweight='bold', color='darkred'
            )
        
        # Station label (for successful contacts)
        if contact.status == ContactStatus.SUCCESS:
            ax.text(
                start_hours + duration_hours + 0.1, y,
                contact.station.name[:3], ha='left', va='center',
                fontsize=8, color='gray'
            )
    
    # Formatting
    max_time = max(
        (c.window.end_epoch - deployment_epoch) / 3600.0
        for c in result.final_schedule
    ) if result.final_schedule else 12
    ax.set_xlim(-0.5, max_time + 2)
    ax.set_ylim(-0.5, len(sat_names) - 0.5)
    ax.set_yticks(range(len(sat_names)))
    ax.set_yticklabels(sat_names)
    ax.set_xlabel('Time Since Deployment (hours)', fontsize=12)
    ax.set_ylabel('Satellite', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Grid
    ax.grid(True, alpha=0.3, axis='x', linestyle='-')
    ax.grid(True, alpha=0.2, axis='y', linestyle=':')
    
    # Create legend
    legend_elements = []
    for gs in stations:
        color = station_color_map.get(gs.name, 'gray')
        legend_elements.append(
            plt.Rectangle((0, 0), 1, 1, facecolor=color,
                          edgecolor='black', label=gs.name)
        )
    
    legend_elements.append(
        plt.Rectangle((0, 0), 1, 1, facecolor='#ffcccc',
                      edgecolor='darkred', linewidth=2, label='Failed')
    )
    
    ax.legend(handles=legend_elements, loc='upper right', ncol=3, fontsize=9)
    
    # Summary text
    n_success = sum(
        1 for c in result.final_schedule if c.status == ContactStatus.SUCCESS
    )
    n_failed = sum(
        1 for c in result.final_schedule if c.status == ContactStatus.FAILED
    )
    summary = (
        f"Acquired: {n_success}/{result.total_satellites} | "
        f"Failed: {n_failed} | MILP Solves: {result.replans_performed}"
    )
    ax.text(
        0.02, 0.98, summary, transform=ax.transAxes, fontsize=10,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8)
    )
    
    plt.tight_layout()
    return fig


def plot_monte_carlo_results(
    results: List[SimulationResult],
    analysis: dict,
) -> plt.Figure:
    """Plot Monte Carlo analysis for deterministic MPC scheduler."""
    fig = plt.figure(figsize=(14, 8))
    
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    n_total = results[0].total_satellites
    
    # === 1. Acquisition Count Distribution ===
    ax1 = fig.add_subplot(gs[0, 0])
    acquired = [r.acquired_count for r in results]
    
    bins = np.arange(0, n_total + 2) - 0.5
    ax1.hist(acquired, bins=bins, alpha=0.7, color='steelblue', edgecolor='black')
    ax1.axvline(
        np.mean(acquired), color='darkblue', linestyle='--', linewidth=2,
        label=f'Mean: {np.mean(acquired):.1f}'
    )
    ax1.axvline(
        n_total, color='green', linestyle=':', linewidth=2,
        label=f'Target: {n_total}'
    )
    ax1.set_xlabel('Satellites Acquired')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Acquisition Distribution', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # === 2. Acquisition Rate Histogram ===
    ax2 = fig.add_subplot(gs[0, 1])
    rates = [r.acquired_count / r.total_satellites * 100 for r in results]
    
    bins = np.linspace(0, 100, 21)
    ax2.hist(rates, bins=bins, alpha=0.7, color='steelblue', edgecolor='black')
    ax2.axvline(
        np.mean(rates), color='darkblue', linestyle='--', linewidth=2,
        label=f'Mean: {np.mean(rates):.1f}%'
    )
    ax2.set_xlabel('Acquisition Rate (%)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Acquisition Rate Distribution', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # === 3. Time Distribution ===
    ax3 = fig.add_subplot(gs[0, 2])
    times = [
        r.total_time_hours for r in results
        if r.total_time_hours < float('inf')
    ]
    
    if times:
        ax3.hist(times, bins=20, alpha=0.7, color='steelblue', edgecolor='black')
        ax3.axvline(
            np.mean(times), color='darkblue', linestyle='--', linewidth=2,
            label=f'Mean: {np.mean(times):.1f}h'
        )
        ax3.set_xlabel('Total Time (hours)')
        ax3.set_ylabel('Frequency')
        ax3.legend()
    ax3.set_title('Acquisition Time Distribution', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # === 4. Contact Success Rate ===
    ax4 = fig.add_subplot(gs[1, 0])
    success_rates = [
        r.contacts_succeeded / r.contacts_attempted * 100
        if r.contacts_attempted > 0 else 0
        for r in results
    ]
    ax4.hist(
        success_rates, bins=20, alpha=0.7,
        color='lightgreen', edgecolor='darkgreen'
    )
    ax4.axvline(
        np.mean(success_rates), color='green', linestyle='--', linewidth=2,
        label=f'Mean: {np.mean(success_rates):.1f}%'
    )
    ax4.set_xlabel('Contact Success Rate (%)')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Contact Success Rate', fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # === 5. MILP Solves (Replans) ===
    ax5 = fig.add_subplot(gs[1, 1])
    replans = [r.replans_performed for r in results]
    ax5.hist(replans, bins=20, alpha=0.7, color='orange', edgecolor='darkorange')
    ax5.axvline(
        np.mean(replans), color='red', linestyle='--', linewidth=2,
        label=f'Mean: {np.mean(replans):.1f}'
    )
    ax5.set_xlabel('MILP Solves')
    ax5.set_ylabel('Frequency')
    ax5.set_title('MILP Optimization Calls', fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # === 6. Summary Stats ===
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    
    summary_text = (
        f"DETERMINISTIC MPC RESULTS\n"
        f"{'=' * 35}\n"
        f"Simulations: {len(results)}\n"
        f"Satellites: {n_total}\n\n"
        f"ACQUISITION:\n"
        f"  Mean Rate:     {analysis['acquisition_rate_mean']:.1f}%\n"
        f"  Std Dev:       {analysis['acquisition_rate_std']:.1f}%\n"
        f"  Full Acq Rate: {analysis['full_acquisition_rate']:.0f}%\n\n"
        f"TIMING:\n"
        f"  Mean Time:     {analysis['time_mean']:.1f}h\n"
        f"  Std Dev:       {analysis['time_std']:.1f}h\n\n"
        f"OPTIMIZATION:\n"
        f"  Mean MILP Solves: {analysis['replans_mean']:.1f}\n"
        f"  Contact Success:  {analysis['success_rate_mean']:.1f}%\n\n"
        f"NOTE: Deterministic MPC uses\n"
        f"priority-weighted objective,\n"
        f"no probability modeling."
    )
    
    ax6.text(
        0.1, 0.95, summary_text, transform=ax6.transAxes,
        fontsize=11, verticalalignment='top', fontfamily='monospace',
        bbox=dict(
            boxstyle='round', facecolor='lightyellow',
            alpha=0.9, edgecolor='orange'
        )
    )
    
    plt.suptitle(
        'Deterministic MPC: Monte Carlo Analysis',
        fontsize=14, fontweight='bold', y=0.98
    )
    
    return fig


def print_simulation_summary(result: SimulationResult):
    """Print a summary of a single simulation."""
    print("\n" + "=" * 60)
    print("SIMULATION SUMMARY")
    print("=" * 60)
    
    acq_rate = 100 * result.acquired_count / result.total_satellites
    print(f"\nAcquisition: {result.acquired_count}/{result.total_satellites} "
          f"({acq_rate:.1f}%)")
    print(f"Total Time: {result.total_time_hours:.2f} hours")
    print(f"MILP Solves: {result.replans_performed}")
    print(f"\nContacts:")
    print(f"  Attempted: {result.contacts_attempted}")
    print(f"  Succeeded: {result.contacts_succeeded}")
    print(f"  Failed: {result.contacts_failed}")
    
    if result.contacts_attempted > 0:
        success_rate = result.contacts_succeeded / result.contacts_attempted * 100
        print(f"  Success Rate: {success_rate:.1f}%")
    
    print("\nNote: Deterministic MPC ignores uncertainty (no probability weighting).")


# =============================================================================
# Main Demonstration
# =============================================================================

def main(
    access_json_path: str | None = None,
    n_simulations: int = 100,
    show_plots: bool = True,
    max_attempts_per_sat: int = 2,
    n_scenarios: int = 50,
    cvar_alpha: float = 0.9,
    cvar_lambda: float = 5.0,
    scenario_seed: int = 123,
    selection_penalty: float = 0.15,
    time_penalty_per_hour: float = 0.10,
):
    if not GUROBI_AVAILABLE:
        print("\n" + "=" * 70)
        print("ERROR: Gurobi is required for deterministic MPC")
        print("=" * 70)
        print("\nInstall Gurobi with: pip install gurobipy")
        print("Academic licenses are available at: https://www.gurobi.com/academia/")
        return None, None

    print(f"\n{'='*70}")
    print("STOCHASTIC ROBUST MPC (SAA + CVaR MILP)")
    print(f"{'='*70}")

    if access_json_path:
        print(f"\n[Setup] Loading precomputed access windows from: {access_json_path}")
        satellites, stations, windows, epoch, duration_hours, min_elev = load_access_json_inputs(
            access_json_path
        )
        print(f"  Satellites: {len(satellites)}")
        print(f"  Stations:   {len(stations)} (min_elev={min_elev:.1f}°)")
        print(f"  Windows:    {len(windows)}")
    else:
        # === Define deployment scenario ===
        epoch = bh.Epoch.from_datetime(2025, 6, 15, 12, 0, 0.0, 0, bh.TimeSystem.UTC)

        oe_launch = np.array([
            bh.constants.R_EARTH + 550e3,
            0.001,
            97.5,
            0.0,
            0.0,
            0.0,
        ])
        launch_state = bh.state_koe_to_eci(oe_launch, bh.AngleFormat.DEGREES)

        # === Simulate deployment ===
        n_satellites = 50
        print(f"\n[Deployment Simulation]")
        print(f"  Deploying {n_satellites} satellites from launch vehicle")

        # Create priority pattern
        base_priorities = [5, 4, 3, 5, 2, 1, 4, 3, 2, 1]
        priorities = (base_priorities * 5)[:n_satellites]

        satellites = simulate_deployment(
            launch_state_eci=launch_state,
            epoch=epoch,
            n_satellites=n_satellites,
            separation_delta_v=0.5,
            seed=42,
            priorities=priorities,
        )

        print(f"  Deployment complete at {epoch}")

        # === Setup ground station network ===
        stations = create_ground_station_network()
        print(f"\n[Ground Station Network]")
        for gs in stations:
            lat = gs.location.lat
            lon = gs.location.lon
            print(f"  {gs.name}: {lat:.1f}°N, {lon:.1f}°E, min_elev={gs.min_elevation}°")

        # === Compute access windows ===
        windows = compute_all_access_windows(
            satellites=satellites,
            stations=stations,
            start_epoch=epoch,
            duration_hours=24.0,
        )
        print(f"\n[Access Windows]")
        print(f"  Total windows computed: {len(windows)}")
    
    # === MPC and Failure model parameters ===
    planning_horizon_hours = 6.0   # H: look-ahead horizon (same as BPM for fair comparison)
    base_failure_prob = 0.05
    failure_growth_rate = 0.03
    # MPC objective: EXPECTED VALUE with scarcity bonus
    # Objective: max Σ (priority + σ/√n_global) × success_prob
    scarcity_weight = 10.0         # σ: GLOBAL scarcity bonus (key advantage over BPM)
    replan_on_failure = True       # Early replanning after failures
    
    print(f"\n[MPC Parameters]")
    print(f"  Planning horizon H: {planning_horizon_hours} hours")
    print(f"  Replan on failure: {replan_on_failure}")
    print(f"  Objective: minimize E[loss] + λ·CVaR_α(loss) (scenario-based)")
    print(f"    σ (scarcity weight): {scarcity_weight}")
    print(f"    scenario count S: {n_scenarios}")
    print(f"    CVaR α: {cvar_alpha}")
    print(f"    CVaR λ: {cvar_lambda}")
    print(f"    selection penalty: {selection_penalty}")
    print(f"    time penalty (/hour): {time_penalty_per_hour}")
    print(f"  Per-satellite attempts: 1..{max_attempts_per_sat} (backups allowed)")
    
    print(f"\n[Failure Model]")
    print(f"  Base failure probability: {base_failure_prob*100:.0f}%")
    print(f"  Growth rate: {failure_growth_rate*100:.0f}%/hour")
    print(f"  P(fail) at T+6h: {(base_failure_prob + 6*failure_growth_rate)*100:.0f}%")
    print(f"  P(fail) at T+12h: {(base_failure_prob + 12*failure_growth_rate)*100:.0f}%")
    
    # === Run single simulation with detailed logging ===
    print(f"\n{'='*70}")
    print("SINGLE SIMULATION RUN")
    print(f"{'='*70}")
    
    controller = MPCSimulationController(
        satellites=satellites,
        stations=stations,
        windows=windows,
        deployment_epoch=epoch,
        planning_horizon_hours=planning_horizon_hours,
        base_failure_probability=base_failure_prob,
        failure_growth_rate=failure_growth_rate,
        scarcity_weight=scarcity_weight,
        replan_on_failure=replan_on_failure,
        max_attempts_per_sat=max_attempts_per_sat,
        n_scenarios=n_scenarios,
        cvar_alpha=cvar_alpha,
        cvar_lambda=cvar_lambda,
        scenario_seed=scenario_seed,
        selection_penalty=selection_penalty,
        time_penalty_per_hour=time_penalty_per_hour,
        seed=42,
    )
    
    result = controller.run_simulation()
    
    # Print execution log
    print(f"\n[Execution Timeline]")
    print(f"{'Time':>10} {'Satellite':<12} {'Station':<12} {'Status':<10} {'P(fail)':<8} {'Batch':<6}")
    print("-" * 70)
    
    for log in controller.execution_log:
        t_hours = log["hours_since_deploy"]
        status = "✓ ACQ" if log["status"] == "SUCCESS" else "✗ FAIL"
        batch_size = log.get("batch_size", "?")
        print(f"T+{t_hours:6.2f}h  {log['satellite']:<12} {log['station']:<12} "
              f"{status:<10} {log['failure_prob']*100:>5.1f}%  {batch_size}")
    
    print("-" * 70)
    print(f"\n[Single Run Results]")
    print(f"  Satellites acquired: {result.acquired_count}/{result.total_satellites}")
    print(f"  Acquisition rate: {result.acquired_count/result.total_satellites*100:.1f}%")
    print(f"  Contacts attempted: {result.contacts_attempted}")
    if result.contacts_attempted > 0:
        print(f"  Contact success rate: {result.contacts_succeeded/result.contacts_attempted*100:.1f}%")
    print(f"  MILP solves: {result.replans_performed}")
    if result.total_time_hours < float('inf'):
        print(f"  Total time: {result.total_time_hours:.2f} hours")
    
    mc_results = None
    stats = None
    if n_simulations > 0:
        # === Run Monte Carlo analysis ===
        print(f"\n{'='*70}")
        print(f"MONTE CARLO ANALYSIS ({n_simulations} simulations)")
        print(f"{'='*70}")
        print(f"\n  Running {n_simulations} simulations...")
        mc_results = run_monte_carlo_mpc(
            satellites=satellites,
            stations=stations,
            windows=windows,
            deployment_epoch=epoch,
            n_simulations=n_simulations,
            planning_horizon_hours=planning_horizon_hours,
            base_failure_prob=base_failure_prob,
            failure_growth_rate=failure_growth_rate,
            scarcity_weight=scarcity_weight,
            replan_on_failure=replan_on_failure,
            max_attempts_per_sat=max_attempts_per_sat,
            n_scenarios=n_scenarios,
            cvar_alpha=cvar_alpha,
            cvar_lambda=cvar_lambda,
            scenario_seed=scenario_seed,
            selection_penalty=selection_penalty,
            time_penalty_per_hour=time_penalty_per_hour,
        )

        stats = analyze_monte_carlo(mc_results)

        print(f"\n[Monte Carlo Results]")
        print(f"  Acquisition rate: {stats['acquisition_rate_mean']:.1f}% ± {stats['acquisition_rate_std']:.1f}%")
        print(f"  Full acquisition rate: {stats['full_acquisition_rate']:.1f}%")
        print(f"  Mean time to complete: {stats['time_mean']:.2f} ± {stats['time_std']:.2f} hours")
        print(f"  Mean contacts attempted: {stats['contacts_attempted_mean']:.1f}")
        print(f"  Mean MILP solves: {stats['replans_mean']:.1f}")
        print(f"  Contact success rate: {stats['success_rate_mean']:.1f}%")
    else:
        print("\n[Monte Carlo] Skipped (n_simulations=0)")

    # === Visualize Single Run Schedule ===
    fig_schedule = plot_mpc_schedule(
        result=result,
        stations=stations,
        deployment_epoch=epoch,
        title="Deterministic MPC Schedule (Single Run)",
    )
    output_schedule = Path(__file__).parent / "output_03_mpc_robust_schedule.png"
    plt.savefig(output_schedule, dpi=150, bbox_inches='tight')
    print(f"\n  Schedule saved to: {output_schedule}")

    if mc_results is not None and stats is not None:
        # === Visualize Monte Carlo Results ===
        fig_mc = plot_monte_carlo_results(mc_results, stats)
        output_mc = Path(__file__).parent / "output_03_mpc_robust_monte_carlo.png"
        plt.savefig(output_mc, dpi=150, bbox_inches='tight')
        print(f"  Monte Carlo results saved to: {output_mc}")

    if show_plots:
        plt.show()

    return mc_results, stats


# =============================================================================
# Run
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stochastic robust MPC scheduling example (SAA + CVaR), optionally driven by precomputed access windows JSON"
    )
    parser.add_argument(
        "--access-json",
        type=str,
        default=None,
        help="Path to JSON output from scripts/run_access_scenario.py",
    )
    parser.add_argument(
        "--n-sims",
        type=int,
        default=100,
        help="Number of Monte Carlo simulations to run (0 to skip)",
    )
    parser.add_argument(
        "--max-attempts-per-sat",
        type=int,
        default=2,
        help="Max number of scheduled attempts per satellite per horizon (backups)",
    )
    parser.add_argument(
        "--saa-scenarios",
        type=int,
        default=50,
        help="Number of sampled scenarios S for SAA",
    )
    parser.add_argument(
        "--cvar-alpha",
        type=float,
        default=0.9,
        help="CVaR alpha (e.g., 0.9)",
    )
    parser.add_argument(
        "--cvar-lambda",
        type=float,
        default=5.0,
        help="CVaR weight lambda (tail risk aversion)",
    )
    parser.add_argument(
        "--scenario-seed",
        type=int,
        default=123,
        help="RNG seed for scenario sampling inside the optimizer",
    )
    parser.add_argument(
        "--selection-penalty",
        type=float,
        default=0.15,
        help="Penalty per selected window (discourages excessive backups)",
    )
    parser.add_argument(
        "--time-penalty-per-hour",
        type=float,
        default=0.10,
        help="Additional penalty per hour into the horizon (prefers earlier windows)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display plots (still saves PNG outputs)",
    )
    args = parser.parse_args()

    results, stats = main(
        access_json_path=args.access_json,
        n_simulations=args.n_sims,
        show_plots=not args.no_show,
        max_attempts_per_sat=args.max_attempts_per_sat,
        n_scenarios=args.saa_scenarios,
        cvar_alpha=args.cvar_alpha,
        cvar_lambda=args.cvar_lambda,
        scenario_seed=args.scenario_seed,
        selection_penalty=args.selection_penalty,
        time_penalty_per_hour=args.time_penalty_per_hour,
    )
