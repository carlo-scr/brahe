# /// script
# dependencies = ["brahe", "numpy", "matplotlib", "scipy"]
# ///
"""
Satellite Acquisition Scheduling: Bipartite Matching with Replanning

This example demonstrates bipartite matching (BPM) for satellite contact
scheduling with adaptive replanning after contact failures.

Algorithm (BPM with Replanning):
    At each planning time t_k:
    1. Build bipartite graph:
       - Left nodes: unconfirmed satellites
       - Right nodes: feasible contact windows in [t_k, t_k + H_BM)
       - Edge weight = expected value (priority × success probability)
    2. Solve maximum weight matching (Hungarian algorithm)
    3. Execute chosen contacts in time order
    4. After each contact outcome (success/failure):
       - Update confirmations
       - Replan: repeat from step 1 at next planning step

Key Properties:
    - Uses success probabilities p_w for edge weights
    - Replans after failures (not one-shot)
    - One-shot assignment per batch (no rolling horizon MPC)
    - "Cheap" optimization compared to full MPC

What this baseline represents:
    - Smart matching using probabilities
    - Shows value of optimization over greedy
    - Baseline between greedy (00) and MPC (02)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from scipy.optimize import linear_sum_assignment
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Set
from pathlib import Path
from enum import Enum
import argparse
import json

import brahe as bh

# Initialize Brahe
bh.initialize_eop()

print("=" * 70)
print("SATELLITE ACQUISITION SCHEDULING")
print("Bipartite Matching with Replanning")
print("=" * 70)


# =============================================================================
# Data Structures
# =============================================================================

class ContactStatus(Enum):
    """Status of a scheduled contact."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class Satellite:
    """Container for satellite information."""
    name: str
    propagator: object  # bh.SGPPropagator or bh.NumericalOrbitPropagator
    deployed_epoch: bh.Epoch
    priority: int = 1  # Higher = more important


@dataclass
class GroundStation:
    """Container for ground station information."""
    name: str
    location: object  # bh.PointLocation
    min_elevation: float = 5.0  # degrees
    

@dataclass
class ContactWindow:
    """A potential contact opportunity."""
    satellite_name: str
    station_name: str
    start_epoch: bh.Epoch
    end_epoch: bh.Epoch
    max_elevation: float  # degrees
    duration: float  # seconds


@dataclass
class ScheduledContact:
    """A contact that has been scheduled and possibly executed."""
    satellite: Satellite
    station: GroundStation
    window: ContactWindow
    status: ContactStatus = ContactStatus.PENDING
    failure_reason: Optional[str] = None

    
@dataclass
class Assignment:
    """An assigned contact (legacy compatibility)."""
    satellite: Satellite
    station: GroundStation
    window: ContactWindow
    

@dataclass
class Schedule:
    """Complete acquisition schedule."""
    assignments: List[Assignment]
    unassigned_satellites: List[Satellite]
    total_acquisition_time: float  # seconds from deployment to last acquisition


@dataclass
class SimulationResult:
    """Results from a single simulation run."""
    final_schedule: List[ScheduledContact]
    acquired_count: int
    total_satellites: int
    total_time_hours: float
    replans_performed: int
    contacts_attempted: int
    contacts_succeeded: int
    contacts_failed: int
    

@dataclass
class ScheduleMetrics:
    """Comprehensive metrics for evaluating schedule quality."""
    
    # === Coverage Metrics ===
    total_satellites: int
    assigned_satellites: int
    unassigned_satellites: int
    assignment_rate: float  # percentage
    
    # === Time Metrics (all in hours) ===
    time_to_first_contact: float  # TTFC - critical for ops
    time_to_last_contact: float   # Total acquisition time
    mean_acquisition_time: float
    median_acquisition_time: float
    std_acquisition_time: float
    max_acquisition_time: float
    
    # === Contact Quality Metrics ===
    mean_elevation: float  # degrees - higher = better link budget
    min_elevation: float
    max_elevation_achieved: float
    mean_duration: float  # minutes
    total_contact_time: float  # minutes
    
    # === Station Utilization ===
    stations_used: int
    total_stations: int
    utilization_rate: float  # percentage of stations used
    contacts_per_station: Dict[str, int]
    time_per_station: Dict[str, float]  # minutes
    
    # === Efficiency Metrics ===
    conflicts_detected: int
    conflicts_resolved: int
    mean_gap_between_contacts: float  # minutes (at same station)
    schedule_density: float  # contacts per hour
    
    # === Robustness (if we have window data) ===
    mean_alternatives_per_sat: float  # average backup options
    min_alternatives: int  # worst case


def load_access_json_inputs(
    access_json_path: str,
) -> tuple[List[Satellite], List[GroundStation], List[ContactWindow], bh.Epoch, float, float]:
    """Load satellites/stations/windows from scripts/run_access_scenario.py JSON output."""
    payload = json.loads(Path(access_json_path).read_text(encoding="utf-8"))

    station_locations_by_name: dict[str, bh.Location] = {}
    try:
        for loc in bh.datasets.groundstations.load("ksat"):
            station_locations_by_name[str(loc.name)] = loc
    except Exception:
        pass

    epoch_start = bh.Epoch(str(payload["time"]["start"]))
    epoch_end = bh.Epoch(str(payload["time"]["end"]))
    duration_hours = float((epoch_end - epoch_start) / 3600.0)
    min_elev = float(payload.get("min_elevation_deg", 5.0))

    satellites_out: List[Satellite] = []
    for i, name in enumerate(payload.get("satellites", [])):
        satellites_out.append(
            Satellite(
                name=str(name) if name else f"SAT-{i+1:02d}",
                propagator=None,
                deployed_epoch=epoch_start,
                priority=1,
            )
        )

    stations_out: List[GroundStation] = []
    for name in payload.get("groundstations", []):
        loc = station_locations_by_name.get(str(name))
        stations_out.append(
            GroundStation(
                name=str(name),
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

    return satellites_out, stations_out, windows_out, epoch_start, duration_hours, min_elev


def compute_metrics(
    schedule: Schedule,
    satellites: List[Satellite],
    stations: List[GroundStation],
    all_windows: List[ContactWindow],
    conflicts_detected: int = 0,
    conflicts_resolved: int = 0,
) -> ScheduleMetrics:
    """
    Compute comprehensive metrics for a schedule.
    
    Args:
        schedule: The computed schedule
        satellites: All satellites in the problem
        stations: All ground stations
        all_windows: All available contact windows (for robustness analysis)
        conflicts_detected: Number of conflicts found during optimization
        conflicts_resolved: Number of conflicts successfully resolved
        
    Returns:
        ScheduleMetrics object with all computed metrics
    """
    n_total = len(satellites)
    n_assigned = len(schedule.assignments)
    n_unassigned = len(schedule.unassigned_satellites)
    
    # Reference epoch
    ref_epoch = satellites[0].deployed_epoch if satellites else None
    
    # Time metrics
    if schedule.assignments and ref_epoch:
        acq_times_hours = [
            (a.window.start_epoch - ref_epoch) / 3600.0 
            for a in schedule.assignments
        ]
        ttfc = min(acq_times_hours)
        ttlc = max(acq_times_hours)
        mean_acq = np.mean(acq_times_hours)
        median_acq = np.median(acq_times_hours)
        std_acq = np.std(acq_times_hours)
        max_acq = max(acq_times_hours)
    else:
        ttfc = ttlc = mean_acq = median_acq = std_acq = max_acq = float('inf')
    
    # Contact quality
    if schedule.assignments:
        elevations = [a.window.max_elevation for a in schedule.assignments]
        durations = [a.window.duration / 60.0 for a in schedule.assignments]  # minutes
        
        mean_elev = np.mean(elevations)
        min_elev = min(elevations)
        max_elev = max(elevations)
        mean_dur = np.mean(durations)
        total_contact = sum(durations)
    else:
        mean_elev = min_elev = max_elev = mean_dur = total_contact = 0.0
    
    # Station utilization
    contacts_per_station = {gs.name: 0 for gs in stations}
    time_per_station = {gs.name: 0.0 for gs in stations}
    
    for a in schedule.assignments:
        contacts_per_station[a.station.name] += 1
        time_per_station[a.station.name] += a.window.duration / 60.0
    
    stations_used = sum(1 for c in contacts_per_station.values() if c > 0)
    
    # Gap analysis (time between consecutive contacts at same station)
    gaps = []
    by_station = {}
    for a in schedule.assignments:
        if a.station.name not in by_station:
            by_station[a.station.name] = []
        by_station[a.station.name].append(a)
    
    for station_name, station_assigns in by_station.items():
        sorted_assigns = sorted(station_assigns, key=lambda a: a.window.start_epoch.mjd())
        for i in range(1, len(sorted_assigns)):
            gap = (sorted_assigns[i].window.start_epoch - 
                   sorted_assigns[i-1].window.end_epoch) / 60.0  # minutes
            gaps.append(gap)
    
    mean_gap = np.mean(gaps) if gaps else 0.0
    
    # Schedule density
    if ttlc > 0:
        schedule_density = n_assigned / ttlc  # contacts per hour
    else:
        schedule_density = 0.0
    
    # Robustness - count alternatives per satellite
    alternatives_per_sat = []
    for sat in satellites:
        n_windows = sum(1 for w in all_windows if w.satellite_name == sat.name)
        alternatives_per_sat.append(n_windows)
    
    mean_alternatives = np.mean(alternatives_per_sat) if alternatives_per_sat else 0.0
    min_alternatives = min(alternatives_per_sat) if alternatives_per_sat else 0
    
    return ScheduleMetrics(
        # Coverage
        total_satellites=n_total,
        assigned_satellites=n_assigned,
        unassigned_satellites=n_unassigned,
        assignment_rate=100.0 * n_assigned / n_total if n_total > 0 else 0.0,
        
        # Time
        time_to_first_contact=ttfc,
        time_to_last_contact=ttlc,
        mean_acquisition_time=mean_acq,
        median_acquisition_time=median_acq,
        std_acquisition_time=std_acq,
        max_acquisition_time=max_acq,
        
        # Quality
        mean_elevation=mean_elev,
        min_elevation=min_elev,
        max_elevation_achieved=max_elev,
        mean_duration=mean_dur,
        total_contact_time=total_contact,
        
        # Utilization
        stations_used=stations_used,
        total_stations=len(stations),
        utilization_rate=100.0 * stations_used / len(stations) if stations else 0.0,
        contacts_per_station=contacts_per_station,
        time_per_station=time_per_station,
        
        # Efficiency
        conflicts_detected=conflicts_detected,
        conflicts_resolved=conflicts_resolved,
        mean_gap_between_contacts=mean_gap,
        schedule_density=schedule_density,
        
        # Robustness
        mean_alternatives_per_sat=mean_alternatives,
        min_alternatives=min_alternatives,
    )


def print_metrics(metrics: ScheduleMetrics):
    """Print a formatted metrics report."""
    print("\n" + "=" * 70)
    print("SCHEDULE METRICS REPORT")
    print("=" * 70)
    
    print("\n📊 COVERAGE")
    print(f"  Assignment Rate:     {metrics.assignment_rate:.1f}% "
          f"({metrics.assigned_satellites}/{metrics.total_satellites} satellites)")
    if metrics.unassigned_satellites > 0:
        print(f"  ⚠️  Unassigned:       {metrics.unassigned_satellites} satellites")
    
    print("\n⏱️  TIMING (hours from deployment)")
    print(f"  Time to First Contact (TTFC): {metrics.time_to_first_contact:.2f} h")
    print(f"  Time to Last Contact:         {metrics.time_to_last_contact:.2f} h")
    print(f"  Mean Acquisition Time:        {metrics.mean_acquisition_time:.2f} h "
          f"(σ={metrics.std_acquisition_time:.2f})")
    print(f"  Median Acquisition Time:      {metrics.median_acquisition_time:.2f} h")
    
    print("\n📡 CONTACT QUALITY")
    print(f"  Mean Max Elevation:   {metrics.mean_elevation:.1f}° "
          f"(range: {metrics.min_elevation:.1f}° - {metrics.max_elevation_achieved:.1f}°)")
    print(f"  Mean Contact Duration: {metrics.mean_duration:.1f} min")
    print(f"  Total Contact Time:    {metrics.total_contact_time:.1f} min")
    
    print("\n🏢 STATION UTILIZATION")
    print(f"  Stations Used: {metrics.stations_used}/{metrics.total_stations} "
          f"({metrics.utilization_rate:.0f}%)")
    for station, count in sorted(metrics.contacts_per_station.items(), 
                                  key=lambda x: -x[1]):
        if count > 0:
            time_min = metrics.time_per_station[station]
            print(f"    {station:<12} {count:>2} contacts, {time_min:>5.1f} min total")
    
    print("\n⚙️  EFFICIENCY")
    print(f"  Conflicts Detected:   {metrics.conflicts_detected}")
    print(f"  Conflicts Resolved:   {metrics.conflicts_resolved}")
    print(f"  Mean Gap at Station:  {metrics.mean_gap_between_contacts:.1f} min")
    print(f"  Schedule Density:     {metrics.schedule_density:.2f} contacts/hour")
    
    print("\n🛡️  ROBUSTNESS")
    print(f"  Mean Alternatives/Sat: {metrics.mean_alternatives_per_sat:.1f} windows")
    print(f"  Worst Case:            {metrics.min_alternatives} windows")
    
    # Overall score (simple weighted combination)
    score = (
        metrics.assignment_rate * 0.4 +  # Coverage is critical
        (1.0 - min(metrics.time_to_last_contact / 24.0, 1.0)) * 100 * 0.3 +  # Faster is better
        min(metrics.mean_elevation / 45.0, 1.0) * 100 * 0.2 +  # Higher elevation is better
        min(metrics.mean_alternatives_per_sat / 50.0, 1.0) * 100 * 0.1  # More backups is better
    )
    
    print(f"\n📈 OVERALL SCORE: {score:.1f}/100")
    print("=" * 70)
    

# =============================================================================
# Satellite Deployment Simulation
# =============================================================================

def simulate_deployment(
    launch_state_eci: np.ndarray,
    epoch: bh.Epoch,
    n_satellites: int,
    separation_delta_v: float = 1.0,  # m/s per satellite
    seed: int = None,
) -> List[Satellite]:
    """
    Simulate satellite deployment from a launch vehicle.
    
    Satellites are released with small delta-V dispersions from the
    launch vehicle state, causing them to drift apart over time.
    
    Args:
        launch_state_eci: Launch vehicle ECI state at deployment [x,y,z,vx,vy,vz]
        epoch: Deployment epoch
        n_satellites: Number of satellites to deploy
        separation_delta_v: RMS delta-V for separation (m/s)
        seed: Random seed for reproducibility
        
    Returns:
        List of Satellite objects with propagators
    """
    if seed is not None:
        np.random.seed(seed)
    
    satellites = []
    
    # Compute velocity direction for along-track separation
    vel = launch_state_eci[3:6]
    vel_dir = vel / np.linalg.norm(vel)
    
    # Cross-track direction (perpendicular to velocity and radial)
    pos = launch_state_eci[0:3]
    radial_dir = pos / np.linalg.norm(pos)
    cross_track_dir = np.cross(vel_dir, radial_dir)
    cross_track_dir = cross_track_dir / np.linalg.norm(cross_track_dir)
    
    for i in range(n_satellites):
        # Random delta-V in RTN frame
        dv_along = np.random.normal(0, separation_delta_v)
        dv_cross = np.random.normal(0, separation_delta_v * 0.5)
        dv_radial = np.random.normal(0, separation_delta_v * 0.3)
        
        # Sequential along-track separation
        dv_along += (i - n_satellites/2) * 0.5  # Spread out along track
        
        # Apply delta-V
        state = launch_state_eci.copy()
        state[3:6] += (dv_along * vel_dir + 
                       dv_cross * cross_track_dir + 
                       dv_radial * radial_dir)
        
        # Create propagator (using Keplerian for simplicity, could use SGP4)
        prop = bh.KeplerianPropagator.from_eci(epoch, state, 60.0)
        
        sat = Satellite(
            name=f"SAT-{i+1:02d}",
            propagator=prop,
            deployed_epoch=epoch,
            priority=1,
        )
        satellites.append(sat)
    
    return satellites


# =============================================================================
# Ground Station Network
# =============================================================================

def create_ground_station_network() -> List[GroundStation]:
    """
    Create a realistic global ground station network.
    
    Returns:
        List of GroundStation objects
    """
    stations = [
        GroundStation(
            name="Svalbard",
            location=bh.PointLocation(15.4, 78.2, 458.0),
            min_elevation=5.0,
        ),
        GroundStation(
            name="Fairbanks",
            location=bh.PointLocation(-147.5, 64.8, 200.0),
            min_elevation=5.0,
        ),
        GroundStation(
            name="Wallops",
            location=bh.PointLocation(-75.5, 37.9, 10.0),
            min_elevation=10.0,
        ),
        GroundStation(
            name="Santiago",
            location=bh.PointLocation(-70.7, -33.4, 500.0),
            min_elevation=5.0,
        ),
        GroundStation(
            name="Bangalore",
            location=bh.PointLocation(77.6, 13.0, 920.0),
            min_elevation=10.0,
        ),
    ]
    return stations


# =============================================================================
# Access Window Computation
# =============================================================================

def compute_all_access_windows(
    satellites: List[Satellite],
    stations: List[GroundStation],
    start_epoch: bh.Epoch,
    duration_hours: float = 24.0,
) -> List[ContactWindow]:
    """
    Compute all access windows for all satellite-station pairs.
    
    Args:
        satellites: List of satellites
        stations: List of ground stations
        start_epoch: Start of scheduling window
        duration_hours: Duration to search for contacts
        
    Returns:
        List of ContactWindow objects
    """
    end_epoch = start_epoch + duration_hours * 3600.0
    
    print(f"\n[Access Computation]")
    print(f"  Satellites: {len(satellites)}")
    print(f"  Stations: {len(stations)}")
    print(f"  Time window: {duration_hours} hours")
    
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
    # (we'll filter by station-specific limits later)
    min_elev = min(gs.min_elevation for gs in stations)
    constraint = bh.ElevationConstraint(min_elevation_deg=min_elev)
    
    # Compute all windows at once (brahe handles the N×M computation efficiently)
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
# Bipartite Matching Solver
# =============================================================================

def solve_bpm_assignment(
    satellites: List[Satellite],
    stations: List[GroundStation],
    windows: List[ContactWindow],
    cost_function: str = "earliest",
    min_gap_seconds: float = 300.0,
) -> Schedule:
    """
    Solve optimal satellite-to-window assignment using Hungarian algorithm
    with integrated conflict resolution.
    
    This uses an iterative approach:
    1. Solve initial bipartite matching (satellites ↔ windows)
    2. Detect conflicts at each station (overlapping passes)
    3. Reassign conflicting satellites to alternative windows
    4. Repeat until no conflicts or no alternatives remain
    
    Args:
        satellites: List of satellites to acquire
        stations: List of ground stations
        windows: List of available contact windows
        cost_function: How to compute assignment cost
            - "earliest": Minimize time to first contact
            - "max_elevation": Maximize link quality (max elevation)
            - "duration": Maximize contact duration
        min_gap_seconds: Minimum gap between contacts at same station
            
    Returns:
        Schedaule with optimal conflict-free assignments
    """
    print(f"\n[Bipartite Matching with Conflict Resolution]")
    print(f"  Cost function: {cost_function}")
    print(f"  Min gap between contacts: {min_gap_seconds}s")
    
    n_sats = len(satellites)
    n_windows = len(windows)
    
    if n_windows == 0:
        print("  ERROR: No access windows available!")
        return Schedule(
            assignments=[],
            unassigned_satellites=satellites.copy(),
            total_acquisition_time=float('inf'),
        )
    
    # Create satellite name to index mapping
    sat_idx = {sat.name: i for i, sat in enumerate(satellites)}
    
    # Reference epoch for cost calculation
    ref_epoch = min(w.start_epoch for w in windows)
    
    # Build cost matrix (n_sats × n_windows)
    # Use large value for infeasible assignments
    INF = 1e12
    cost_matrix = np.full((n_sats, n_windows), INF)
    
    for j, w in enumerate(windows):
        if w.satellite_name not in sat_idx:
            continue
        i = sat_idx[w.satellite_name]
        
        if cost_function == "earliest":
            # Minimize time to contact (seconds from reference)
            cost_matrix[i, j] = w.start_epoch - ref_epoch
        elif cost_function == "max_elevation":
            # Maximize elevation (negate for minimization)
            cost_matrix[i, j] = -w.max_elevation
        elif cost_function == "duration":
            # Maximize duration (negate for minimization)
            cost_matrix[i, j] = -w.duration
        else:
            cost_matrix[i, j] = w.start_epoch - ref_epoch
    
    # Solve initial assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Build initial assignments
    initial_assignments = []
    for sat_i, win_j in zip(row_ind, col_ind):
        if cost_matrix[sat_i, win_j] >= INF:
            continue
        sat = satellites[sat_i]
        window = windows[win_j]
        station = next(gs for gs in stations if gs.name == window.station_name)
        initial_assignments.append(Assignment(satellite=sat, station=station, window=window))
    
    print(f"  Initial assignments: {len(initial_assignments)}")
    
    # Resolve conflicts iteratively
    used_window_ids = set()
    final_assignments = []
    to_reassign = []
    
    # Group by station and sort by time
    by_station = {}
    for a in initial_assignments:
        if a.station.name not in by_station:
            by_station[a.station.name] = []
        by_station[a.station.name].append(a)
    
    for station_name in by_station:
        by_station[station_name].sort(key=lambda a: a.window.start_epoch.mjd())
    
    # Greedy selection respecting min_gap
    conflicts_found = 0
    for station_name, station_assigns in by_station.items():
        last_end = None
        for a in station_assigns:
            if last_end is None:
                final_assignments.append(a)
                used_window_ids.add(id(a.window))
                last_end = a.window.end_epoch
            else:
                gap = a.window.start_epoch - last_end
                if gap >= min_gap_seconds:
                    final_assignments.append(a)
                    used_window_ids.add(id(a.window))
                    last_end = a.window.end_epoch
                else:
                    conflicts_found += 1
                    to_reassign.append(a.satellite)
    
    print(f"  Conflicts detected: {conflicts_found}")
    
    # Try to reassign conflicting satellites to alternative windows
    reassigned_count = 0
    still_unassigned = []
    
    for sat in to_reassign:
        # Find unused windows for this satellite
        sat_i = sat_idx[sat.name]
        alt_windows = []
        for j, w in enumerate(windows):
            if w.satellite_name != sat.name:
                continue
            if id(w) in used_window_ids:
                continue
            alt_windows.append((j, w))
        
        # Sort by cost (prefer lower cost = earlier/better)
        alt_windows.sort(key=lambda x: cost_matrix[sat_i, x[0]])
        
        assigned = False
        for win_j, w in alt_windows:
            station_name = w.station_name
            # Check conflict with existing assignments at this station
            station_assigns = [a for a in final_assignments if a.station.name == station_name]
            
            conflict = False
            for a in station_assigns:
                # Check gap before and after
                gap_before = w.start_epoch - a.window.end_epoch
                gap_after = a.window.start_epoch - w.end_epoch
                
                # Conflict if windows overlap or gap too small
                if gap_before < min_gap_seconds and gap_after < min_gap_seconds:
                    conflict = True
                    break
            
            if not conflict:
                station = next(gs for gs in stations if gs.name == w.station_name)
                new_assign = Assignment(satellite=sat, station=station, window=w)
                final_assignments.append(new_assign)
                used_window_ids.add(id(w))
                reassigned_count += 1
                assigned = True
                break
        
        if not assigned:
            still_unassigned.append(sat)
    
    print(f"  Reassigned to alternatives: {reassigned_count}")
    
    # Sort final assignments by start time
    final_assignments.sort(key=lambda a: a.window.start_epoch.mjd())
    
    # Find all unassigned satellites
    assigned_sat_names = set(a.satellite.name for a in final_assignments)
    unassigned = [sat for sat in satellites if sat.name not in assigned_sat_names]
    
    # Calculate total acquisition time
    if final_assignments:
        deployment_epoch = satellites[0].deployed_epoch
        last_contact = max(a.window.end_epoch for a in final_assignments)
        total_time = last_contact - deployment_epoch
    else:
        total_time = float('inf')
    
    print(f"  Final assignments: {len(final_assignments)}/{n_sats} satellites")
    print(f"  Unassigned: {len(unassigned)}")
    if final_assignments:
        print(f"  Total acquisition time: {total_time/3600:.2f} hours")
    
    schedule = Schedule(
        assignments=final_assignments,
        unassigned_satellites=unassigned,
        total_acquisition_time=total_time,
    )
    
    # Return schedule plus conflict stats for metrics
    return schedule, conflicts_found, reassigned_count


# =============================================================================
# Conflict Resolution
# =============================================================================

def check_and_resolve_conflicts(
    schedule: Schedule,
    min_gap_seconds: float = 300.0,
) -> Schedule:
    """
    Check for and resolve scheduling conflicts.
    
    Conflicts occur when:
    1. Same station has overlapping windows
    2. Insufficient time for antenna slew between contacts
    
    Args:
        schedule: Initial schedule from BPM
        min_gap_seconds: Minimum gap between contacts at same station
        
    Returns:
        Conflict-free schedule (may have fewer assignments)
    """
    print(f"\n[Conflict Resolution]")
    print(f"  Minimum gap: {min_gap_seconds} seconds")
    
    # Group assignments by station
    by_station = {}
    for a in schedule.assignments:
        if a.station.name not in by_station:
            by_station[a.station.name] = []
        by_station[a.station.name].append(a)
    
    # Sort by start time within each station
    for station_name in by_station:
        by_station[station_name].sort(key=lambda a: a.window.start_epoch.mjd())
    
    # Check for conflicts and remove later conflicting assignments
    valid_assignments = []
    removed_sats = []
    
    for station_name, station_assignments in by_station.items():
        last_end = None
        for a in station_assignments:
            if last_end is None:
                valid_assignments.append(a)
                last_end = a.window.end_epoch
            else:
                gap = a.window.start_epoch - last_end
                if gap >= min_gap_seconds:
                    valid_assignments.append(a)
                    last_end = a.window.end_epoch
                else:
                    print(f"  Conflict: {a.satellite.name} at {station_name} "
                          f"(gap={gap:.0f}s < {min_gap_seconds}s)")
                    removed_sats.append(a.satellite)
    
    # Update unassigned list
    unassigned = schedule.unassigned_satellites + removed_sats
    
    # Recalculate total time
    if valid_assignments:
        deployment_epoch = valid_assignments[0].satellite.deployed_epoch
        last_contact = max(a.window.end_epoch for a in valid_assignments)
        total_time = last_contact - deployment_epoch
    else:
        total_time = float('inf')
    
    print(f"  Valid assignments: {len(valid_assignments)}")
    print(f"  Removed due to conflicts: {len(removed_sats)}")
    
    return Schedule(
        assignments=valid_assignments,
        unassigned_satellites=unassigned,
        total_acquisition_time=total_time,
    )


# =============================================================================
# BPM Solver for Simulation (with probability weights)
# =============================================================================

def solve_bpm_batch(
    satellites: List[Satellite],
    stations: List[GroundStation],
    windows: List[ContactWindow],
    current_time: bh.Epoch,
    horizon_hours: float,
    deployment_epoch: bh.Epoch,
    confirmed_sats: Set[str],
    scheduled_windows: Dict[str, List[ContactWindow]],
    base_failure_prob: float = 0.05,
    failure_growth_rate: float = 0.03,
    max_failure_probability: float = 0.35,
    min_gap_seconds: float = 300.0,
) -> List[Tuple[Satellite, GroundStation, ContactWindow]]:
    """
    Solve BPM for a planning horizon and return ALL matched contacts.
    
    This is the proper BPM algorithm:
        1. Build bipartite graph: unconfirmed satellites × windows in [t_k, t_k + H_BM)
        2. Edge weight = priority × success_probability
        3. Solve maximum weight matching (Hungarian algorithm)
        4. Return ALL matched contacts (not just one!)
    
    Args:
        satellites: All satellites
        stations: All ground stations  
        windows: All contact windows
        current_time: Current planning time t_k
        horizon_hours: Planning horizon H_BM in hours
        deployment_epoch: Deployment epoch for failure probability
        confirmed_sats: Set of confirmed satellite names
        scheduled_windows: Already scheduled windows per station
        base_failure_prob: Base failure probability
        failure_growth_rate: Failure probability growth per hour
        max_failure_probability: Maximum failure probability cap
        min_gap_seconds: Minimum gap between contacts
        
    Returns:
        List of (satellite, station, window) tuples for all matched contacts
    """
    # Get unconfirmed satellites
    remaining_sats = [s for s in satellites if s.name not in confirmed_sats]
    
    if not remaining_sats:
        return []
    
    # Get windows in planning horizon for remaining satellites
    horizon_end = current_time + horizon_hours * 3600.0
    horizon_windows = [
        w for w in windows
        if w.start_epoch >= current_time 
        and w.start_epoch < horizon_end
        and w.satellite_name not in confirmed_sats
    ]
    
    if not horizon_windows:
        return []
    
    # Filter windows that conflict with already scheduled contacts
    def has_conflict_with_scheduled(window: ContactWindow) -> bool:
        station_scheduled = scheduled_windows.get(window.station_name, [])
        for scheduled in station_scheduled:
            gap_before = window.start_epoch - scheduled.end_epoch
            gap_after = scheduled.start_epoch - window.end_epoch
            if gap_before < min_gap_seconds and gap_after < min_gap_seconds:
                return True
        return False
    
    valid_windows = [w for w in horizon_windows if not has_conflict_with_scheduled(w)]
    
    if not valid_windows:
        return []
    
    # Build lookups
    sat_lookup = {sat.name: sat for sat in remaining_sats}
    station_lookup = {gs.name: gs for gs in stations}
    sat_idx = {sat.name: i for i, sat in enumerate(remaining_sats)}
    
    n_sats = len(remaining_sats)
    n_windows = len(valid_windows)
    
    # Build cost matrix with probability weights
    # cost = -priority * success_probability (negative for minimization)
    INF = 1e12
    cost_matrix = np.full((n_sats, n_windows), INF)
    
    for j, w in enumerate(valid_windows):
        if w.satellite_name not in sat_idx:
            continue
        i = sat_idx[w.satellite_name]
        sat = sat_lookup[w.satellite_name]
        
        # Compute success probability for this window
        hours_since_deployment = (w.start_epoch - deployment_epoch) / 3600.0
        failure_prob = base_failure_prob + failure_growth_rate * hours_since_deployment

        elev = float(np.clip(w.max_elevation, 0.0, 90.0))
        elevation_factor = 1.0 - 0.5 * (elev / 90.0)
        failure_prob *= elevation_factor

        failure_prob = min(failure_prob, max_failure_probability)
        success_prob = 1.0 - failure_prob
        
        # Cost = -priority * success_prob (we want to maximize expected value)
        cost_matrix[i, j] = -sat.priority * success_prob
    
    # Solve assignment (Hungarian algorithm)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Collect ALL matched contacts (not just one!)
    matched_contacts = []
    for sat_i, win_j in zip(row_ind, col_ind):
        if cost_matrix[sat_i, win_j] >= INF:
            continue
        
        window = valid_windows[win_j]
        sat = remaining_sats[sat_i]
        station = station_lookup[window.station_name]
        matched_contacts.append((sat, station, window))
    
    # Sort by start time for execution order
    matched_contacts.sort(key=lambda x: x[2].start_epoch.mjd())
    
    # Post-processing: check for conflicts WITHIN the batch
    # (ground station can only do one contact at a time)
    feasible_contacts = []
    batch_scheduled: Dict[str, List[ContactWindow]] = {gs.name: [] for gs in stations}
    
    for sat, station, window in matched_contacts:
        # Check if this window conflicts with already-selected windows in this batch
        station_batch = batch_scheduled[station.name]
        has_conflict = False
        for scheduled in station_batch:
            gap_before = window.start_epoch - scheduled.end_epoch
            gap_after = scheduled.start_epoch - window.end_epoch
            if gap_before < min_gap_seconds and gap_after < min_gap_seconds:
                has_conflict = True
                break
        
        if not has_conflict:
            feasible_contacts.append((sat, station, window))
            batch_scheduled[station.name].append(window)
    
    return feasible_contacts


# =============================================================================
# BPM Simulation Controller (Batch Execution with Replanning)
# =============================================================================

class BPMSimulationController:
    """
    Simulation controller for BPM scheduler with batch execution.
    
    This implements proper BPM scheduling:
        1. At planning time t_k, solve BPM for horizon [t_k, t_k + H_BM)
        2. Execute ALL matched contacts in the batch (in time order)
        3. After batch completes, replan at next planning step
    
    Key differences from greedy:
        - Uses success probabilities p_w for edge weights
        - Solves optimization (Hungarian algorithm) once per batch
        - Executes MULTIPLE contacts before replanning
        - "Cheap" optimization: one-shot assignment per batch
    
    Key difference from MPC:
        - No rolling horizon with receding optimization
        - No integer programming over many time slots
        - Just smart one-shot matching per batch
    """
    
    def __init__(
        self,
        satellites: List[Satellite],
        stations: List[GroundStation],
        windows: List[ContactWindow],
        deployment_epoch: bh.Epoch,
        planning_horizon_hours: float = 4.0,  # H_BM parameter
        base_failure_probability: float = 0.05,
        failure_growth_rate: float = 0.03,
        max_failure_probability: float = 0.35,
        min_gap_seconds: float = 300.0,
        seed: int = 42,
    ):
        self.satellites = satellites
        self.stations = stations
        self.windows = windows
        self.deployment_epoch = deployment_epoch
        self.planning_horizon_hours = planning_horizon_hours
        self.base_failure_probability = base_failure_probability
        self.failure_growth_rate = failure_growth_rate
        self.max_failure_probability = max_failure_probability
        self.min_gap_seconds = min_gap_seconds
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
        """Compute time-dependent failure probability (easier + elevation-aware)."""
        hours_since_deployment = (window.start_epoch - self.deployment_epoch) / 3600.0
        failure_prob = self.base_failure_probability + self.failure_growth_rate * hours_since_deployment

        elev = float(np.clip(window.max_elevation, 0.0, 90.0))
        elevation_factor = 1.0 - 0.5 * (elev / 90.0)
        failure_prob *= elevation_factor

        return float(min(failure_prob, self.max_failure_probability))
    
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
        Run the full acquisition campaign with BPM batch scheduling.
        
        Algorithm:
            1. At planning time t_k, solve BPM for horizon [t_k, t_k + H_BM)
            2. Execute ALL matched contacts in time order
            3. Update confirmations after each contact
            4. After batch completes (or end of horizon), replan
            5. Repeat until all confirmed or no more windows
        """
        contacts_attempted = 0
        contacts_succeeded = 0
        contacts_failed = 0
        final_contacts: List[ScheduledContact] = []
        
        current_time = self.deployment_epoch
        
        while True:
            if len(self.confirmed_satellites) >= len(self.satellites):
                break
            
            # Solve BPM for the planning horizon - get ALL matched contacts
            batch = solve_bpm_batch(
                satellites=self.satellites,
                stations=self.stations,
                windows=self.windows,
                current_time=current_time,
                horizon_hours=self.planning_horizon_hours,
                deployment_epoch=self.deployment_epoch,
                confirmed_sats=self.confirmed_satellites,
                scheduled_windows=self.scheduled_windows,
                base_failure_prob=self.base_failure_probability,
                failure_growth_rate=self.failure_growth_rate,
                max_failure_probability=self.max_failure_probability,
                min_gap_seconds=self.min_gap_seconds,
            )
            
            if not batch:
                # No contacts in this horizon, advance time
                current_time = current_time + self.planning_horizon_hours * 3600.0
                # Check if we've gone past all windows
                future_windows = [w for w in self.windows if w.start_epoch >= current_time]
                if not future_windows:
                    break
                continue
            
            self.replans_count += 1
            batch_size = len(batch)
            
            # Execute ALL contacts in the batch (in time order)
            for sat, station, window in batch:
                # Skip if satellite was already confirmed (by earlier contact in batch)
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
                        "batch_size": batch_size,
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
                        "batch_size": batch_size,
                    })
            
            # After batch completes, advance to end of last contact and replan
            if batch:
                current_time = batch[-1][2].end_epoch
        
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

def run_monte_carlo_bpm(
    satellites: List[Satellite],
    stations: List[GroundStation],
    windows: List[ContactWindow],
    deployment_epoch: bh.Epoch,
    n_simulations: int = 100,
    planning_horizon_hours: float = 4.0,
    base_failure_prob: float = 0.05,
    failure_growth_rate: float = 0.03,
    max_failure_probability: float = 0.35,
) -> List[SimulationResult]:
    """Run Monte Carlo simulations with BPM batch scheduler."""
    results = []
    
    for i in range(n_simulations):
        controller = BPMSimulationController(
            satellites=satellites,
            stations=stations,
            windows=windows,
            deployment_epoch=deployment_epoch,
            planning_horizon_hours=planning_horizon_hours,
            base_failure_probability=base_failure_prob,
            failure_growth_rate=failure_growth_rate,
            max_failure_probability=max_failure_probability,
            seed=i * 1000,
        )
        
        result = controller.run_simulation()
        results.append(result)
    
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
# Visualization (Simulation with Replanning)
# =============================================================================

def plot_bpm_schedule(
    result: SimulationResult,
    stations: List[GroundStation],
    deployment_epoch: bh.Epoch,
    title: str = "BPM Schedule with Replanning",
) -> plt.Figure:
    """
    Plot the BPM schedule timeline showing success/failure contacts.
    """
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
        elif contact.status == ContactStatus.SKIPPED:
            face_color = 'lightgray'
            edge_color = 'gray'
            edge_width = 1
            alpha = 0.3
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
    legend_elements.append(
        plt.Rectangle((0, 0), 1, 1, facecolor='lightgray',
                      edgecolor='gray', linewidth=1, alpha=0.3, label='Skipped')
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
        f"Failed: {n_failed} | Replans: {result.replans_performed}"
    )
    ax.text(
        0.02, 0.98, summary, transform=ax.transAxes, fontsize=10,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8)
    )
    
    plt.tight_layout()
    return fig


def plot_monte_carlo_results(
    results: List[SimulationResult],
    analysis: dict,
) -> plt.Figure:
    """
    Plot Monte Carlo analysis for BPM scheduler.
    """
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
    
    # === 5. Contacts Attempted ===
    ax5 = fig.add_subplot(gs[1, 1])
    contacts = [r.contacts_attempted for r in results]
    ax5.hist(contacts, bins=20, alpha=0.7, color='orange', edgecolor='darkorange')
    ax5.axvline(
        np.mean(contacts), color='red', linestyle='--', linewidth=2,
        label=f'Mean: {np.mean(contacts):.1f}'
    )
    ax5.set_xlabel('Contacts Attempted')
    ax5.set_ylabel('Frequency')
    ax5.set_title('Contacts Attempted', fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # === 6. Summary Stats ===
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    
    summary_text = (
        f"BPM SCHEDULER RESULTS\n"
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
        f"CONTACTS:\n"
        f"  Mean Attempted: {analysis['contacts_attempted_mean']:.1f}\n"
        f"  Mean Replans:   {analysis['replans_mean']:.1f}\n"
        f"  Success Rate:   {analysis['success_rate_mean']:.1f}%\n\n"
        f"NOTE: BPM uses probability-weighted\n"
        f"matching, replans after each contact."
    )
    
    ax6.text(
        0.1, 0.95, summary_text, transform=ax6.transAxes,
        fontsize=11, verticalalignment='top', fontfamily='monospace',
        bbox=dict(
            boxstyle='round', facecolor='lightcyan',
            alpha=0.9, edgecolor='steelblue'
        )
    )
    
    plt.suptitle(
        'BPM Scheduler: Monte Carlo Analysis',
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
    print(f"Replans: {result.replans_performed}")
    print(f"\nContacts:")
    print(f"  Attempted: {result.contacts_attempted}")
    print(f"  Succeeded: {result.contacts_succeeded}")
    print(f"  Failed: {result.contacts_failed}")
    
    if result.contacts_attempted > 0:
        success_rate = result.contacts_succeeded / result.contacts_attempted * 100
        print(f"  Success Rate: {success_rate:.1f}%")
    
    print("\nNote: BPM uses probability-weighted matching, replans after each contact.")


# =============================================================================
# Legacy Visualization (One-Shot Schedule)
# =============================================================================

def plot_gantt_schedule(
    schedule: Schedule,
    stations: List[GroundStation],
    title: str = "Satellite Acquisition Schedule",
) -> plt.Figure:
    """
    Create Gantt chart visualization of the acquisition schedule.
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Reference time
    if schedule.assignments:
        ref_epoch = schedule.assignments[0].satellite.deployed_epoch
    else:
        return fig
    
    # Station colors
    colors = plt.cm.Set3(np.linspace(0, 1, len(stations)))
    station_colors = {gs.name: colors[i] for i, gs in enumerate(stations)}
    
    # Y-axis: satellites
    sat_names = sorted(set(a.satellite.name for a in schedule.assignments))
    sat_y = {name: i for i, name in enumerate(sat_names)}
    
    # Add unassigned satellites
    for sat in schedule.unassigned_satellites:
        if sat.name not in sat_y:
            sat_y[sat.name] = len(sat_y)
            sat_names.append(sat.name)
    
    # Plot each assignment as a bar
    bar_height = 0.6
    for a in schedule.assignments:
        y = sat_y[a.satellite.name]
        start_hours = (a.window.start_epoch - ref_epoch) / 3600.0
        duration_hours = a.window.duration / 3600.0
        
        rect = Rectangle(
            (start_hours, y - bar_height/2),
            duration_hours, bar_height,
            facecolor=station_colors[a.station.name],
            edgecolor='black',
            linewidth=1,
        )
        ax.add_patch(rect)
        
        # Add station label
        ax.text(start_hours + duration_hours/2, y, 
                a.station.name[:3], ha='center', va='center', fontsize=8)
    
    # Mark unassigned satellites
    for sat in schedule.unassigned_satellites:
        y = sat_y[sat.name]
        ax.text(0.5, y, "UNASSIGNED", ha='left', va='center', 
                fontsize=9, color='red', style='italic')
    
    # Formatting
    ax.set_xlim(-0.5, schedule.total_acquisition_time/3600 + 1)
    ax.set_ylim(-0.5, len(sat_names) - 0.5)
    ax.set_yticks(range(len(sat_names)))
    ax.set_yticklabels(sat_names)
    ax.set_xlabel('Time Since Deployment (hours)')
    ax.set_ylabel('Satellite')
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis='x')
    
    # Legend for stations
    legend_patches = [plt.Rectangle((0,0), 1, 1, facecolor=station_colors[gs.name], 
                                      edgecolor='black', label=gs.name)
                      for gs in stations]
    ax.legend(handles=legend_patches, loc='upper right', title='Ground Stations')
    
    plt.tight_layout()
    return fig


def plot_schedule_summary(
    schedule: Schedule,
    satellites: List[Satellite],
    stations: List[GroundStation],
    metrics: Optional[ScheduleMetrics] = None,
) -> plt.Figure:
    """
    Create comprehensive summary statistics visualization (2x3 grid).
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    # Reference epoch
    ref_epoch = satellites[0].deployed_epoch if satellites else None
    
    # === Row 1 ===
    
    # 1.1 Station utilization (contacts per station)
    ax = axes[0, 0]
    station_counts = {gs.name: 0 for gs in stations}
    for a in schedule.assignments:
        station_counts[a.station.name] += 1
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(stations)))
    bars = ax.bar(station_counts.keys(), station_counts.values(), 
                  color=colors, edgecolor='black')
    ax.set_xlabel('Ground Station')
    ax.set_ylabel('Number of Satellites')
    ax.set_title('Contacts per Station')
    ax.tick_params(axis='x', rotation=30)
    for bar, count in zip(bars, station_counts.values()):
        if count > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    str(count), ha='center', va='bottom', fontweight='bold')
    
    # 1.2 Station time utilization (minutes per station)
    ax = axes[0, 1]
    time_per_station = {gs.name: 0.0 for gs in stations}
    for a in schedule.assignments:
        time_per_station[a.station.name] += a.window.duration / 60.0
    
    bars = ax.bar(time_per_station.keys(), time_per_station.values(), 
                  color=colors, edgecolor='black')
    ax.set_xlabel('Ground Station')
    ax.set_ylabel('Contact Time (minutes)')
    ax.set_title('Total Contact Time per Station')
    ax.tick_params(axis='x', rotation=30)
    for bar, t in zip(bars, time_per_station.values()):
        if t > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{t:.1f}', ha='center', va='bottom', fontsize=9)
    
    # 1.3 Acquisition timeline (cumulative)
    ax = axes[0, 2]
    if schedule.assignments and ref_epoch:
        acq_times = sorted([
            (a.window.start_epoch - ref_epoch) / 3600.0 
            for a in schedule.assignments
        ])
        cumulative = np.arange(1, len(acq_times) + 1)
        ax.step(acq_times, cumulative, where='post', color='steelblue', linewidth=2)
        ax.fill_between(acq_times, cumulative, step='post', alpha=0.3, color='steelblue')
        
        # Mark key milestones
        ax.axhline(len(satellites) * 0.5, color='orange', linestyle='--', 
                   alpha=0.7, label='50% acquired')
        ax.axhline(len(satellites), color='green', linestyle='--', 
                   alpha=0.7, label='100% acquired')
        ax.legend(loc='lower right')
    ax.set_xlabel('Time Since Deployment (hours)')
    ax.set_ylabel('Satellites Acquired')
    ax.set_title('Cumulative Acquisition Progress')
    ax.grid(True, alpha=0.3)
    
    # === Row 2 ===
    
    # 2.1 Acquisition time distribution
    ax = axes[1, 0]
    if schedule.assignments and ref_epoch:
        acq_times = [(a.window.start_epoch - ref_epoch) / 3600.0 
                     for a in schedule.assignments]
        ax.hist(acq_times, bins=12, color='forestgreen', edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(acq_times), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {np.mean(acq_times):.2f}h')
        ax.axvline(np.median(acq_times), color='orange', linestyle=':', linewidth=2,
                   label=f'Median: {np.median(acq_times):.2f}h')
        ax.legend()
    ax.set_xlabel('Time to First Contact (hours)')
    ax.set_ylabel('Number of Satellites')
    ax.set_title('Acquisition Time Distribution')
    
    # 2.2 Contact quality (elevation vs duration scatter)
    ax = axes[1, 1]
    if schedule.assignments:
        elevations = [a.window.max_elevation for a in schedule.assignments]
        durations = [a.window.duration / 60.0 for a in schedule.assignments]
        station_names = [a.station.name for a in schedule.assignments]
        
        # Color by station
        station_color_map = {gs.name: colors[i] for i, gs in enumerate(stations)}
        scatter_colors = [station_color_map[s] for s in station_names]
        
        ax.scatter(elevations, durations, c=scatter_colors, s=100, 
                   edgecolor='black', alpha=0.8)
        
        # Add regression line
        if len(elevations) > 2:
            z = np.polyfit(elevations, durations, 1)
            p = np.poly1d(z)
            x_line = np.linspace(min(elevations), max(elevations), 100)
            ax.plot(x_line, p(x_line), 'r--', alpha=0.5, label='Trend')
        
        ax.set_xlabel('Max Elevation (degrees)')
        ax.set_ylabel('Contact Duration (minutes)')
        ax.set_title('Contact Quality: Elevation vs Duration')
        ax.grid(True, alpha=0.3)
    
    # 2.3 Metrics summary card
    ax = axes[1, 2]
    ax.axis('off')
    
    if metrics:
        summary_text = (
            f"SCHEDULE METRICS\n"
            f"{'=' * 30}\n\n"
            f"Coverage:        {metrics.assignment_rate:.0f}% "
            f"({metrics.assigned_satellites}/{metrics.total_satellites})\n\n"
            f"Time to First:   {metrics.time_to_first_contact:.2f} h\n"
            f"Time to Last:    {metrics.time_to_last_contact:.2f} h\n"
            f"Mean Acq Time:   {metrics.mean_acquisition_time:.2f} h\n\n"
            f"Mean Elevation:  {metrics.mean_elevation:.1f} deg\n"
            f"Mean Duration:   {metrics.mean_duration:.1f} min\n"
            f"Total Contact:   {metrics.total_contact_time:.1f} min\n\n"
            f"Stations Used:   {metrics.stations_used}/{metrics.total_stations}\n"
            f"Conflicts:       {metrics.conflicts_resolved}/{metrics.conflicts_detected} resolved\n\n"
            f"Alternatives/Sat: {metrics.mean_alternatives_per_sat:.1f}\n"
            f"Schedule Density: {metrics.schedule_density:.2f}/hr"
        )
        ax.text(0.1, 0.95, summary_text, transform=ax.transAxes, 
                fontsize=11, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
    
    plt.tight_layout()
    return fig


def print_schedule(schedule: Schedule):
    """Print the schedule in a readable format."""
    print("\n" + "=" * 70)
    print("ACQUISITION SCHEDULE")
    print("=" * 70)
    
    if not schedule.assignments:
        print("\nNo assignments made!")
        return
    
    ref_epoch = schedule.assignments[0].satellite.deployed_epoch
    
    # Sort by start time
    sorted_assignments = sorted(schedule.assignments, 
                                 key=lambda a: a.window.start_epoch.mjd())
    
    print(f"\n{'Satellite':<12} {'Station':<12} {'Start (T+h:mm)':<15} "
          f"{'Duration':<10} {'Max Elev':<10}")
    print("-" * 70)
    
    for a in sorted_assignments:
        t_hours = (a.window.start_epoch - ref_epoch) / 3600.0
        hours = int(t_hours)
        minutes = int((t_hours - hours) * 60)
        
        print(f"{a.satellite.name:<12} {a.station.name:<12} "
              f"T+{hours:02d}:{minutes:02d}         "
              f"{a.window.duration/60:>6.1f} min  {a.window.max_elevation:>6.1f}°")
    
    print("-" * 70)
    print(f"Total satellites: {len(schedule.assignments)}")
    print(f"Total acquisition time: {schedule.total_acquisition_time/3600:.2f} hours")
    
    if schedule.unassigned_satellites:
        print(f"\nUNASSIGNED ({len(schedule.unassigned_satellites)}):")
        for sat in schedule.unassigned_satellites:
            print(f"  - {sat.name}")


# =============================================================================
# Main Demonstration
# =============================================================================

def main(access_json_path: str | None = None):
    """
    Main demonstration of BPM-based acquisition scheduling with replanning.
    
    This demonstrates the BPM scheduler's behavior under uncertainty:
        1. Setup: Create satellites, ground stations, compute windows
        2. Simulation: Run BPM scheduler with batch execution per horizon
        3. Monte Carlo: Run 100 simulations to show statistical behavior
        4. Analysis: Compare acquisition rates and timing
    
    Key BPM parameters:
        - H_BM: Planning horizon (how far ahead to look for matching)
        - Batch execution: Execute ALL matched contacts before replanning
    """

    print(f"\n{'='*70}")
    print("BPM ACQUISITION SCHEDULING (BATCH EXECUTION)")
    print(f"{'='*70}")
    
    if access_json_path:
        print(f"\n[Setup] Loading precomputed access windows from: {access_json_path}")
        satellites, stations, windows, epoch, duration_hours, min_elev = load_access_json_inputs(
            access_json_path
        )
        n_satellites = len(satellites)
        print(f"  Satellites: {n_satellites}")
        print(f"  Stations:   {len(stations)} (min_elev={min_elev:.1f}°)")
        print(f"  Windows:    {len(windows)}")
    else:
        # === Define deployment scenario ===
        # Sun-synchronous launch to 550 km altitude
        epoch = bh.Epoch.from_datetime(2025, 6, 15, 12, 0, 0.0, 0, bh.TimeSystem.UTC)
    
        # Launch vehicle state at deployment (SSO at 550 km)
        oe_launch = np.array([
            bh.constants.R_EARTH + 550e3,  # Semi-major axis (m)
            0.001,                          # Eccentricity
            97.5,                           # Inclination (deg) - SSO
            0.0,                            # RAAN (deg)
            0.0,                            # Argument of perigee (deg)
            0.0,                            # Mean anomaly (deg)
        ])
        launch_state = bh.state_koe_to_eci(oe_launch, bh.AngleFormat.DEGREES)

        # === Simulate deployment ===
        n_satellites = 50
        print(f"\n[Deployment Simulation]")
        print(f"  Deploying {n_satellites} satellites from launch vehicle")

        satellites = simulate_deployment(
            launch_state_eci=launch_state,
            epoch=epoch,
            n_satellites=n_satellites,
            separation_delta_v=0.5,  # 0.5 m/s dispersion
            seed=42,
        )

        print(f"  Deployment complete at {epoch}")

        # === Setup ground station network ===
        stations = create_ground_station_network()
        print(f"\n[Ground Station Network]")
        for gs in stations:
            lat = gs.location.latitude(bh.AngleFormat.DEGREES)
            lon = gs.location.longitude(bh.AngleFormat.DEGREES)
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
    
    # === BPM and Failure model parameters ===
    planning_horizon_hours = 4.0  # H_BM: planning horizon
    base_failure_prob = 0.03
    failure_growth_rate = 0.01
    max_fail = 0.35
    
    print(f"\n[BPM Parameters]")
    print(f"  Planning horizon H_BM: {planning_horizon_hours} hours")
    print(f"  Batch execution: Execute ALL matched contacts per horizon")
    
    print(f"\n[Failure Model]")
    print(
        f"  P(fail) = ( {base_failure_prob*100:.0f}% + {failure_growth_rate*100:.0f}%/hour × hours_since_deploy )"
        f" × elevation_factor, capped at {max_fail*100:.0f}%"
    )
    
    # === Run single simulation with detailed logging ===
    print(f"\n{'='*70}")
    print("SINGLE SIMULATION RUN")
    print(f"{'='*70}")
    
    controller = BPMSimulationController(
        satellites=satellites,
        stations=stations,
        windows=windows,
        deployment_epoch=epoch,
        planning_horizon_hours=planning_horizon_hours,
        base_failure_probability=base_failure_prob,
        failure_growth_rate=failure_growth_rate,
        max_failure_probability=max_fail,
        seed=42,
    )
    
    result = controller.run_simulation()
    
    # Print execution log with batch info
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
    print(f"  Contact success rate: {result.contacts_succeeded/result.contacts_attempted*100:.1f}%")
    print(f"  Batches (replans): {result.replans_performed}")
    if result.total_time_hours < float('inf'):
        print(f"  Total time: {result.total_time_hours:.2f} hours")
    
    # === Run Monte Carlo analysis ===
    print(f"\n{'='*70}")
    print("MONTE CARLO ANALYSIS (100 simulations)")
    print(f"{'='*70}")
    
    n_simulations = 100
    print(f"\n  Running {n_simulations} simulations...")
    
    mc_results = run_monte_carlo_bpm(
        satellites=satellites,
        stations=stations,
        windows=windows,
        deployment_epoch=epoch,
        n_simulations=n_simulations,
        planning_horizon_hours=planning_horizon_hours,
        base_failure_prob=base_failure_prob,
        failure_growth_rate=failure_growth_rate,
        max_failure_probability=max_fail,
    )
    
    stats = analyze_monte_carlo(mc_results)
    
    print(f"\n[Monte Carlo Results]")
    print(f"  Acquisition rate: {stats['acquisition_rate_mean']:.1f}% ± {stats['acquisition_rate_std']:.1f}%")
    print(f"  Full acquisition rate: {stats['full_acquisition_rate']:.1f}%")
    print(f"  Mean time to complete: {stats['time_mean']:.2f} ± {stats['time_std']:.2f} hours")
    print(f"  Mean contacts attempted: {stats['contacts_attempted_mean']:.1f}")
    print(f"  Mean replans: {stats['replans_mean']:.1f}")
    print(f"  Contact success rate: {stats['success_rate_mean']:.1f}%")
    
    # === Visualize Single Run Schedule ===
    fig_schedule = plot_bpm_schedule(
        result=result,
        stations=stations,
        deployment_epoch=epoch,
        title="BPM Schedule with Replanning (Single Run)",
    )
    output_schedule = Path(__file__).parent / "output_01_bpm_schedule.png"
    plt.savefig(output_schedule, dpi=150, bbox_inches='tight')
    print(f"\n  Schedule saved to: {output_schedule}")
    
    # === Visualize Monte Carlo Results ===
    fig_mc = plot_monte_carlo_results(mc_results, stats)
    output_mc = Path(__file__).parent / "output_01_bpm_monte_carlo.png"
    plt.savefig(output_mc, dpi=150, bbox_inches='tight')
    print(f"  Monte Carlo results saved to: {output_mc}")
    
    plt.show()
    
    return mc_results, stats


# =============================================================================
# Run
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="BPM scheduling example (optionally driven by precomputed access windows JSON)"
    )
    parser.add_argument(
        "--access-json",
        type=str,
        default=None,
        help="Path to JSON output from scripts/run_access_scenario.py",
    )
    args = parser.parse_args()

    results, stats = main(access_json_path=args.access_json)
