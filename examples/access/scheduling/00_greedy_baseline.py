# /// script
# dependencies = ["brahe", "numpy", "matplotlib"]
# ///
"""
Satellite Acquisition Scheduling: Reactive Greedy Baseline

This example demonstrates a reactive greedy baseline for satellite contact
scheduling. It represents a "reasonable human operator" approach using a
priority-sorted list of satellites with myopic but adaptive replanning.

Algorithm (Myopic but Adaptive):
    1. Maintain state: which satellites are confirmed, which contacts attempted
    2. At each decision point (after each contact finishes):
       a. Update state with the outcome (success/failure)
       b. Rebuild the priority-ordered list of unconfirmed satellites
       c. Look at all future windows and greedily pick the next contact:
          - Select highest priority unconfirmed satellite
          - Pick earliest feasible window (respects station capacity, no overlap)
    3. Repeat until all satellites confirmed or LEOP horizon ends

Key Properties:
    - Does NOT use probabilities p_w - treats all windows as equal
      except for priority and time
    - Replans after EVERY contact (success or failure) - this is realistic
      as operators always adjust after seeing outcomes
    - Myopic: no look-ahead optimization, just picks the immediate best
    - No optimization solver, no combinatorial planning

What this baseline represents:
    - "Reasonable human operator" doing greedy planning with feedback
    - Realistic closed-loop LEOP operations
    - Baseline for comparing against BPM (01) and MPC (02) approaches
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Set
from pathlib import Path
from enum import Enum
import argparse

import brahe as bh

# Initialize Brahe
bh.initialize_eop()

print("=" * 70)
print("SATELLITE ACQUISITION SCHEDULING")
print("Reactive Greedy Baseline")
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
    propagator: object
    deployed_epoch: bh.Epoch
    priority: int = 1  # Higher = more critical
    acquired: bool = False


@dataclass
class GroundStation:
    """Container for ground station information."""
    name: str
    location: object
    min_elevation: float = 5.0
    capacity: int = 1  # Max concurrent contacts


@dataclass
class ContactWindow:
    """A potential contact opportunity."""
    satellite_name: str
    station_name: str
    start_epoch: bh.Epoch
    end_epoch: bh.Epoch
    max_elevation: float
    duration: float


@dataclass
class ScheduledContact:
    """A contact that has been scheduled."""
    satellite: Satellite
    station: GroundStation
    window: ContactWindow
    status: ContactStatus = ContactStatus.PENDING
    failure_reason: Optional[str] = None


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


def load_access_json_inputs(
    access_json_path: str,
) -> tuple[List[Satellite], List[GroundStation], List[ContactWindow], bh.Epoch, float]:
    """Load scheduling inputs from scripts/run_access_scenario.py JSON output."""
    import json

    payload = json.loads(Path(access_json_path).read_text(encoding="utf-8"))
    epoch_start = bh.Epoch(str(payload["time"]["start"]))
    epoch_end = bh.Epoch(str(payload["time"]["end"]))
    duration_hours = float((epoch_end - epoch_start) / 3600.0)
    min_elev = float(payload.get("min_elevation_deg", 5.0))

    satellites_out: List[Satellite] = []
    for name in payload.get("satellites", []):
        satellites_out.append(
            Satellite(
                name=str(name),
                propagator=None,
                deployed_epoch=epoch_start,
                priority=1,
                acquired=False,
            )
        )

    stations_out: List[GroundStation] = []
    for name in payload.get("groundstations", []):
        stations_out.append(
            GroundStation(
                name=str(name),
                location=None,
                min_elevation=min_elev,
                capacity=1,
            )
        )

    windows_out: List[ContactWindow] = []
    for w in payload.get("windows", []):
        props = w.get("properties", {}) if isinstance(w, dict) else {}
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

    # Filter any malformed windows
    windows_out = [
        cw
        for cw in windows_out
        if cw.satellite_name and cw.station_name and cw.duration >= 0.0
    ]

    return satellites_out, stations_out, windows_out, epoch_start, duration_hours


# =============================================================================
# Simulation Functions (reused from other examples)
# =============================================================================

def simulate_deployment(
    launch_state_eci: np.ndarray,
    epoch: bh.Epoch,
    n_satellites: int,
    separation_delta_v: float = 1.0,
    seed: int = 42,
    priorities: List[int] = None,
) -> List[Satellite]:
    """
    Simulate satellite deployment with dispersion and priorities.
    
    Args:
        launch_state_eci: Launch vehicle ECI state at deployment [x,y,z,vx,vy,vz]
        epoch: Deployment epoch
        n_satellites: Number of satellites to deploy
        separation_delta_v: Delta-V dispersion magnitude (m/s)
        seed: Random seed for reproducibility
        priorities: Optional list of priorities (higher = more critical)
    """
    np.random.seed(seed)
    satellites = []
    
    # Generate priorities if not provided (random or uniform)
    if priorities is None:
        # Assign random priorities from 1-5
        priorities = np.random.randint(1, 6, size=n_satellites).tolist()
    
    for i in range(n_satellites):
        # Add random velocity dispersion
        dv = np.random.randn(3) * separation_delta_v
        state = launch_state_eci.copy()
        state[3:6] += dv
        
        # Create propagator
        prop = bh.KeplerianPropagator.from_eci(epoch, state, 60.0)
        
        sat = Satellite(
            name=f"SAT-{i+1:02d}",
            propagator=prop,
            deployed_epoch=epoch,
            priority=priorities[i],
        )
        satellites.append(sat)
    
    return satellites


def create_ground_station_network() -> List[GroundStation]:
    """Create a global ground station network."""
    stations = [
        GroundStation(
            name="Svalbard",
            location=bh.PointLocation(15.4, 78.2, 400.0),
            min_elevation=5.0,
            capacity=1,
        ),
        GroundStation(
            name="Fairbanks",
            location=bh.PointLocation(-147.5, 64.8, 150.0),
            min_elevation=5.0,
            capacity=1,
        ),
        GroundStation(
            name="Wallops",
            location=bh.PointLocation(-75.5, 37.9, 10.0),
            min_elevation=10.0,
            capacity=1,
        ),
        GroundStation(
            name="Santiago",
            location=bh.PointLocation(-70.7, -33.4, 500.0),
            min_elevation=5.0,
            capacity=1,
        ),
        GroundStation(
            name="Bangalore",
            location=bh.PointLocation(77.6, 13.0, 900.0),
            min_elevation=10.0,
            capacity=1,
        ),
    ]
    return stations


def compute_access_windows(
    satellites: List[Satellite],
    stations: List[GroundStation],
    start_epoch: bh.Epoch,
    duration_hours: float = 24.0,
) -> List[ContactWindow]:
    """Compute all access windows for satellite-station pairs."""
    
    # Create named propagators and locations
    propagators = []
    for sat in satellites:
        prop = sat.propagator.with_name(sat.name)
        propagators.append(prop)
    
    locations = []
    for gs in stations:
        loc = gs.location.with_name(gs.name)
        locations.append(loc)
    
    end_epoch = start_epoch + duration_hours * 3600.0
    
    min_elev = min(gs.min_elevation for gs in stations)
    constraint = bh.ElevationConstraint(min_elevation_deg=min_elev)
    
    raw_windows = bh.location_accesses(
        locations, propagators,
        start_epoch, end_epoch,
        constraint
    )
    
    # Convert to ContactWindow objects
    station_elevations = {gs.name: gs.min_elevation for gs in stations}
    contact_windows = []
    
    for w in raw_windows:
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
    
    return contact_windows


# =============================================================================
# Greedy Selector (Single Decision)
# =============================================================================

def select_next_greedy_contact(
    satellites: List[Satellite],
    stations: List[GroundStation],
    windows: List[ContactWindow],
    current_time: bh.Epoch,
    confirmed_sats: Set[str],
    scheduled_windows: Dict[str, List[ContactWindow]],
    min_gap_seconds: float = 300.0,
) -> Optional[Tuple[Satellite, GroundStation, ContactWindow]]:
    """
    Greedily select the next contact to attempt.
    
    This is a single myopic decision:
        1. Get unconfirmed satellites sorted by priority (highest first)
        2. For each satellite, find the earliest feasible future window
        3. Return the first valid (satellite, station, window) tuple
    
    Args:
        satellites: All satellites
        stations: All ground stations
        windows: All contact windows
        current_time: Current simulation time
        confirmed_sats: Set of satellite names already confirmed
        scheduled_windows: Dict mapping station_name -> list of scheduled windows
        min_gap_seconds: Minimum gap between contacts at same station
        
    Returns:
        Tuple of (satellite, station, window) or None if no valid contact
    """
    # Build lookups
    sat_lookup = {sat.name: sat for sat in satellites}
    station_lookup = {gs.name: gs for gs in stations}
    
    # Get unconfirmed satellites sorted by priority (descending)
    unconfirmed = sorted(
        [sat for sat in satellites if sat.name not in confirmed_sats],
        key=lambda s: -s.priority  # Higher priority first
    )
    
    if not unconfirmed:
        return None
    
    # Helper: check if window conflicts with scheduled windows at its station
    def has_conflict(window: ContactWindow) -> bool:
        station_scheduled = scheduled_windows.get(window.station_name, [])
        for scheduled in station_scheduled:
            # Check for overlap (with minimum gap requirement)
            gap_before = window.start_epoch - scheduled.end_epoch
            gap_after = scheduled.start_epoch - window.end_epoch
            
            # Conflict if gap in either direction is less than minimum
            if gap_before < min_gap_seconds and gap_after < min_gap_seconds:
                return True
        return False
    
    # Try each unconfirmed satellite in priority order
    for sat in unconfirmed:
        # Get future windows for this satellite
        sat_windows = [
            w for w in windows
            if w.satellite_name == sat.name and w.start_epoch >= current_time
        ]
        
        # Sort by start time (earliest first)
        sat_windows.sort(key=lambda w: w.start_epoch.mjd())
        
        # Find the earliest non-conflicting window
        for window in sat_windows:
            if not has_conflict(window):
                station = station_lookup[window.station_name]
                return (sat, station, window)
    
    return None


def select_next_greedy_contact_for_station(
    satellites: List[Satellite],
    stations: List[GroundStation],
    windows: List[ContactWindow],
    station_name: str,
    current_time: bh.Epoch,
    confirmed_sats: Set[str],
    scheduled_windows: Dict[str, List[ContactWindow]],
    min_gap_seconds: float = 300.0,
) -> Optional[Tuple[Satellite, GroundStation, ContactWindow]]:
    """Greedy selection restricted to a single station.

    This enables parallel scheduling across stations by selecting the next
    feasible contact *per station* when that station becomes free.
    """
    sat_lookup = {sat.name: sat for sat in satellites}
    station_lookup = {gs.name: gs for gs in stations}

    if station_name not in station_lookup:
        return None

    def has_conflict(window: ContactWindow) -> bool:
        station_scheduled = scheduled_windows.get(window.station_name, [])
        for scheduled in station_scheduled:
            gap_before = window.start_epoch - scheduled.end_epoch
            gap_after = scheduled.start_epoch - window.end_epoch
            if gap_before < min_gap_seconds and gap_after < min_gap_seconds:
                return True
        return False

    unconfirmed = sorted(
        [sat for sat in satellites if sat.name not in confirmed_sats],
        key=lambda s: -s.priority,
    )
    if not unconfirmed:
        return None

    for sat in unconfirmed:
        sat_windows = [
            w
            for w in windows
            if w.station_name == station_name
            and w.satellite_name == sat.name
            and w.start_epoch >= current_time
        ]

        sat_windows.sort(key=lambda w: w.start_epoch.mjd())
        for window in sat_windows:
            if not has_conflict(window):
                return (sat_lookup[sat.name], station_lookup[station_name], window)

    return None


# =============================================================================
# Simulation Controller (Myopic but Adaptive)
# =============================================================================

class GreedySimulationController:
    """
    Simulation controller for the greedy scheduler with replanning.
    
    This implements "myopic but adaptive" greedy scheduling:
        - At each decision point, greedily select the next contact
        - Execute the contact and observe outcome
        - Update state (confirmed satellites, scheduled windows)
        - Replan: select next greedy contact given updated state
        - Repeat until all satellites confirmed or no more windows
    
    Key difference from one-shot greedy:
        - Replans after EVERY contact (success or failure)
        - This is realistic: operators always adjust after outcomes
        - Still myopic: no optimization, just immediate best choice
    
    Key difference from MPC:
        - Does not use success probabilities p_w for planning
        - No look-ahead optimization over combinations
        - Just picks the immediate highest-priority contact
    """
    
    def __init__(
        self,
        satellites: List[Satellite],
        stations: List[GroundStation],
        windows: List[ContactWindow],
        deployment_epoch: bh.Epoch,
        base_failure_probability: float = 0.05,
        failure_growth_rate: float = 0.02,
        max_failure_probability: float = 0.35,
        min_gap_seconds: float = 300.0,
        seed: int = 42,
    ):
        self.satellites = satellites
        self.stations = stations
        self.windows = windows
        self.deployment_epoch = deployment_epoch
        self.base_failure_probability = base_failure_probability
        self.failure_growth_rate = failure_growth_rate
        self.max_failure_probability = max_failure_probability
        self.min_gap_seconds = min_gap_seconds
        self.rng = np.random.default_rng(seed)
        
        # State tracking
        self.confirmed_satellites: Set[str] = set()
        self.execution_log: List[dict] = []
        self.replans_count = 0
        
        # Track scheduled windows per station (for conflict checking)
        self.scheduled_windows: Dict[str, List[ContactWindow]] = {
            gs.name: [] for gs in stations
        }

        # Station availability timeline (enables parallel contacts across stations)
        self.station_free_time: Dict[str, bh.Epoch] = {gs.name: deployment_epoch for gs in stations}
    
    def compute_failure_probability(self, window: ContactWindow) -> float:
        """
        Compute time-dependent failure probability.
        
        Note: The greedy scheduler does NOT use this probability for planning.
        It only uses it during simulation to determine contact outcomes.
        
        P(fail) = base_prob + growth_rate * hours_since_deployment
        """
        hours_since_deployment = (
            window.start_epoch - self.deployment_epoch
        ) / 3600.0
        
        # Time-driven term
        failure_prob = self.base_failure_probability + self.failure_growth_rate * hours_since_deployment

        # Geometry term: higher max elevation => easier contact => lower failure.
        # Scale factor ranges from 1.0 (0°) down to 0.5 (90°).
        elev = float(np.clip(window.max_elevation, 0.0, 90.0))
        elevation_factor = 1.0 - 0.5 * (elev / 90.0)
        failure_prob *= elevation_factor

        # Cap at configurable maximum
        return float(min(failure_prob, self.max_failure_probability))
    
    def simulate_contact_outcome(self, window: ContactWindow) -> Tuple[bool, float, Optional[str]]:
        """
        Simulate whether a contact succeeds or fails.
        
        Returns:
            Tuple of (success: bool, failure_probability: float, failure_reason: str or None)
        """
        failure_prob = self.compute_failure_probability(window)
        
        if self.rng.random() < failure_prob:
            failure_reasons = [
                f"Orbit uncertainty (p={failure_prob:.2f})",
                "Weather conditions",
                "Equipment fault",
                "RF interference",
                "Tracking error",
            ]
            hours = (
                window.start_epoch - self.deployment_epoch
            ) / 3600.0
            weights = [0.4 + 0.03 * hours, 0.2, 0.15, 0.15, 0.1]
            weights = np.array(weights) / sum(weights)
            reason = self.rng.choice(failure_reasons, p=weights)
            return False, failure_prob, reason
        
        return True, failure_prob, None
    
    def run_simulation(self) -> SimulationResult:
        """
        Run the full acquisition campaign with myopic-but-adaptive replanning.
        
        Algorithm:
            1. Start at deployment time
            2. Greedily select next contact (highest priority sat, earliest window)
            3. Execute contact, observe outcome
            4. Update state:
               - If success: mark satellite confirmed
               - If failure: satellite remains unconfirmed
               - In both cases: record window as used (station busy)
            5. Replan: go to step 2 with updated state
            6. Stop when all satellites confirmed or no more valid windows
        """
        contacts_attempted = 0
        contacts_succeeded = 0
        contacts_failed = 0
        final_contacts: List[ScheduledContact] = []
        
        # Parallel-capable main simulation loop:
        # schedule contacts on each station whenever that station becomes free.
        while True:
            if len(self.confirmed_satellites) >= len(self.satellites):
                break

            # Next decision time is when *any* station becomes free
            current_time = min(self.station_free_time.values())
            free_stations = [
                gs for gs in self.stations if self.station_free_time.get(gs.name, current_time) <= current_time
            ]

            scheduled_any = False

            for station in free_stations:
                selection = select_next_greedy_contact_for_station(
                    satellites=self.satellites,
                    stations=self.stations,
                    windows=self.windows,
                    station_name=station.name,
                    current_time=current_time,
                    confirmed_sats=self.confirmed_satellites,
                    scheduled_windows=self.scheduled_windows,
                    min_gap_seconds=self.min_gap_seconds,
                )

                if selection is None:
                    continue

                sat, station, window = selection
                scheduled_any = True
                self.replans_count += 1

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

                # Mark station busy for this window
                self.scheduled_windows[station.name].append(window)
                self.station_free_time[station.name] = window.end_epoch

                if success:
                    self.confirmed_satellites.add(sat.name)
                    contacts_succeeded += 1

                    self.execution_log.append(
                        {
                            "time": window.start_epoch,
                            "satellite": sat.name,
                            "station": station.name,
                            "status": "SUCCESS",
                            "elevation": window.max_elevation,
                            "hours_since_deploy": hours_since_deploy,
                            "failure_prob": failure_prob,
                            "failure_reason": None,
                        }
                    )
                else:
                    # Satellite remains unconfirmed - will try again later
                    contacts_failed += 1

                    self.execution_log.append(
                        {
                            "time": window.start_epoch,
                            "satellite": sat.name,
                            "station": station.name,
                            "status": "FAILED",
                            "elevation": window.max_elevation,
                            "hours_since_deploy": hours_since_deploy,
                            "failure_prob": failure_prob,
                            "failure_reason": failure_reason,
                        }
                    )

            if not scheduled_any:
                # No station could schedule any further contacts
                break
            
            # Loop continues - will replan with updated state
        
        # Calculate total time
        if self.execution_log:
            last_success = [
                e for e in self.execution_log if e["status"] == "SUCCESS"
            ]
            if last_success:
                total_time = (
                    last_success[-1]["time"] - self.deployment_epoch
                ) / 3600.0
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

def run_monte_carlo_greedy(
    satellites: List[Satellite],
    stations: List[GroundStation],
    windows: List[ContactWindow],
    deployment_epoch: bh.Epoch,
    n_simulations: int = 100,
    base_failure_prob: float = 0.05,
    failure_growth_rate: float = 0.02,
) -> List[SimulationResult]:
    """
    Run Monte Carlo simulations with greedy scheduler.
    """
    results = []
    
    for i in range(n_simulations):
        controller = GreedySimulationController(
            satellites=satellites,
            stations=stations,
            windows=windows,
            deployment_epoch=deployment_epoch,
            base_failure_probability=base_failure_prob,
            failure_growth_rate=failure_growth_rate,
            seed=i * 1000,
        )
        
        result = controller.run_simulation()
        results.append(result)
    
    return results


def analyze_monte_carlo(
    results: List[SimulationResult],
) -> dict:
    """Analyze Monte Carlo results."""
    acquired = [r.acquired_count for r in results]
    times = [
        r.total_time_hours for r in results 
        if r.total_time_hours < float('inf')
    ]
    replans = [r.replans_performed for r in results]
    
    n_total = results[0].total_satellites
    
    return {
        "acquisition_rate_mean": np.mean(acquired) / n_total * 100,
        "acquisition_rate_std": np.std(acquired) / n_total * 100,
        "full_acquisition_rate": (
            sum(1 for r in results if r.acquired_count == n_total) 
            / len(results) * 100
        ),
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

def plot_greedy_schedule(
    result: SimulationResult,
    stations: List[GroundStation],
    deployment_epoch: bh.Epoch,
    title: str = "Greedy Baseline Schedule",
) -> plt.Figure:
    """
    Plot the greedy schedule timeline.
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
        start_hours = (
            contact.window.start_epoch - deployment_epoch
        ) / 3600.0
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
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    )
    
    plt.tight_layout()
    return fig


def plot_monte_carlo_results(
    results: List[SimulationResult],
    analysis: dict,
) -> plt.Figure:
    """
    Plot Monte Carlo analysis for greedy baseline.
    """
    fig = plt.figure(figsize=(14, 8))
    
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # === 1. Acquisition Count Distribution ===
    ax1 = fig.add_subplot(gs[0, 0])
    acquired = [r.acquired_count for r in results]
    n_total = results[0].total_satellites
    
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
        f"GREEDY BASELINE RESULTS\n"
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
        f"NOTE: Greedy replans after each\n"
        f"contact (myopic but adaptive)."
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
        'Reactive Greedy Baseline: Monte Carlo Analysis',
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
    
    print("\nNote: Greedy replans after each contact (myopic but adaptive).")


def print_schedule_details(schedule: List[ScheduledContact], deployment_epoch: bh.Epoch):
    """Print detailed schedule information."""
    print("\n" + "-" * 60)
    print("GREEDY SCHEDULE DETAILS")
    print("-" * 60)
    print(f"{'Satellite':<10} {'Station':<12} {'T+ (hrs)':<10} {'Priority':<10}")
    print("-" * 60)
    
    for contact in schedule:
        t_hours = (contact.window.start_epoch - deployment_epoch) / 3600.0
        print(f"{contact.satellite.name:<10} {contact.station.name:<12} "
              f"{t_hours:<10.2f} {contact.satellite.priority:<10}")


# =============================================================================
# Main Demonstration
# =============================================================================

def main(access_json_path: str | None = None):
    """Main demonstration of reactive greedy baseline.

    If `scenario_path` is provided, satellites/stations/time horizon are loaded
    from that access scenario TOML (CelesTrak + KSAT selection).
    """

    if access_json_path:
        print(f"\n[Setup] Loading precomputed access windows from: {access_json_path}")
        satellites, stations, windows, epoch, duration_hours = load_access_json_inputs(
            access_json_path
        )
        n_satellites = len(satellites)
        print(f"  Satellites: {n_satellites}")
        print(f"  Stations:   {len(stations)}")
        print(f"  Windows:    {len(windows)}")
    else:
        # === Setup scenario (same as other scheduling examples) ===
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

        # Deploy satellites with varying priorities
        n_satellites = 50
        print(f"\n[Setup]")
        print(f"  Deploying {n_satellites} satellites with varying priorities")

        # Assign some satellites higher priorities (simulating critical vs routine)
        # Priority 5 = critical, 1 = routine
        # Create a repeating pattern of priorities for 50 satellites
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

        print("  Satellite priorities:")
        for sat in sorted(satellites, key=lambda s: -s.priority):
            print(f"    {sat.name}: Priority {sat.priority}")
    
    if not access_json_path:
        # Setup ground stations
        stations = create_ground_station_network()

    print(f"\n  Ground stations: {len(stations)}")
    for gs in stations:
        print(f"    {gs.name}: min_elev={gs.min_elevation}°")
    
    if not access_json_path:
        # Compute access windows
        print(f"\n  Computing access windows...")
        windows = compute_access_windows(
            satellites=satellites,
            stations=stations,
            start_epoch=epoch,
            duration_hours=24.0,
        )
        print(f"  Found {len(windows)} access windows")
    
    # === Greedy Algorithm Description ===
    print("\n" + "=" * 60)
    print("GREEDY ALGORITHM (Myopic but Adaptive)")
    print("=" * 60)
    print("\nAt each decision point:")
    print("  1. Update state with contact outcome (success/failure)")
    print("  2. Rebuild priority-ordered list of unconfirmed satellites")
    print("  3. Greedily pick next contact:")
    print("     - Select highest priority unconfirmed satellite")
    print("     - Pick earliest feasible window (no conflicts)")
    print("  4. Repeat until all confirmed or no windows left")
    print("\nKey: Replans after EVERY contact, but no optimization.")
    
    # === Single Simulation ===
    print("\n" + "=" * 60)
    print("SINGLE SIMULATION (Time-Dependent Failure Model)")
    print("=" * 60)
    
    # Time-dependent failure model
    base_fail = 0.03    # 3% base failure rate
    growth_rate = 0.01  # +1% per hour
    max_fail = 0.35     # cap
    print(
        f"\nFailure model: P(fail) = ( {base_fail:.0%} + {growth_rate:.0%}/hour × hours_since_deploy )"
        f" × elevation_factor, capped at {max_fail:.0%}"
    )
    
    controller = GreedySimulationController(
        satellites=satellites,
        stations=stations,
        windows=windows,
        deployment_epoch=epoch,
        base_failure_probability=base_fail,
        failure_growth_rate=growth_rate,
        max_failure_probability=max_fail,
        seed=42,
    )
    result = controller.run_simulation()
    print_simulation_summary(result)
    
    # === Monte Carlo Analysis ===
    n_sims = 100
    print("\n" + "=" * 60)
    print(f"MONTE CARLO ANALYSIS ({n_sims} simulations)")
    print("=" * 60)
    
    print(f"\n  Running {n_sims} simulations...")
    mc_results = run_monte_carlo_greedy(
        satellites=satellites,
        stations=stations,
        windows=windows,
        deployment_epoch=epoch,
        n_simulations=n_sims,
        base_failure_prob=base_fail,
        failure_growth_rate=growth_rate,
    )
    
    analysis = analyze_monte_carlo(mc_results)
    
    print("\n" + "-" * 60)
    print("MONTE CARLO RESULTS")
    print("-" * 60)
    print(f"\nAcquisition:")
    print(f"  Mean Rate:       {analysis['acquisition_rate_mean']:.1f}% "
          f"(σ={analysis['acquisition_rate_std']:.1f}%)")
    print(f"  Full Acq Rate:   {analysis['full_acquisition_rate']:.0f}%")
    print(f"\nTiming:")
    print(f"  Mean Time:       {analysis['time_mean']:.1f}h "
          f"(σ={analysis['time_std']:.1f}h)")
    print(f"\nContacts:")
    print(f"  Mean Attempted:  {analysis['contacts_attempted_mean']:.1f}")
    print(f"  Success Rate:    {analysis['success_rate_mean']:.1f}%")
    
    # === Visualizations ===
    output_dir = Path(__file__).parent
    
    print("\n[Generating Visualizations]")
    
    # Schedule timeline
    fig_schedule = plot_greedy_schedule(
        result, stations, epoch,
        title="Reactive Greedy Baseline - Single Simulation"
    )
    output_schedule = output_dir / "output_00_greedy_schedule.png"
    plt.savefig(output_schedule, dpi=150, bbox_inches='tight')
    print(f"  Schedule saved to: {output_schedule}")
    
    # Monte Carlo analysis
    fig_mc = plot_monte_carlo_results(mc_results, analysis)
    output_mc = output_dir / "output_00_greedy_monte_carlo.png"
    plt.savefig(output_mc, dpi=150, bbox_inches='tight')
    print(f"  Monte Carlo analysis saved to: {output_mc}")
    
    plt.show()
    
    return result, analysis


# =============================================================================
# Run
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Reactive greedy baseline (optionally driven by precomputed access windows JSON)"
    )
    parser.add_argument(
        "--access-json",
        type=str,
        default=None,
        help="Path to JSON output from scripts/run_access_scenario.py",
    )
    args = parser.parse_args()

    result, analysis = main(access_json_path=args.access_json)
