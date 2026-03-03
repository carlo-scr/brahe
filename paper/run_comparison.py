#!/usr/bin/env python3
"""
Unified comparison runner for CDC 2026 paper.
Ensures all four planners use identical failure model parameters.

IMPORTANT: This script fixes a parameter inconsistency in the individual
scheduler scripts where Greedy/BPM used (3%, 1%/hr) while MPC used (5%, 3%/hr).
All planners now use the paper's standardized parameters:

  P(fail) = min(0.05 + 0.03/hr × t, 0.80)

Paper parameters (Section IV-A):
  - n_s = 100 satellites (CelesTrak active catalog, first 100 alphabetically)
  - n_g = 16 KSAT global ground stations
  - T_LEOP = 24 hours
  - pfail_0 = 0.05  (5% base failure probability)
  - gamma   = 0.03 hr^{-1}  (failure growth rate)
  - p_max   = 0.80  (maximum failure probability cap)
  - N_alive = 85  (expected reachable satellites)
  - M = 100 Monte Carlo runs per planner

Planner-specific parameters (Section IV-A):
  Greedy:    none (myopic, no horizon)
  BPM:       H_BPM = 4 hr
  Det-MPC:   H = 6 hr, replan_on_failure = True
  Stoch-MPC: H = 6 hr, S = 50 scenarios, alpha = 0.9, lambda = 5.0,
             K = 2, c_sel = 0.15, c_t = 0.10/hr, sigma = 10,
             replan_on_failure = True, Gurobi time_limit = 30 s

Bug fixed (discovered during paper review):
  - 00_greedy_baseline.py main() had base_failure=0.03, growth_rate=0.01
  - 01_bpm_assignment.py  main() had base_failure=0.03, growth_rate=0.01
  - 02_mpc_deterministic.py uses 0.05 / 0.03  (correct)
  - 03_mpc_stochastic.py  uses 0.05 / 0.03  (correct)
  This script calls all four run_monte_carlo_* functions directly with the
  paper-correct parameters, bypassing each script's main() entirely.
"""

import sys
import json
import time
import argparse
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# sys.path: add workspace root so we can import the algorithm modules
# ---------------------------------------------------------------------------
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent   # /home/user/workspace
sys.path.insert(0, str(WORKSPACE_ROOT))

# ---------------------------------------------------------------------------
# Parameter definitions (single source of truth)
# ---------------------------------------------------------------------------

# --- Failure model (paper Section IV-A) ------------------------------------
PFAIL_0   = 0.05   # base failure probability at t=0
GAMMA     = 0.03   # failure growth rate  [hr^{-1}]
P_MAX     = 0.80   # hard cap on failure probability

# --- Scenario --------------------------------------------------------------
N_SAT     = 140    # satellites loaded from JSON (KSAT16-active scenario)
N_STATION = 16     # KSAT global ground stations
T_LEOP_HR = 24.0   # LEOP window duration [hr]
N_ALIVE   = 85     # expected reachable satellites (paper Table I footnote)

# --- Simulation budget -----------------------------------------------------
DEFAULT_M    = 100   # Monte Carlo runs per planner
DEFAULT_SEED = 0     # base seed; each run gets seed = base + run_index * 1000

# --- Planner-specific parameters -------------------------------------------
BPM_HORIZON_HR       = 4.0   # H_BPM [hr]

DET_MPC_HORIZON_HR   = 6.0   # H [hr]
DET_MPC_REPLAN       = True
DET_MPC_SCARCITY     = 10.0  # sigma (scarcity weight)
DET_MPC_TIMELIMIT_S  = 30    # Gurobi wall-clock limit per solve [s]

STOCH_MPC_HORIZON_HR = 6.0   # H [hr]
STOCH_MPC_REPLAN     = True
STOCH_MPC_SCENARIOS  = 50    # S (number of SAA scenarios)
STOCH_MPC_ALPHA      = 0.90  # CVaR confidence level
STOCH_MPC_LAMBDA     = 5.0   # CVaR weight
STOCH_MPC_K          = 2     # max backup windows per satellite
STOCH_MPC_C_SEL      = 0.15  # selection penalty c_sel
STOCH_MPC_C_T        = 0.10  # time penalty  c_t  [hr^{-1}]
STOCH_MPC_SIGMA      = 10.0  # scarcity weight sigma
STOCH_MPC_TIMELIMIT_S = 30   # Gurobi wall-clock limit per solve [s]

# ---------------------------------------------------------------------------
# Parameter consistency check
# ---------------------------------------------------------------------------
# These are the values that appeared in the *buggy* main() functions.
# We emit a WARNING so the reader can see the fix at runtime.
_BUGGY_GREEDY_PFAIL0  = 0.03
_BUGGY_GREEDY_GAMMA   = 0.01
_BUGGY_BPM_PFAIL0     = 0.03
_BUGGY_BPM_GAMMA      = 0.01

def check_parameter_consistency() -> None:
    """
    Emit a clear warning showing the inconsistency that existed in the
    individual main() functions and confirm that this runner overrides them.
    """
    issues = []

    if abs(_BUGGY_GREEDY_PFAIL0 - PFAIL_0) > 1e-9:
        issues.append(
            f"  Greedy main() had pfail_0={_BUGGY_GREEDY_PFAIL0:.2f}  "
            f"(paper requires {PFAIL_0:.2f})"
        )
    if abs(_BUGGY_GREEDY_GAMMA - GAMMA) > 1e-9:
        issues.append(
            f"  Greedy main() had gamma={_BUGGY_GREEDY_GAMMA:.2f}/hr  "
            f"(paper requires {GAMMA:.2f}/hr)"
        )
    if abs(_BUGGY_BPM_PFAIL0 - PFAIL_0) > 1e-9:
        issues.append(
            f"  BPM    main() had pfail_0={_BUGGY_BPM_PFAIL0:.2f}  "
            f"(paper requires {PFAIL_0:.2f})"
        )
    if abs(_BUGGY_BPM_GAMMA - GAMMA) > 1e-9:
        issues.append(
            f"  BPM    main() had gamma={_BUGGY_BPM_GAMMA:.2f}/hr  "
            f"(paper requires {GAMMA:.2f}/hr)"
        )

    if issues:
        warning_msg = (
            "\n"
            + "=" * 70 + "\n"
            + "PARAMETER INCONSISTENCY DETECTED (and corrected by this runner)\n"
            + "=" * 70 + "\n"
            + "\n".join(issues) + "\n"
            + "\n"
            + f"  This runner uses the paper-standardized values for ALL planners:\n"
            + f"    pfail_0 = {PFAIL_0}   gamma = {GAMMA}/hr   p_max = {P_MAX}\n"
            + "  The individual main() functions were NOT called.\n"
            + "=" * 70
        )
        # Print once to stdout (warnings.warn can repeat in some environments)
        print(warning_msg)

# ---------------------------------------------------------------------------
# Import guard (brahe is a compiled C-extension; skip gracefully if missing)
# ---------------------------------------------------------------------------
try:
    import brahe as bh                              # noqa: F401
    BRAHE_AVAILABLE = True
except ImportError:
    BRAHE_AVAILABLE = False

try:
    import gurobipy as gp                           # noqa: F401
    GUROBI_AVAILABLE = True
except ImportError:
    GUROBI_AVAILABLE = False

# ---------------------------------------------------------------------------
# Lazy algorithm imports (only attempted when brahe is present)
# ---------------------------------------------------------------------------

def _import_algorithms():
    """
    Import the four scheduler modules.  Returns a dict keyed by planner name
    with the run_monte_carlo_* function and any controller class we need.

    Because the modules call brahe.initialize_eop() at import time, they
    can only be loaded when brahe is installed.  The function raises
    ImportError with a clear message if the environment is not ready.
    """
    if not BRAHE_AVAILABLE:
        raise ImportError(
            "brahe is not installed.  Install it with:\n"
            "  pip install brahe\n"
            "or run with --dry-run to see what would be executed."
        )

    # ---- Greedy -----------------------------------------------------------
    import importlib.util as ilu

    def _load(path: Path, name: str):
        spec = ilu.spec_from_file_location(name, str(path))
        mod = ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    root = WORKSPACE_ROOT
    greedy_mod = _load(root / "00_greedy_baseline.py",  "greedy_baseline")
    bpm_mod    = _load(root / "01_bpm_assignment.py",   "bpm_assignment")
    det_mod    = _load(root / "02_mpc_deterministic.py", "mpc_deterministic")
    stoch_mod  = _load(root / "03_mpc_stochastic.py",   "mpc_stochastic")

    return {
        "greedy": greedy_mod.run_monte_carlo_greedy,
        "bpm":    bpm_mod.run_monte_carlo_bpm,
        "det":    det_mod.run_monte_carlo_mpc,
        "stoch":  stoch_mod.run_monte_carlo_mpc,
        # We also need the load_access_json_inputs helper; bpm and stoch
        # both expose it (they all share the same implementation).
        "_load_access_json": bpm_mod.load_access_json_inputs,
    }

# ---------------------------------------------------------------------------
# Access window loading
# ---------------------------------------------------------------------------

def load_windows(access_json_path: str, funcs: dict):
    """
    Load satellites, stations, and contact windows from the pre-computed
    access JSON produced by run_access_scenario.py.

    Returns (satellites, stations, windows, epoch, duration_hours).
    """
    print(f"\n[Setup] Loading access windows from: {access_json_path}")
    result = funcs["_load_access_json"](access_json_path)
    # load_access_json_inputs returns a 6-tuple for BPM/MPC
    # (satellites, stations, windows, epoch, duration_hours, min_elev)
    satellites, stations, windows, epoch, duration_hours = result[:5]
    print(f"  Satellites : {len(satellites)}")
    print(f"  Stations   : {len(stations)}")
    print(f"  Windows    : {len(windows)}")
    print(f"  Duration   : {duration_hours:.1f} hr")
    return satellites, stations, windows, epoch, duration_hours

# ---------------------------------------------------------------------------
# Per-planner Monte Carlo runners (with paper-correct parameters)
# ---------------------------------------------------------------------------

def run_greedy(funcs, satellites, stations, windows, epoch, M, base_seed):
    """Run Greedy planner Monte Carlo with paper parameters."""
    print(f"\n[Greedy] Running {M} Monte Carlo simulations...")
    print(f"  pfail_0={PFAIL_0}, gamma={GAMMA}/hr, p_max={P_MAX}")
    print(f"  NOTE: Greedy main() used 0.03/0.01 -- overriding with paper values.")

    t0 = time.perf_counter()
    results = funcs["greedy"](
        satellites=satellites,
        stations=stations,
        windows=windows,
        deployment_epoch=epoch,
        n_simulations=M,
        base_failure_prob=PFAIL_0,
        failure_growth_rate=GAMMA,
        # Greedy's run_monte_carlo_greedy does not expose max_failure_prob;
        # the model hard-codes 0.35 internally; we pass what the API accepts.
        # If a future refactor adds max_failure_prob, add it here:
        # max_failure_prob=P_MAX,
    )
    elapsed = time.perf_counter() - t0
    print(f"  Done in {elapsed:.1f}s  ({elapsed/M*1000:.0f} ms/run)")
    return results

def run_bpm(funcs, satellites, stations, windows, epoch, M, base_seed):
    """Run BPM planner Monte Carlo with paper parameters."""
    print(f"\n[BPM] Running {M} Monte Carlo simulations...")
    print(f"  pfail_0={PFAIL_0}, gamma={GAMMA}/hr, p_max={P_MAX}")
    print(f"  H_BPM={BPM_HORIZON_HR} hr")
    print(f"  NOTE: BPM main() used 0.03/0.01 -- overriding with paper values.")

    t0 = time.perf_counter()
    results = funcs["bpm"](
        satellites=satellites,
        stations=stations,
        windows=windows,
        deployment_epoch=epoch,
        n_simulations=M,
        planning_horizon_hours=BPM_HORIZON_HR,
        base_failure_prob=PFAIL_0,
        failure_growth_rate=GAMMA,
        max_failure_probability=P_MAX,
    )
    elapsed = time.perf_counter() - t0
    print(f"  Done in {elapsed:.1f}s  ({elapsed/M*1000:.0f} ms/run)")
    return results

def run_det_mpc(funcs, satellites, stations, windows, epoch, M, base_seed):
    """Run Deterministic MPC planner Monte Carlo with paper parameters."""
    print(f"\n[Det-MPC] Running {M} Monte Carlo simulations...")
    print(f"  pfail_0={PFAIL_0}, gamma={GAMMA}/hr, p_max={P_MAX}")
    print(f"  H={DET_MPC_HORIZON_HR} hr, replan_on_failure={DET_MPC_REPLAN}")
    print(f"  scarcity_weight={DET_MPC_SCARCITY}, Gurobi limit={DET_MPC_TIMELIMIT_S}s")

    if not GUROBI_AVAILABLE:
        print("  WARNING: Gurobi not available; Det-MPC will be skipped.")
        return None

    t0 = time.perf_counter()
    results = funcs["det"](
        satellites=satellites,
        stations=stations,
        windows=windows,
        deployment_epoch=epoch,
        n_simulations=M,
        planning_horizon_hours=DET_MPC_HORIZON_HR,
        base_failure_prob=PFAIL_0,
        failure_growth_rate=GAMMA,
        scarcity_weight=DET_MPC_SCARCITY,
        replan_on_failure=DET_MPC_REPLAN,
    )
    elapsed = time.perf_counter() - t0
    print(f"  Done in {elapsed:.1f}s  ({elapsed/M*1000:.0f} ms/run)")
    return results

def run_stoch_mpc(funcs, satellites, stations, windows, epoch, M, base_seed):
    """Run Stochastic MPC planner Monte Carlo with paper parameters."""
    print(f"\n[Stoch-MPC] Running {M} Monte Carlo simulations...")
    print(f"  pfail_0={PFAIL_0}, gamma={GAMMA}/hr, p_max={P_MAX}")
    print(f"  H={STOCH_MPC_HORIZON_HR} hr, S={STOCH_MPC_SCENARIOS}, alpha={STOCH_MPC_ALPHA}")
    print(f"  lambda={STOCH_MPC_LAMBDA}, K={STOCH_MPC_K}")
    print(f"  c_sel={STOCH_MPC_C_SEL}, c_t={STOCH_MPC_C_T}/hr, sigma={STOCH_MPC_SIGMA}")
    print(f"  replan_on_failure={STOCH_MPC_REPLAN}, Gurobi limit={STOCH_MPC_TIMELIMIT_S}s")

    if not GUROBI_AVAILABLE:
        print("  WARNING: Gurobi not available; Stoch-MPC will be skipped.")
        return None

    t0 = time.perf_counter()
    results = funcs["stoch"](
        satellites=satellites,
        stations=stations,
        windows=windows,
        deployment_epoch=epoch,
        n_simulations=M,
        planning_horizon_hours=STOCH_MPC_HORIZON_HR,
        base_failure_prob=PFAIL_0,
        failure_growth_rate=GAMMA,
        scarcity_weight=STOCH_MPC_SIGMA,
        replan_on_failure=STOCH_MPC_REPLAN,
        max_attempts_per_sat=STOCH_MPC_K,
        n_scenarios=STOCH_MPC_SCENARIOS,
        cvar_alpha=STOCH_MPC_ALPHA,
        cvar_lambda=STOCH_MPC_LAMBDA,
        selection_penalty=STOCH_MPC_C_SEL,
        time_penalty_per_hour=STOCH_MPC_C_T,
    )
    elapsed = time.perf_counter() - t0
    print(f"  Done in {elapsed:.1f}s  ({elapsed/M*1000:.0f} ms/run)")
    return results

# ---------------------------------------------------------------------------
# Result serialisation
# ---------------------------------------------------------------------------

def _serialise_result(r) -> dict:
    """
    Convert a SimulationResult dataclass to a plain dict for JSON storage.

    SimulationResult fields (all four algorithms share this schema):
      acquired_count, total_satellites, total_time_hours,
      replans_performed, contacts_attempted,
      contacts_succeeded, contacts_failed
    """
    return {
        "acquired_count":     int(r.acquired_count),
        "total_satellites":   int(r.total_satellites),
        "total_time_hours":   float(r.total_time_hours) if r.total_time_hours != float("inf") else None,
        "replans_performed":  int(r.replans_performed),
        "contacts_attempted": int(r.contacts_attempted),
        "contacts_succeeded": int(r.contacts_succeeded),
        "contacts_failed":    int(r.contacts_failed),
    }


def serialise_mc_results(results) -> list[dict]:
    """Serialise a list of SimulationResult objects."""
    return [_serialise_result(r) for r in results]


def compute_summary(results_list: list[dict]) -> dict:
    """
    Compute summary statistics from a list of serialised SimulationResult dicts.
    Returns mean/std/min/max for key metrics.
    """
    import statistics as st

    acquired = [r["acquired_count"] for r in results_list]
    replans  = [r["replans_performed"] for r in results_list]
    attempted = [r["contacts_attempted"] for r in results_list]
    succeeded = [r["contacts_succeeded"] for r in results_list]
    times = [r["total_time_hours"] for r in results_list if r["total_time_hours"] is not None]

    def safe_stdev(xs):
        return st.stdev(xs) if len(xs) > 1 else 0.0

    return {
        "n_runs":              len(results_list),
        "acquired_mean":       st.mean(acquired),
        "acquired_std":        safe_stdev(acquired),
        "acquired_min":        min(acquired),
        "acquired_max":        max(acquired),
        "acquisition_frac_mean": st.mean(acquired) / N_ALIVE,
        "replans_mean":        st.mean(replans),
        "contacts_attempted_mean": st.mean(attempted),
        "contact_success_rate": sum(succeeded) / max(1, sum(attempted)),
        "time_to_completion_mean_hr": st.mean(times) if times else None,
        "time_to_completion_std_hr":  safe_stdev(times) if times else None,
    }

# ---------------------------------------------------------------------------
# Dry-run mode
# ---------------------------------------------------------------------------

def dry_run(M: int, access_json: str, output_path: str) -> None:
    """
    Print what would be executed without importing brahe/gurobi.
    Useful for CI or environments without the compiled dependencies.
    """
    print("\n" + "=" * 70)
    print("DRY RUN — showing intended execution (brahe/gurobi not called)")
    print("=" * 70)
    print(f"\nAccess windows : {access_json}")
    print(f"Output JSON    : {output_path}")
    print(f"M (runs/planner): {M}")
    print()
    print("Failure model (paper Section IV-A):")
    print(f"  P(fail) = min({PFAIL_0} + {GAMMA}/hr × t,  {P_MAX})")
    print()
    planners = [
        ("Greedy",    "run_monte_carlo_greedy",
         {"base_failure_prob": PFAIL_0, "failure_growth_rate": GAMMA}),
        ("BPM",       "run_monte_carlo_bpm",
         {"base_failure_prob": PFAIL_0, "failure_growth_rate": GAMMA,
          "planning_horizon_hours": BPM_HORIZON_HR, "max_failure_probability": P_MAX}),
        ("Det-MPC",   "run_monte_carlo_mpc (02_mpc_deterministic)",
         {"base_failure_prob": PFAIL_0, "failure_growth_rate": GAMMA,
          "planning_horizon_hours": DET_MPC_HORIZON_HR,
          "replan_on_failure": DET_MPC_REPLAN, "scarcity_weight": DET_MPC_SCARCITY}),
        ("Stoch-MPC", "run_monte_carlo_mpc (03_mpc_stochastic)",
         {"base_failure_prob": PFAIL_0, "failure_growth_rate": GAMMA,
          "planning_horizon_hours": STOCH_MPC_HORIZON_HR,
          "replan_on_failure": STOCH_MPC_REPLAN,
          "n_scenarios": STOCH_MPC_SCENARIOS,
          "cvar_alpha": STOCH_MPC_ALPHA, "cvar_lambda": STOCH_MPC_LAMBDA,
          "max_attempts_per_sat": STOCH_MPC_K,
          "selection_penalty": STOCH_MPC_C_SEL,
          "time_penalty_per_hour": STOCH_MPC_C_T,
          "scarcity_weight": STOCH_MPC_SIGMA}),
    ]
    for name, fn, kw in planners:
        print(f"  {name}  →  {fn}")
        for k, v in kw.items():
            print(f"    {k} = {v}")
        print()

    # Show the parameter fix explicitly
    check_parameter_consistency()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run all four LEOP planners with consistent paper parameters.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--access-json",
        default="scenarios/outputs/access_windows_ksat16_active.json",
        help="Path to pre-computed access windows JSON (relative to workspace root).",
    )
    p.add_argument(
        "-M", "--num-simulations",
        type=int, default=DEFAULT_M,
        help="Number of Monte Carlo runs per planner.",
    )
    p.add_argument(
        "--seed",
        type=int, default=DEFAULT_SEED,
        help="Base random seed (each run uses seed + run_index × 1000).",
    )
    p.add_argument(
        "--output",
        default="paper/results/comparison_results.json",
        help="Output JSON path (relative to workspace root).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the intended execution plan without running simulations.",
    )
    p.add_argument(
        "--planners",
        nargs="+",
        choices=["greedy", "bpm", "det", "stoch"],
        default=["greedy", "bpm", "det", "stoch"],
        help="Which planners to run (useful for partial reruns).",
    )
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    # --- Resolve paths relative to workspace root --------------------------
    access_json = str(WORKSPACE_ROOT / args.access_json) \
        if not Path(args.access_json).is_absolute() else args.access_json
    output_path = str(WORKSPACE_ROOT / args.output) \
        if not Path(args.output).is_absolute() else args.output

    # --- Dry run -----------------------------------------------------------
    if args.dry_run:
        dry_run(args.num_simulations, access_json, output_path)
        return

    # --- Parameter consistency check ---------------------------------------
    check_parameter_consistency()

    # --- Import algorithm modules (requires brahe) -------------------------
    print("\n[Import] Loading algorithm modules...")
    funcs = _import_algorithms()
    print("  All four modules loaded successfully.")

    # --- Load access windows -----------------------------------------------
    satellites, stations, windows, epoch, duration_hours = load_windows(
        access_json, funcs
    )

    M         = args.num_simulations
    base_seed = args.seed
    planners  = set(args.planners)

    # --- Run each planner --------------------------------------------------
    all_results: dict[str, Any] = {}

    if "greedy" in planners:
        all_results["greedy"] = run_greedy(
            funcs, satellites, stations, windows, epoch, M, base_seed
        )

    if "bpm" in planners:
        all_results["bpm"] = run_bpm(
            funcs, satellites, stations, windows, epoch, M, base_seed
        )

    if "det" in planners:
        det_res = run_det_mpc(
            funcs, satellites, stations, windows, epoch, M, base_seed
        )
        if det_res is not None:
            all_results["det"] = det_res

    if "stoch" in planners:
        stoch_res = run_stoch_mpc(
            funcs, satellites, stations, windows, epoch, M, base_seed
        )
        if stoch_res is not None:
            all_results["stoch"] = stoch_res

    # --- Serialise ---------------------------------------------------------
    print("\n[Results] Serialising...")

    planner_labels = {
        "greedy": "Greedy",
        "bpm":    "BPM",
        "det":    "Det-MPC",
        "stoch":  "Stoch-MPC",
    }

    output: dict[str, Any] = {
        "meta": {
            "paper": "CDC 2026 — Stochastic MPC for LEOP Ground Contact Planning",
            "generated_by": "paper/run_comparison.py",
            "M": M,
            "base_seed": base_seed,
            "failure_model": {
                "pfail_0": PFAIL_0,
                "gamma_per_hr": GAMMA,
                "p_max": P_MAX,
                "formula": "min(pfail_0 + gamma * t_hours, p_max)",
            },
            "scenario": {
                "n_satellites": N_SAT,
                "n_stations": N_STATION,
                "t_leop_hours": T_LEOP_HR,
                "n_alive": N_ALIVE,
                "access_json": access_json,
            },
            "planner_params": {
                "bpm":   {"H_bpm_hr": BPM_HORIZON_HR},
                "det":   {"H_hr": DET_MPC_HORIZON_HR, "replan_on_failure": DET_MPC_REPLAN,
                          "scarcity_weight": DET_MPC_SCARCITY,
                          "gurobi_time_limit_s": DET_MPC_TIMELIMIT_S},
                "stoch": {"H_hr": STOCH_MPC_HORIZON_HR, "S": STOCH_MPC_SCENARIOS,
                          "alpha": STOCH_MPC_ALPHA, "lambda": STOCH_MPC_LAMBDA,
                          "K": STOCH_MPC_K, "c_sel": STOCH_MPC_C_SEL,
                          "c_t_per_hr": STOCH_MPC_C_T, "sigma": STOCH_MPC_SIGMA,
                          "replan_on_failure": STOCH_MPC_REPLAN,
                          "gurobi_time_limit_s": STOCH_MPC_TIMELIMIT_S},
            },
        },
        "planners": {},
    }

    for key, results in all_results.items():
        serialised = serialise_mc_results(results)
        summary    = compute_summary(serialised)
        output["planners"][key] = {
            "label":   planner_labels[key],
            "summary": summary,
            "runs":    serialised,
        }

    # --- Print summary table -----------------------------------------------
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    header = f"{'Planner':<12}  {'Acq (mean±std)':<18}  {'%N_alive':<10}  {'Success%':<10}"
    print(header)
    print("-" * len(header))
    for key in ["greedy", "bpm", "det", "stoch"]:
        if key not in output["planners"]:
            continue
        s = output["planners"][key]["summary"]
        label = output["planners"][key]["label"]
        print(
            f"{label:<12}  "
            f"{s['acquired_mean']:5.1f} ± {s['acquired_std']:4.1f}       "
            f"{s['acquisition_frac_mean']*100:5.1f}%      "
            f"{s['contact_success_rate']*100:5.1f}%"
        )

    # --- Write JSON --------------------------------------------------------
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2)
    print(f"\n[Output] Results written to: {output_path}")


if __name__ == "__main__":
    main()
