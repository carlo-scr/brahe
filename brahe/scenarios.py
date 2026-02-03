"""Scenario helpers.

This module provides small, dependency-free utilities for running repeatable
experiments (e.g., batch access + scheduling) using config files under the
repo's top-level `scenarios/` directory.

It is intentionally lightweight and *not* a full framework.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import brahe as bh

try:
    import tomllib  # Python 3.11+
except Exception:  # pragma: no cover
    tomllib = None  # type: ignore


@dataclass(frozen=True)
class AccessScenario:
    # Time
    start: str
    end: Optional[str]
    duration_days: Optional[float]

    # Satellites
    celestrak_group: str
    sat_count: int
    sat_step_s: float
    sat_name_contains: str
    sat_sort: str

    # Groundstations
    gs_provider: str
    gs_mode: str
    gs_count: int
    gs_names: list[str]
    gs_sort: str

    # Access
    min_elevation_deg: float

    # Performance
    num_threads: int


def _load_toml(path: Path) -> dict[str, Any]:
    if tomllib is None:
        raise RuntimeError(
            "tomllib is unavailable. Use Python 3.11+ or install tomli and update brahe.scenarios."
        )

    with path.open("rb") as f:
        return tomllib.load(f)


def _require(d: dict[str, Any], key: str, ctx: str) -> Any:
    if key not in d:
        raise KeyError(f"Missing required key '{key}' in [{ctx}]")
    return d[key]


def epoch_from_start(start: str) -> bh.Epoch:
    """Convert a scenario start string into a Brahe Epoch."""
    if start.strip().lower() == "now":
        dt = datetime.now(timezone.utc)
        return bh.Epoch.from_datetime(
            dt.year,
            dt.month,
            dt.day,
            dt.hour,
            dt.minute,
            dt.second,
            0.0,
            bh.TimeSystem.UTC,
        )

    return bh.Epoch(start)


def parse_access_scenario_toml(path: str | Path) -> AccessScenario:
    """Parse an access scenario TOML file into an AccessScenario."""
    p = Path(path)
    cfg = _load_toml(p)

    time_cfg = _require(cfg, "time", "root")
    sat_cfg = _require(cfg, "satellites", "root")
    gs_cfg = _require(cfg, "groundstations", "root")
    access_cfg = _require(cfg, "access", "root")
    perf_cfg = cfg.get("performance", {})

    return AccessScenario(
        start=str(_require(time_cfg, "start", "time")),
        end=time_cfg.get("end"),
        duration_days=time_cfg.get("duration_days"),
        celestrak_group=str(_require(sat_cfg, "celestrak_group", "satellites")),
        sat_count=int(_require(sat_cfg, "count", "satellites")),
        sat_step_s=float(_require(sat_cfg, "step_s", "satellites")),
        sat_name_contains=str(sat_cfg.get("name_contains", "")),
        sat_sort=str(sat_cfg.get("sort", "name")),
        gs_provider=str(_require(gs_cfg, "provider", "groundstations")),
        gs_mode=str(gs_cfg.get("mode", "first_n_sorted")),
        gs_count=int(gs_cfg.get("count", 16)),
        gs_names=list(gs_cfg.get("names", [])),
        gs_sort=str(gs_cfg.get("sort", "name")),
        min_elevation_deg=float(access_cfg.get("min_elevation_deg", 10.0)),
        num_threads=int(perf_cfg.get("num_threads", 0)),
    )


def scenario_time_range(scenario: AccessScenario) -> tuple[bh.Epoch, bh.Epoch]:
    epoch_start = epoch_from_start(scenario.start)
    if scenario.end:
        epoch_end = bh.Epoch(str(scenario.end))
    else:
        if scenario.duration_days is None:
            raise ValueError("Provide either time.end or time.duration_days")
        epoch_end = epoch_start + float(scenario.duration_days) * 86400.0
    return epoch_start, epoch_end


def select_celestrak_propagators(
    *,
    group: str,
    step_s: float,
    count: int,
    name_contains: str = "",
    sort_mode: str = "name",
) -> list[Any]:
    """Select N satellites from a CelesTrak group deterministically."""
    propagators = bh.datasets.celestrak.get_tles_as_propagators(group, step_s)

    if name_contains:
        needle = name_contains.upper()
        propagators = [p for p in propagators if needle in (p.get_name() or "").upper()]

    if sort_mode == "name":
        propagators = sorted(propagators, key=lambda p: (p.get_name() or "").upper())
    elif sort_mode in ("none", ""):
        pass
    else:
        raise ValueError(f"Unknown satellites.sort: {sort_mode!r} (use 'name' or 'none')")

    if count <= 0:
        raise ValueError("satellites.count must be >= 1")

    if len(propagators) < count:
        raise RuntimeError(
            f"Requested {count} satellites but only {len(propagators)} available after filtering"
        )

    return list(propagators[:count])


def select_groundstations(
    *,
    provider: str,
    mode: str,
    count: int,
    names: Iterable[str] = (),
    sort_mode: str = "name",
) -> list[Any]:
    """Select ground stations from an embedded provider."""
    stations = bh.datasets.groundstations.load(provider)

    if mode == "explicit_names":
        wanted = [n for n in names if n]
        wanted_upper = {w.upper(): w for w in wanted}

        by_upper = {
            (s.get_name() or "").upper(): s
            for s in stations
            if s.get_name() is not None
        }

        missing = [orig for up, orig in wanted_upper.items() if up not in by_upper]
        if missing:
            raise RuntimeError(
                f"Missing {len(missing)} station(s) in provider '{provider}': {missing}"
            )

        return [by_upper[w.upper()] for w in wanted]

    if mode != "first_n_sorted":
        raise ValueError(
            f"Unknown groundstations.mode: {mode!r} (use 'first_n_sorted' or 'explicit_names')"
        )

    if sort_mode == "name":
        stations = sorted(stations, key=lambda s: (s.get_name() or "").upper())
    else:
        raise ValueError(f"Unknown groundstations.sort: {sort_mode!r} (use 'name')")

    if count <= 0:
        raise ValueError("groundstations.count must be >= 1")

    if len(stations) < count:
        raise RuntimeError(
            f"Requested {count} groundstations but provider '{provider}' only has {len(stations)}"
        )

    return list(stations[:count])


def load_access_inputs_from_toml(
    path: str | Path,
) -> tuple[AccessScenario, bh.Epoch, bh.Epoch, list[Any], list[Any]]:
    """Load scenario + resolve into concrete epoch range, stations, propagators."""
    scenario = parse_access_scenario_toml(path)

    # Initialize EOP if not already configured by caller
    # (calling multiple times is fine)
    bh.initialize_eop()

    if scenario.num_threads and scenario.num_threads > 0:
        bh.set_num_threads(scenario.num_threads)

    epoch_start, epoch_end = scenario_time_range(scenario)

    stations = select_groundstations(
        provider=scenario.gs_provider,
        mode=scenario.gs_mode,
        count=scenario.gs_count,
        names=scenario.gs_names,
        sort_mode=scenario.gs_sort,
    )

    propagators = select_celestrak_propagators(
        group=scenario.celestrak_group,
        step_s=scenario.sat_step_s,
        count=scenario.sat_count,
        name_contains=scenario.sat_name_contains,
        sort_mode=scenario.sat_sort,
    )

    return scenario, epoch_start, epoch_end, stations, propagators
