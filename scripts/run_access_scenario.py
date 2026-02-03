"""Run a batch satellite-to-ground access scenario from a config file.

This is intentionally lightweight scaffolding for SWE-style experiments:
- Change satellite count by editing `satellites.count` in the scenario TOML
- Use KSAT ground stations and select exactly 16 deterministically

Example:
    python scripts/run_access_scenario.py scenarios/access_ksat16_active.toml
"""

from __future__ import annotations

import json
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
class Scenario:
    start: str
    end: Optional[str]
    duration_days: Optional[float]

    celestrak_group: str
    sat_count: int
    sat_step_s: float
    sat_name_contains: str
    sat_sort: str

    gs_provider: str
    gs_mode: str
    gs_count: int
    gs_names: list[str]
    gs_sort: str

    min_elevation_deg: float

    num_threads: int


def _load_toml(path: Path) -> dict[str, Any]:
    # Kept for backwards-compatibility: the runner still expects an [output] section.
    if tomllib is None:
        raise RuntimeError(
            "tomllib is unavailable. Use Python 3.11+ or install tomli and update this script."
        )

    with path.open("rb") as f:
        return tomllib.load(f)


def _require(d: dict[str, Any], key: str, ctx: str) -> Any:
    if key not in d:
        raise KeyError(f"Missing required key '{key}' in [{ctx}]")
    return d[key]


def _as_str(x: Any) -> str:
    return "" if x is None else str(x)


def _epoch_from_start(start: str) -> bh.Epoch:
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


def _select_satellites(
    *,
    group: str,
    step_s: float,
    count: int,
    name_contains: str,
    sort_mode: str,
) -> list[Any]:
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


def _select_groundstations(
    *,
    provider: str,
    mode: str,
    count: int,
    names: Iterable[str],
    sort_mode: str,
) -> list[Any]:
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


def _window_start_end(window: Any) -> tuple[Any, Any]:
    # Older examples use .start/.end; core access examples use .window_open/.window_close
    start = getattr(window, "start", None)
    end = getattr(window, "end", None)
    if start is None or end is None:
        start = getattr(window, "window_open", None)
        end = getattr(window, "window_close", None)
    return start, end


def _window_names(window: Any) -> tuple[Optional[str], Optional[str]]:
    location_name = getattr(window, "location_name", None)
    satellite_name = getattr(window, "satellite_name", None)

    if location_name is None:
        loc = getattr(window, "location", None)
        if loc is not None and hasattr(loc, "get_name"):
            location_name = loc.get_name()

    if satellite_name is None:
        sat = getattr(window, "satellite", None)
        if sat is not None and hasattr(sat, "get_name"):
            satellite_name = sat.get_name()

    return location_name, satellite_name


def _window_to_dict(window: Any) -> dict[str, Any]:
    start, end = _window_start_end(window)
    location_name, satellite_name = _window_names(window)

    props = getattr(window, "properties", None)
    props_out: dict[str, Any] = {}
    if props is not None:
        for k in (
            "elevation_max",
            "azimuth_open",
            "azimuth_close",
            "range_min",
            "range_max",
        ):
            if hasattr(props, k):
                props_out[k] = getattr(props, k)

    duration_s = None
    if start is not None and end is not None:
        try:
            duration_s = end - start
        except Exception:
            duration_s = None

    return {
        "location": _as_str(location_name),
        "satellite": _as_str(satellite_name),
        "start": _as_str(start),
        "end": _as_str(end),
        "duration_s": duration_s,
        "properties": props_out,
    }


def _parse_scenario(cfg: dict[str, Any]) -> tuple[Scenario, str]:
    # Parse everything except output via brahe.scenarios
    scenario_path = Path("<in-memory>")
    # We still have cfg already; brahe.scenarios expects a file.
    # To avoid overengineering, re-parse fields here by delegating through the same keys.
    time_cfg = _require(cfg, "time", "root")
    sat_cfg = _require(cfg, "satellites", "root")
    gs_cfg = _require(cfg, "groundstations", "root")
    access_cfg = _require(cfg, "access", "root")
    perf_cfg = cfg.get("performance", {})
    out_cfg = _require(cfg, "output", "root")

    scenario = Scenario(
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

    json_path = str(_require(out_cfg, "json_path", "output"))
    return scenario, json_path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run a Brahe batch access scenario")
    parser.add_argument(
        "scenario",
        type=Path,
        help="Path to scenario TOML (e.g., scenarios/access_ksat16_active.toml)",
    )
    args = parser.parse_args()

    scenario_path: Path = args.scenario
    cfg = _load_toml(scenario_path)
    scenario, json_path = _parse_scenario(cfg)

    # Initialize EOP (required for access computations)
    bh.initialize_eop()

    if scenario.num_threads > 0:
        bh.set_num_threads(scenario.num_threads)

    epoch_start = _epoch_from_start(scenario.start)
    if scenario.end:
        epoch_end = bh.Epoch(str(scenario.end))
    else:
        if scenario.duration_days is None:
            raise ValueError("Provide either time.end or time.duration_days")
        epoch_end = epoch_start + float(scenario.duration_days) * 86400.0

    stations = _select_groundstations(
        provider=scenario.gs_provider,
        mode=scenario.gs_mode,
        count=scenario.gs_count,
        names=scenario.gs_names,
        sort_mode=scenario.gs_sort,
    )

    propagators = _select_satellites(
        group=scenario.celestrak_group,
        step_s=scenario.sat_step_s,
        count=scenario.sat_count,
        name_contains=scenario.sat_name_contains,
        sort_mode=scenario.sat_sort,
    )

    constraint = bh.ElevationConstraint(min_elevation_deg=scenario.min_elevation_deg)

    print(
        "Scenario loaded:\n"
        f"  Satellites: {len(propagators)} from CelesTrak group '{scenario.celestrak_group}'\n"
        f"  Ground stations: {len(stations)} from provider '{scenario.gs_provider}' (mode={scenario.gs_mode})\n"
        f"  Time: {epoch_start} -> {epoch_end}\n"
        f"  Min elevation: {scenario.min_elevation_deg:.1f} deg\n"
    )

    windows = bh.location_accesses(stations, propagators, epoch_start, epoch_end, constraint)
    print(f"Computed {len(windows)} access windows")

    out_path = (
        (scenario_path.parent / json_path).resolve()
        if not Path(json_path).is_absolute()
        else Path(json_path)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "scenario_file": str(scenario_path),
        "time": {"start": str(epoch_start), "end": str(epoch_end)},
        "satellites": [p.get_name() for p in propagators],
        "groundstations": [s.get_name() for s in stations],
        "min_elevation_deg": scenario.min_elevation_deg,
        "windows": [_window_to_dict(w) for w in windows],
    }

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote JSON: {out_path}")


if __name__ == "__main__":
    main()
