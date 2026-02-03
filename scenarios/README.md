# Scenarios

Scenario files are lightweight experiment configs for running repeatable analyses.

## Batch access (N satellites × 16 KSAT stations)

- Config: [scenarios/access_ksat16_active.toml](scenarios/access_ksat16_active.toml)
- Runner: [scripts/run_access_scenario.py](scripts/run_access_scenario.py)

Run:

```bash
python scripts/run_access_scenario.py scenarios/access_ksat16_active.toml
```

### Use the same scenario for scheduling examples

Compute access windows once and reuse them for scheduling:

```bash
python scripts/run_access_scenario.py scenarios/access_ksat16_active.toml
python examples/access/scheduling/00_greedy_baseline.py --access-json scenarios/outputs/access_windows_ksat16_active.json
python examples/access/scheduling/01_bpm_assignment.py --access-json scenarios/outputs/access_windows_ksat16_active.json
```

### Change how many satellites you simulate

Edit:

- `satellites.count`
- optionally `satellites.celestrak_group` (e.g., `"active"`, `"starlink"`, `"gnss"`)
- optionally `satellites.name_contains` to restrict by substring

### Use exactly 16 KSAT stations

Default behavior is deterministic:

- `groundstations.provider = "ksat"`
- `groundstations.mode = "first_n_sorted"`
- `groundstations.count = 16`

If you want a specific curated set of 16, switch to explicit names:

```toml
[groundstations]
provider = "ksat"
mode = "explicit_names"
names = ["Svalbard", "Punta Arenas", "Hartebeesthoek", "Awarua", "Athens"]
```

(Provide all 16 names.)
