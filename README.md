# Hsinchu Flood Evacuation ABM

**Who gets stuck, where, and how should shelters be assigned when a 350 mm rainstorm hits Hsinchu City's East District?**

An agent-based evacuation model built on open government data, combining urban-planning knowledge (land use, road networks, population) with industrial-engineering methods (simulation and optimization).

> Status: **in progress** — data pipeline done; agent-based simulation and shelter-assignment optimization next.

![Study area](outputs/ext_study_area_350mm.png)

## Why this scenario

In 2026, Hsinchu City recorded about 328 mm of rain in 24 hours, its second-highest total since 2004, with flooded underpasses and gridlock on commuter routes into the Science Park. This project uses the official flood-potential map closest to that event (24 h / 350 mm) to ask how residents would evacuate under the same kind of storm.

## Findings so far (24 h / 350 mm scenario)

| Metric | Value |
| --- | --- |
| East District population (Dec 2024) | 223,988 |
| Residents in areas flooded ≥ 0.3 m (area-weighted estimate) | ~12,600 (~1,900 aged 65+) |
| Residents in areas flooded ≥ 0.5 m | ~5,900 |
| Road segments closed (water ≥ 0.5 m) / slowed (0.3–0.5 m) | 227 / 248 of 5,419 |
| Flood-suitable shelters within reach | 39, total capacity ~88,700 |
| Evacuating agents generated (1 agent = 10 people) | 3,583 (14% aged 65+) |

| Flooded roads | Evacuating residents |
| --- | --- |
| ![Flooded roads](outputs/east_flood_roads_350mm.png) | ![Agents](outputs/east_agents_350mm.png) |

## Pipeline

| Notebook | What it does |
| --- | --- |
| `01_road_network` | Download East District drive network from OpenStreetMap |
| `02_flood_overlay` | Overlay the flood-potential map; mark each road segment normal / slowed / closed |
| `03_shelters` | Filter flood-suitable shelters, check whether they flood, snap to the road network |
| `04_network_extended` | Extend the study area 1 km beyond the district so residents can reach neighbouring shelters |
| `05_population_agents` | Join population to statistical-area boundaries, estimate exposure, generate agents |

Shared logic lives in `src/flood_tools.py`.

## Assumptions

- Roads: water 0.3–0.5 m → speed halved; ≥ 0.5 m → closed; motorways, bridges and viaducts unaffected; a segment counts as flooded only if ≥ 10 m of it is under water.
- Shelters: unusable if water within 30 m reaches ≥ 0.5 m.
- Evacuation demand: every resident of a statistical area with ≥ 10% of its area flooded evacuates.
- Flood-potential maps are design-rainfall scenarios for preparedness, not forecasts of a specific storm.

All thresholds are parameters and will be tested in a sensitivity analysis.

## Data quality issues found and handled

1. **Flood depth labels contain typos** (e.g. `0.3-0.>3.0`) → depth taken from the numeric `Class` field instead.
2. **Statistical-area boundary file declares the wrong projection** (geographic instead of TWD97 TM2) → reassigned EPSG:3826; area check matches the district's official size.
3. **Shelter fields for "indoor" and "suitable for vulnerable groups" are almost all "No"** (59 of 60 in Hsinchu City), which looks unfilled → not used for prioritisation.
4. **Shelter manager names and phone numbers** are personal data → dropped.

## Roadmap

- [x] Data pipeline: roads, flood scenario, shelters, population, agents
- [ ] Agent-based evacuation simulation (Mesa): routing on flooded network, congestion, shelter capacity
- [ ] Shelter-assignment optimization (integer programming) vs. nearest-shelter baseline
- [ ] Scenario comparison: rush-hour departure, 500 mm extreme rainfall, sensitivity analysis
- [ ] Interactive web map with time-lapse playback

## Reproduce

```bash
conda env create -f environment.yml
conda activate flood-abm
# download raw data as described in data/README.md, then run notebooks 01 → 05
```

On Windows, start VS Code from the activated environment (`open_project.bat`) so the Jupyter kernel picks up conda's DLL paths.

## Data sources

Water Resources Agency (MOEA), National Fire Agency, Ministry of the Interior (Open Government Data License v1.0); base map © National Land Surveying and Mapping Center; road network © OpenStreetMap contributors. Details in [`data/README.md`](data/README.md).

## Author

柯至均 · Integration & Collaboration Lab, Department of Industrial Engineering and Engineering Management, National Tsing Hua University
