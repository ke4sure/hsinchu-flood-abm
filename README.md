# Hsinchu Flood Evacuation ABM

**Who gets stuck, where, and how should shelters be assigned when a 350 mm rainstorm hits Hsinchu City's East District?**

An agent-based evacuation model built on open government data, combining urban-planning knowledge (land use, road networks, population) with industrial-engineering methods (simulation and optimization).

> Status: **in progress** — data pipeline and baseline simulation done; shelter-assignment optimization next.

![Evacuation simulation](outputs/abm_baseline.gif)



https://github.com/user-attachments/assets/c2a54f39-6ca9-402c-8d06-97b8d8922313


*3,583 agents (1 dot = 10 people) walking to shelters on the flooded road network. Full-resolution video: [`outputs/abm_baseline.mp4`](outputs/abm_baseline.mp4).*

*The evacuation order is issued when hourly rainfall reaches 40 mm/h, a reference value: the Water Resources Agency issued a level-2 flood warning for East District when the East station recorded 44.5 mm/h, and the city's roadside drains are designed for about 40 mm/h. The hyetograph is illustrative (24 h total 350 mm, peak about 75 mm/h as in the 26 June 2026 storm). Flood extent and road closures are the 350 mm scenario's expected peak, so residents route around roads that are about to flood.*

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

### Baseline simulation: everyone heads to the nearest shelter

| Metric | Value |
| --- | --- |
| Residents cut off by flooded roads (cannot reach any shelter) | **4,620 (13%)** — 19.5% of residents aged 65+ vs 11.8% of others |
| Time for 50% / 80% of evacuees to arrive | 32 min / 61 min |
| Mean walking time (all / aged 65+) | 16.7 min / 25.6 min |
| Shelters that fill up | 11 |
| People turned away and rerouted because a shelter was full | 6,850 |
| Spare places left across all shelters at the end | **55,870** |

The shortage is one of **allocation, not capacity**: eleven shelters overflow while the network still has room for 55,870 more people. That is the gap the optimization stage targets.

| Evacuation curve | Shelter fill rates |
| --- | --- |
| ![Curve](outputs/abm_baseline_curve.png) | ![Shelters](outputs/abm_baseline_shelters.png) |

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
| `06_abm_baseline` | Run the Mesa evacuation model (nearest-shelter baseline), charts, trajectory export |

Shared logic lives in `src/flood_tools.py`; the model is `src/evac_model.py`; `src/make_video.py` renders the animation from recorded trajectories.

## Model

Each agent is a group of 10 residents with a departure delay (0–30 min, or 10–45 min if aged 65+), a walking speed (1.2 m/s, or 0.8 m/s if aged 65+) and a target shelter. Agents walk shortest routes on the road network with closed segments removed; speed drops on shallow-flooded segments and with crowding (pedestrian density, jam at 5.4 people/m²). A shelter admits arrivals until full; later arrivals reroute to the next-nearest shelter with room. When two shelters are equally close (e.g. neighbouring schools on the same road node), the one with more spare places is chosen. Agents do not know in advance whether a shelter will fill up before they arrive — the gap the optimization stage addresses. Time step: 10 s.

## Assumptions

- Roads: water 0.3–0.5 m → speed halved; ≥ 0.5 m → closed; motorways, bridges and viaducts unaffected; a segment counts as flooded only if ≥ 10 m of it is under water.
- Shelters: unusable if water within 30 m reaches ≥ 0.5 m.
- Evacuation demand: every resident of a statistical area with ≥ 10% of its area flooded evacuates.
- Evacuation on foot; one-way restrictions ignored; flood extent fixed at the scenario's peak.
- Flood-potential maps are design-rainfall scenarios for preparedness, not forecasts of a specific storm.

All thresholds are parameters and will be tested in a sensitivity analysis.

## Data quality issues found and handled

1. **Flood depth labels contain typos** (e.g. `0.3-0.>3.0`) → depth taken from the numeric `Class` field instead.
2. **Statistical-area boundary file declares the wrong projection** (geographic instead of TWD97 TM2) → reassigned EPSG:3826; area check matches the district's official size.
3. **Shelter fields for "indoor" and "suitable for vulnerable groups" are almost all "No"** (59 of 60 in Hsinchu City), which looks unfilled → not used for prioritisation.
4. **Shelter manager names and phone numbers** are personal data → dropped.

## Roadmap

- [x] Data pipeline: roads, flood scenario, shelters, population, agents
- [x] Agent-based evacuation simulation (Mesa): routing on flooded network, congestion, shelter capacity
- [x] Animated visualisation of agent trajectories
- [ ] Shelter-assignment optimization (integer programming) vs. nearest-shelter baseline
- [ ] Scenario comparison: rush-hour departure, 500 mm extreme rainfall, sensitivity analysis
- [ ] Interactive web map with time-lapse playback

## Reproduce

```bash
conda env create -f environment.yml
conda activate flood-abm
# download raw data as described in data/README.md, then run notebooks 01 → 06
# optional, for the video: conda install -c conda-forge ffmpeg cairocffi
```

On Windows, start VS Code from the activated environment (`open_project.bat`) so the Jupyter kernel picks up conda's DLL paths.

## Data sources

Water Resources Agency (MOEA), National Fire Agency, Ministry of the Interior (Open Government Data License v1.0); base map © National Land Surveying and Mapping Center; road network © OpenStreetMap contributors. Details in [`data/README.md`](data/README.md).

## Author

柯至均 · Integration & Collaboration Lab, Department of Industrial Engineering and Engineering Management, National Tsing Hua University
