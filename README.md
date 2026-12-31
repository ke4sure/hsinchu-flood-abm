# Hsinchu Flood Evacuation ABM

**English** ｜ [繁體中文](README.zh-TW.md)

**When a 350 mm rainstorm hits Hsinchu City's East District, who gets trapped, and how many can better planning save?**

An agent-based evacuation model on open government data, combining urban planning (land use, road networks, population) with industrial engineering (simulation, integer programming, scheduling). Water rises with the rain, roads close one by one, and 3,583 agents (1 agent = 10 people) try to reach 39 shelters.

## At a glance

![Five strategies compared](outputs/strategy_summary_en.png)

*Five evacuation strategies for the same storm; each adds one measure to the one before. Red row = people caught outdoors by rising water. One run (seed 42); the videos below show each strategy, and the 10-seed averages are further down.*

## Key findings

1. **Planning removes the most dangerous outcome.** Under the current warning threshold, about 2,100 people are caught outdoors by rising water when everyone simply heads for the nearest shelter. Centrally assigned shelters, forecast-aware routes, and a "stay home if your route will flood" rule bring that to **0**.
2. **Warning time matters more than any routing rule.** Issuing the evacuation order 45 minutes earlier cuts the number trapped from 3,580 to 890, whatever the strategy.
3. **The remaining risk is concentrated and schedulable.** 620 people end up in homes flooded ≥ 0.5 m. With 6 rescue boats, an integer-programming schedule gets the priority group (aged 65+, single-storey homes) out in 64 minutes on average, against 90 minutes for a "go where most people are" rule.
4. **Shelter shortage is about allocation, not capacity.** In the nearest-shelter baseline, 11 shelters overflow while 55,870 places stay empty elsewhere. Shadow prices show that four schools in the south-east (Guandong, Guangwu, Longshan and Keyuan) are where extra capacity saves the most walking time, about 20 person-minutes per bed.

## Watch each strategy

Each strategy adds one measure to the one before it. The same 350 mm storm, the same 35,830 residents; only the plan changes. Red × = trapped outdoors by rising water; blue squares = waiting at home for rescue. Videos are bilingual (Chinese with English).

### A · Everyone heads to the nearest shelter
*Today's default. People find out a shelter is full only when they get there, and some roads flood while they are still walking.*

https://github.com/user-attachments/assets/02158c3d-efef-4960-b7c6-c947885d22ca

### B · Book a shelter with an app when leaving
*Nobody is turned away, but whoever leaves first takes the nearest places.*

https://github.com/user-attachments/assets/9e7d21c7-07b6-485a-bb97-8e6bb665746e

### C · Shelters assigned in advance (integer programming)
*Each group is sent to a shelter so that total walking time is minimised without exceeding any shelter's capacity.*

https://github.com/user-attachments/assets/6240fd0c-ef39-4939-a3c7-a3635d3fb425

### D · C + forecast-aware routes + high-risk homes leave first
*Routes use only roads that will not flood in this storm; households that will be cut off are told to leave first.*

https://github.com/user-attachments/assets/ab84a23e-b3c4-4388-8d5c-991a7ec2ccaa

### E · D + stay home if the route will flood
*Before leaving, each group checks whether its route can be finished before the water arrives (10-minute margin). If not, it stays home and moves upstairs.*

https://github.com/user-attachments/assets/2555024e-40d7-4490-8dda-8a581fabd59a

*Side-by-side A vs E: [`outputs/abm_compare.mp4`](outputs/abm_compare.mp4).*

## Results across 10 random seeds

Mean of 10 random seeds (departure times differ); the ranking A > B > C > D > E holds in **10 out of 10** seeds.

| Strategy | What changes | Trapped outdoors | Total not reaching a shelter |
| --- | --- | --- | --- |
| **A** Nearest shelter | Everyone walks to the nearest shelter with room | 2,098 | 3,613 |
| **B** App reservation | Book the nearest shelter with space (incl. people en route) when leaving | 1,514 | 3,029 |
| **C** Integer programming | Assign groups to shelters in advance, minimising total walking time under capacity | 1,248 | 2,763 |
| **D** + Forecast & priority | Route only on roads that will not flood in this storm; homes that will be cut off leave first | 330 | 1,240 |
| **E** + Stay home if unsafe | Before leaving, check whether the route can be completed before it floods (10-min margin); if not, shelter in place | **0** | 910 trapped at home + 620 chose to stay |

"Total not reaching a shelter" counts people trapped at home (roads cut before they could leave) and people trapped outdoors. People who choose to stay home in E are counted separately.

| Who does not reach a shelter | Earlier warnings |
| --- | --- |
| ![Stranded by strategy](outputs/dyn_stranded_en.png) | ![Lead time](outputs/dyn_lead_time_en.png) |

## Rescue boats for those who stay home

People in homes flooded ≥ 0.5 m are grouped into 10 pickup sites. Boats launch from the nearest road that stays dry, carry 6 people a trip, and move between sites by truck (or by water if no dry road connects them). Priority group: aged 65+ and an assumed 15% living in single-storey buildings (OpenStreetMap had storey counts for only 21% of buildings).

| Boats | All 620 rescued | Priority group, mean wait | Naive rule, mean wait |
| --- | --- | --- | --- |
| 2 | 11.0 h | 223 min | 236 min |
| 4 | 8.3 h | 98 min | 120 min |
| 6 | 4.3 h | **64 min** | 90 min |
| 10 | 3.2 h | 47 min | 59 min |

![Rescue boats](outputs/rescue_boats_en.png)

## Static-flood analysis: shelter assignment and capacity

Before adding rising water, notebooks 06–08 study shelter assignment with the flood at its final extent:

- **Integer programming vs. nearest shelter:** last arrival 147 → 80 min, mean walk for aged 65+ 25.6 → 15.3 min, people turned away from full shelters 6,850 → 0.
- **App reservation** captures most of the average gain but shifts the cost to older residents, who leave later and find nearby places already booked (aged 65+ mean walk 19.3 min vs 15.3 with integer programming).
- **Changing the objective** (minimax, elderly weighting) changes results by less than 1%. The worst-off group is limited by geography: a shelter 499 m away in a straight line is about 2.3 km away along the roads that stay open (counting slowed segments).

| Walking-time distribution | Where to add capacity (shadow prices) |
| --- | --- |
| ![Histogram](outputs/abm_opt_hist_en.png) | ![Shadow price map](outputs/shadow_price_map_en.png) |

## How the model works

- **Rising water.** Each road segment's depth is interpolated against cumulative rainfall from the Water Resources Agency's 24 h / 200, 350 and 500 mm flood-potential maps. A segment slows walking at 0.3 m and closes at 0.5 m. The storm is an illustrative 24 h, 350 mm hyetograph peaking at about 75 mm/h, as in the 26 June 2026 storm; the order is issued at 40 mm/h.
- **Agents (Mesa).** Groups of 10 residents with departure delays (0–30 min; 10–45 min if aged 65+), walking speeds (1.2 / 0.8 m/s), crowd slowdown (jam at 5.4 people/m²) and shortest-path routing on the currently open network. They replan when a road ahead closes. Anyone on a segment when it closes is trapped outdoors. Anyone whose home is cut off before leaving is trapped at home.
- **Shelter assignment (PuLP + HiGHS).** A transportation problem: minimise total walking time subject to shelter capacities. With forecast routing, travel times come from the network of roads that stay open for the whole storm. Shadow prices of the capacity constraints come from the LP relaxation and are checked by re-solving with 50 extra beds.
- **Rescue scheduling.** An integer program on a time-expanded network (10-min periods) with integer boat flows, minimising priority-weighted waiting. It is compared with two dispatch rules and bounded by its LP relaxation.

## Robustness and sensitivity

| Change | A trapped | C trapped | E trapped | E trapped outdoors |
| --- | --- | --- | --- | --- |
| Baseline settings | 3,580 | 2,730 | 910 | 0 |
| Walking 20% slower | 4,100 | 2,970 | 910 | 0 |
| Slower departure (delays × 1.5) | 3,510 | 3,000 | 910 | 0 |
| Flooded roads even slower (× 0.3) | 2,550 | 2,600 | 940 | 30 |
| Warning 1 h earlier | 890 | 890 | 890 | 0 |

- **Safety margin in E:** 0 min leaves 20 people trapped outdoors; 10 min is the smallest margin that brings it to zero; 20 min sends 2,370 people home unnecessarily.
- **Single-storey share (0 / 15 / 30%):** priority group 150 / 220 / 291 people, mean wait with 6 boats 55 / 68 / 76 min.
- **Ponding below 200 mm** (no water before 50, 100 or 150 mm) does not affect results at the current threshold, because 221 mm has already fallen when the order goes out. With a warning 1 hour earlier the trapped count stays at 890 to 910.

## Pipeline

| Notebook | What it does |
| --- | --- |
| `01_road_network` | Download the East District road network from OpenStreetMap |
| `02_flood_overlay` | Overlay the flood-potential map; mark segments normal / slowed / closed |
| `03_shelters` | Filter flood-suitable shelters and snap them to the network |
| `04_network_extended` | Extend the study area 1 km so residents can reach neighbouring shelters |
| `05_population_agents` | Join population to statistical areas, estimate exposure, generate agents |
| `06_abm_baseline` | Nearest-shelter baseline with static flooding |
| `07_optimization` | Strategies A / B / C with static flooding |
| `08_objectives_shadow_prices` | Alternative objectives; shadow prices of shelter capacity |
| `09_dynamic_flood` | Rising water; strategies A–E; earlier warnings |
| `10_rescue_robustness` | Rescue-boat scheduling; 10-seed robustness; sensitivity analysis |

Code: `src/evac_model.py` (ABM), `src/optimize.py` (shelter assignment), `src/rescue.py` (boat scheduling), `src/rain.py` (hyetograph), `src/flood_tools.py` (GIS helpers), `src/make_video.py` (bilingual animations; `--en` or `--zh` for one language), `src/make_compare_video.py`, `src/make_summary_card.py` and `src/make_figures_en.py` (English figures for this README).

## Assumptions and limitations

- Flood-potential maps are design scenarios, not forecasts. Depth classes are converted to class midpoints, so roads close in waves rather than smoothly.
- No 24 h map exists below 200 mm, so water is assumed to start rising at 100 mm of cumulative rain; this only affects the earlier-warning scenarios.
- Evacuation is on foot; one-way rules are ignored. Shelters that flood ≥ 0.5 m within 30 m are excluded.
- Agents are placed at random within statistical areas, not at real addresses.
- The number of rescue boats in Hsinchu is not public, so it is varied from 2 to 10. Boat speed (4 km/h) and capacity (6) are assumptions.

## Data quality issues found and handled

1. **Flood depth labels contain typos** (e.g. `0.3-0.>3.0`): depth is taken from the numeric `Class` field instead.
2. **The statistical-area boundary file declares the wrong projection**: reassigned to EPSG:3826, and the area matches the district's official size.
3. **Shelter fields for "indoor" and "suitable for vulnerable groups" are almost all "No"** (59 of 60), which looks unfilled, so they are not used.
4. **Shelter manager names and phone numbers** are personal data and are dropped.

## Reproduce

```bash
conda env create -f environment.yml
conda activate flood-abm
# download raw data as described in data/README.md, then run notebooks 01 → 10
# for the videos: conda install -c conda-forge ffmpeg cairocffi, then in notebooks/: python ../src/make_video.py
```

On Windows, start VS Code from the activated environment (`open_project.bat`) so the Jupyter kernel picks up conda's DLL paths.

## Data sources

Water Resources Agency (MOEA), National Fire Agency and Ministry of the Interior (Open Government Data License v1.0); base map © National Land Surveying and Mapping Center; roads and buildings © OpenStreetMap contributors. Details in [`data/README.md`](data/README.md).

## Author

柯至均 · Integration & Collaboration Lab, Department of Industrial Engineering and Engineering Management, National Tsing Hua University
