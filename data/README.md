# Data

`data/raw/` is not tracked in git. Download the files below into `data/raw/` to rerun the notebooks.
All government data is used under the Open Government Data License, version 1.0 (政府資料開放授權條款第1版).

| File / folder | Source | Notes |
| --- | --- | --- |
| `Flood_350mm_24HR/` | Water Resources Agency, MOEA — flood potential map, 24 h / 350 mm design rainfall (2022), [data.gov.tw/dataset/25766](https://data.gov.tw/dataset/25766) | Use the `Class` field (1–5) for depth; the `flood_dept` text field contains typos |
| `避難收容處所點位檔案v9.csv` | National Fire Agency — evacuation shelter locations, [data.gov.tw/dataset/73242](https://data.gov.tw/dataset/73242) | Manager name / phone columns are dropped in processing |
| `最小統計區.xml` | Ministry of the Interior — population by basic statistical area, 3 age groups (Dec 2024), [data.gov.tw/dataset/18370](https://data.gov.tw/dataset/18370) | Hsinchu City (10018), basic statistical area level |
| `G97_10018_U0200_2015/` | Ministry of the Interior — basic statistical area boundaries, Hsinchu City, [data.gov.tw/dataset/25128](https://data.gov.tw/dataset/25128) | The `.prj` says geographic, but coordinates are TWD97 TM2; set EPSG:3826 |
| `hsinchu_ext_drive.graphml` | © OpenStreetMap contributors (ODbL), downloaded by notebook 04 | |

`data/processed/scenario_350mm.gpkg` is tracked and holds every layer the simulation needs:
`roads`, `flood`, `shelters`, `population`, `agents`, `areas`.
