"""新竹淹水疏散專案共用的資料處理函式。

notebook 裡用法：
    import sys; sys.path.append("../src")
    from flood_tools import *
"""
import xml.etree.ElementTree as ET

import geopandas as gpd
import pandas as pd

CRS = 3826  # TWD97 / TM2，單位公尺

# 淹水潛勢圖的 flood_dept 文字欄有錯字，改用 Class 編號對應水深
DEPTH = {1: "0.3-0.5 m", 2: "0.5-1.0 m", 3: "1.0-2.0 m", 4: "2.0-3.0 m", 5: "> 3.0 m"}


def load_flood(shp_path, area):
    """讀全台淹水潛勢圖，切出 area（TWD97 多邊形）範圍內的部分。"""
    flood = gpd.read_file(shp_path)
    flood = flood[flood.intersects(area)].copy()
    flood = gpd.clip(flood, area)
    flood["geometry"] = flood.geometry.force_2d()
    flood["depth"] = flood["Class"].map(DEPTH)
    return flood[["Class", "depth", "geometry"]].reset_index(drop=True)


def road_flood_status(edges, flood, min_wet_m=10):
    """判斷每條路段的淹水狀態。

    規則（都是假設，報告裡要寫清楚）：
      - 國道、橋梁、高架道路不受地面淹水影響
      - 連續泡水 min_wet_m 公尺以上才算受影響，用碰到的最深水深判斷
      - 水深 0.3-0.5 m -> 降速；>= 0.5 m -> 封閉
    edges 要是 osmnx 的 edges（index 為 u, v, key），座標 TWD97。
    回傳 (edges 加上 elevated / flood_class / status 欄位, 泡水的小段 pieces)。
    """
    edges = edges.copy()
    hw = edges["highway"].astype(str)
    br = edges["bridge"].astype(str) if "bridge" in edges else pd.Series("nan", index=edges.index)
    edges["elevated"] = hw.str.contains("motorway") | br.isin(["yes", "viaduct"])

    ground = edges[~edges["elevated"]].reset_index()[["u", "v", "key", "geometry"]]
    pieces = gpd.overlay(ground, flood[["Class", "geometry"]], how="intersection", keep_geom_type=True)
    pieces["wet_m"] = pieces.length
    pieces = pieces[pieces["wet_m"] >= min_wet_m]

    max_class = pieces.groupby(["u", "v", "key"])["Class"].max()
    edges["flood_class"] = max_class.reindex(edges.index).fillna(0).astype(int)
    edges["status"] = edges["flood_class"].map(lambda c: "正常" if c == 0 else ("降速" if c == 1 else "封閉"))
    return edges, pieces


def road_flood_class(roads, flood, min_wet_m=10):
    """roads 圖層（已有 u, v, key, elevated 欄位）在某個淹水情境下，每條路段碰到的最深 Class（0 = 沒淹）。
    規則和 road_flood_status 一樣：高架不受影響，連續泡水 min_wet_m 公尺以上才算。"""
    ground = roads[~roads["elevated"]][["u", "v", "key", "geometry"]]
    pieces = gpd.overlay(ground, flood[["Class", "geometry"]], how="intersection", keep_geom_type=True)
    pieces = pieces[pieces.length >= min_wet_m]
    cls = pieces.groupby(["u", "v", "key"])["Class"].max()
    idx = pd.MultiIndex.from_frame(roads[["u", "v", "key"]])
    return pd.Series(cls.reindex(idx).fillna(0).astype(int).to_numpy(), index=roads.index)


def load_shelters(csv_path, area):
    """讀消防署收容所 CSV，留下新竹市、適用水災、在 area 範圍內的。去掉管理人個資。"""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    hc = df[df["縣市及鄉鎮市區"].astype(str).str.startswith("新竹市")].copy()
    hc = hc[hc["適用災害類別"].astype(str).str.contains("水災")]
    hc = hc.drop(columns=["管理人姓名", "管理人電話"]).rename(columns={
        "縣市及鄉鎮市區": "district", "避難收容處所名稱": "name", "避難收容處所地址": "address",
        "預計收容人數": "capacity", "預計收容村里": "served_villages",
    })
    g = gpd.GeoDataFrame(hc, geometry=gpd.points_from_xy(hc["經度"], hc["緯度"]), crs=4326).to_crs(CRS)
    g = g[g.within(area)].copy()
    return g[["name", "district", "address", "capacity", "served_villages", "geometry"]].reset_index(drop=True)


def shelter_flood_check(shelters, flood, radius_m=30):
    """收容所周圍 radius_m 公尺內的最深水深；>= 0.5 m 視為不可用。"""
    shelters = shelters.copy()
    buf = gpd.GeoDataFrame(geometry=shelters.buffer(radius_m), crs=CRS)
    near = gpd.sjoin(buf, flood[["Class", "geometry"]], how="left", predicate="intersects")
    shelters["flood_class"] = near.groupby(level=0)["Class"].max().reindex(shelters.index).fillna(0).astype(int)
    shelters["usable"] = shelters["flood_class"] < 2
    return shelters


def load_population(xml_path, shp_path):
    """讀最小統計區人口（XML）與邊界（SHP），用 CODEBASE 接起來。

    注意：內政部這份 SHP 的 .prj 寫成經緯度，但座標其實是 TWD97 公尺，所以強制設定 EPSG:3826。
    """
    root = ET.parse(xml_path).getroot()
    df = pd.DataFrame([{c.tag: c.text for c in rd} for rd in root.iter("RowData")])
    cnt = [c for c in df.columns if c.endswith("_CNT")]
    df[cnt] = df[cnt].apply(pd.to_numeric)

    units = gpd.read_file(shp_path).set_crs(CRS, allow_override=True)
    units["geometry"] = units.geometry.force_2d()
    units = units.merge(df[["CODEBASE", "INFO_TIME", "A0A14_CNT", "A15A64_CNT", "A65UP_CNT"]], on="CODEBASE", how="left")
    units["pop"] = units[["A0A14_CNT", "A15A64_CNT", "A65UP_CNT"]].sum(axis=1)
    units["elder_ratio"] = (units["A65UP_CNT"] / units["pop"]).fillna(0)
    return units[["CODEBASE", "TOWN", "INFO_TIME", "pop", "A0A14_CNT", "A15A64_CNT", "A65UP_CNT", "elder_ratio", "geometry"]]


def flood_exposure(units, flood):
    """每個統計區被淹水（>= 0.3 m）與深淹水（>= 0.5 m）覆蓋的面積比例。"""
    units = units.copy()
    area = units.set_index("CODEBASE").area
    inter = gpd.overlay(units[["CODEBASE", "geometry"]], flood[["Class", "geometry"]], how="intersection")
    inter["a"] = inter.area
    units["flood_share"] = units["CODEBASE"].map(inter.groupby("CODEBASE")["a"].sum() / area).fillna(0).clip(0, 1)
    deep = inter[inter["Class"] >= 2]
    units["deep_share"] = units["CODEBASE"].map(deep.groupby("CODEBASE")["a"].sum() / area).fillna(0).clip(0, 1)
    return units
