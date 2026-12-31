"""README 用的英文版圖表（中文版由 notebook 07–10 產生，給中文 README 用）。

用法（在 notebooks 資料夾，先跑完 06–10）：python ../src/make_figures_en.py
產生 outputs/ 下的 dyn_stranded_en.png、dyn_lead_time_en.png、rescue_boats_en.png、
abm_opt_hist_en.png、shadow_price_map_en.png。
"""
import os
import sys

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.append(os.path.dirname(__file__))

import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt

OUT = "../outputs"
GPKG = "../data/processed/scenario_350mm.gpkg"
plt.rcParams["font.family"] = "DejaVu Sans"   # matplotlib 內建，每台電腦都有
plt.rcParams["axes.unicode_minus"] = False


def clean(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def stranded():
    t = pd.read_csv(os.path.join(OUT, "dyn_compare.csv"), index_col=0, encoding="utf-8-sig")
    labels = ["A  Nearest shelter", "B  App booking", "C  Integer programming",
              "D  + Forecast routes, high-risk first", "E  + Stay home if unsafe"]
    route = t.loc["途中受困（走到一半被水困住）"].to_numpy()
    home = t.loc["家中受困（還沒出門路就斷了）"].to_numpy()
    stay = t.loc["主動留在家（垂直避難）"].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.barh(labels, route, color="#E24B4A", label="Trapped outdoors (most dangerous)")
    ax.barh(labels, home, left=route, color="#5F5E5A", label="Trapped at home (roads cut early)")
    ax.barh(labels, stay, left=route + home, color="#85B7EB", label="Chose to stay home (upstairs)")
    for y, (r, h, s) in enumerate(zip(route, home, stay)):
        ax.text(r + h + s + 60, y, f"outdoors {r:,.0f}", va="center", fontsize=11, fontweight="bold",
                color="#A32D2D" if r > 0 else "#0F6E56")
    ax.invert_yaxis()
    ax.set_xlabel("People not reaching a shelter")
    ax.set_xlim(0, max(route + home + stay) * 1.35)
    clean(ax)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Staying home when the route will flood brings 'trapped outdoors' to zero", fontsize=13, loc="left")
    save(fig, "dyn_stranded_en.png")


def lead_time():
    s = pd.read_csv(os.path.join(OUT, "dyn_lead_time.csv"), encoding="utf-8-sig")
    p = s.pivot(index="提早（小時）", columns="策略", values="受困人數")
    names = {c: ("A  Nearest shelter" if c.startswith("A") else "D  Integer programming + forecast") for c in p.columns}
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for col, color in zip(p.columns, ["#888780", "#185FA5"]):
        ax.plot(p.index, p[col], "-o", color=color, linewidth=2.5, label=names[col])
    ax.set_xlabel("Hours earlier than the current threshold (40 mm/h) the order is issued")
    ax.set_ylabel("People trapped")
    ax.set_ylim(0, None)
    ax.grid(axis="y", color="#E5E4DF")
    clean(ax)
    ax.legend(frameon=False)
    ax.set_title("Issuing the order 45 minutes earlier cuts the number trapped from 3,580 to 890", fontsize=13, loc="left")
    save(fig, "dyn_lead_time_en.png")


def rescue():
    b = pd.read_csv(os.path.join(OUT, "rescue_boats.csv"), index_col=0, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(b.index, b["全部接完（小時）"], "-o", color="#185FA5", linewidth=2.5, label="All rescued")
    axes[0].set_ylabel("Hours after rescue starts")
    axes[0].set_title("How many boats? Time to rescue all 620 people", fontsize=13, loc="left")
    axes[1].plot(b.index, b["直覺做法：優先對象平均等待（分）"], "--o", color="#888780", linewidth=2,
                 label="Naive rule (go where most people are)")
    axes[1].plot(b.index, b["優先對象平均等待（分）"], "-o", color="#A32D2D", linewidth=2.5, label="Optimised schedule")
    axes[1].set_ylabel("Mean wait, priority group (min)")
    axes[1].set_title("Same boats, better schedule: priority group waits less", fontsize=13, loc="left")
    for ax in axes:
        ax.set_xlabel("Number of rescue boats")
        ax.set_ylim(0, None)
        ax.grid(axis="y", color="#E5E4DF")
        ax.legend(frameon=False)
        clean(ax)
    save(fig, "rescue_boats_en.png")


def histogram():
    runs = [("abm_baseline_agents.csv", "A  Nearest shelter", None, "#B4B2A9"),
            ("abm_reserve_agents.csv", "B  App booking", "step", "#EF9F27"),
            ("abm_opt_agents.csv", "C  Integer programming", "step", "#185FA5")]
    bins = range(0, 135, 5)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    mx = []
    for f, lab, kind, color in runs:
        a = pd.read_csv(os.path.join(OUT, f), encoding="utf-8-sig")
        t = a.loc[a["state"] == "arrived", "travel_min"]
        mx.append(t.max())
        if kind:
            ax.hist(t, bins=bins, histtype="step", color=color, linewidth=2, label=lab)
        else:
            ax.hist(t, bins=bins, color=color, label=lab)
    ax.set_xlabel("Walking time (min)")
    ax.set_ylabel("Agents (1 = 10 people)")
    clean(ax)
    ax.legend(frameon=False)
    ax.set_title(f"Longest walk: A {mx[0]:.0f} min → B {mx[1]:.0f} min → C {mx[2]:.0f} min (static flood)",
                 fontsize=13, loc="left")
    save(fig, "abm_opt_hist_en.png")


def shadow_map():
    from evac_model import EvacModel
    from optimize import build_groups, travel_minutes, latest_departure
    from make_video import SHELTER_EN
    roads = gpd.read_file(GPKG, layer="roads")
    shelters = gpd.read_file(GPKG, layer="shelters")
    agents = gpd.read_file(GPKG, layer="agents")
    flood = gpd.read_file(GPKG, layer="flood")
    sp = pd.read_csv(os.path.join(OUT, "shadow_prices.csv"), index_col=0, encoding="utf-8-sig")
    m0 = EvacModel(roads, shelters, agents, seed=42)
    sh = m0.shelters.copy()
    sh["sp"] = sp["每多 1 床省下的總步行時間（人·分鐘）"].reindex(range(len(sh))).fillna(0).values
    groups = build_groups(m0)
    t = travel_minutes(m0, groups)
    off = latest_departure(m0, groups)
    worst = max(groups.index, key=lambda g: off[g] + min(t[g].values()))
    worst_pts = agents[agents["agent_id"].isin(groups.at[worst, "agent_ids"])]

    fig, ax = plt.subplots(figsize=(9, 9))
    xmin, ymin, xmax, ymax = pd.concat([agents.geometry, sh.geometry]).total_bounds
    ax.set_xlim(xmin - 600, xmax + 600)
    ax.set_ylim(ymin - 600, ymax + 600)
    roads.plot(ax=ax, color="#D3D1C7", linewidth=0.5)
    flood.plot(ax=ax, color="#85B7EB", alpha=0.45, linewidth=0)
    agents.plot(ax=ax, color="#5F5E5A", markersize=1, alpha=0.4)
    zero, hot = sh[sh["sp"] <= 0.5], sh[sh["sp"] > 0.5]
    zero.plot(ax=ax, color="white", edgecolor="#5F5E5A", markersize=40, linewidth=1, zorder=3)
    hot.plot(ax=ax, column="sp", cmap="YlOrRd", vmin=0, vmax=sh["sp"].max(), edgecolor="#2C2C2A",
             markersize=40 + hot["sp"] * 12, linewidth=1, zorder=4)
    pos = {"科園國小": ((-16, -4), "right")}
    for _, r in hot.nlargest(4, "sp").iterrows():
        xy, ha = pos.get(r["name"], ((10, 8), "left"))
        ax.annotate(f'{SHELTER_EN.get(r["name"], r["name"])}  {r["sp"]:.0f}', (r.geometry.x, r.geometry.y),
                    xytext=xy, ha=ha, textcoords="offset points", fontsize=11, fontweight="bold")
    worst_pts.plot(ax=ax, color="#A32D2D", marker="X", markersize=120, zorder=5)
    if len(worst_pts):
        p = worst_pts.geometry.iloc[0]
        ax.annotate("Latest-arriving group", (p.x, p.y), xytext=(8, -14), textcoords="offset points",
                    fontsize=11, color="#A32D2D", fontweight="bold")
    ax.set_axis_off()
    ax.set_title("Shadow prices: person-minutes saved per extra bed (darker, larger = more useful)",
                 fontsize=13, loc="left")
    save(fig, "shadow_price_map_en.png")


if __name__ == "__main__":
    stranded()
    lead_time()
    rescue()
    histogram()
    shadow_map()
