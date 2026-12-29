"""救援船調度（疏散結束後，還留在積水住家裡的人）。

問題：有 B 艘救援橡皮艇，要把困在水深 ≥ 0.5 m 住家裡的人接到沒淹水的路邊（再由車子載去收容所）。
      船要先用卡車載到某個地點下水，接完一個地點再上卡車移到下一個地點。
      怎麼安排每艘船「什麼時候在哪裡」，讓大家等待的時間最短，而且最危險的人先被接走？

做法：時間展開網路（time-expanded network）上的整數規劃。
  - 時間切成 Δ 分鐘一格；地點 j 是需要救援的住家群（把附近的人聚成一群）
  - 船在每一格要嘛「在 j 工作」，要嘛「在路上（從 j 移到 k，要 τ_jk 格）」
  - 一艘船在 j 工作一格可以接走 ρ_j 人（依來回距離、每趟可載人數計算）
  - 目標：所有人「還沒被接走的人·時間」加權總和最小；優先救援對象（無法垂直避難）權重較高

  變數  w[j,t] ∈ Z+   第 t 格在地點 j 工作的船數
        x[j,k,t] ∈ Z+ 第 t 格從 j 出發往 k 的船數（τ_jk 格後抵達）
        d[j] ∈ Z+     一開始派到 j 的船數（出動準備 τ0 格後抵達）
        r[j,t], u[j,t] ≥ 0  第 t 格結束時 j 還沒被接走的人數 / 其中優先救援對象人數
  min   Σ_j Σ_t ( r[j,t] + (W − 1)·u[j,t] ) · Δ
  s.t.  Σ_j d[j] = B
        在 j 的船（上一格在工作的 + 剛抵達的）= 這一格工作的 + 這一格出發的        （船的流量守恆）
        r[j,t] ≥ n_j − ρ_j Σ_{s≤t} w[j,s]；u[j,t] ≥ n^u_j − ρ_j Σ_{s≤t} w[j,s]       （先接優先對象）

對照組：
  - 直覺做法：每艘船空下來就去「還剩最多人」的地點
  - 派遣規則：船空下來就去「單位時間救援價值最高」的地點（考慮優先對象和移動時間）
  - 線性鬆弛下界：允許「半艘船」，算出不可能再更好的等待時間，用來衡量其他方法離最佳多遠
"""
import math

import networkx as nx
import numpy as np
import pandas as pd
import pulp
from scipy.spatial import cKDTree

from rain import RAIN_MM

DEFAULTS = dict(
    period_min=10,          # 一格幾分鐘
    boat_capacity=6,        # 每趟載幾人（橡皮艇，扣掉 2 名救難人員）
    boat_kmh=4.0,           # 在淹水街道中的船速（km/h，有障礙物、要慢慢開）
    water_detour=1.4,       # 水路繞行係數（直線距離 × 1.4）
    load_min=6,             # 每趟上下船時間（分鐘）
    truck_kmh=20.0,         # 卡車在沒淹水道路上的速度（km/h，災時路況差）
    move_overhead_min=15,   # 換地點時，船上下卡車的時間（分鐘）
    deploy_min=30,          # 一開始從消防分隊出動、到第一個地點的時間（分鐘）
    urgent_weight=5,        # 優先救援對象的等待時間權重
    cluster_m=200,          # 把多遠以內的住家聚成同一個救援地點
)


def rescue_jobs(homes, flood, cluster_m=200, min_class=2, single_story_share=0.0, people_per_agent=10):
    """把留在家裡的人整理成「救援地點」。

    homes：留在家裡的 agent（要有 elderly 欄位，座標 TWD97）
    只有家裡水深 ≥ 0.5 m（Class ≥ 2）的人需要坐船；其他人只是路斷了，家裡沒淹水，
    等水退或送物資就好。
    優先救援對象 = 65 歲以上（可能爬不上樓）＋ 住單層建物、沒辦法垂直避難的人。
    single_story_share 可以是一個數字，或是每個 agent 一個值（例如從建物樓層資料算出來）。
    """
    h = homes.copy()
    cls = h.sjoin(flood[["Class", "geometry"]], how="left", predicate="within").groupby(level=0)["Class"].max()
    h["flood_class"] = cls.reindex(h.index).fillna(0).astype(int)
    h["single_story"] = single_story_share
    need = h[h["flood_class"] >= min_class].copy()
    # 優先對象的期望人數：長者全部算；非長者乘上單層建物比例
    need["urgent"] = np.where(need["elderly"], 1.0, need["single_story"])
    need["cell"] = list(zip((need.geometry.x // cluster_m).astype(int), (need.geometry.y // cluster_m).astype(int)))
    jobs = need.groupby("cell").agg(people=("elderly", "size"), urgent=("urgent", "sum"),
                                    elderly=("elderly", "sum"),
                                    x=("geometry", lambda g: g.x.mean()), y=("geometry", lambda g: g.y.mean()),
                                    max_class=("flood_class", "max")).reset_index(drop=True)
    for c in ("people", "urgent", "elderly"):
        jobs[c] = jobs[c] * people_per_agent
    return jobs, h


def network_times(jobs, roads, p):
    """每個救援地點的下水點（最近的、這場雨都不會淹的路口），以及船在水裡來回一趟要多久、
    卡車在不同下水點之間移動要多久。"""
    from evac_model import rain_thresholds
    _, r_close = rain_thresholds(roads)
    safe = roads[(r_close > RAIN_MM) | roads["elevated"]]
    G = nx.Graph()
    xy = {}
    for r in safe.itertuples():
        G.add_edge(int(r.u), int(r.v), length=float(r.length))
        c = r.geometry.coords
        xy[int(r.u)], xy[int(r.v)] = c[0], c[-1]
    nodes = list(xy)
    tree = cKDTree(np.array([xy[n] for n in nodes]))
    dist, idx = tree.query(jobs[["x", "y"]].to_numpy())
    jobs = jobs.copy()
    jobs["launch_node"] = [nodes[i] for i in idx]
    jobs["water_m"] = dist * p["water_detour"]
    trip_min = 2 * jobs["water_m"] / (p["boat_kmh"] * 1000 / 60) + p["load_min"]
    jobs["trip_min"] = trip_min
    jobs["rate_per_period"] = p["boat_capacity"] * p["period_min"] / trip_min     # 一艘船一格接幾人

    J = len(jobs)
    move = np.zeros((J, J))
    pts = jobs[["x", "y"]].to_numpy()
    for a in range(J):
        d = nx.single_source_dijkstra_path_length(G, jobs.at[a, "launch_node"], weight="length")
        for b in range(J):
            if a != b:
                truck = d.get(jobs.at[b, "launch_node"], np.inf) / (p["truck_kmh"] * 1000 / 60) + p["move_overhead_min"]
                # 卡車到不了（中間的路都淹了）就直接開船過去
                boat = np.hypot(*(pts[a] - pts[b])) * p["water_detour"] / (p["boat_kmh"] * 1000 / 60)
                move[a, b] = min(truck, boat)
    return jobs, move


def solve_schedule(jobs, move, boats, p, horizon_h=None, time_limit=120, relax=False):
    """時間展開網路整數規劃。回傳每格每個地點的工作船數、剩餘人數，以及摘要。
    relax=True 解線性鬆弛（船數可以是小數），得到「不可能更好」的下界，用來評估其他方法離最佳有多遠。"""
    J = len(jobs)
    D = p["period_min"]
    tau = np.ceil(move / D).astype(int)
    tau0 = math.ceil(p["deploy_min"] / D)
    n = jobs["people"].to_numpy(float)
    nu = jobs["urgent"].to_numpy(float)
    rho = jobs["rate_per_period"].to_numpy(float)
    if horizon_h is None:     # 用派遣規則的完成時間當上限，再加一點餘裕
        g = priority_schedule(jobs, move, boats, p)
        horizon_h = g["all_done_min"] / 60 * 1.3 + 0.5
    T = int(math.ceil(horizon_h * 60 / D))

    prob = pulp.LpProblem("rescue", pulp.LpMinimize)
    V = lambda name, cat="Integer": _var(prob, name, "Continuous" if relax else cat)
    # w 由整數的 d、x 經流量守恆決定，本來就會是整數，所以宣告成連續變數，讓求解器少分支
    w = {(j, t): V(f"w_{j}_{t}", "Continuous") for j in range(J) for t in range(T)}
    x = {(j, k, t): V(f"x_{j}_{k}_{t}") for j in range(J) for k in range(J)
         if j != k and np.isfinite(move[j, k]) for t in range(T - tau[j, k])}
    d = {j: V(f"d_{j}") for j in range(J)}
    r = {(j, t): V(f"r_{j}_{t}", "Continuous") for j in range(J) for t in range(T)}
    u = {(j, t): V(f"u_{j}_{t}", "Continuous") for j in range(J) for t in range(T)}

    W = p["urgent_weight"]
    # 目標：加權等待；時間範圍結束時還沒接走的人，額外罰「再等 12 小時」，避免模型把人留到最後
    prob += (pulp.lpSum((r[j, t] + (W - 1) * u[j, t]) * D for j in range(J) for t in range(T))
             + pulp.lpSum(r[j, T - 1] * 720 * W for j in range(J)))
    prob += pulp.lpSum(d.values()) == boats
    for j in range(J):
        for t in range(T):
            arrive = [x[k, j, t - tau[k, j]] for k in range(J)
                      if k != j and (k, j, t - tau[k, j]) in x]
            if t == tau0:
                arrive.append(d[j])
            prev = [w[j, t - 1]] if t > 0 else []
            leave = [x[j, k, t] for k in range(J) if (j, k, t) in x]
            prob += pulp.lpSum(prev + arrive) == w[j, t] + pulp.lpSum(leave)
            done = rho[j] * pulp.lpSum(w[j, s] for s in range(t + 1))
            prob += r[j, t] >= n[j] - done
            prob += u[j, t] >= nu[j] - done
            prob += r[j, t] >= 0
            prob += u[j, t] >= 0
    for j in range(J):
        for t in range(tau0):
            prob += w[j, t] == 0

    import time as _time
    t0 = _time.perf_counter()
    res = prob.solve(pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=0.01))
    sec = _time.perf_counter() - t0
    status = pulp.LpStatus[res] if isinstance(res, int) else res.status.name
    W_ = np.array([[w[j, t].value() or 0 for t in range(T)] for j in range(J)])
    if relax:
        out = summarize(jobs, W_, p, status=status, solve_sec=sec)
        out["weighted_wait"] = pulp.value(prob.objective)     # 下界
        return out
    return summarize(jobs, W_.round().astype(int), p, status=status, solve_sec=sec)


def greedy_schedule(jobs, move, boats, p, horizon_h=72):
    """對照組：船空下來就去「還剩最多人」的地點（移動中的船已經要去的地點，先扣掉它的人數）。"""
    J = len(jobs)
    D = p["period_min"]
    tau = np.ceil(move / D).astype(int)
    tau0 = math.ceil(p["deploy_min"] / D)
    T = int(horizon_h * 60 / D)
    rem = jobs["people"].to_numpy(float).copy()
    rho = jobs["rate_per_period"].to_numpy(float)
    W_ = np.zeros((J, T), dtype=int)
    # 每艘船：(地點, 可以開始工作的時間)
    fleet = []
    for b in range(boats):
        pledged = np.zeros(J)
        for (jj, _) in fleet:
            pledged[jj] += 1
        j = int(np.argmax(rem / (1 + pledged)))
        fleet.append((j, tau0))
    for t in range(T):
        working = np.zeros(J, dtype=int)
        for b, (j, ready) in enumerate(fleet):
            if t >= ready and rem[j] > 1e-9:
                working[j] += 1
        for j in range(J):
            take = min(rem[j], working[j] * rho[j])
            rem[j] -= take
        W_[:, t] = working
        for b, (j, ready) in enumerate(fleet):
            if t >= ready and rem[j] <= 1e-9 and rem.sum() > 1e-9:
                pledged = np.zeros(J)
                for bb, (jj, _) in enumerate(fleet):
                    if bb != b:
                        pledged[jj] += 1
                k = int(np.argmax(rem / (1 + pledged)))
                fleet[b] = (k, t + 1 + tau[j, k])
        if rem.sum() <= 1e-9:
            break
    return summarize(jobs, W_, p, status="heuristic")


def priority_schedule(jobs, move, boats, p, horizon_h=72):
    """派遣規則（不用解數學模型，現場也算得出來）：船空下來就去「單位時間救援價值最高」的地點。
    價值 = 一格能接走的人數 × 這些人的權重（還有優先對象就用高權重），
    再扣掉移動時間的損失；同一個地點已經有其他船在做，就把剩餘人數平分來看。"""
    J = len(jobs)
    D = p["period_min"]
    W = p["urgent_weight"]
    tau = np.ceil(move / D).astype(int)
    tau0 = math.ceil(p["deploy_min"] / D)
    T = int(horizon_h * 60 / D)
    rem = jobs["people"].to_numpy(float).copy()
    rem_u = jobs["urgent"].to_numpy(float).copy()
    rho = jobs["rate_per_period"].to_numpy(float)
    W_ = np.zeros((J, T), dtype=int)

    def pick(j_from, others, t):
        pledged = np.bincount([o for o in others], minlength=J).astype(float)
        best, best_score = None, -1
        for k in range(J):
            if rem[k] <= 1e-9:
                continue
            share = rem[k] / (1 + pledged[k])              # 這艘船大概分得到的人數
            weight = W if rem_u[k] > 1e-9 else 1.0
            work = share / rho[k]                          # 要做幾格
            travel = tau0 if j_from is None else tau[j_from, k]
            score = rho[k] * weight * work / (work + travel)
            if score > best_score:
                best, best_score = k, score
        return best

    fleet = []
    for b in range(boats):
        k = pick(None, [f[0] for f in fleet], 0)
        fleet.append((k if k is not None else 0, tau0))
    for t in range(T):
        working = np.zeros(J, dtype=int)
        for (j, ready) in fleet:
            if t >= ready and rem[j] > 1e-9:
                working[j] += 1
        take = np.minimum(rem, working * rho)
        rem -= take
        rem_u = np.maximum(rem_u - take, 0)
        W_[:, t] = working
        if rem.sum() <= 1e-9:
            break
        for b, (j, ready) in enumerate(fleet):
            if t >= ready and rem[j] <= 1e-9:
                k = pick(j, [f[0] for bb, f in enumerate(fleet) if bb != b and rem[f[0]] > 1e-9], t)
                if k is not None:
                    fleet[b] = (k, t + 1 + tau[j, k])
    return summarize(jobs, W_, p, status="priority rule")


def summarize(jobs, W_, p, status="", solve_sec=None):
    """依工作排程算出每個地點每格剩多少人（優先對象先接），以及關鍵指標。"""
    D = p["period_min"]
    n = jobs["people"].to_numpy(float)
    nu = jobs["urgent"].to_numpy(float)
    rho = jobs["rate_per_period"].to_numpy(float)
    done = np.cumsum(W_ * rho[:, None], axis=1)
    rem = np.clip(n[:, None] - done, 0, None)
    rem_u = np.clip(nu[:, None] - done, 0, None)
    t_end = (np.arange(W_.shape[1]) + 1) * D
    def finish(R):
        left = R.sum(axis=0)
        k = np.flatnonzero(left <= 1e-6)
        return t_end[k[0]] if len(k) else np.nan
    wait = (rem.sum(axis=0) * D).sum()
    wait_u = (rem_u.sum(axis=0) * D).sum()
    weighted = wait + (p["urgent_weight"] - 1) * wait_u
    return dict(status=status, solve_sec=solve_sec, schedule=W_, remaining=rem, remaining_urgent=rem_u,
                all_done_min=finish(rem), urgent_done_min=finish(rem_u),
                avg_wait_min=wait / n.sum(), avg_wait_urgent_min=wait_u / max(nu.sum(), 1e-9),
                weighted_wait=weighted)


def _var(prob, name, cat):
    if hasattr(prob, "add_variable"):
        return prob.add_variable(name, lowBound=0, cat=cat)
    return pulp.LpVariable(name, lowBound=0, cat=cat)


def best_schedule(jobs, move, boats, p, time_limit=60):
    """實務上的做法：先用派遣規則排一次，再用整數規劃在限定時間內找更好的排程，取比較好的那個。
    另外解線性鬆弛當下界，算出離「理論上不可能更好」還差多少（gap）。"""
    rule = priority_schedule(jobs, move, boats, p)
    mip = solve_schedule(jobs, move, boats, p, time_limit=time_limit)
    lb = solve_schedule(jobs, move, boats, p, relax=True, time_limit=time_limit)
    ok = np.isfinite(mip["all_done_min"]) and mip["weighted_wait"] < rule["weighted_wait"]
    best = dict(mip if ok else rule)
    best["method"] = "整數規劃" if ok else "派遣規則（整數規劃在時限內沒找到更好的解）"
    best["lower_bound"] = lb["weighted_wait"]
    best["gap"] = best["weighted_wait"] / lb["weighted_wait"] - 1
    best["rule"] = rule
    return best
