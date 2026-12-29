"""收容所分派最佳化（整數規劃）。

問題：事先決定每一群居民要去哪一個收容所，讓「所有人的步行時間總和」最小，
      而且每個收容所收的人不能超過容量。

  集合   g ∈ G  居民群組（同一個出發路口、同一個年齡組 = 一群）
         j ∈ J  收容所
  參數   n_g    群組 g 有幾個 agent（1 agent = 10 人）
         t_gj   群組 g 走到收容所 j 的時間（分鐘）= 路網最短通行成本 / 步行速度
         w_g    權重（65 歲以上可以加權，預設 1）
         C_j    收容所 j 的容量（以 agent 數計）
  變數   y_gj   群組 g 派幾個 agent 去收容所 j（非負整數）

  min   Σ_g Σ_j  w_g · t_gj · y_gj
  s.t.  Σ_j y_gj = n_g        每個人都要被分派到一個收容所
        Σ_g y_gj ≤ C_j        不能超過收容所容量
        y_gj ∈ Z+

這就是運輸問題（transportation problem），和最佳化課用 AMPL 寫的模型結構一樣。
走不到的組合（被封閉道路隔開）直接不建變數。
"""
import numpy as np
import pandas as pd
import time
import pulp   # pip install pulp highspy（PuLP 3 或 4 都可以）


def build_groups(model):
    """把 agent 依（出發路口、是否 65 歲以上）分群。一開始就受困的人不分派。"""
    rows = [{"agent_id": a.agent_id, "node": a.origin, "elderly": a.elderly}
            for a in model.residents if a.state != "stranded"]
    ag = pd.DataFrame(rows)
    groups = (ag.groupby(["node", "elderly"]).agg(n=("agent_id", "size"),
                                                 agent_ids=("agent_id", list)).reset_index())
    return groups


def travel_minutes(model, groups):
    """t[g][j]：群組 g 走到收容所 j 要幾分鐘（不含擁擠）。走不到就不放。"""
    p = model.p
    t = {}
    for g, r in groups.iterrows():
        speed = p["walk_speed_elderly"] if r.elderly else p["walk_speed_adult"]
        dist = getattr(model, "plan_dist", model.dist)    # 看預報時用安全路網的距離
        t[g] = {j: dist[j][r.node] / speed / 60
                for j in dist if r.node in dist[j]}
    return t


def solve_assignment(model, w_elderly=1.0, max_minutes=None, relax=False,
                     offset=None, time_limit=120, verbose=False):
    """解分派模型，回傳 (每個 agent 分到的收容所 dict, 結果摘要 dict, groups 表)。

    w_elderly   65 歲以上的權重（策略 E：大於 1 代表長者的每分鐘比較重要）
    max_minutes 不允許「offset + 步行時間」超過這個分鐘數的組合（策略 D 的第二階段用）
    offset      每群的時間位移（分鐘），策略 D 用「最晚出發時間」
    relax       True = 解線性鬆弛（變數可以是小數），用來讀影子價格。
                運輸問題的限制式矩陣是全單模（totally unimodular），
                所以鬆弛後的最佳解本來就是整數，目標值和整數規劃一樣。
    """
    groups = build_groups(model)
    t = travel_minutes(model, groups)
    if max_minutes is not None:
        off = offset or {}
        t = {g: {j: v for j, v in tg.items() if off.get(g, 0) + v <= max_minutes + 1e-9}
             for g, tg in t.items()}
    C = model.capacity
    J = range(len(C))

    prob = pulp.LpProblem("shelter_assignment", pulp.LpMinimize)
    y = {(g, j): _var(prob, f"y_{g}_{j}", relax) for g in t for j in t[g]}
    w = {g: (w_elderly if groups.at[g, "elderly"] else 1.0) for g in t}

    # 目標：加權步行時間總和（以 agent 為單位，乘 10 才是「人·分鐘」）
    prob += pulp.lpSum(w[g] * t[g][j] * y[g, j] for (g, j) in y)
    # 限制 1：每群人都要分派完
    for g in t:
        prob += pulp.lpSum(y[g, j] for j in t[g]) == int(groups.at[g, "n"]), f"assign_{g}"
    # 限制 2：收容所容量
    cap = {}
    for j in J:
        terms = [y[g, j] for g in t if j in t[g]]
        if terms:
            cap[j] = f"cap_{j}"
            prob += pulp.lpSum(terms) <= int(C[j]), cap[j]

    status, solve_sec = _solve(prob, time_limit, verbose)
    if status != "Optimal":
        raise RuntimeError(f"求解失敗：{status}")

    # 把群組的分派數量，展開成每個 agent 要去哪裡
    assignment = {}
    for g in t:
        ids = iter(sorted(groups.at[g, "agent_ids"]))
        for j in sorted(t[g], key=lambda j: t[g][j]):       # 近的先分
            k = int(round(y[g, j].value() or 0))
            for _ in range(k):
                assignment[next(ids)] = j

    info = {
        "status": status,
        "groups": len(t),
        "variables": len(y),
        "constraints": _n_constraints(prob),
        "objective_agent_min": pulp.value(prob.objective),
        "solve_sec": round(solve_sec, 2),
        "max_walk_min": max(t[g][j] for (g, j) in y if (y[g, j].value() or 0) > 0.5),
    }
    if relax:
        cons = _constraints(prob)
        # 容量限制的對偶值 ≤ 0：容量 +1 個 agent，目標值會減少 |pi|
        info["duals"] = {j: cons[name].pi for j, name in cap.items()}
    return assignment, info, groups


def latest_departure(model, groups):
    """每群「最晚可能出發」的時間（分鐘）：規劃者知道年齡，但不知道每個人確切幾點出發，
    所以保守地用出發延遲的上限（未滿 65 歲 30 分、65 歲以上 45 分）。"""
    adult, elderly = model.p["depart_adult"][1], model.p["depart_elderly"][1]
    return {g: (elderly if groups.at[g, "elderly"] else adult) for g in groups.index}


def solve_minimax(model, time_limit=120, verbose=False):
    """策略 D：讓「最後一個人抵達的時間」（疏散完成時間）越早越好。

    抵達時間 ≈ 最晚出發時間 + 步行時間。長者出發得晚，所以會被優先派到近的收容所。

    第一階段（瓶頸運輸問題）：找最小的 T，使得只用「抵達 ≤ T 分鐘」的組合也能分派所有人。
      用二分搜尋：每次只要檢查一個運輸問題有沒有可行解。
    第二階段：在抵達 ≤ T* 的組合裡，解原本的最小總步行時間模型（打破平手）。
    """
    groups = build_groups(model)
    t = travel_minutes(model, groups)
    off = latest_departure(model, groups)
    arr = {g: {j: off[g] + v for j, v in tg.items()} for g, tg in t.items()}
    n = {g: int(groups.at[g, "n"]) for g in t}
    cand = sorted({round(v, 3) for ag in arr.values() for v in ag.values()})
    # 每群至少要能到一間收容所，所以 T 不可能小於「每群最近那間的抵達時間」裡面最大的
    lo = cand.index(max(round(min(ag.values()), 3) for ag in arr.values()))
    hi = len(cand) - 1
    checks = 0
    while lo < hi:
        mid = (lo + hi) // 2
        checks += 1
        if _feasible(arr, n, model.capacity, cand[mid], time_limit):
            hi = mid
        else:
            lo = mid + 1
    T = cand[lo]
    assignment, info, groups = solve_assignment(model, max_minutes=T, offset=off,
                                                time_limit=time_limit, verbose=verbose)
    info["minimax_T"] = T
    info["feasibility_checks"] = checks
    return assignment, info, groups


def planned_clearance(model, assignment, groups):
    """用「最晚出發 + 步行」估計某個分派方案的疏散完成時間（分鐘），不含擁擠。"""
    t = travel_minutes(model, groups)
    off = latest_departure(model, groups)
    where = {}
    for g in groups.index:
        for aid in groups.at[g, "agent_ids"]:
            if aid in assignment:
                where.setdefault(g, set()).add(assignment[aid])
    return max(off[g] + t[g][j] for g, js in where.items() for j in js)


def shadow_prices(model, people_per_agent=10):
    """影子價格：每間收容所「多 1 個床位」能讓全體總步行時間減少幾分鐘。

    用線性鬆弛的對偶值計算。回傳依效益排序的表。
    注意：對偶值只在容量「小幅」變動時成立，加很多床位時效益會遞減，
    所以下面也用「真的加 50 床再解一次」來驗證。
    """
    _, info, _ = solve_assignment(model, relax=True)
    sh = model.shelters
    df = pd.DataFrame({
        "收容所": [sh.loc[j, "name"] for j in info["duals"]],
        "容量（人）": [int(model.capacity[j]) * people_per_agent for j in info["duals"]],
        # 對偶值單位是「agent·分鐘 / agent 容量」，剛好等於「人·分鐘 / 床位」
        "每多 1 床省下的總步行時間（人·分鐘）": [round(-pi, 2) for pi in info["duals"].values()],
    }, index=list(info["duals"]))
    df = df.sort_values("每多 1 床省下的總步行時間（人·分鐘）", ascending=False)
    return df, info["objective_agent_min"] * people_per_agent


def verify_shadow_price(model, sid, extra_beds=50, people_per_agent=10):
    """真的把收容所 sid 加 extra_beds 床，重解一次，看總時間實際少多少。"""
    _, base, _ = solve_assignment(model, relax=True)
    original = model.capacity
    model.capacity = original.copy()
    model.capacity[sid] += extra_beds // people_per_agent
    try:
        _, new, _ = solve_assignment(model, relax=True)
    finally:
        model.capacity = original
    saved = (base["objective_agent_min"] - new["objective_agent_min"]) * people_per_agent
    return saved / extra_beds      # 平均每床省下的人·分鐘


def _feasible(t, n, C, T, time_limit):
    """只用步行 ≤ T 分鐘的組合，能不能把所有人分派完？（解一個沒有目標的運輸問題）"""
    prob = pulp.LpProblem("check", pulp.LpMinimize)
    y = {(g, j): _var(prob, f"y_{g}_{j}", True) for g in t for j in t[g] if t[g][j] <= T + 1e-9}
    for g in t:
        terms = [y[g, j] for j in t[g] if (g, j) in y]
        if not terms:
            return False
        prob += pulp.lpSum(terms) == n[g]
    for j in range(len(C)):
        terms = [v for (g, jj), v in y.items() if jj == j]
        if terms:
            prob += pulp.lpSum(terms) <= int(C[j])
    prob += pulp.lpSum(y.values()) * 0
    status, _ = _solve(prob, time_limit, False)
    return status == "Optimal"


def _solve(prob, time_limit, verbose):
    t0 = time.perf_counter()
    res = prob.solve(_solver(time_limit, verbose))
    # PuLP 3 回傳狀態代碼（整數），PuLP 4 回傳一個結果物件
    status = pulp.LpStatus[res] if isinstance(res, int) else res.status.name
    return status, time.perf_counter() - t0


def _var(prob, name, relax=False):
    """建立非負變數：relax=True 是連續變數，否則是整數（PuLP 4 和 3 的寫法不同）。"""
    cat = "Continuous" if relax else "Integer"
    if hasattr(prob, "add_variable"):                              # PuLP 4
        return prob.add_variable(name, lowBound=0, cat=cat)
    return pulp.LpVariable(name, lowBound=0, cat=cat)               # PuLP 3


def _constraints(prob):
    c = prob.constraints
    c = c() if callable(c) else c
    return c if isinstance(c, dict) else {k.name: k for k in c}


def _n_constraints(prob):
    c = prob.constraints
    return len(c() if callable(c) else c)


def _solver(time_limit, verbose):
    """優先用 HiGHS（pip install highspy），沒有的話用 PuLP 內建的 CBC。"""
    avail = pulp.listSolvers(onlyAvailable=True)
    if "HiGHS" in avail:
        return pulp.HiGHS(msg=verbose, timeLimit=time_limit)
    if "PULP_CBC_CMD" in avail:
        return pulp.PULP_CBC_CMD(msg=verbose, timeLimit=time_limit)
    raise RuntimeError("找不到求解器，請在命令提示字元執行：pip install highspy")


def nearest_assignment(model):
    """對照組：每個人都分到最近的收容所（不管容量），用來算「如果沒有容量限制」的下限。"""
    out = {}
    for a in model.residents:
        if a.state == "stranded":
            continue
        best = min((model.dist[j][a.origin], j) for j in model.dist if a.origin in model.dist[j])
        out[a.agent_id] = best[1]
    return out
