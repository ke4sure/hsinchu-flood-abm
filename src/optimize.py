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
        t[g] = {j: model.dist[j][r.node] / speed / 60
                for j in model.dist if r.node in model.dist[j]}
    return t


def solve_assignment(model, w_elderly=1.0, time_limit=120, verbose=False):
    """解整數規劃，回傳 (每個 agent 分到的收容所 dict, 結果摘要 dict, groups 表)。"""
    groups = build_groups(model)
    t = travel_minutes(model, groups)
    C = model.capacity
    J = range(len(C))

    prob = pulp.LpProblem("shelter_assignment", pulp.LpMinimize)
    y = {(g, j): _int_var(prob, f"y_{g}_{j}") for g in t for j in t[g]}
    w = {g: (w_elderly if groups.at[g, "elderly"] else 1.0) for g in t}

    # 目標：加權步行時間總和（以 agent 為單位，乘 10 才是「人·分鐘」）
    prob += pulp.lpSum(w[g] * t[g][j] * y[g, j] for (g, j) in y)
    # 限制 1：每群人都要分派完
    for g in t:
        prob += pulp.lpSum(y[g, j] for j in t[g]) == int(groups.at[g, "n"]), f"assign_{g}"
    # 限制 2：收容所容量
    for j in J:
        terms = [y[g, j] for g in t if j in t[g]]
        if terms:
            prob += pulp.lpSum(terms) <= int(C[j]), f"cap_{j}"

    solver = _solver(time_limit, verbose)
    t0 = time.perf_counter()
    res = prob.solve(solver)
    solve_sec = time.perf_counter() - t0
    # PuLP 3 回傳狀態代碼（整數），PuLP 4 回傳一個結果物件
    status = pulp.LpStatus[res] if isinstance(res, int) else res.status.name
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
    }
    return assignment, info, groups


def _int_var(prob, name):
    """建立非負整數變數（PuLP 4 和 PuLP 3 的寫法不同）。"""
    if hasattr(prob, "add_variable"):                              # PuLP 4
        return prob.add_variable(name, lowBound=0, cat="Integer")
    return pulp.LpVariable(name, lowBound=0, cat="Integer")         # PuLP 3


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
