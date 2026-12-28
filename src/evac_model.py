"""淹水疏散 agent-based model（Mesa 3）。

基準情境（baseline）：每個居民各自走到「離自己最近」的可用收容所，
到了才知道有沒有滿；滿了就改去下一個最近的。
預約情境（reserve=True）：居民出發時用 App 預約「最近、還有名額」的收容所，
名額把「已抵達 + 正在路上」的人都算進去，所以不會被拒絕；但先出發的人先選，沒有統籌。
最佳化情境：傳入 assignment（agent_id -> 收容所編號），居民先去被分派的收容所；
萬一那裡滿了，才退回基準規則找最近的。

主要假設（都寫成參數，之後做敏感度分析）：
  - 居民步行疏散，在道路網上移動，不受單行道限制
  - 步行速度：一般 1.2 m/s，65 歲以上 0.8 m/s
  - 淹水 0.3-0.5 m 的路段速度打 5 折；>= 0.5 m 的路段封閉不能走
  - 擁擠：路段上人越多越慢（行人密度到 5.4 人/平方公尺時幾乎走不動）
  - 出發時間：一般居民在通知後 0-30 分鐘內出發，65 歲以上 10-45 分鐘
  - 1 個 agent 代表 10 個人
"""
import networkx as nx
import numpy as np
import pandas as pd
import mesa

DEFAULTS = dict(
    walk_speed_adult=1.2,      # m/s
    walk_speed_elderly=0.8,    # m/s
    slow_factor=0.5,           # 淹水 0.3-0.5 m 路段的速度倍數
    people_per_agent=10,
    walk_width_m=4.0,          # 一條路上行人可用的寬度
    jam_density=5.4,           # 人/平方公尺，到這個密度幾乎走不動
    min_speed_factor=0.05,
    depart_adult=(0, 30),      # 分鐘，均勻分布
    depart_elderly=(10, 45),
    dt=10,                     # 每一步代表幾秒
    max_hours=6,
)


def build_walk_network(roads, slow_factor=0.5):
    """用道路圖層建步行網路：封閉路段拿掉，降速路段的通行成本變高。"""
    G = nx.Graph()
    for r in roads.itertuples():
        if r.status == "封閉":
            continue
        factor = slow_factor if r.status == "降速" else 1.0
        cost = r.length / factor
        if G.has_edge(r.u, r.v) and G[r.u][r.v]["cost"] <= cost:
            continue
        G.add_edge(int(r.u), int(r.v), length=float(r.length), factor=factor, cost=cost,
                   geom=r.geometry, gu=int(r.u))
    return G


class Resident(mesa.Agent):
    """一個 agent = 一群一起疏散的居民（預設 10 人）。"""

    def __init__(self, model, agent_id, origin, elderly, depart_s):
        super().__init__(model)
        self.agent_id = agent_id
        self.origin = origin
        self.node = origin
        self.elderly = elderly
        self.depart_s = depart_s
        p = model.p
        self.base_speed = p["walk_speed_elderly"] if elderly else p["walk_speed_adult"]
        self.state = "waiting"          # waiting / moving / arrived / stranded
        self.path, self.i, self.pos_m = [], 0, 0.0
        self.target = None
        self.tried = set()
        self.reroutes = 0
        self.walked_m = 0.0
        self.arrive_s = None
        self.assigned = model.assignment.get(agent_id)   # 最佳化分派的收容所（沒有就是 None）

    # ---------- 決策 ----------
    def choose_shelter(self):
        sid = self.assigned
        m = self.model
        if m.reserve:
            sid = m.nearest_open_shelter(self.node, exclude=self.tried, count=m.reserved)
            if sid is not None:
                m.reserved[sid] += 1
        elif sid is None or sid in self.tried or self.node not in m.dist[sid]:
            sid = m.nearest_open_shelter(self.node, exclude=self.tried)
        if sid is None:
            self.state = "stranded"
            return
        self.target = sid
        self.path = list(reversed(self.model.paths[sid][self.node]))   # 目前位置 -> 收容所
        self.i, self.pos_m = 0, 0.0
        if len(self.path) == 1:
            self.reach_shelter()
        else:
            self.model.enter_edge(self.path[0], self.path[1])

    def reach_shelter(self):
        m = self.model
        if m.has_room(self.target):
            m.admit(self.target)
            self.state = "arrived"
            self.arrive_s = m.time_s
        else:
            self.tried.add(self.target)
            self.reroutes += 1
            self.choose_shelter()

    # ---------- 每一步 ----------
    def step(self):
        m = self.model
        if self.state == "waiting":
            if m.time_s >= self.depart_s:
                self.state = "moving"
                self.choose_shelter()
            return
        if self.state != "moving":
            return

        t_left = m.p["dt"]
        while t_left > 0 and self.state == "moving":
            a, b = self.path[self.i], self.path[self.i + 1]
            e = m.G[a][b]
            v = self.base_speed * e["factor"] * m.congestion_factor(a, b)
            remain = e["length"] - self.pos_m
            if v * t_left < remain:
                self.pos_m += v * t_left
                self.walked_m += v * t_left
                t_left = 0
            else:
                t_left -= remain / v
                self.walked_m += remain
                m.leave_edge(a, b)
                self.i += 1
                self.pos_m = 0.0
                self.node = b
                if self.i == len(self.path) - 1:
                    self.reach_shelter()
                else:
                    m.enter_edge(self.path[self.i], self.path[self.i + 1])


class EvacModel(mesa.Model):
    def __init__(self, roads, shelters, agents, seed=42, trace=False, assignment=None, reserve=False, **params):
        try:
            super().__init__(rng=seed)
        except TypeError:
            super().__init__(seed=seed)
        self.p = {**DEFAULTS, **params}
        self.np_rng = np.random.default_rng(seed)
        self.time_s = 0
        self.assignment = dict(assignment or {})
        self.reserve = reserve

        # 路網與每個收容所的最短路徑（以通行成本計）
        self.G = build_walk_network(roads, self.p["slow_factor"])
        sh = shelters[shelters["usable"] & shelters["node"].isin(self.G.nodes)].reset_index(drop=True)
        self.shelters = sh
        self.capacity = (sh["capacity"] // self.p["people_per_agent"]).astype(int).to_numpy()  # 以 agent 數計
        self.occupied = np.zeros(len(sh), dtype=int)
        self.reserved = np.zeros(len(sh), dtype=int)     # 預約情境用：已預約名額
        self.dist, self.paths = {}, {}
        for sid, node in enumerate(sh["node"].astype(int)):
            self.dist[sid], self.paths[sid] = nx.single_source_dijkstra(self.G, node, weight="cost")

        # 路段上的人數（擁擠用）
        self.on_edge = {}
        self.edge_peak = {}

        # 建立居民
        self.residents = []
        self.home_xy = np.column_stack([agents.geometry.x, agents.geometry.y])
        lo_a, hi_a = self.p["depart_adult"]
        lo_e, hi_e = self.p["depart_elderly"]
        for r in agents.itertuples():
            lo, hi = (lo_e, hi_e) if r.elderly else (lo_a, hi_a)
            depart = self.np_rng.uniform(lo, hi) * 60
            origin = int(r.node)
            res = Resident(self, int(r.agent_id), origin, bool(r.elderly), depart)
            self.residents.append(res)
            if origin not in self.G or all(origin not in d for d in self.dist.values()):
                res.state = "stranded"   # 出發點被淹水封閉的路包圍，走不出去

        self.datacollector = mesa.DataCollector(model_reporters={
            "time_min": lambda m: m.time_s / 60,
            "arrived": lambda m: m.count("arrived"),
            "moving": lambda m: m.count("moving"),
            "waiting": lambda m: m.count("waiting"),
            "stranded": lambda m: m.count("stranded"),
            "arrived_elderly": lambda m: sum(1 for a in m.agents if a.state == "arrived" and a.elderly),
        })
        self.datacollector.collect(self)

        # 軌跡紀錄（做動畫用）：每一步每個人的位置、狀態，以及各收容所的人數
        self.trace = trace
        self.trace_t, self.trace_xy, self.trace_state, self.trace_occ = [], [], [], []
        if trace:
            self.record()

    # ---------- 工具 ----------
    def count(self, state):
        return sum(1 for a in self.agents if a.state == state)

    def nearest_open_shelter(self, node, exclude=(), count=None):
        """離 node 最近、而且目前還有空位的收容所。
        count：用哪個數字判斷滿了沒（預設是已抵達人數；預約情境傳入已預約人數）。
        距離一樣時（例如兩間學校相鄰、對應到同一個路口），選剩餘空位比較多的那間。"""
        count = self.occupied if count is None else count
        best, best_key = None, None
        for sid, d in self.dist.items():
            if sid in exclude or count[sid] >= self.capacity[sid]:
                continue
            dd = d.get(node)
            if dd is None:
                continue
            key = (round(dd, 1), -(self.capacity[sid] - count[sid]))
            if best_key is None or key < best_key:
                best, best_key = sid, key
        return best

    def has_room(self, sid):
        return self.occupied[sid] < self.capacity[sid]

    def admit(self, sid):
        self.occupied[sid] += 1

    def _key(self, a, b):
        return (a, b) if a < b else (b, a)

    def enter_edge(self, a, b):
        k = self._key(a, b)
        n = self.on_edge.get(k, 0) + 1
        self.on_edge[k] = n
        if n > self.edge_peak.get(k, 0):
            self.edge_peak[k] = n

    def leave_edge(self, a, b):
        k = self._key(a, b)
        self.on_edge[k] -= 1

    def congestion_factor(self, a, b):
        p = self.p
        n_people = self.on_edge.get(self._key(a, b), 0) * p["people_per_agent"]
        density = n_people / (self.G[a][b]["length"] * p["walk_width_m"])
        return max(p["min_speed_factor"], 1 - density / p["jam_density"])

    # ---------- 執行 ----------
    STATE_CODE = {"waiting": 0, "moving": 1, "arrived": 2, "stranded": 3}

    def record(self):
        """記錄目前每個人的位置（moving 的人用路段幾何內插）。"""
        import shapely
        xy = self.home_xy.copy()
        state = np.array([self.STATE_CODE[a.state] for a in self.residents], dtype=np.int8)
        idx, geoms, dists = [], [], []
        for k, a in enumerate(self.residents):
            if a.state == "moving":
                u, v = a.path[a.i], a.path[a.i + 1]
                e = self.G[u][v]
                frac = min(a.pos_m / e["length"], 1.0) if e["length"] > 0 else 0.0
                L = e["geom"].length
                idx.append(k)
                geoms.append(e["geom"])
                dists.append(frac * L if u == e["gu"] else (1 - frac) * L)
            elif a.state == "arrived":
                xy[k] = np.nan
        if idx:
            pts = shapely.line_interpolate_point(np.array(geoms, dtype=object), np.array(dists))
            xy[idx, 0] = shapely.get_x(pts)
            xy[idx, 1] = shapely.get_y(pts)
        self.trace_t.append(self.time_s)
        self.trace_xy.append(xy.astype(np.float32))
        self.trace_state.append(state)
        self.trace_occ.append(self.occupied.copy())

    def step(self):
        self.agents.shuffle_do("step")
        self.time_s += self.p["dt"]
        if self.time_s % 60 == 0:
            self.datacollector.collect(self)
        if self.trace:
            self.record()

    def done(self):
        return self.count("waiting") == 0 and self.count("moving") == 0

    def save_trace(self, path):
        """把軌跡存成 .npz，給 make_video.py 畫動畫。"""
        np.savez_compressed(
            path, t=np.array(self.trace_t), xy=np.stack(self.trace_xy), state=np.stack(self.trace_state),
            occ=np.stack(self.trace_occ), capacity=self.capacity,
            elderly=np.array([a.elderly for a in self.residents]),
            shelter_xy=np.column_stack([self.shelters.geometry.x, self.shelters.geometry.y]),
            shelter_name=self.shelters["name"].to_numpy(), people_per_agent=self.p["people_per_agent"],
        )

    def run(self):
        while not self.done() and self.time_s < self.p["max_hours"] * 3600:
            self.step()
        self.datacollector.collect(self)

    # ---------- 結果 ----------
    def agent_table(self):
        return pd.DataFrame([{
            "agent_id": a.agent_id, "elderly": a.elderly, "state": a.state,
            "depart_min": a.depart_s / 60,
            "arrive_min": None if a.arrive_s is None else a.arrive_s / 60,
            "travel_min": None if a.arrive_s is None else (a.arrive_s - a.depart_s) / 60,
            "walked_km": a.walked_m / 1000, "reroutes": a.reroutes,
            "assigned": None if a.assigned is None else self.shelters.loc[a.assigned, "name"],
            "shelter": None if a.state != "arrived" else self.shelters.loc[a.target, "name"],
        } for a in self.agents])

    def shelter_table(self):
        """各收容所結果。模型以 agent（10 人）為單位收人，所以有效容量是 capacity 無條件捨去到 10 的倍數。"""
        ppa = self.p["people_per_agent"]
        t = self.shelters[["name", "district", "capacity"]].copy()
        t["model_capacity"] = self.capacity * ppa
        t["arrived_people"] = self.occupied * ppa
        t["spare"] = t["model_capacity"] - t["arrived_people"]
        t["fill_rate"] = (t["arrived_people"] / t["model_capacity"]).round(3)
        t["full"] = self.occupied >= self.capacity
        return t.sort_values("fill_rate", ascending=False)
