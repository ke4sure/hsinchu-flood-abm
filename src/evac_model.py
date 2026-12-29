"""淹水疏散 agent-based model（Mesa 3）。

基準情境（baseline）：每個居民各自走到「離自己最近」的可用收容所，
到了才知道有沒有滿；滿了就改去下一個最近的。
預約情境（reserve=True）：居民出發時用 App 預約「最近、還有名額」的收容所，
名額把「已抵達 + 正在路上」的人都算進去，所以不會被拒絕；但先出發的人先選，沒有統籌。
最佳化情境：傳入 assignment（agent_id -> 收容所編號），居民先去被分派的收容所；
萬一那裡滿了，才退回基準規則找最近的。

動態淹水（dynamic=True）：水不是一開始就淹到最深，而是跟著累積雨量慢慢漲。
  - 每條路用 24 小時 200 / 350 / 500 mm 三張淹水潛勢圖的水深，依累積雨量線性內插，
    算出「累積雨量到多少 mm 時這條路水深達 0.3 m（降速）、0.5 m（封閉）」
  - 疏散中途路段封閉：正在那條路上的人「途中受困」；還沒出發、家裡四周都封閉的人「家中受困」
  - 路線被切斷的人走到下一個路口時重新規劃
  - notice_lead_h：比現行門檻（時雨量 40 mm/h）提早幾小時發布疏散通知
  - shelter_in_place=True：出發前先看預報，估計路線能不能在淹水封閉前走完；
    哪個收容所都走不完的人留在家裡（垂直避難，等救援），不冒險出門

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
    flood_update_s=60,         # 動態淹水：每隔幾秒更新一次路況
    rain_no_pond_mm=100,       # 動態淹水假設：累積雨量 100 mm 以前地面不積水（排水系統還吃得下）
    safety_margin_min=10,      # 「走不完就留在家」的安全緩衝：路線要在封閉前至少 10 分鐘走完
)

# 淹水潛勢圖 Class 對應的代表水深（公尺），取各級距的中間值
CLASS_DEPTH = {0: 0.0, 1: 0.4, 2: 0.75, 3: 1.5, 4: 2.5, 5: 3.5}


def rain_thresholds(roads, no_pond_mm=100, scenarios=(200, 350, 500)):
    """每條路段「累積雨量到幾 mm 時水深達 0.3 m / 0.5 m」。

    roads 要有 class_200、class_350、class_500 欄位（三個情境的淹水 Class）。
    水深對累積雨量做分段線性內插：(no_pond_mm, 0)、(200, d200)、(350, d350)、(500, d500)。
    回傳 (r_slow, r_close)，永遠不會到的是 inf。高架道路永遠不淹。
    """
    xs = np.array([no_pond_mm, *scenarios], dtype=float)
    depth = np.column_stack([np.zeros(len(roads))] +
                            [roads[f"class_{mm}"].map(CLASS_DEPTH).to_numpy() for mm in scenarios])
    depth = np.maximum.accumulate(depth, axis=1)

    def first_cross(level):
        out = np.full(len(roads), np.inf)
        for k in range(1, len(xs)):
            d0, d1 = depth[:, k - 1], depth[:, k]
            hit = np.isinf(out) & (d0 < level) & (d1 >= level)
            out[hit] = xs[k - 1] + (level - d0[hit]) / (d1[hit] - d0[hit]) * (xs[k] - xs[k - 1])
        return out

    elevated = roads["elevated"].to_numpy().astype(bool)
    r_slow, r_close = first_cross(0.3), first_cross(0.5)
    r_slow[elevated] = np.inf
    r_close[elevated] = np.inf
    return r_slow, r_close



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


def build_full_network(roads, no_pond_mm=100):
    """動態淹水用：所有路段都放進來，每段記下「幾 mm 降速、幾 mm 封閉」。
    兩個路口之間有好幾條路時，留最晚封閉的那條（一樣就留比較短的）。"""
    r_slow, r_close = rain_thresholds(roads, no_pond_mm)
    G = nx.Graph()
    for r, rs, rc in zip(roads.itertuples(), r_slow, r_close):
        u, v = int(r.u), int(r.v)
        if G.has_edge(u, v):
            d = G[u][v]
            if (d["r_close"], -d["length"]) >= (rc, -r.length):
                continue
        G.add_edge(u, v, length=float(r.length), r_slow=float(rs), r_close=float(rc), geom=r.geometry, gu=u)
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
        self.reroutes_flood = 0
        self.walked_m = 0.0
        self.arrive_s = None
        self.assigned = model.assignment.get(agent_id)   # 最佳化分派的收容所（沒有就是 None）
        self.strand_reason = None       # "home"（家中受困）/ "route"（途中受困）
        self.stuck_xy = None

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
            self.strand("home" if self.walked_m == 0 else "route")
            return
        orig = sid
        path = self.model.route(sid, self.node)   # 目前位置 -> 收容所
        if m.shelter_in_place and self.walked_m == 0 and not m.completable(path, self.base_speed):
            sid, path = m.first_completable(self.node, self.base_speed, exclude=self.tried)
            if m.reserve:                          # 預約情境：先把原本預約的名額還回去
                m.reserved[orig] -= 1
                if sid is not None:
                    m.reserved[sid] += 1
            if sid is None:                        # 哪裡都走不到 → 留在家垂直避難
                self.state = "sheltering"
                return
        self.target = sid
        self.path = path
        self.i, self.pos_m = 0, 0.0
        if len(self.path) == 1:
            self.reach_shelter()
        else:
            self.model.enter_edge(self.path[0], self.path[1])

    def strand(self, reason, xy=None):
        self.state = "stranded"
        self.strand_reason = reason
        self.stuck_xy = xy
        if self.model.reserve and self.target is not None:
            self.model.reserved[self.target] -= 1      # 預約的名額還回去

    def path_open(self):
        """剩下的路線是不是都還能走（動態淹水時路會一條條封閉）。"""
        G = self.model.G
        return all(G.has_edge(self.path[k], self.path[k + 1]) for k in range(self.i, len(self.path) - 1))

    def replan(self):
        """路線被淹水切斷：先試著換條路去同一個收容所，到不了就重新選收容所。"""
        m = self.model
        self.reroutes_flood += 1
        if self.node in m.dist.get(self.target, {}):
            self.path = m.route(self.target, self.node)
            self.i, self.pos_m = 0, 0.0
            if len(self.path) == 1:
                self.reach_shelter()
            else:
                m.enter_edge(self.path[0], self.path[1])
            return
        self.tried.add(self.target)
        if m.reserve:
            m.reserved[self.target] -= 1
        self.target = None
        self.choose_shelter()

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
                elif m.dynamic and not self.path_open():
                    self.replan()
                else:
                    m.enter_edge(self.path[self.i], self.path[self.i + 1])


class EvacModel(mesa.Model):
    def __init__(self, roads, shelters, agents, seed=42, trace=False, assignment=None, reserve=False,
                 dynamic=False, notice_lead_h=0.0, forecast=False, priority_at_risk=False,
                 shelter_in_place=False, **params):
        try:
            super().__init__(rng=seed)
        except TypeError:
            super().__init__(seed=seed)
        self.p = {**DEFAULTS, **params}
        self.np_rng = np.random.default_rng(seed)
        self.time_s = 0
        self.assignment = dict(assignment or {})
        self.reserve = reserve
        self.dynamic = dynamic
        self.notice_lead_h = notice_lead_h
        self.forecast = forecast and dynamic
        self.shelter_in_place = shelter_in_place and dynamic

        # 路網與每個收容所的最短路徑（以通行成本計）
        if dynamic:
            self.G_all = build_full_network(roads, self.p["rain_no_pond_mm"])
            self.closed_keys, self.slow_keys = None, None
            self.G = self.G_all            # 第一次 update_flood() 會換成目前能走的路網
            self.rain_mm = self.rain_now()
            self._open_network()
        else:
            self.G = build_walk_network(roads, self.p["slow_factor"])
        sh = shelters[shelters["usable"] & shelters["node"].isin(self.G_all.nodes if dynamic else self.G.nodes)]
        sh = sh.reset_index(drop=True)
        self.shelters = sh
        self.shelter_nodes = sh["node"].astype(int).to_list()
        self.capacity = (sh["capacity"] // self.p["people_per_agent"]).astype(int).to_numpy()  # 以 agent 數計
        self.occupied = np.zeros(len(sh), dtype=int)
        self.reserved = np.zeros(len(sh), dtype=int)     # 預約情境用：已預約名額
        self._shortest_paths()
        if self.forecast:
            self._safe_paths()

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
            if priority_at_risk and self.forecast and self.at_risk(origin):
                depart = self.np_rng.uniform(0, 10) * 60     # 高風險區：里長、消防逐戶通知，最先撤離
            res = Resident(self, int(r.agent_id), origin, bool(r.elderly), depart)
            self.residents.append(res)
            if origin not in self.G or all(origin not in d for d in self.dist.values()):
                res.strand("home")       # 出發點被淹水封閉的路包圍，走不出去

        self.datacollector = mesa.DataCollector(model_reporters={
            "time_min": lambda m: m.time_s / 60,
            "arrived": lambda m: m.count("arrived"),
            "moving": lambda m: m.count("moving"),
            "waiting": lambda m: m.count("waiting"),
            "stranded": lambda m: m.count("stranded"),
            "stranded_route": lambda m: sum(1 for a in m.agents if a.strand_reason == "route"),
            "sheltering": lambda m: m.count("sheltering"),
            "rain_mm": lambda m: m.rain_now(),
            "arrived_elderly": lambda m: sum(1 for a in m.agents if a.state == "arrived" and a.elderly),
        })
        self.datacollector.collect(self)

        # 軌跡紀錄（做動畫用）：每一步每個人的位置、狀態，以及各收容所的人數
        self.trace = trace
        self.trace_t, self.trace_xy, self.trace_state, self.trace_occ, self.trace_rain = [], [], [], [], []
        if trace:
            self.record()

    # ---------- 路網 ----------
    def _shortest_paths(self):
        self.dist, self.paths = {}, {}
        for sid, node in enumerate(self.shelter_nodes):
            if node in self.G:
                self.dist[sid], self.paths[sid] = nx.single_source_dijkstra(self.G, node, weight="cost")
            else:
                self.dist[sid], self.paths[sid] = {}, {}

    def _safe_paths(self):
        """看預報：這場雨下完都不會封閉的路（r_close > 降雨總量）組成「安全路網」。
        能走安全路網的人就走安全路線，不會走到一半被水困住。"""
        from rain import RAIN_MM
        G = nx.Graph()
        for (a, b), d in self.G_all.edges.items():
            if d["r_close"] > RAIN_MM:
                factor = self.p["slow_factor"] if d["r_slow"] <= RAIN_MM else 1.0
                G.add_edge(a, b, cost=d["length"] / factor)
        self.G_safe = G
        self.safe_dist, self.safe_paths = {}, {}
        for sid, node in enumerate(self.shelter_nodes):
            if node in G:
                self.safe_dist[sid], self.safe_paths[sid] = nx.single_source_dijkstra(G, node, weight="cost")
            else:
                self.safe_dist[sid], self.safe_paths[sid] = {}, {}

    def route(self, sid, node):
        """從 node 到收容所 sid 的路線：看預報時優先走安全路網，而且要現在也走得通。"""
        if self.forecast and node in self.safe_paths.get(sid, {}):
            path = list(reversed(self.safe_paths[sid][node]))
            if all(self.G.has_edge(path[k], path[k + 1]) for k in range(len(path) - 1)):
                return path
        return list(reversed(self.paths[sid][node]))

    def rain_at(self, t_s):
        from rain import cumulative
        return cumulative(t_s / 3600 - self.notice_lead_h)

    def completable(self, path, speed, margin_s=None):
        """照預報估計：用平常的速度走這條路線，每一段路在走完之前（再加安全緩衝）會不會封閉？"""
        if margin_s is None:
            margin_s = self.p["safety_margin_min"] * 60
        t = self.time_s
        for k in range(len(path) - 1):
            a, b = path[k], path[k + 1]
            e = self.G[a][b]
            t += e["length"] / (speed * e["factor"])
            if self.G_all[a][b]["r_close"] <= self.rain_at(t + margin_s):
                return False
        return True

    def first_completable(self, node, speed, exclude=()):
        """由近到遠找第一個「走得完」的收容所；都沒有就回傳 (None, None)。"""
        order = sorted((d[node], sid) for sid, d in self.dist.items()
                       if node in d and sid not in exclude and self.occupied[sid] < self.capacity[sid])
        for _, sid in order:
            path = self.route(sid, node)
            if self.completable(path, speed):
                return sid, path
        return None, None

    def at_risk(self, node):
        """這個路口到不了任何收容所的安全路線 = 之後會被水困住的高風險住家。"""
        return all(node not in d for d in self.safe_dist.values())

    @property
    def plan_dist(self):
        """給整數規劃用的距離：看預報時用安全路網的距離，沒有安全路線的才用目前路網。"""
        if not self.forecast:
            return self.dist
        return {sid: {**self.dist[sid], **self.safe_dist[sid]} for sid in self.dist}

    def rain_now(self):
        """目前的累積雨量（mm）。模擬時間 0 = 發布疏散通知；提早發布就是在雨型上往前移。"""
        from rain import cumulative
        return cumulative(self.time_s / 3600 - self.notice_lead_h)

    def _open_network(self):
        """依目前雨量，算出還能走的路網。回傳路況有沒有改變。"""
        R = self.rain_mm
        closed = frozenset(k for k, d in self.G_all.edges.items() if d["r_close"] <= R)
        slow = frozenset(k for k, d in self.G_all.edges.items() if d["r_slow"] <= R)
        if closed == self.closed_keys and slow == self.slow_keys:
            return False
        self.closed_keys, self.slow_keys = closed, slow
        G = nx.Graph()
        sf = self.p["slow_factor"]
        for (a, b), d in self.G_all.edges.items():
            if (a, b) in closed:
                continue
            factor = sf if (a, b) in slow else 1.0
            G.add_edge(a, b, length=d["length"], factor=factor, cost=d["length"] / factor,
                       geom=d["geom"], gu=d["gu"])
        self.G = G
        return True

    def update_flood(self):
        """水又漲了：更新路網，困住正在被淹的路上的人，重算到各收容所的最短路徑。"""
        self.rain_mm = self.rain_now()
        old = self.G
        if not self._open_network():
            return
        self._shortest_paths()
        for a in self.residents:
            if a.state == "moving":
                u, v = a.path[a.i], a.path[a.i + 1]
                if not self.G.has_edge(u, v):          # 腳下這段路淹到 0.5 m 以上
                    self.leave_edge(u, v)
                    a.strand("route", self._point_on(old, u, v, a.pos_m))
            elif a.state == "waiting":
                if all(a.node not in d for d in self.dist.values()):
                    a.strand("home")

    def _point_on(self, G, u, v, pos_m):
        e = G[u][v]
        frac = min(pos_m / e["length"], 1.0) if e["length"] > 0 else 0.0
        L = e["geom"].length
        p = e["geom"].interpolate(frac * L if u == e["gu"] else (1 - frac) * L)
        return (p.x, p.y)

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
    STATE_CODE = {"waiting": 0, "moving": 1, "arrived": 2, "stranded": 3, "sheltering": 4}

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
            elif a.state == "stranded" and a.stuck_xy is not None:
                xy[k] = a.stuck_xy
        if idx:
            pts = shapely.line_interpolate_point(np.array(geoms, dtype=object), np.array(dists))
            xy[idx, 0] = shapely.get_x(pts)
            xy[idx, 1] = shapely.get_y(pts)
        self.trace_t.append(self.time_s)
        self.trace_xy.append(xy.astype(np.float32))
        self.trace_state.append(state)
        self.trace_occ.append(self.occupied.copy())
        self.trace_rain.append(self.rain_now() if self.dynamic else np.nan)

    def step(self):
        if self.dynamic and self.time_s % self.p["flood_update_s"] == 0:
            self.update_flood()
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
            rain_mm=np.array(self.trace_rain), notice_lead_h=self.notice_lead_h,
            strand_reason=np.array([a.strand_reason or "" for a in self.residents]),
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
            "reroutes_flood": a.reroutes_flood, "strand_reason": a.strand_reason,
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
