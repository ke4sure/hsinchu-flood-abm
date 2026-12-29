"""把 ABM 軌跡畫成影片（1920x1080, 30 fps）。

需要：cairocffi、ffmpeg（conda install -c conda-forge ffmpeg cairocffi）
用法（在 notebooks 資料夾，先跑完 06 和 07）：
    python ../src/make_video.py          # 五種策略都做（A–E），中英雙語
    python ../src/make_video.py C        # 只做策略 C
    python ../src/make_video.py --en     # 只有英文（--zh 只有中文）
畫面：左邊地圖，右邊資訊面板。三段：降雨累積（示意）→ 疏散過程 → 畫面變白、跳出總結。
"""
import math, os, subprocess, sys

import cairocffi as cairo
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

W, H, FPS, MAP = 1920, 1080, 30, 1080
FONT = "Noto Sans CJK TC" if sys.platform != "win32" else "Microsoft JhengHei"
INK, MUTED, FAINT = (0.17, 0.17, 0.16), (0.37, 0.37, 0.35), (0.53, 0.53, 0.50)
ORANGE, CRIMSON, GREEN, RED, BLUE = (0.94, 0.62, 0.15), (0.64, 0.18, 0.18), (0.11, 0.62, 0.46), (0.89, 0.29, 0.29), (0.09, 0.37, 0.65)
FLOOD_COLORS = {1: "#B5D4F4", 2: "#85B7EB", 3: "#378ADD", 4: "#185FA5", 5: "#0C447C"}
from rain import RAIN_MM, WARN_MMH, intensity, cumulative   # 雨型放在 rain.py，和動態淹水模型共用


LANG = "both"     # "both" 中英雙語（預設）；"zh" 只有中文；"en" 只有英文


def L(zh, en):
    """依 LANG 回傳中文或英文（雙語時回傳中文，英文另外用 btext 畫）。"""
    return en if LANG == "en" else zh


def btext(ctx, zh, en, x, y, size, color=INK, bold=False, anchor="left", en_ratio=0.78, gap=10):
    """雙語文字：中文照常，後面接一段小一號的灰色英文。只有一種語言時就只畫那一種。"""
    if LANG != "both":
        return text(ctx, L(zh, en), x, y, size, color, bold, anchor)
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    w1 = ctx.text_extents(zh)[4]
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size * en_ratio)
    w2 = ctx.text_extents(en)[4]
    total = w1 + gap + w2
    if anchor == "right":
        x -= total
    elif anchor == "center":
        x -= total / 2
    text(ctx, zh, x, y, size, color, bold)
    text(ctx, en, x + w1 + gap, y, size * en_ratio, FAINT)
    return total


SHELTER_EN = {
    "中華大學": "Chung Hua Univ.", "青草湖國小": "Qingcaohu Elem.", "新竹實驗中學": "Experimental HS",
    "新科國中": "Xinke Jr. High", "科園國小": "Keyuan Elem.", "關東國小": "Guandong Elem.",
    "交通大學": "NYCU", "光武國中": "Guangwu Jr. High", "育賢國中": "Yuxian Jr. High",
    "陽光國小": "Yangguang Elem.", "龍山國小": "Longshan Elem.", "成德高中": "Chengde HS",
    "建華國中": "Jianhua Jr. High", "培英國中": "Peiying Jr. High", "清華大學": "NTHU",
    "新竹高中": "Hsinchu HS", "新竹高商": "Hsinchu Commercial HS", "新竹國小": "Hsinchu Elem.",
    "頂埔國小": "Dingpu Elem.", "建功高中": "Jiangong HS", "光復中學": "Guangfu HS",
    "新竹教育大學附設實驗小學": "NTHU Affiliated Elem.", "東園國小": "Dongyuan Elem.",
    "西門國小": "Ximen Elem.", "新竹女中": "Hsinchu Girls' HS", "東區區公所": "East District Office",
    "東門國小": "Dongmen Elem.", "民富國小": "Minfu Elem.", "新竹高工": "Hsinchu Vocational HS",
    "曙光女中": "Shuguang Girls' HS", "曙光國小": "Shuguang Elem.", "三民國中": "Sanmin Jr. High",
    "水源國小": "Shuiyuan Elem.", "三民國小": "Sanmin Elem.", "北門國小": "Beimen Elem.",
    "北區區公所": "North District Office", "光華國中": "Guanghua Jr. High", "載熙國小": "Zaixi Elem.",
    "舊社國小": "Jiushe Elem.",
}

STRATEGIES = {    # 動態淹水（notebook 09）的五種策略
    "A": dict(trace="dyn_A_trace.npz", out="video_A.mp4",
              name="策略 A：各自去最近的收容所",
              evac="居民各自走向最近、還沒滿的收容所",
              name_en="Strategy A: everyone heads to the nearest shelter",
              evac_en="Residents walk to the nearest shelter that is not yet full"),
    "B": dict(trace="dyn_B_trace.npz", out="video_B.mp4",
              name="策略 B：出發時用 App 預約",
              evac="居民出發時用 App 預約最近、還有名額的收容所（先出發先選）",
              name_en="Strategy B: book a shelter with an app",
              evac_en="Residents book the nearest shelter with space as they leave"),
    "C": dict(trace="dyn_C_trace.npz", out="video_C.mp4",
              name="策略 C：整數規劃事先分派",
              evac="依整數規劃事先分派的收容所出發（考慮容量，總步行時間最短）",
              name_en="Strategy C: shelters assigned in advance",
              evac_en="Groups go to shelters assigned by integer programming"),
    "D": dict(trace="dyn_D_trace.npz", out="video_D.mp4",
              name="策略 D：C＋看預報＋高風險區先撤",
              evac="只走這場雨不會淹的路；之後會被水包圍的住家最先撤離",
              name_en="Strategy D: C + forecast routes + high-risk first",
              evac_en="Routes avoid roads that will flood; at-risk homes leave first"),
    "E": dict(trace="dyn_E_trace.npz", out="video_E.mp4",
              name="策略 E：D＋走不完就留在家",
              evac="出門前確認路線能在淹水前走完；走不完就留在家垂直避難",
              name_en="Strategy E: D + stay home if the route will flood",
              evac_en="Stay home upstairs if the route will flood before you arrive"),
}


def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


# ---------------- 底圖（matplotlib 畫一次） ----------------
def render_layers(gpkg, focus_xy=None):
    roads = gpd.read_file(gpkg, layer="roads")
    flood = gpd.read_file(gpkg, layer="flood")
    areas = gpd.read_file(gpkg, layer="areas")
    east = areas[areas["name"] == "east"]
    if focus_xy is not None:   # 聚焦在居民與收容所所在的範圍
        x0, y0 = np.nanmin(focus_xy, axis=0); x1, y1 = np.nanmax(focus_xy, axis=0)
    else:
        x0, y0, x1, y1 = east.total_bounds
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2 + 350
    ext = (cx - half, cy - half, cx + half, cy + half)

    def draw(fn, transparent=True):
        fig = plt.figure(figsize=(MAP / 100, MAP / 100), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(ext[0], ext[2]); ax.set_ylim(ext[1], ext[3]); ax.set_aspect("equal"); ax.set_axis_off()
        if not transparent:
            fig.patch.set_facecolor("#F7F6F2")
        else:
            fig.patch.set_alpha(0)
        fn(ax)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba()).copy()
        plt.close(fig)
        return img  # RGBA uint8

    base = draw(lambda ax: (roads.plot(ax=ax, color="#C9C7BE", linewidth=0.45),
                            east.boundary.plot(ax=ax, color="#888780", linewidth=1.0, linestyle=(0, (4, 3)))),
                transparent=False)
    floods = {k: draw(lambda ax, k=k: flood[flood["Class"] == k].plot(ax=ax, color=FLOOD_COLORS[k], linewidth=0))
              for k in sorted(flood["Class"].unique())}
    def closed_fn(ax):
        c = roads[roads["status"] == "封閉"]
        c.plot(ax=ax, color="white", linewidth=4.2)        # 白色外框，讓封閉路段更醒目
        c.plot(ax=ax, color="#C0262D", linewidth=2.4)
    closed = draw(closed_fn)
    slowed = draw(lambda ax: roads[roads["status"] == "降速"].plot(ax=ax, color="#D4537E", linewidth=1.4, linestyle=(0, (3, 2))))
    floods200 = None
    try:   # 動態淹水：另外畫 200 mm 情境的淹水範圍
        f200 = gpd.read_file(gpkg, layer="flood_200")
        floods200 = {k: draw(lambda ax, k=k: f200[f200["Class"] == k].plot(ax=ax, color=FLOOD_COLORS[k], linewidth=0))
                     for k in sorted(f200["Class"].unique())}
    except Exception:
        pass
    return ext, base, floods, closed, slowed, floods200


def stack_rgba(layers, alpha=0.8):
    """把好幾個 RGBA 圖層疊成一張（之後每一格只要疊一次）。"""
    rgb = np.zeros(next(iter(layers.values())).shape[:2] + (3,), dtype=np.float32)
    acc = np.zeros(rgb.shape[:2] + (1,), dtype=np.float32)
    for lay in layers.values():
        a = lay[..., 3:4].astype(np.float32) / 255 * alpha
        rgb = lay[..., :3] * a + rgb * (1 - a)
        acc = a + acc * (1 - a)
    out = np.zeros(rgb.shape[:2] + (4,), dtype=np.uint8)
    safe = np.where(acc > 0, acc, 1)
    out[..., :3] = np.clip(rgb / safe, 0, 255)
    out[..., 3:4] = np.clip(acc * 255, 0, 255)
    return out


def over(dst, src, alpha):
    """把 RGBA 圖層 src 以透明度 alpha 疊到 RGB float dst 上。"""
    a = src[..., 3:4].astype(np.float32) / 255 * alpha
    return dst * (1 - a) + src[..., :3].astype(np.float32) * a


# ---------------- cairo 小工具 ----------------
def text(ctx, s, x, y, size, color=INK, bold=False, anchor="left", halo=False):
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    w = ctx.text_extents(s)[4]
    if anchor == "right":
        x -= w
    elif anchor == "center":
        x -= w / 2
    if halo:
        ctx.move_to(x, y); ctx.text_path(s)
        ctx.set_source_rgba(1, 1, 1, 0.9); ctx.set_line_width(4); ctx.stroke()
    ctx.move_to(x, y); ctx.set_source_rgb(*color); ctx.show_text(s)
    return w


def rounded(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0); ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi); ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def ease(p):
    return p * p * (3 - 2 * p)


# ---------------- 主程式 ----------------
class Renderer:
    def __init__(self, trace_path, gpkg, strategy=None):
        self.strategy = strategy or STRATEGIES["A"]
        d = np.load(trace_path, allow_pickle=True)
        self.t, self.xy, self.state, self.occ = d["t"], d["xy"], d["state"], d["occ"]
        self.cap, self.elderly = d["capacity"], d["elderly"]
        self.sxy, self.sname, self.ppa = d["shelter_xy"], d["shelter_name"], int(d["people_per_agent"])
        self.n = self.xy.shape[1]
        self.ext, self.base, self.floods, self.closed, self.slowed, floods200 = \
            render_layers(gpkg, np.vstack([self.xy[0], self.sxy]))
        rain = d["rain_mm"] if "rain_mm" in d.files else np.array([np.nan])
        self.dynamic = bool(np.isfinite(rain).all()) and floods200 is not None
        self.rain_mm = rain
        self.reason = d["strand_reason"] if "strand_reason" in d.files else np.array([""] * self.xy.shape[1])
        sx = MAP / (self.ext[2] - self.ext[0])
        self.px = lambda X: (X - self.ext[0]) * sx
        self.py = lambda Y: (self.ext[3] - Y) * sx
        self.spx, self.spy = self.px(self.sxy[:, 0]), self.py(self.sxy[:, 1])
        self.home_px, self.home_py = self.px(self.xy[0, :, 0]), self.py(self.xy[0, :, 1])
        rng = np.random.default_rng(7)
        self.rain = rng.uniform(0, 1, (520, 3))  # x, y, speed
        self.curve = np.array([(s == 2).sum() for s in self.state]) / self.n
        self.stranded = (self.state[-1] == 3)
        full = self.base[..., :3].astype(np.float32)
        for k, lay in self.floods.items():
            full = over(full, lay, 0.8)
        full = over(full, self.slowed, 1.0)
        self.full_map = over(full, self.closed, 1.0).astype(np.uint8)
        if self.dynamic:
            self.f200 = stack_rgba(floods200)
            self.f350 = stack_rgba(self.floods)
            self._road_lines(gpkg)

    def _road_lines(self, gpkg):
        """動態淹水：每條路「幾 mm 降速、幾 mm 封閉」，以及畫在畫面上的座標。"""
        from evac_model import rain_thresholds
        roads = gpd.read_file(gpkg, layer="roads")
        r_slow, r_close = rain_thresholds(roads)
        keep = np.isfinite(r_slow) | np.isfinite(r_close)
        self.road_xy, self.road_slow, self.road_close = [], [], []
        for geom, rs, rc in zip(roads.geometry[keep], r_slow[keep], r_close[keep]):
            c = np.asarray(geom.coords)
            self.road_xy.append(np.column_stack([self.px(c[:, 0]), self.py(c[:, 1])]))
            self.road_slow.append(rs)
            self.road_close.append(rc)
        self.road_slow, self.road_close = np.array(self.road_slow), np.array(self.road_close)

    def flood_map(self, R, reveal=1.0):
        """累積雨量 R mm 時的淹水範圍：200 mm 以下慢慢出現，200 到 350 mm 之間漸漸擴大到 350 mm 的範圍。"""
        img = self.base[..., :3].astype(np.float32)
        a200 = np.clip((R - 100) / 100, 0, 1) * reveal
        a350 = np.clip((R - 200) / 150, 0, 1) * reveal
        if a200 > 0:
            img = over(img, self.f200, a200)
        if a350 > 0:
            img = over(img, self.f350, a350)
        return img.astype(np.uint8)

    def draw_roads(self, ctx, R, alpha=1.0):
        """依目前雨量畫降速（粉紅虛線）和封閉（紅線白框）的道路。"""
        slow = [k for k in range(len(self.road_xy)) if self.road_slow[k] <= R < self.road_close[k]]
        closed = [k for k in range(len(self.road_xy)) if self.road_close[k] <= R]
        def path(k):
            c = self.road_xy[k]
            ctx.move_to(*c[0])
            for x, y in c[1:]:
                ctx.line_to(x, y)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_source_rgba(0.83, 0.33, 0.49, alpha); ctx.set_line_width(1.6); ctx.set_dash([4, 3])
        for k in slow:
            path(k)
        ctx.stroke(); ctx.set_dash([])
        for width, col in ((4.6, (1, 1, 1)), (2.6, (0.75, 0.15, 0.18))):
            ctx.set_source_rgba(*col, alpha); ctx.set_line_width(width)
            for k in closed:
                path(k)
            ctx.stroke()

    # ---- 每一格 ----
    def surface(self, map_rgb):
        buf = np.zeros((H, W, 4), dtype=np.uint8)
        buf[...] = (242, 241, 237, 255)  # BGRA 面板底色（淺灰）
        buf[:, :MAP, 0] = map_rgb[..., 2]; buf[:, :MAP, 1] = map_rgb[..., 1]; buf[:, :MAP, 2] = map_rgb[..., 0]
        surf = cairo.ImageSurface.create_for_data(memoryview(buf.reshape(-1)), cairo.FORMAT_ARGB32, W, H)
        return buf, surf, cairo.Context(surf)

    def draw_rain(self, ctx, f, mmh):
        n = int(len(self.rain) * min(mmh / 75, 1))
        if n <= 0:
            return
        ctx.set_line_width(1.2)
        ctx.set_source_rgba(0.35, 0.5, 0.7, 0.30)
        for x, y, s in self.rain[:n]:
            yy = (y * MAP + f * (14 + 10 * s)) % MAP
            xx = (x * MAP - (yy - y * MAP) * 0.25) % MAP
            ctx.move_to(xx, yy); ctx.line_to(xx - 4, yy + 16)
        ctx.stroke()

    def draw_agents(self, ctx, i, alpha=1.0):
        st, xy = self.state[i], self.xy[i]
        X, Y = self.px(xy[:, 0]), self.py(xy[:, 1])
        # 等待出發：灰色小點
        ctx.set_source_rgba(0.45, 0.45, 0.42, 0.55 * alpha)
        for k in np.flatnonzero(st == 0):
            ctx.arc(X[k], Y[k], 1.7, 0, 2 * math.pi); ctx.new_sub_path()
        ctx.fill()
        if self.dynamic:
            # 留在家等救援（家裡四周路斷了，或主動垂直避難）：藍色小方塊
            home = np.flatnonzero((st == 4) | ((st == 3) & (self.reason == "home")))
            ctx.set_source_rgba(0.09, 0.37, 0.65, 0.85 * alpha)
            for k in home:
                ctx.rectangle(X[k] - 2.2, Y[k] - 2.2, 4.4, 4.4)
            ctx.fill()
            # 途中受困（被困在水裡）：大的紅色 x
            ctx.set_source_rgba(0.86, 0.12, 0.12, alpha); ctx.set_line_width(2.2)
            for k in np.flatnonzero((st == 3) & (self.reason == "route")):
                ctx.move_to(X[k] - 4, Y[k] - 4); ctx.line_to(X[k] + 4, Y[k] + 4)
                ctx.move_to(X[k] - 4, Y[k] + 4); ctx.line_to(X[k] + 4, Y[k] - 4)
            ctx.stroke()
        else:
            # 受困：深紅 x
            ctx.set_source_rgba(0.31, 0.07, 0.07, 0.85 * alpha); ctx.set_line_width(1.3)
            for k in np.flatnonzero(st == 3):
                ctx.move_to(X[k] - 2.4, Y[k] - 2.4); ctx.line_to(X[k] + 2.4, Y[k] + 2.4)
                ctx.move_to(X[k] - 2.4, Y[k] + 2.4); ctx.line_to(X[k] + 2.4, Y[k] - 2.4)
            ctx.stroke()
        # 移動中：一般橘色、65 歲以上深紅
        for eld, col in ((False, ORANGE), (True, CRIMSON)):
            ctx.set_source_rgba(*col, alpha)
            for k in np.flatnonzero((st == 1) & (self.elderly == eld)):
                ctx.arc(X[k], Y[k], 2.4, 0, 2 * math.pi); ctx.new_sub_path()
            ctx.fill()

    def draw_shelters(self, ctx, i, labels=True):
        occ = self.occ[i]
        placed = []
        order = sorted(range(len(self.cap)), key=lambda s: -int(occ[s] >= self.cap[s]))   # 額滿的先放標籤
        geo = []
        for s in range(len(self.cap)):
            x, y = self.spx[s], self.spy[s]
            r = 6 + math.sqrt(self.cap[s] * self.ppa) / 7
            frac = min(occ[s] / max(self.cap[s], 1), 1)
            full = occ[s] >= self.cap[s]
            geo.append((x, y, r, full))
            ctx.arc(x, y, r, 0, 2 * math.pi); ctx.set_source_rgb(1, 1, 1); ctx.fill()
            if frac > 0:
                ctx.move_to(x, y); ctx.arc(x, y, r, -math.pi / 2, -math.pi / 2 + 2 * math.pi * frac); ctx.close_path()
                ctx.set_source_rgb(*(RED if full else GREEN)); ctx.fill()
            ctx.arc(x, y, r, 0, 2 * math.pi); ctx.set_line_width(2)
            ctx.set_source_rgb(*(RED if full else GREEN)); ctx.stroke()
            placed.append((x - r, y - r, x + r, y + r))
        if not labels:
            return
        for s in order:
            x, y, r, full = geo[s]
            name = SHELTER_EN.get(self.sname[s], self.sname[s]) if LANG == "en" else self.sname[s]
            lab = f"{name}{(L('  額滿', '  FULL') if LANG != 'both' else '  額滿 FULL') if full else ''}"
            size, col = (15, RED) if full else (13, (0.32, 0.32, 0.30))
            ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if full else cairo.FONT_WEIGHT_NORMAL)
            ctx.set_font_size(size)
            tw = ctx.text_extents(lab)[4]
            for lx, ly, anc in ((x + r + 5, y + size / 3, "left"), (x, y - r - 5, "center"),
                                (x, y + r + size + 2, "center"), (x - r - 5, y + size / 3, "right")):
                bx0 = lx - tw / 2 if anc == "center" else (lx if anc == "left" else lx - tw)
                box = (bx0 - 2, ly - size, bx0 + tw + 2, ly + 3)
                if box[0] < 4 or box[2] > MAP - 4 or box[1] < 4 or box[3] > H - 4:
                    continue
                if all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in placed):
                    placed.append(box)
                    text(ctx, lab, lx, ly, size, col, bold=full, anchor=anc, halo=True)
                    break

    def panel(self, ctx, hour, i, phase):
        X0, R = 1130, 1870
        mmh, cum = intensity(hour), cumulative(hour)
        if LANG == "both":
            text(ctx, "新竹市東區 淹水疏散模擬", X0, 76, 38, INK, bold=True)
            text(ctx, "Hsinchu East District flood evacuation", X0, 106, 18, FAINT)
            text(ctx, f"{self.strategy['name']}｜24 小時 350 mm", X0, 138, 20, MUTED)
            text(ctx, self.strategy["name_en"], X0, 160, 15, FAINT)
        else:
            text(ctx, L("新竹市東區 淹水疏散模擬", "Hsinchu East District flood evacuation"), X0, 88, L(40, 36), INK, bold=True)
            text(ctx, L(f"{self.sname_of('name')}｜24 小時 350 mm 降雨", self.sname_of("name")), X0, 124, L(21, 20), MUTED)

        # 雨量：時雨量（含警戒門檻）與累積雨量
        y = 196 if LANG == "both" else 180
        for col_x, lab, val, unit, vmax, frac_mark in ((X0, ("時雨量", "Rainfall rate"), mmh, "mm/h", 80, WARN_MMH / 80),
                                                    (X0 + 390, ("累積雨量", "Rain so far" if LANG == "both" else "Rain so far (24 h total 350 mm)"),
                                                     cum, "mm", RAIN_MM, None)):
            btext(ctx, *lab, col_x, y, 19, MUTED)
            w = text(ctx, f"{val:.0f}", col_x, y + 50, 46, BLUE, bold=True)
            text(ctx, unit, col_x + w + 8, y + 50, 20, MUTED)
            bw = 340
            rounded(ctx, col_x, y + 66, bw, 14, 7); ctx.set_source_rgb(0.88, 0.87, 0.84); ctx.fill()
            fill = max(14, bw * min(val / vmax, 1))
            hot = frac_mark is not None and mmh >= WARN_MMH
            rounded(ctx, col_x, y + 66, fill, 14, 7); ctx.set_source_rgb(*(RED if hot else BLUE)); ctx.fill()
            if frac_mark is not None:
                mx = col_x + bw * frac_mark
                ctx.set_source_rgb(*INK); ctx.set_line_width(2)
                ctx.move_to(mx, y + 60); ctx.line_to(mx, y + 86); ctx.stroke()
                btext(ctx, f"疏散門檻 {WARN_MMH} mm/h", "evacuation order", mx, y + 104, 14, INK, anchor="center") \
                    if LANG == "both" else \
                    text(ctx, L(f"疏散門檻 {WARN_MMH} mm/h", f"Evacuation order at {WARN_MMH} mm/h"), mx, y + 104, 14, INK, anchor="center")
        if LANG == "both":
            text(ctx, "雨型為示意（峰值參考 2026/6/26 新竹豪雨約 75 mm/h）；淹水隨累積雨量上漲（200／350 mm 潛勢圖內插）",
                 X0, y + 128, 13, FAINT)
            text(ctx, "Illustrative storm (peak ~75 mm/h, as on 26 Jun 2026); water rises with cumulative rain", X0, y + 146, 13, FAINT)
        elif LANG == "en":
            text(ctx, "Illustrative storm (peak ~75 mm/h, as on 26 Jun 2026); water rises with cumulative rain",
                 X0, y + 134, 14, FAINT)
        else:
            note = ("淹水隨累積雨量上漲（200／350 mm 潛勢圖內插）" if self.dynamic
                    else "淹水範圍為 350 mm 情境預估")
            text(ctx, f"雨型為示意（峰值參考 2026/6/26 新竹豪雨時雨量約 75 mm）；{note}", X0, y + 134, 14, FAINT)

        # 時鐘
        y = 375 if LANG == "both" else 360
        btext(ctx, *(("疏散通知後經過", "Time since evacuation order") if phase != "rain"
                     else ("距離發布疏散通知", "Time to evacuation order")), X0, y, 19, MUTED)
        if phase == "rain":
            if abs(hour) < 0.05:
                btext(ctx, "發布通知", "Order issued", X0, y + 52, 48, INK, bold=True, en_ratio=0.45)
            else:
                text(ctx, L(f"−{abs(hour):.1f} 小時", f"−{abs(hour):.1f} h"), X0, y + 52, 48, INK, bold=True)
        else:   # 用「分鐘」顯示，和結尾總結卡的單位一致
            w = text(ctx, f"{round(hour * 60)}", X0, y + 52, 48, INK, bold=True)
            btext(ctx, *("分鐘", "min"), X0 + w + 10, y + 52, 22, MUTED)

        # 計數
        st = self.state[i] if phase != "rain" else np.zeros(self.n)
        if self.dynamic:
            route = ((st == 3) & (self.reason == "route")).sum() if phase != "rain" else 0
            home = ((st == 4) | ((st == 3) & (self.reason == "home"))).sum() if phase != "rain" else 0
            counts = [(("已抵達收容所", "Reached a shelter"), (st == 2).sum(), GREEN),
                      (("移動中・等待出發", "Walking / about to leave"), ((st == 0) | (st == 1)).sum(), ORANGE),
                      (("途中受困（困在水裡）", "Trapped outdoors"), route, (0.86, 0.12, 0.12)),
                      (("留在家等救援", "At home awaiting rescue"), home, BLUE)]
        else:
            counts = [("已抵達收容所", (st == 2).sum(), GREEN), ("移動中", (st == 1).sum(), ORANGE),
                      ("等待出發", (st == 0).sum(), FAINT), ("受困・走不出去", (st == 3).sum(), CRIMSON)]
        y = 478 if LANG == "both" else 465
        for j, (lab, c, col) in enumerate(counts):
            cx, cy = X0 + (j % 2) * 390, y + (j // 2) * 86
            ctx.arc(cx + 8, cy - 7, 7, 0, 2 * math.pi); ctx.set_source_rgb(*col); ctx.fill()
            if isinstance(lab, tuple):
                btext(ctx, *lab, cx + 24, cy, 18, MUTED, en_ratio=0.8)
            else:
                text(ctx, lab, cx + 24, cy, 18, MUTED)
            text(ctx, "—" if phase == "rain" else L(f"{int(c) * self.ppa:,} 人", f"{int(c) * self.ppa:,}"), cx, cy + 40, 32, INK, bold=True)

        # 疏散曲線
        gx, gy, gw, gh = X0, 680, R - X0, (140 if LANG == "both" else 150)
        btext(ctx, "已抵達比例", "Share reached a shelter", gx, gy - 14, 18, MUTED)
        ctx.set_source_rgb(0.85, 0.84, 0.80); ctx.set_line_width(1)
        for p in (0, 0.5, 1):
            ctx.move_to(gx, gy + gh * (1 - p)); ctx.line_to(gx + gw, gy + gh * (1 - p))
        ctx.stroke()
        for p in (0.5, 1):
            text(ctx, f"{int(p * 100)}%", gx + gw, gy + gh * (1 - p) - 5, 13, FAINT, anchor="right")
        T = self.t[-1]
        for m in range(0, int(T / 60) + 1, 30):
            text(ctx, L(f"{m} 分", f"{m} min") if LANG != "both" else f"{m} min", gx + gw * m * 60 / T, gy + gh + 20, 13, FAINT, anchor="center")
        if phase != "rain":
            ctx.set_source_rgb(*BLUE); ctx.set_line_width(3)
            for k in range(0, i + 1, 3):
                xx, yy = gx + gw * self.t[k] / T, gy + gh * (1 - self.curve[k])
                ctx.line_to(xx, yy) if k else ctx.move_to(xx, yy)
            ctx.stroke()

        # 圖例（兩列）
        if self.dynamic and LANG == "both":
            rows = [[("dot", ORANGE, ("移動中", "Walking")), ("dot", CRIMSON, ("65 歲以上", "Aged 65+")),
                     ("bigx", (0.86, 0.12, 0.12), ("途中受困", "Trapped outdoors"))],
                    [("square", BLUE, ("留在家", "At home")), ("ring", GREEN, ("收容所", "Shelter")),
                     ("disc", RED, ("額滿", "Full"))],
                    [("line", (0.75, 0.15, 0.18), ("封閉道路 ≥ 0.5 m", "Closed")),
                     ("dash", (0.83, 0.33, 0.49), ("降速道路", "Slowed")), ("box", (0.52, 0.72, 0.92), ("淹水範圍", "Flooded"))]]
        elif self.dynamic:
            rows = [[("dot", ORANGE, L("移動中居民", "Walking")), ("dot", CRIMSON, L("65 歲以上", "Aged 65+")),
                     ("bigx", (0.86, 0.12, 0.12), L("途中受困", "Trapped outdoors")),
                     ("square", BLUE, L("留在家等救援", "At home"))],
                    [("ring", GREEN, L("收容所", "Shelter")), ("disc", RED, L("額滿", "Full")),
                     ("line", (0.75, 0.15, 0.18), L("封閉道路（≥ 0.5 m）", "Closed (≥ 0.5 m)")),
                     ("dash", (0.83, 0.33, 0.49), L("降速道路", "Slowed")), ("box", (0.52, 0.72, 0.92), L("淹水範圍", "Flooded"))]]
        else:
            rows = [[("dot", ORANGE, "移動中居民"), ("dot", CRIMSON, "65 歲以上"), ("x", (0.31, 0.07, 0.07), "受困居民"),
                     ("ring", GREEN, "收容所（扇形＝已使用）")],
                    [("disc", RED, "額滿收容所"), ("line", (0.75, 0.15, 0.18), "封閉道路（水深 ≥ 0.5 m）"),
                     ("dash", (0.83, 0.33, 0.49), "降速道路"), ("box", (0.52, 0.72, 0.92), "淹水範圍")]]
        for r_i, row in enumerate(rows):
            yy = (872 + r_i * 28) if LANG == "both" else (900 + r_i * 32)
            cx = X0
            colx = [X0, X0 + 250, X0 + 500] if LANG == "both" else None
            for kind, col, lab in row:
                ctx.new_path()
                ctx.set_source_rgb(*col)
                if kind == "dot":
                    ctx.arc(cx + 6, yy - 6, 4, 0, 2 * math.pi); ctx.fill()
                elif kind == "x":
                    ctx.set_line_width(2); ctx.move_to(cx + 2, yy - 10); ctx.line_to(cx + 10, yy - 2)
                    ctx.move_to(cx + 2, yy - 2); ctx.line_to(cx + 10, yy - 10); ctx.stroke()
                elif kind == "ring":
                    ctx.set_line_width(2); ctx.arc(cx + 6, yy - 6, 6, 0, 2 * math.pi); ctx.stroke()
                elif kind == "disc":
                    ctx.arc(cx + 6, yy - 6, 6, 0, 2 * math.pi); ctx.fill()
                elif kind == "line":
                    ctx.set_line_width(4); ctx.move_to(cx - 2, yy - 6); ctx.line_to(cx + 14, yy - 6); ctx.stroke()
                elif kind == "dash":
                    ctx.set_line_width(2); ctx.set_dash([4, 3]); ctx.move_to(cx - 2, yy - 6); ctx.line_to(cx + 14, yy - 6)
                    ctx.stroke(); ctx.set_dash([])
                elif kind == "bigx":
                    ctx.set_line_width(2.4); ctx.move_to(cx + 1, yy - 11); ctx.line_to(cx + 11, yy - 1)
                    ctx.move_to(cx + 1, yy - 1); ctx.line_to(cx + 11, yy - 11); ctx.stroke()
                elif kind == "square":
                    ctx.rectangle(cx + 1, yy - 11, 10, 10); ctx.fill()
                elif kind == "box":
                    ctx.rectangle(cx - 1, yy - 12, 14, 12); ctx.fill()
                if isinstance(lab, tuple):
                    btext(ctx, *lab, cx + 20, yy, 15, MUTED, en_ratio=0.85, gap=7)
                    k = row.index((kind, col, lab))
                    cx = colx[k + 1] if k + 1 < len(colx) else cx
                else:
                    cx += 22 + text(ctx, lab, cx + 20, yy, 15, MUTED) + 22
        if LANG == "both":
            text(ctx, "1 點 ＝ 10 人。疏散門檻為參考值：東站時雨量 44.5 mm 時曾發布二級淹水警戒，市區側溝設計約 40 mm/h。", X0, 975, 13, FAINT)
            text(ctx, "1 dot = 10 people. The 40 mm/h threshold is a reference (level-2 warning at 44.5 mm/h; drains ~40 mm/h).",
                 X0, 995, 13, FAINT)
            text(ctx, "資料 Data：經濟部水利署 WRA、內政部消防署 NFA、內政部 MOI、© OpenStreetMap contributors", X0, 1017, 13, FAINT)
            return
        text(ctx, L("1 點 ＝ 10 人。疏散門檻為參考值：東站時雨量 44.5 mm 時曾發布二級淹水警戒，市區側溝設計約 40 mm/h。",
                    "1 dot = 10 people. The 40 mm/h threshold is a reference (level-2 warning issued at 44.5 mm/h; drains ~40 mm/h)."),
             X0, 990, 13, FAINT)
        text(ctx, L("資料：經濟部水利署、內政部消防署、內政部、© OpenStreetMap contributors",
                    "Data: Water Resources Agency, National Fire Agency, Ministry of the Interior, © OpenStreetMap contributors"),
             X0, 1012, 13, FAINT)

    def banner(self, ctx, s, alpha, en=None):
        """左上角的說明橫幅；雙語時第二行放英文。"""
        if alpha <= 0:
            return
        two = LANG == "both" and en
        ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); ctx.set_font_size(30 if not two else 28)
        w = ctx.text_extents(s)[4]
        if two:
            ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL); ctx.set_font_size(19)
            w = max(w, ctx.text_extents(en)[4])
        rounded(ctx, 30, 30, w + 44, 92 if two else 62, 12); ctx.set_source_rgba(0.17, 0.17, 0.16, 0.82 * alpha); ctx.fill()
        ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); ctx.set_font_size(30 if not two else 28)
        ctx.move_to(52, 70); ctx.set_source_rgba(1, 1, 1, alpha); ctx.show_text(s)
        if two:
            ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL); ctx.set_font_size(19)
            ctx.move_to(52, 102); ctx.set_source_rgba(1, 1, 1, 0.78 * alpha); ctx.show_text(en)

    # ---- 三段 ----
    PRE_H = 6.0   # 降雨段影片涵蓋「發布通知前 6 小時」到發布通知

    def frame_rain(self, f, nf):
        p = f / (nf - 1)
        hour = -self.PRE_H * max(0.0, 1 - p / 0.86)   # 最後 14% 的畫面停在發布通知那一刻
        reveal = ease(np.clip((p - 0.86) / 0.14, 0, 1))   # 發布通知時，預估淹水與封閉道路出現
        if self.dynamic:
            buf, surf, ctx = self.surface(self.flood_map(self.rain_mm[0], reveal))
            if reveal > 0:
                self.draw_roads(ctx, self.rain_mm[0], reveal)
        else:
            mapimg = self.base[..., :3].astype(np.float32)
            if reveal > 0:
                for k, lay in self.floods.items():
                    mapimg = over(mapimg, lay, 0.8 * reveal)
                mapimg = over(mapimg, self.slowed, reveal)
                mapimg = over(mapimg, self.closed, reveal)
            buf, surf, ctx = self.surface(mapimg.astype(np.uint8))
        self.draw_rain(ctx, f, intensity(hour))
        if reveal > 0:
            self.draw_agents(ctx, 0, reveal)
        self.draw_shelters(ctx, 0, labels=True)
        self.panel(ctx, hour, 0, "rain")
        if p < 0.86:
            self.banner(ctx, L(f"降雨中（時雨量 {intensity(hour):.0f} mm/h）", f"Raining ({intensity(hour):.0f} mm/h)"), 1.0,
                        en=f"Raining ({intensity(hour):.0f} mm/h)")
        else:
            self.banner(ctx, L(f"時雨量達 {WARN_MMH} mm/h，發布疏散通知", f"Rain reaches {WARN_MMH} mm/h: evacuation order issued"), 1.0,
                        en=f"Rain reaches {WARN_MMH} mm/h: evacuation order issued")
        return buf

    def frame_evac(self, i):
        if self.dynamic:
            R = self.rain_mm[i]
            buf, surf, ctx = self.surface(self.flood_map(R))
            self.draw_roads(ctx, R)
        else:
            buf, surf, ctx = self.surface(self.full_map)
        sec = i / FPS
        hour = self.t[i] / 3600
        self.draw_rain(ctx, i + 400, intensity(hour))
        self.draw_agents(ctx, i)
        self.draw_shelters(ctx, i)
        self.panel(ctx, hour, i, "evac")
        if sec < 3.5:
            self.banner(ctx, self.sname_of("evac"), max(0, min(1, 3.5 - sec)), en=self.strategy.get("evac_en"))
        return buf

    def sname_of(self, key):
        """策略名稱／說明（依語言）。"""
        return self.strategy.get(key + "_en", self.strategy[key]) if LANG == "en" else self.strategy[key]

    def results(self):
        """結尾要顯示的數字。"""
        st = self.state
        stranded = int((st[-1] == 3).sum()) * self.ppa
        active = (st == 0) | (st == 1)
        done = np.flatnonzero(active.sum(axis=1) == 0)
        done_min = self.t[done[0]] / 60 if len(done) else self.t[-1] / 60
        arr = self.curve
        def t_at(p):
            k = np.argmax(arr >= p)
            return f"{math.ceil(self.t[k] / 60)} 分鐘" if arr[-1] >= p else "—"
        last = st[-1]
        route = int(((last == 3) & (self.reason == "route")).sum()) * self.ppa
        home = int(((last == 4) | ((last == 3) & (self.reason == "home"))).sum()) * self.ppa
        arrived = int((last == 2).sum()) * self.ppa
        return dict(done_min=round(done_min), stranded=stranded, need=self.n * self.ppa,
                    route=route, home=home, arrived=arrived,
                    half=t_at(0.5), p80=t_at(0.8), full=int((self.occ[-1] >= self.cap).sum()))

    def frame_outro(self, p, res):
        """結尾：p = 0→1。前半段畫面變白，後半段總結卡彈出。"""
        buf = self.frame_evac(len(self.t) - 1)
        surf = cairo.ImageSurface.create_for_data(memoryview(buf.reshape(-1)), cairo.FORMAT_ARGB32, W, H)
        ctx = cairo.Context(surf)
        white = ease(min(p / 0.5, 1))
        ctx.rectangle(0, 0, W, H); ctx.set_source_rgba(1, 1, 1, 0.9 * white); ctx.fill()
        q = ease(np.clip((p - 0.35) / 0.65, 0, 1))
        if q <= 0:
            return buf
        bw, bh = (1400, 660 if LANG == "both" else 600) if self.dynamic else (1180, 600)
        ctx.save()
        ctx.translate(W / 2, H / 2 + 30 * (1 - q))
        sc = 0.92 + 0.08 * q
        ctx.scale(sc, sc)
        ctx.push_group()
        x0, y0 = -bw / 2, -bh / 2
        rounded(ctx, x0 + 4, y0 + 8, bw, bh, 24); ctx.set_source_rgba(0, 0, 0, 0.06); ctx.fill()
        rounded(ctx, x0, y0, bw, bh, 24); ctx.set_source_rgb(1, 1, 1); ctx.fill_preserve()
        ctx.set_source_rgb(0.85, 0.84, 0.80); ctx.set_line_width(1.5); ctx.stroke()
        btext(ctx, "模擬結果", "Result", x0 + 60, y0 + 78, 24, MUTED)
        text(ctx, self.sname_of("name"), x0 + 60, y0 + 128, L(40, 36), INK, bold=True)
        top = 180
        if LANG == "both":
            text(ctx, self.strategy["name_en"], x0 + 60, y0 + 162, 22, FAINT)
            top = 200
        if self.dynamic:   # 三個大數字：多久撤完、多少人困在水裡、多少人留在家等救援
            if LANG == "both":
                tiles = [(("全部抵達收容所", "Everyone who left has arrived"), f"{res['done_min']}", "分鐘", BLUE,
                          (f"共 {res['arrived']:,} 人抵達收容所", f"{res['arrived']:,} people reached a shelter")),
                         (("途中受困（困在水裡）", "Trapped outdoors by water"), f"{res['route']:,}", "人",
                          (0.86, 0.12, 0.12),
                          ("沒有人被困在外面", "Nobody caught outdoors") if res["route"] == 0
                          else ("出發時路還通，走到一半水漲上來", "The road flooded while they walked")),
                         (("留在家等救援", "At home awaiting rescue"), f"{res['home']:,}", "人", (0.37, 0.37, 0.35),
                          ("其中家裡淹水的人由救援船接", "Flooded homes are reached by boat"))]
            else:
              tiles = [(L("全部抵達收容所", "Everyone who left has arrived"), f"{res['done_min']}", L("分鐘", "min"), BLUE,
                      L(f"共 {res['arrived']:,} 人抵達收容所", f"{res['arrived']:,} people reached a shelter")),
                     (L("途中受困（困在水裡）", "Trapped outdoors by water"), f"{res['route']:,}", L("人", "people"),
                      (0.86, 0.12, 0.12),
                      L("沒有人被困在外面", "Nobody caught outdoors") if res["route"] == 0
                      else L("出發時路還通，走到一半水漲上來", "The road flooded while they walked")),
                     (L("留在家等救援", "At home awaiting rescue"), f"{res['home']:,}", L("人", "people"), (0.37, 0.37, 0.35),
                      L("其中家裡淹水的人由救援船接", "Flooded homes are reached by boat"))]
            size, gap = L(100, 88), 30
        else:
            tiles = [("所有能撤離的人全部抵達收容所", f"{res['done_min']}", "分鐘", BLUE,
                      f"一半的人 {res['half']}抵達，80% 的人 {res['p80']}抵達"),
                     ("沒能撤離、需要救援", f"{res['stranded']:,}", "人", CRIMSON,
                      "住處四周道路積水 ≥ 0.5 m，步行走不出去")]
            size, gap = 112, 40
        tw, th = (bw - 60 * 2 - gap * (len(tiles) - 1)) / len(tiles), 300
        for j, (lab, val, unit, col, note) in enumerate(tiles):
            tx, ty = x0 + 60 + j * (tw + gap), y0 + (top if self.dynamic else 180)
            rounded(ctx, tx, ty, tw, th + (20 if isinstance(note, tuple) else 0), 18)
            ctx.set_source_rgb(0.97, 0.96, 0.94); ctx.fill()
            ctx.rectangle(tx, ty + 24, 8, 70); ctx.set_source_rgb(*col); ctx.fill()
            if isinstance(lab, tuple):       # 雙語：中文標題下面一行英文
                text(ctx, lab[0], tx + 36, ty + 58, 24, MUTED)
                text(ctx, lab[1], tx + 36, ty + 86, 17, FAINT)
            else:
                text(ctx, lab, tx + 36, ty + 62, 24, MUTED)
            w = text(ctx, val, tx + 36, ty + 190, size, col, bold=True)
            text(ctx, unit, tx + 36 + w + 12, ty + 190, L(34, 28), col, bold=True)
            if isinstance(note, tuple):
                text(ctx, note[0], tx + 36, ty + 248, 19, MUTED)
                text(ctx, note[1], tx + 36, ty + 274, 16, FAINT)
            else:
                text(ctx, note, tx + 36, ty + 252, 19, MUTED)
        if LANG == "both":
            text(ctx, f"需疏散 {res['need']:,} 人｜額滿收容所 {res['full']} 處｜1 點 ＝ 10 人", x0 + 60, y0 + bh - 52, 18, FAINT)
            text(ctx, f"{res['need']:,} people to evacuate | {res['full']} shelters full | 1 dot = 10 people",
                 x0 + 60, y0 + bh - 26, 15, FAINT)
        else:
            text(ctx, L(f"需疏散 {res['need']:,} 人｜額滿收容所 {res['full']} 處｜1 點 ＝ 10 人",
                        f"{res['need']:,} people to evacuate | {res['full']} shelters full | 1 dot = 10 people"),
                 x0 + 60, y0 + bh - 44, 19, FAINT)
        ctx.pop_group_to_source()
        ctx.paint_with_alpha(q)
        ctx.restore()
        return buf


def encode(frames, out, n):
    tmp = out[:-4] + ".tmp.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", tmp]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k in range(n):
        b = frames(k)
        pr.stdin.write(np.ascontiguousarray(b[..., [2, 1, 0]]).tobytes())
    pr.stdin.close()
    if pr.wait() == 0:
        os.replace(tmp, out)
    else:
        raise RuntimeError("ffmpeg failed: " + out)


def make_video(key, out_dir="../outputs", gpkg="../data/processed/scenario_350mm.gpkg"):
    cfg = STRATEGIES[key]
    suffix = {"both": "", "zh": "_zh", "en": "_en"}[LANG]
    out = os.path.join(out_dir, cfg["out"].replace(".mp4", f"{suffix}.mp4"))
    R = Renderer(os.path.join(out_dir, cfg["trace"]), gpkg, cfg)
    res = R.results()
    nA, nB, nC = 8 * FPS, len(R.t), int(1.6 * FPS)
    parts = [os.path.join(out_dir, f"_scene_{key}{k}.mp4") for k in "abcd"]
    encode(lambda f: R.frame_rain(f, nA), parts[0], nA)
    encode(R.frame_evac, parts[1], nB)
    encode(lambda f: R.frame_outro(f / (nC - 1), res), parts[2], nC)
    # 最後一張停 5 秒
    png = os.path.join(out_dir, f"_end_{key}.png")
    plt.imsave(png, R.frame_outro(1.0, res)[..., [2, 1, 0]])
    tmp = parts[3][:-4] + ".tmp.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", png, "-vf",
                    "format=yuv420p,loop=-1:1,trim=duration=5", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", tmp], check=True)
    os.replace(tmp, parts[3])
    lst = os.path.join(out_dir, f"_list_{key}.txt")
    with open(lst, "w") as fh:
        for p in parts:
            fh.write(f"file '{os.path.abspath(p)}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out],
                   check=True)
    for p in parts + [lst, png]:
        os.remove(p)
    print(f"{cfg['name']}：全部抵達 {res['done_min']} 分鐘、需要救援 {res['stranded']:,} 人 → {out}")


if __name__ == "__main__":
    args = sys.argv[1:]
    for flag, lang in (("--en", "en"), ("--zh", "zh")):
        if flag in args:
            LANG = lang
            args.remove(flag)
    keys = [k.upper() for k in args] or list(STRATEGIES)
    for k in keys:
        make_video(k)
