"""把 ABM 軌跡畫成影片（1920x1080, 30 fps）。

需要：cairocffi、ffmpeg（conda install -c conda-forge ffmpeg cairocffi）
用法（在 notebooks 資料夾）：
    python ../src/make_video.py
畫面：左邊地圖，右邊資訊面板。三段：降雨累積（示意）→ 疏散過程 → 結果摘要。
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
RAIN_MM = 350
WARN_MMH = 40   # 發布疏散的時雨量門檻（參考值：東站時雨量 44.5 mm 曾發布二級警戒；新竹市側溝設計約 40 mm/h）


def intensity(h):
    """示意雨型：h = 距離發布疏散通知的小時數（負的是之前）。回傳時雨量 mm/h。
    前段穩定降雨，通知前 3 小時增強到 40 mm/h，之後衝到約 75 mm/h 的峰值再減弱
    （峰值參考 2026/6/26 新竹豪雨時雨量 74.5 mm）。整體 24 小時累積 350 mm。"""
    pts = [(-21.5, BASE_MMH), (-3, BASE_MMH), (0, WARN_MMH), (0.5, 75), (1, 60), (2, 40), (2.5, 25)]
    return float(np.interp(h, [p[0] for p in pts], [p[1] for p in pts]))


def _calibrate():
    """調整前段的平穩雨量，讓 -21.5 到 +2.5 小時（共 24 小時）的累積剛好 350 mm。"""
    global BASE_MMH
    lo, hi = 0.0, 30.0
    for _ in range(50):
        BASE_MMH = (lo + hi) / 2
        tot = cumulative(2.5)
        lo, hi = (BASE_MMH, hi) if tot < RAIN_MM else (lo, BASE_MMH)


def cumulative(h):
    xs = np.linspace(-21.5, h, 600)
    return float(np.trapezoid([intensity(x) for x in xs], xs)) if h > -21.5 else 0.0


BASE_MMH = 5.0
_calibrate()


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
    return ext, base, floods, closed, slowed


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
    def __init__(self, trace_path, gpkg):
        d = np.load(trace_path, allow_pickle=True)
        self.t, self.xy, self.state, self.occ = d["t"], d["xy"], d["state"], d["occ"]
        self.cap, self.elderly = d["capacity"], d["elderly"]
        self.sxy, self.sname, self.ppa = d["shelter_xy"], d["shelter_name"], int(d["people_per_agent"])
        self.n = self.xy.shape[1]
        self.ext, self.base, self.floods, self.closed, self.slowed = render_layers(gpkg, np.vstack([self.xy[0], self.sxy]))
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
            lab = f"{self.sname[s]}{'  額滿' if full else ''}"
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
        text(ctx, "新竹市東區 淹水疏散模擬", X0, 88, 40, INK, bold=True)
        text(ctx, "24 小時 350 mm 降雨情境｜Agent-based model（Mesa）", X0, 124, 21, MUTED)

        # 雨量：時雨量（含警戒門檻）與累積雨量
        y = 180
        for col_x, lab, val, unit, vmax, frac_mark in ((X0, "時雨量", mmh, "mm/h", 80, WARN_MMH / 80),
                                                    (X0 + 390, "累積雨量", cum, "mm", RAIN_MM, None)):
            text(ctx, lab, col_x, y, 19, MUTED)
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
                text(ctx, f"疏散門檻 {WARN_MMH} mm/h", mx, y + 104, 14, INK, anchor="center")
        text(ctx, "雨型為示意（峰值參考 2026/6/26 新竹豪雨時雨量約 75 mm）；淹水範圍為 350 mm 情境預估", X0, y + 134, 14, FAINT)

        # 時鐘
        y = 360
        text(ctx, "疏散通知後經過" if phase != "rain" else "距離發布疏散通知", X0, y, 19, MUTED)
        if phase == "rain":
            clock = "發布通知" if abs(hour) < 0.05 else f"−{abs(hour):.1f} 小時"
        else:
            m = hour * 60
            clock = f"{int(m) // 60}:{int(m) % 60:02d}"
        text(ctx, clock, X0, y + 52, 48, INK, bold=True)

        # 計數
        st = self.state[i] if phase != "rain" else np.zeros(self.n)
        counts = [("已抵達收容所", (st == 2).sum(), GREEN), ("移動中", (st == 1).sum(), ORANGE),
                  ("等待出發", (st == 0).sum(), FAINT), ("受困・走不出去", (st == 3).sum(), CRIMSON)]
        y = 465
        for j, (lab, c, col) in enumerate(counts):
            cx, cy = X0 + (j % 2) * 390, y + (j // 2) * 86
            ctx.arc(cx + 8, cy - 7, 7, 0, 2 * math.pi); ctx.set_source_rgb(*col); ctx.fill()
            text(ctx, lab, cx + 24, cy, 18, MUTED)
            text(ctx, "—" if phase == "rain" else f"{int(c) * self.ppa:,} 人", cx, cy + 40, 32, INK, bold=True)

        # 疏散曲線
        gx, gy, gw, gh = X0, 680, R - X0, 150
        text(ctx, "已抵達比例", gx, gy - 14, 18, MUTED)
        ctx.set_source_rgb(0.85, 0.84, 0.80); ctx.set_line_width(1)
        for p in (0, 0.5, 1):
            ctx.move_to(gx, gy + gh * (1 - p)); ctx.line_to(gx + gw, gy + gh * (1 - p))
        ctx.stroke()
        for p in (0.5, 1):
            text(ctx, f"{int(p * 100)}%", gx + gw, gy + gh * (1 - p) - 5, 13, FAINT, anchor="right")
        T = self.t[-1]
        for m in range(0, int(T / 60) + 1, 30):
            text(ctx, f"{m} 分", gx + gw * m * 60 / T, gy + gh + 20, 13, FAINT, anchor="center")
        if phase != "rain":
            ctx.set_source_rgb(*BLUE); ctx.set_line_width(3)
            for k in range(0, i + 1, 3):
                xx, yy = gx + gw * self.t[k] / T, gy + gh * (1 - self.curve[k])
                ctx.line_to(xx, yy) if k else ctx.move_to(xx, yy)
            ctx.stroke()

        # 圖例（兩列）
        rows = [[("dot", ORANGE, "移動中居民"), ("dot", CRIMSON, "65 歲以上"), ("x", (0.31, 0.07, 0.07), "受困居民"),
                 ("ring", GREEN, "收容所（扇形＝已使用）")],
                [("disc", RED, "額滿收容所"), ("line", (0.75, 0.15, 0.18), "封閉道路（水深 ≥ 0.5 m）"),
                 ("dash", (0.83, 0.33, 0.49), "降速道路"), ("box", (0.52, 0.72, 0.92), "淹水範圍")]]
        for r_i, row in enumerate(rows):
            yy = 900 + r_i * 32
            cx = X0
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
                elif kind == "box":
                    ctx.rectangle(cx - 1, yy - 12, 14, 12); ctx.fill()
                cx += 22 + text(ctx, lab, cx + 20, yy, 15, MUTED) + 22
        text(ctx, "1 點 ＝ 10 人。疏散門檻為參考值：東站時雨量 44.5 mm 時曾發布二級淹水警戒，市區側溝設計約 40 mm/h。", X0, 990, 13, FAINT)
        text(ctx, "資料：經濟部水利署、內政部消防署、內政部、© OpenStreetMap contributors", X0, 1012, 13, FAINT)

    def banner(self, ctx, s, alpha):
        if alpha <= 0:
            return
        ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); ctx.set_font_size(30)
        w = ctx.text_extents(s)[4]
        rounded(ctx, 30, 30, w + 44, 62, 12); ctx.set_source_rgba(0.17, 0.17, 0.16, 0.82 * alpha); ctx.fill()
        ctx.move_to(52, 72); ctx.set_source_rgba(1, 1, 1, alpha); ctx.show_text(s)

    # ---- 三段 ----
    PRE_H = 6.0   # 降雨段影片涵蓋「發布通知前 6 小時」到發布通知

    def frame_rain(self, f, nf):
        p = f / (nf - 1)
        hour = -self.PRE_H * max(0.0, 1 - p / 0.86)   # 最後 14% 的畫面停在發布通知那一刻
        reveal = ease(np.clip((p - 0.86) / 0.14, 0, 1))   # 發布通知時，預估淹水與封閉道路出現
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
            self.banner(ctx, f"降雨中（時雨量 {intensity(hour):.0f} mm/h）", 1.0)
        else:
            self.banner(ctx, f"時雨量達 {WARN_MMH} mm/h，發布疏散通知", 1.0)
        return buf

    def frame_evac(self, i):
        buf, surf, ctx = self.surface(self.full_map)
        sec = i / FPS
        hour = self.t[i] / 3600
        self.draw_rain(ctx, i + 400, intensity(hour))
        self.draw_agents(ctx, i)
        self.draw_shelters(ctx, i)
        self.panel(ctx, hour, i, "evac")
        if sec < 3.5:
            self.banner(ctx, "預估淹水範圍：紅線道路封閉，居民走最近且走得到的收容所", max(0, min(1, 3.5 - sec)))
        return buf

    def frame_summary(self, lines):
        i = len(self.t) - 1
        buf = self.frame_evac(i)
        surf = cairo.ImageSurface.create_for_data(memoryview(buf.reshape(-1)), cairo.FORMAT_ARGB32, W, H)
        ctx = cairo.Context(surf)
        ctx.rectangle(0, 0, MAP, H); ctx.set_source_rgba(1, 1, 1, 0.72); ctx.fill()
        bx, by, bw, bh = 140, 250, 800, 120 + 58 * len(lines)
        rounded(ctx, bx, by, bw, bh, 18); ctx.set_source_rgb(1, 1, 1); ctx.fill_preserve()
        ctx.set_source_rgb(0.8, 0.79, 0.75); ctx.set_line_width(1.5); ctx.stroke()
        text(ctx, "基準情境結果：各自去最近的收容所", bx + 40, by + 70, 30, INK, bold=True)
        for j, (lab, val, col) in enumerate(lines):
            yy = by + 135 + 58 * j
            text(ctx, lab, bx + 40, yy, 24, MUTED)
            text(ctx, val, bx + bw - 40, yy, 28, col, bold=True, anchor="right")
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


if __name__ == "__main__":
    import pandas as pd
    trace = sys.argv[1] if len(sys.argv) > 1 else "../outputs/abm_baseline_trace.npz"
    gpkg = sys.argv[2] if len(sys.argv) > 2 else "../data/processed/scenario_350mm.gpkg"
    out = sys.argv[3] if len(sys.argv) > 3 else "../outputs/abm_baseline.mp4"
    R = Renderer(trace, gpkg)
    tmpdir = os.path.dirname(out) or "."
    nA, nB = 8 * FPS, len(R.t)
    a, b, c = (os.path.join(tmpdir, f"_scene{k}.mp4") for k in "abc")
    encode(lambda f: R.frame_rain(f, nA), a, nA)
    encode(R.frame_evac, b, nB)

    st_last = R.state[-1]
    arr = R.curve
    def t_at(p):
        k = np.argmax(arr >= p); return f"{math.ceil(R.t[k] / 60)} 分鐘" if arr[-1] >= p else "—"
    lines = [
        ("需疏散人數", f"{R.n * R.ppa:,} 人", INK),
        ("一半的人抵達", t_at(0.5), INK),
        ("80% 的人抵達", t_at(0.8), INK),
        ("受困、走不出去", f"{(st_last == 3).sum() * R.ppa:,} 人", CRIMSON),
        ("額滿的收容所", f"{int((R.occ[-1] >= R.cap).sum())} 處", RED),
        ("所有收容所剩餘空位", f"{int(np.clip(R.cap - R.occ[-1], 0, None).sum()) * R.ppa:,} 個", GREEN),
    ]
    still = R.frame_summary(lines)
    png = os.path.join(tmpdir, "_summary.png")
    plt.imsave(png, still[..., [2, 1, 0]])
    tmp = c[:-4] + ".tmp.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", png, "-vf",
                    "format=yuv420p,loop=-1:1,trim=duration=5", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", tmp], check=True)
    os.replace(tmp, c)
    lst = os.path.join(tmpdir, "_list.txt")
    with open(lst, "w") as fh:
        for p in (a, b, c):
            fh.write(f"file '{os.path.abspath(p)}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out], check=True)
    for p in (a, b, c, lst, png):
        os.remove(p)
    print("影片已存到", out)
