"""左右對照影片：左邊策略 A（各自去最近的），右邊策略 E（整數規劃＋預報＋走不完就留在家）。
動態淹水：水隨著雨慢慢漲、道路一條條封閉。

需要：cairocffi、ffmpeg（和 make_video.py 一樣）
用法（在 notebooks 資料夾，先跑完 09）：
    python ../src/make_compare_video.py
畫面：上方標題與時鐘，左右兩張地圖同一時間點並排；最後一張比較表。
"""
import math, os, subprocess, sys

import numpy as np
import pandas as pd
import cairocffi as cairo
import matplotlib.pyplot as plt

import make_video as mv

W, H, FPS = 1920, 1080, 30
MAP = 930                       # 每張地圖的邊長（像素）
TOP = 112                       # 地圖上緣
LEFT_X, RIGHT_X = 20, W - 20 - MAP
mv.MAP, mv.H = MAP, MAP         # 讓 make_video 的繪圖函式用小一點的地圖尺寸
INK, MUTED, FAINT = mv.INK, mv.MUTED, mv.FAINT
GREEN, RED, ORANGE, CRIMSON, BLUE = mv.GREEN, mv.RED, mv.ORANGE, mv.CRIMSON, mv.BLUE
text, rounded = mv.text, mv.rounded


class Side:
    """一邊的地圖：沿用 make_video.Renderer 的地圖、居民和收容所畫法。"""

    def __init__(self, trace, gpkg, title, subtitle, color):
        self.r = mv.Renderer(trace, gpkg)
        self.title, self.subtitle, self.color = title, subtitle, color
        self.last = len(self.r.t) - 1
        st = self.r.state
        moving_or_wait = ((st == 0) | (st == 1)).sum(axis=1)
        self.done_i = int(np.argmax(moving_or_wait == 0)) if (moving_or_wait == 0).any() else self.last
        self.done_min = self.r.t[self.done_i] / 60

    def draw(self, ctx, x0, k):
        """畫第 k 個時間步（超過模擬長度就停在最後一格）。"""
        i = min(k, self.last)
        r = self.r
        ctx.save()
        ctx.translate(x0, TOP)
        ctx.rectangle(0, 0, MAP, MAP); ctx.clip()
        if r.dynamic:
            r.draw_roads(ctx, r.rain_mm[i])
        r.draw_agents(ctx, i)
        r.draw_shelters(ctx, i)
        self.card(ctx, i, k)
        ctx.restore()
        ctx.rectangle(x0, TOP, MAP, MAP); ctx.set_source_rgb(0.8, 0.79, 0.75); ctx.set_line_width(1); ctx.stroke()

    def card(self, ctx, i, k):
        """右下角的資訊卡（地圖右下比較空，不會蓋到收容所）。"""
        r = self.r
        st = r.state[i]
        ppa = r.ppa
        w, h = 372, 258
        x, y = MAP - w - 16, MAP - h - 16
        rounded(ctx, x, y, w, h, 14); ctx.set_source_rgb(1, 1, 1); ctx.fill_preserve()
        ctx.set_source_rgb(0.82, 0.81, 0.77); ctx.set_line_width(1); ctx.stroke()
        ctx.rectangle(x, y + 14, 6, 52); ctx.set_source_rgb(*self.color); ctx.fill()
        text(ctx, self.title, x + 22, y + 40, 25, INK, bold=True)
        text(ctx, self.subtitle, x + 22, y + 66, 16, MUTED)
        arrived = (st == 2).sum()
        if r.dynamic:
            route = ((st == 3) & (r.reason == "route")).sum()
            home = ((st == 4) | ((st == 3) & (r.reason == "home"))).sum()
            rows = [("已抵達收容所", f"{arrived * ppa:,} 人", GREEN),
                    ("途中受困（困在水裡）", f"{route * ppa:,} 人", (0.86, 0.12, 0.12)),
                    ("留在家等救援", f"{home * ppa:,} 人", BLUE)]
        else:
            need = r.n - (st == 3).sum()
            rows = [("已抵達", f"{arrived * ppa:,} 人（{arrived / need * 100:.0f}%）", GREEN),
                    ("移動中", f"{(st == 1).sum() * ppa:,} 人", ORANGE),
                    ("額滿收容所", f"{int((r.occ[i] >= r.cap).sum())} 處", RED)]
        for j, (lab, val, col) in enumerate(rows):
            yy = y + 102 + j * 34
            ctx.arc(x + 30, yy - 7, 6, 0, 2 * math.pi); ctx.set_source_rgb(*col); ctx.fill()
            text(ctx, lab, x + 46, yy, 18, MUTED)
            text(ctx, val, x + w - 20, yy, 22, INK, bold=True, anchor="right")
        by = y + h - 58
        if k >= self.done_i:
            rounded(ctx, x + 16, by, w - 32, 44, 10); ctx.set_source_rgb(*GREEN); ctx.fill()
            text(ctx, f"全部抵達　{self.done_min:.0f} 分鐘", x + w / 2, by + 31, 23, (1, 1, 1), bold=True, anchor="center")
        else:
            rounded(ctx, x + 16, by, w - 32, 44, 10); ctx.set_source_rgb(0.94, 0.93, 0.90); ctx.fill()
            text(ctx, "還有人在路上…", x + w / 2, by + 30, 20, MUTED, anchor="center")


def blank():
    buf = np.zeros((H, W, 4), dtype=np.uint8)
    buf[...] = (242, 241, 237, 255)
    surf = cairo.ImageSurface.create_for_data(memoryview(buf.reshape(-1)), cairo.FORMAT_ARGB32, W, H)
    return buf, cairo.Context(surf)


def paste_maps(buf, left, right, k=0):
    for x0, side in ((LEFT_X, left), (RIGHT_X, right)):
        r = side.r
        m = r.flood_map(r.rain_mm[min(k, side.last)]) if r.dynamic else r.full_map
        buf[TOP:TOP + MAP, x0:x0 + MAP, 0] = m[..., 2]
        buf[TOP:TOP + MAP, x0:x0 + MAP, 1] = m[..., 1]
        buf[TOP:TOP + MAP, x0:x0 + MAP, 2] = m[..., 0]


def header(ctx, minutes):
    text(ctx, "同一場淹水，兩種疏散方式", LEFT_X, 56, 38, INK, bold=True)
    text(ctx, "新竹市東區・24 小時 350 mm 降雨情境・35,830 位居民需疏散（1 點 ＝ 10 人）", LEFT_X, 94, 19, MUTED)
    w = text(ctx, "分鐘", W - 20, 62, 22, MUTED, anchor="right")
    w2 = text(ctx, f"{round(minutes)}", W - 20 - w - 10, 62, 52, INK, bold=True, anchor="right")
    text(ctx, "疏散通知後經過", W - 20 - w - 10 - w2 - 18, 50, 18, MUTED, anchor="right")
    # 圖例
    x, y = W - 20 - 860, 98
    for kind, col, lab in (("dot", ORANGE, "移動中"), ("dot", CRIMSON, "65 歲以上"), ("x", (0.86, 0.12, 0.12), "途中受困"),
                           ("sq", BLUE, "留在家"), ("ring", GREEN, "收容所"), ("line", (0.75, 0.15, 0.18), "封閉道路")):
        ctx.new_path(); ctx.set_source_rgb(*col)
        if kind == "dot":
            ctx.arc(x + 6, y - 6, 4.5, 0, 2 * math.pi); ctx.fill()
        elif kind == "ring":
            ctx.set_line_width(2); ctx.arc(x + 6, y - 6, 6, 0, 2 * math.pi); ctx.stroke()
        elif kind == "disc":
            ctx.arc(x + 6, y - 6, 6, 0, 2 * math.pi); ctx.fill()
        elif kind == "x":
            ctx.set_line_width(2.4); ctx.move_to(x + 1, y - 11); ctx.line_to(x + 11, y - 1)
            ctx.move_to(x + 1, y - 1); ctx.line_to(x + 11, y - 11); ctx.stroke()
        elif kind == "sq":
            ctx.rectangle(x + 1, y - 11, 10, 10); ctx.fill()
        else:
            ctx.set_line_width(4); ctx.move_to(x - 2, y - 6); ctx.line_to(x + 16, y - 6); ctx.stroke()
        x += 26 + text(ctx, lab, x + 22, y, 16, MUTED) + 26


def frame(left, right, k):
    buf, ctx = blank()
    paste_maps(buf, left, right, k)
    header(ctx, left.r.t[min(k, left.last)] / 60)
    left.draw(ctx, LEFT_X, k)
    right.draw(ctx, RIGHT_X, k)
    return buf


def summary(left, right, table):
    buf = frame(left, right, left.last)
    surf = cairo.ImageSurface.create_for_data(memoryview(buf.reshape(-1)), cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    ctx.rectangle(0, TOP, W, MAP); ctx.set_source_rgba(0.95, 0.95, 0.93, 0.82); ctx.fill()
    cols = list(table.columns)
    bw, bh = 1500, 150 + 62 * len(table)
    bx, by = (W - bw) / 2, TOP + (MAP - bh) / 2
    rounded(ctx, bx, by, bw, bh, 18); ctx.set_source_rgb(1, 1, 1); ctx.fill_preserve()
    ctx.set_source_rgb(0.8, 0.79, 0.75); ctx.set_line_width(1.5); ctx.stroke()
    text(ctx, "五種策略比較", bx + 44, by + 62, 32, INK, bold=True)
    n = len(cols)
    cx = [bx + 470 + j * (bw - 520) / n for j in range(n)]
    short = {"A": "各自去最近", "B": "App 預約", "C": "整數規劃", "D": "＋預報先撤", "E": "＋走不完留家"}
    for x, hd in zip(cx, cols):
        col = BLUE if hd == cols[-1] else MUTED
        text(ctx, f"{hd} {short.get(hd, '')}", x + 100, by + 116, 19, col, bold=True, anchor="right")
    for j, (lab, row) in enumerate(table.iterrows()):
        yy = by + 178 + 62 * j
        ctx.set_source_rgb(0.9, 0.89, 0.86); ctx.set_line_width(1)
        ctx.move_to(bx + 44, yy - 42); ctx.line_to(bx + bw - 44, yy - 42); ctx.stroke()
        text(ctx, lab, bx + 44, yy, 22, MUTED)
        for x, c in zip(cx, cols):
            best = c == cols[-1]
            text(ctx, row[c], x + 100, yy, 26 if best else 24, BLUE if best else INK, bold=best, anchor="right")
    return buf


def encode(fn, out, n):
    tmp = out[:-4] + ".tmp.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", tmp]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k in range(n):
        pr.stdin.write(np.ascontiguousarray(fn(k)[..., [2, 1, 0]]).tobytes())
    pr.stdin.close()
    if pr.wait() != 0:
        raise RuntimeError("ffmpeg failed: " + out)
    os.replace(tmp, out)


def still(img, out, seconds):
    png = out[:-4] + ".png"
    plt.imsave(png, img[..., [2, 1, 0]])
    tmp = out[:-4] + ".tmp.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", png, "-vf",
                    f"format=yuv420p,loop=-1:1,trim=duration={seconds}", "-c:v", "libx264", "-crf", "20",
                    "-preset", "veryfast", "-pix_fmt", "yuv420p", tmp], check=True)
    os.replace(tmp, out)
    os.remove(png)


if __name__ == "__main__":
    out_dir = "../outputs"
    gpkg = "../data/processed/scenario_350mm.gpkg"
    out = os.path.join(out_dir, "abm_compare.mp4")
    left = Side(os.path.join(out_dir, "dyn_A_trace.npz"), gpkg,
                "A 現況：各自去最近的", "到了才知道滿了，路也可能半路淹掉", (0.53, 0.53, 0.50))
    right = Side(os.path.join(out_dir, "dyn_E_trace.npz"), gpkg,
                 "E 統籌分派＋看預報", "走不完就留在家，不冒險出門", BLUE)

    # 最後的比較表：五種策略的軌跡都讀進來算
    res = {}
    for k in "ABCDE":
        d = np.load(os.path.join(out_dir, f"dyn_{k}_trace.npz"), allow_pickle=True)
        st, reason, t = d["state"], d["strand_reason"], d["t"]
        active = ((st == 0) | (st == 1)).sum(axis=1)
        done = t[np.argmax(active == 0)] / 60 if (active == 0).any() else t[-1] / 60
        last = st[-1]
        res[k] = {"全部抵達收容所": f"{done:.0f} 分",
                  "途中受困（困在水裡）": f"{int(((last == 3) & (reason == 'route')).sum()) * 10:,} 人",
                  "留在家等救援": f"{int(((last == 4) | ((last == 3) & (reason == 'home'))).sum()) * 10:,} 人",
                  "抵達收容所": f"{int((last == 2).sum()) * 10:,} 人"}
    table = pd.DataFrame(res)
    table = table.loc[["途中受困（困在水裡）", "留在家等救援", "抵達收容所", "全部抵達收容所"]]

    n = left.last + 1 + FPS            # 跑完左邊，再停 1 秒
    parts = [os.path.join(out_dir, f"_cmp{k}.mp4") for k in "ab"]
    encode(lambda k: frame(left, right, k), parts[0], n)
    still(summary(left, right, table), parts[1], 6)
    lst = os.path.join(out_dir, "_cmp_list.txt")
    with open(lst, "w") as fh:
        for p in parts:
            fh.write(f"file '{os.path.abspath(p)}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out],
                   check=True)
    for p in parts + [lst]:
        os.remove(p)
    print("影片已存到", out)
