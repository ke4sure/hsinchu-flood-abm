"""五種策略的總結圖（和影片結尾同樣的風格）：outputs/strategy_summary.png
用法（在 notebooks 資料夾，先跑完 09）：python ../src/make_summary_card.py
"""
import os
import numpy as np
import cairocffi as cairo
import matplotlib.pyplot as plt
import make_video as mv

W, H = 1600, 640
NAMES = {"A": "各自去最近的", "B": "App 預約", "C": "整數規劃", "D": "＋預報、先撤", "E": "＋走不完留家"}
RED = (0.86, 0.12, 0.12)


def results(out_dir):
    res = {}
    for k in "ABCDE":
        d = np.load(os.path.join(out_dir, f"dyn_{k}_trace.npz"), allow_pickle=True)
        st, reason, t = d["state"], d["strand_reason"], d["t"]
        active = ((st == 0) | (st == 1)).sum(axis=1)
        done = t[np.argmax(active == 0)] / 60 if (active == 0).any() else t[-1] / 60
        last = st[-1]
        res[k] = dict(route=int(((last == 3) & (reason == "route")).sum()) * 10,
                      home=int(((last == 4) | ((last == 3) & (reason == "home"))).sum()) * 10,
                      arrived=int((last == 2).sum()) * 10, done=round(done))
    return res


def draw(res, out):
    buf = np.zeros((H, W, 4), dtype=np.uint8)
    buf[...] = 255
    surf = cairo.ImageSurface.create_for_data(memoryview(buf.reshape(-1)), cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    T = mv.text
    T(ctx, "同一場淹水，五種疏散策略", 60, 78, 38, mv.INK, bold=True)
    T(ctx, "新竹市東區・24 小時 350 mm・35,830 人需疏散；每個策略都在前一個的基礎上多做一件事", 60, 118, 20, mv.MUTED)
    rows = [("途中受困（困在水裡）", "route", "人", RED),
            ("留在家等救援", "home", "人", mv.MUTED),
            ("抵達收容所", "arrived", "人", mv.MUTED),
            ("全部抵達收容所", "done", "分鐘", mv.MUTED)]
    x0, colw = 470, 220
    for j, k in enumerate("ABCDE"):
        x = x0 + j * colw + colw - 20
        col = mv.BLUE if k == "E" else mv.INK
        T(ctx, k, x, 190, 34, col, bold=True, anchor="right")
        T(ctx, NAMES[k], x, 222, 18, mv.BLUE if k == "E" else mv.MUTED, anchor="right")
    for i, (lab, key, unit, col) in enumerate(rows):
        y = 300 + i * 82
        ctx.set_source_rgb(0.9, 0.89, 0.86); ctx.set_line_width(1)
        ctx.move_to(60, y - 50); ctx.line_to(W - 60, y - 50); ctx.stroke()
        T(ctx, lab, 60, y, 24, mv.INK if key == "route" else mv.MUTED, bold=key == "route")
        vals = [res[k][key] for k in "ABCDE"]
        # 途中受困：畫一條長度和人數成比例的紅條，一眼看出差距
        for j, k in enumerate("ABCDE"):
            x = x0 + j * colw + colw - 20
            v = res[k][key]
            if key == "route":
                bw = (colw - 40) * v / max(vals)
                ctx.rectangle(x - bw, y + 12, bw, 8); ctx.set_source_rgb(*RED); ctx.fill()
            big = key == "route"
            T(ctx, f"{v:,} {unit}", x, y, 30 if big else 24, RED if big else (mv.BLUE if k == "E" else mv.INK),
              bold=big or k == "E", anchor="right")
    T(ctx, "1 點 ＝ 10 人。途中受困：出發時路還通，走到一半水漲到 0.5 m 以上；"
           "留在家：路斷了出不了門，或判斷路線來不及走完而垂直避難", 60, H - 40, 17, mv.FAINT)
    plt.imsave(out, buf[..., [2, 1, 0]])
    print("已存到", out)


if __name__ == "__main__":
    draw(results("../outputs"), "../outputs/strategy_summary.png")
