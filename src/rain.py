"""示意雨型（24 小時 350 mm），影片和動態淹水模型共用。

h = 距離「時雨量達 40 mm/h、發布疏散通知」的小時數（負的是之前）。
前段穩定降雨，通知前 3 小時增強到 40 mm/h，之後衝到約 75 mm/h 的峰值再減弱
（峰值參考 2026/6/26 新竹豪雨時雨量 74.5 mm）。從 -21.5 到 +2.5 小時，共 24 小時累積 350 mm。
"""
import numpy as np

RAIN_MM = 350
WARN_MMH = 40      # 發布疏散的時雨量門檻（參考值：東站時雨量 44.5 mm 曾發布二級警戒；新竹市側溝設計約 40 mm/h）
START_H, END_H = -21.5, 2.5
BASE_MMH = 5.0


def intensity(h):
    """時雨量 mm/h；降雨結束（+2.5 小時）之後是 0。"""
    if h > END_H:
        return 0.0
    pts = [(START_H, BASE_MMH), (-3, BASE_MMH), (0, WARN_MMH), (0.5, 75), (1, 60), (2, 40), (END_H, 25)]
    return float(np.interp(h, [p[0] for p in pts], [p[1] for p in pts]))


def cumulative(h):
    """從降雨開始到 h 的累積雨量 mm。"""
    h = min(h, END_H)
    if h <= START_H:
        return 0.0
    xs = np.linspace(START_H, h, 600)
    ys = [intensity(x) for x in xs]
    return float(np.trapezoid(ys, xs)) if hasattr(np, "trapezoid") else float(np.trapz(ys, xs))


def _calibrate():
    """調整前段的平穩雨量，讓 24 小時累積剛好 RAIN_MM。"""
    global BASE_MMH
    lo, hi = 0.0, 30.0
    for _ in range(50):
        BASE_MMH = (lo + hi) / 2
        lo, hi = (BASE_MMH, hi) if cumulative(END_H) < RAIN_MM else (lo, BASE_MMH)


_calibrate()
