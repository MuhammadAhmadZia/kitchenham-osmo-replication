"""Methodology figures for the study (Fig. 1 overview, Fig. 2 methodology).

Numbers in Fig. 1 are read from the result tables, so a rerun stays consistent.
Icons come from Font Awesome Free (pip install fontawesomefree); if it is not
installed, plain drawn circles with letters are used instead.
"""
import glob
import os
import sys
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

NAVY, TEAL, BLUE, AMBER, GREEN, RED, SLATE = "#1B3A5C", "#1F7A8C", "#2E6F9E", "#C9820A", "#2F8A6A", "#B5473A", "#5B6B7B"
INK, MUTED, LINE = "#1F2D3A", "#4A5866", "#C9D3DD"
TINT = {NAVY: "#EDF2F7", TEAL: "#EAF4F6", BLUE: "#ECF3F9", AMBER: "#FBF4E6", GREEN: "#EAF5F0", RED: "#F8ECEA", SLATE: "#F0F2F4"}

ICONS = {"building": "\uf1ad", "laptop-code": "\uf5fc", "database": "\uf1c0", "circle-question": "\uf059",
         "clock-rotate-left": "\uf1da", "scale-balanced": "\uf24e", "triangle-exclamation": "\uf071",
         "arrows-up-down": "\uf07d", "chart-column": "\ue0e3", "gears": "\uf085", "handshake": "\uf2b5",
         "filter": "\uf0b0", "layer-group": "\uf5fd", "robot": "\uf544", "bullseye": "\uf140", "table": "\uf0ce",
         "image": "\uf03e", "book": "\uf02d", "file-zipper": "\uf1c6", "lightbulb": "\uf0eb", "flask": "\uf0c3",
         "chevron-right": "\uf054", "circle-check": "\uf058", "shield-halved": "\uf3ed"}


def _fa_font():
    try:
        import fontawesomefree
        hits = glob.glob(os.path.join(os.path.dirname(fontawesomefree.__file__), "**", "fa-solid-900.ttf"), recursive=True)
        return FontProperties(fname=hits[0]) if hits else None
    except Exception:
        return None


FA = _fa_font()
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300})


class Canvas:
    """Axes in inch coordinates, with a record of text artists per card for layout checks."""

    def __init__(self, w, h):
        self.fig = plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1]); self.ax.set_xlim(0, w); self.ax.set_ylim(0, h); self.ax.axis("off")
        self.w, self.h = w, h; self.cards = []; self.texts = []

    def text(self, x, y, s, card=None, **kw):
        kw.setdefault("color", INK); kw.setdefault("fontsize", 6.8)
        t = self.ax.text(x, y, s, **kw); self.texts.append((t, card)); return t

    def icon(self, x, y, name, size=9, color="white", card=None, fallback=None):
        if FA is not None:
            t = self.ax.text(x, y, ICONS[name], fontproperties=FA, fontsize=size, color=color, ha="center", va="center")
        else:
            t = self.ax.text(x, y, fallback or name[0].upper(), fontsize=size * 0.8, color=color, ha="center",
                             va="center", fontweight="bold")
        self.texts.append((t, card)); return t

    def card(self, x, y, w, h, title, color, icon, head=0.3):
        cid = len(self.cards); self.cards.append((x, y, w, h, head))
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                         fc=TINT[color], ec=color, lw=0.9))
        self.ax.add_patch(FancyBboxPatch((x, y + h - head), w, head, boxstyle="round,pad=0,rounding_size=0.06",
                                         fc=color, ec=color, lw=0.9))
        self.ax.add_patch(Rectangle((x, y + h - head), w, head * 0.45, fc=color, ec="none"))
        self.icon(x + 0.19, y + h - head / 2, icon, size=8.5, card=("h", cid))
        self.text(x + 0.36, y + h - head / 2, title, card=("h", cid), color="white", fontsize=8, fontweight="bold",
                  va="center")
        return cid

    def arrow(self, p0, p1, color=SLATE, lw=1.3, ms=9, **kw):
        self.ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                          shrinkA=0, shrinkB=0, **kw))

    def check(self):
        """Every text must sit inside its card, and no two texts may overlap."""
        self.fig.canvas.draw(); r = self.fig.canvas.get_renderer(); inv = self.ax.transData.inverted()
        boxes, problems = [], []
        for t, cid in self.texts:
            if not t.get_text().strip():
                continue
            bb = t.get_window_extent(r); (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
            boxes.append((t.get_text()[:30], x0, y0, x1, y1))
            if x0 < -1e-3 or y0 < -1e-3 or x1 > self.w + 1e-3 or y1 > self.h + 1e-3:
                problems.append(f"outside canvas: {t.get_text()[:40]!r}")
            if cid is not None:
                hdr = isinstance(cid, tuple); cx, cy, cw, ch, hd = self.cards[cid[1] if hdr else cid]
                ytop = cy + ch - 0.005 if hdr else cy + ch - hd - 0.01
                if x0 < cx + 0.02 or x1 > cx + cw - 0.02 or y0 < cy + 0.01 or y1 > ytop:
                    problems.append(f"outside card {cid}: {t.get_text()[:40]!r} x {x0:.2f}-{x1:.2f} "
                                    f"(card {cx:.2f}-{cx+cw:.2f}) y {y0:.2f}-{y1:.2f} (card {cy:.2f}-{cy+ch:.2f})")
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[1] < b[3] - 0.01 and b[1] < a[3] - 0.01 and a[2] < b[4] - 0.01 and b[2] < a[4] - 0.01:
                    problems.append(f"overlap: {a[0]!r} / {b[0]!r}")
        return problems


def wrap(s, n):
    return "\n".join(textwrap.wrap(s, n))


def bullets(cv, x, y, items, cid, width, fs=6.8, gap=0.06, dot=TEAL):
    """Bulleted, wrapped list; returns the y below the last item."""
    lh = fs / 72 * 1.22; nchar = int((width - 0.14) / (fs / 72 * 0.56))
    for it in items:
        txt = wrap(it, nchar); n = txt.count("\n") + 1
        cv.ax.add_patch(Circle((x + 0.035, y - lh * 0.5), 0.022, color=dot, lw=0))
        cv.text(x + 0.11, y, txt, card=cid, fontsize=fs, va="top", linespacing=1.22)
        y -= n * lh + gap
    return y


# ----------------------------------------------------------------------------- Fig. 1

def _numbers(tables):
    T2 = pd.read_csv(os.path.join(tables, "T2_chronological.csv")).set_index("model")
    T10 = pd.read_csv(os.path.join(tables, "T10_randomcv_common_cohort.csv"))
    T6 = pd.read_csv(os.path.join(tables, "T6_overrun.csv"))
    T7 = pd.read_csv(os.path.join(tables, "T7_conformal.csv")).set_index(["method", "level"])
    V, R = "Vendor estimate, split conformal", "RF size-based, jackknife+-after-bootstrap"
    RH = "RF hybrid, jackknife+-after-bootstrap"
    size = T2[T2.feature_set == "S+D"].MdMRE; hyb = T2[T2.feature_set == "H"].MdMRE
    o = T6[(T6.threshold.str.startswith(">1.25")) & (T6.model == "LogReg L2")].iloc[0]
    olsh = T10[(T10.model == "OLS") & (T10.feature_set == "H")].iloc[0]
    return {"vendor": T2.loc["Vendor", "MdMRE"], "vendor_p25": T2.loc["Vendor", "Pred25"],
            "size_best": size.min(), "size_name": size.idxmin().split(" [")[0],
            "hyb_best": hyb.min(), "hyb_name": hyb.idxmin().split(" [")[0],
            "cv_olsh": olsh.randomCV_on108, "chrono_olsh": olsh.time_ordered_on108,
            "vendor_108": T10[T10.model == "Vendor"].randomCV_on108.iloc[0],
            "auc": o.AUC, "auc_lo": o.AUC_lo, "auc_hi": o.AUC_hi,
            "v_cov": T7.loc[(V, 80), "coverage"], "v_w": T7.loc[(V, 80), "median_width_ratio"],
            "r_cov": T7.loc[(R, 80), "coverage"], "r_w": T7.loc[(R, 80), "median_width_ratio"],
            "h_cov": T7.loc[(RH, 80), "coverage"], "h_w": T7.loc[(RH, 80), "median_width_ratio"],
            "v_cov90": T7.loc[(V, 90), "coverage"], "v_w90": T7.loc[(V, 90), "median_width_ratio"]}


def fig1(tables, path):
    N = _numbers(tables)
    W, H = 7.0, 3.95
    cv = Canvas(W, H); top = H - 0.05; bot = 0.05; ch = top - bot
    cols = [(0.05, 2.2), (2.4, 2.2), (4.75, 2.2)]
    for (x, w), nxt in zip(cols[:-1], cols[1:]):
        cv.icon((x + w + nxt[0]) / 2, bot + ch / 2, "chevron-right", size=11, color=SLATE)

    # ---- Problem
    x, w = cols[0]; c = cv.card(x, bot, w, ch, "Problem", NAVY, "handshake")
    yc = top - 0.68; xl, xr = x + 0.5, x + w - 0.55
    for xx, ic, lab in [(xl, "building", "Client"), (xr, "laptop-code", "Vendor")]:
        cv.ax.add_patch(Circle((xx, yc), 0.21, fc=NAVY, ec="none"))
        cv.icon(xx, yc, ic, size=10, card=c)
        cv.text(xx, yc - 0.27, lab, card=c, ha="center", va="top", fontsize=6.8, fontweight="bold")
    cv.arrow((xr - 0.25, yc + 0.07), (xl + 0.25, yc + 0.07), color=AMBER, lw=1.2, ms=7)
    cv.arrow((xl + 0.25, yc - 0.07), (xr - 0.25, yc - 0.07), color=SLATE, lw=1.2, ms=7)
    cv.text((xl + xr) / 2, yc + 0.11, "first estimate", card=c, ha="center", va="bottom", fontsize=6.3, color=AMBER, fontweight="bold")
    cv.text((xl + xr) / 2, yc - 0.11, "budget, SLA", card=c, ha="center", va="top", fontsize=6.3, color=MUTED)
    y = yc - 0.55
    cv.text(x + 0.12, y, wrap("In software outsourcing the vendor estimates each project's effort before "
                              "it starts. The client sets budget, staffing and SLA buffers around that number.", 42),
            card=c, va="top", fontsize=6.8, linespacing=1.25)
    qy0, qh = bot + 0.98, 0.88
    cv.ax.add_patch(FancyBboxPatch((x + 0.1, qy0), w - 0.2, qh, boxstyle="round,pad=0,rounding_size=0.05",
                                   fc="white", ec=AMBER, lw=0.9))
    cv.icon(x + 0.27, qy0 + qh - 0.17, "circle-question", size=9, color=AMBER, card=c)
    cv.text(x + 0.42, qy0 + qh - 0.17, "Research question", card=c, va="center", fontsize=6.8, fontweight="bold", color=AMBER)
    cv.text(x + 0.18, qy0 + qh - 0.31, wrap("Can ML trained only on projects already finished beat the vendor's "
                                            "first estimate? If not, can it size the buffer?", 40),
            card=c, va="top", fontsize=6.6, linespacing=1.22)
    cv.icon(x + 0.26, bot + 0.62, "database", size=10, color=NAVY, card=c)
    cv.text(x + 0.45, bot + 0.75, "Kitchenham data (CSC)", card=c, va="top", fontsize=6.8, fontweight="bold")
    cv.text(x + 0.45, bot + 0.58, "145 projects, 6 clients,\n1994 to 1998; effort 219 to\n113,930 person-hours", card=c,
            va="top", fontsize=6.5, linespacing=1.2, color=MUTED)

    # ---- Approach
    x, w = cols[1]; c = cv.card(x, bot, w, ch, "Approach", TEAL, "gears")
    rows = [("clock-rotate-left", "Time-ordered evaluation",
             "Train only on projects finished before each one starts; 108 test projects"),
            ("scale-balanced", "ML versus the vendor",
             "8 learners on 3 feature sets; the hybrid set adds the vendor estimate"),
            ("triangle-exclamation", "Overrun warning",
             "Flag projects that end above 1.10, 1.25 or 1.50 times the estimate"),
            ("arrows-up-down", "Conformal buffers",
             "80% and 90% ranges around the vendor estimate versus around an ML model")]
    rh = (ch - 0.36) / 4
    for k, (ic, ttl, body) in enumerate(rows):
        yc = top - 0.36 - rh * (k + 0.5)
        if k:
            cv.ax.plot([x + 0.12, x + w - 0.12], [yc + rh / 2] * 2, color=LINE, lw=0.6)
        cv.ax.add_patch(Circle((x + 0.28, yc + 0.08), 0.17, fc=TEAL, ec="none"))
        cv.icon(x + 0.28, yc + 0.08, ic, size=8.5, card=c)
        cv.text(x + 0.53, yc + 0.27, ttl, card=c, va="top", fontsize=7, fontweight="bold", color=TEAL)
        cv.text(x + 0.53, yc + 0.1, wrap(body, 30), card=c, va="top", fontsize=6.5, linespacing=1.2)

    # ---- Results
    x, w = cols[2]; c = cv.card(x, bot, w, ch, "Main results", AMBER, "chart-column")
    fw, fh = W, H

    def inset(y0, h, title, labels, vals, colors, fmt, xmax, notes=None):
        cv.text(x + 0.12, y0 + h + 0.2, title, card=c, va="top", fontsize=6.8, fontweight="bold")
        a = cv.fig.add_axes([(x + 0.95) / fw, y0 / fh, (w - 1.5) / fw, h / fh])
        yy = np.arange(len(vals))[::-1]
        a.barh(yy, vals, color=colors, height=0.62)
        for yi, v, lab, nt in zip(yy, vals, labels, notes or [None] * len(vals)):
            cv.texts.append((a.text(v + xmax * 0.03, yi, fmt.format(v) + (f"  {nt}" if nt else ""), va="center",
                                    fontsize=6.3, color=INK), c))
            cv.text(x + 0.9, y0 + (yi + 0.5) / len(vals) * h, lab, card=c, ha="right", va="center", fontsize=6.3)
        a.set_xlim(0, xmax); a.set_ylim(-0.5, len(vals) - 0.5); a.axis("off")
        return a

    inset(top - 1.27, 0.62, "Error, MdMRE (lower is better)",
          ["Vendor", f"{N['hyb_name']} hybrid", f"{N['size_name']}, size based"],
          [N["vendor"], N["hyb_best"], N["size_best"]], [NAVY, GREEN, RED], "{:.3f}", 0.53,
          [None, "n.s.", None])
    inset(top - 2.3, 0.5, "80% range width (high / low)",
          ["Vendor based", "RF hybrid", "RF size based"], [N["v_w"], N["h_w"], N["r_w"]], [NAVY, GREEN, RED],
          "{:.2f}x", 7.0)
    cv.text(x + 0.12, top - 2.36, f"Coverage, same order: {N['v_cov']:.1f}%, {N['h_cov']:.1f}%, {N['r_cov']:.1f}%",
            card=c, va="top", fontsize=6.3, color=MUTED)
    y = bot + 1.33
    y = bullets(cv, x + 0.1, y, [
        f"Same 108 projects: random CV gives the OLS hybrid {N['cv_olsh']:.3f} (vendor {N['vendor_108']:.3f}); "
        f"time-ordered it is {N['chrono_olsh']:.3f}",
        f"Overrun above 25%: AUC {N['auc']:.2f} (95% CI {N['auc_lo']:.2f} to {N['auc_hi']:.2f}), no useful discrimination"],
        c, w - 0.2, fs=6.5, dot=AMBER)
    cv.ax.add_patch(FancyBboxPatch((x + 0.1, bot + 0.1), w - 0.2, 0.42, boxstyle="round,pad=0,rounding_size=0.05",
                                   fc=NAVY, ec="none"))
    cv.icon(x + 0.27, bot + 0.31, "lightbulb", size=9, color="#F2C14E", card=c)
    cv.text(x + 0.42, bot + 0.31, "Keep the vendor estimate;\ncalibrate its buffer on history", card=c, va="center",
            fontsize=6.8, color="white", fontweight="bold", linespacing=1.2)
    probs = cv.check()
    cv.fig.savefig(path, dpi=300); plt.close(cv.fig)
    return probs


# ----------------------------------------------------------------------------- Fig. 2

def fig2(path):
    W, H = 7.0, 5.5
    cv = Canvas(W, H)
    # row 1
    r1y, r1h = 3.8, 1.65
    c = cv.card(0.05, r1y, 1.75, r1h, "Data", NAVY, "database")
    bullets(cv, 0.13, r1y + r1h - 0.4, ["Kitchenham et al. (2002), CSC", "145 projects, 6 clients",
                                       "Starts 1994 to 1998", "10 attributes, PROMISE ARFF",
                                       "SHA-256 checked"], c, 1.6, dot=NAVY)
    c = cv.card(2.0, r1y, 2.0, r1h, "Preparation", BLUE, "filter")
    bullets(cv, 2.08, r1y + r1h - 0.4, ["Sort by start date", "Derive end date, estimated duration, effort ratio",
                                       "Log of effort, size, estimate", "Type D, P, Other; method EO, A, Other",
                                       "Gaps filled from past projects only"], c, 1.85, dot=BLUE)
    c = cv.card(4.2, r1y, 2.75, r1h, "Time-ordered training rule", TEAL, "clock-rotate-left")
    # timeline graphic
    gx0, gx1, gy = 4.35, 6.8, r1y + 0.66
    ts = 5.75  # start of project i
    cv.ax.annotate("", xy=(gx1, gy), xytext=(gx0, gy), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, mutation_scale=7))
    cv.text(gx1, gy - 0.05, "time", card=c, ha="right", va="top", fontsize=6.2, color=MUTED)
    segs = [(4.75, 5.3, gy + 0.56, True), (4.95, 5.6, gy + 0.46, True), (4.45, 5.5, gy + 0.36, True),
            (5.25, 6.05, gy + 0.26, False), (5.45, 6.2, gy + 0.16, False)]
    for a, b, yy, ok in segs:
        cv.ax.plot([a, b], [yy, yy], color=TEAL if ok else "#A9B4BE", lw=3.2, solid_capstyle="round")
    cv.ax.plot([ts, ts], [gy - 0.02, gy + 0.63], color=AMBER, lw=1.1, ls=(0, (3, 2)))
    cv.ax.add_patch(Rectangle((ts + 0.02, gy + 0.04), 0.42, 0.06, fc=AMBER, ec="none"))
    cv.text(ts + 0.06, gy + 0.62, "project i starts", card=c, va="top", fontsize=6.2, color=AMBER, fontweight="bold")
    cv.text(ts + 0.49, gy + 0.07, "project i", card=c, va="center", fontsize=6.0, color=AMBER, fontweight="bold")
    cv.text(4.42, gy + 0.56, "train", card=c, va="center", fontsize=6.2, color=TEAL, fontweight="bold")
    cv.text(6.27, gy + 0.21, "running:\nexcluded", card=c, va="center", fontsize=5.9, color=MUTED, linespacing=1.1)
    cv.text(4.3, r1y + 0.39, wrap("Score project i only when at least 20 projects had finished; this gives 108 test "
                                   "projects, the first starting 1 Oct 1995", 56),
            card=c, va="top", fontsize=6.5, linespacing=1.2)
    cv.arrow((1.82, r1y + r1h / 2), (1.98, r1y + r1h / 2))
    cv.arrow((4.02, r1y + r1h / 2), (4.18, r1y + r1h / 2))

    # row 2 (snake: right to left)
    r2y, r2h = 2.3, 1.25
    c = cv.card(3.75, r2y, 3.2, r2h, "Feature sets (known at start)", BLUE, "layer-group")
    chips = [("S", "log size (adjusted FP), type, client 2, method EO"),
             ("S+D", "S plus log estimated duration"),
             ("H", "hybrid: S+D plus log vendor first estimate"),
             ("F,E,H0", "checks without estimated duration")]
    for k, (tag, body) in enumerate(chips):
        yy = r2y + r2h - 0.45 - k * 0.205
        cv.ax.add_patch(FancyBboxPatch((3.85, yy - 0.08), 0.42, 0.16, boxstyle="round,pad=0,rounding_size=0.04",
                                       fc=GREEN if tag == "H" else SLATE if "," in tag else BLUE, ec="none"))
        cv.text(4.06, yy, tag, card=c, ha="center", va="center", fontsize=6.6 if "," not in tag else 5.4,
                color="white", fontweight="bold")
        cv.text(4.36, yy, body, card=c, va="center", fontsize=6.6)
    c = cv.card(0.05, r2y, 3.5, r2h, "Models", RED, "robot")
    cv.text(0.15, r2y + r2h - 0.38, "Baselines", card=c, va="top", fontsize=6.8, fontweight="bold", color=RED)
    bullets(cv, 0.13, r2y + r2h - 0.55, ["Vendor first estimate", "Bias-corrected vendor",
                                        "Median productivity x size"], c, 1.55, dot=RED)
    cv.text(1.78, r2y + r2h - 0.38, "Learners on log effort", card=c, va="top", fontsize=6.8, fontweight="bold", color=RED)
    bullets(cv, 1.76, r2y + r2h - 0.55, ["OLS, Huber, kNN (k = 1, 3, 5)", "CART (min leaf 5)",
                                        "Random forest (300 trees)", "LightGBM (200 trees)"], c, 1.75, dot=RED, gap=0.03)
    cv.arrow((5.575, r1y - 0.02), (5.575, r2y + r2h + 0.02))
    cv.text(5.64, (r1y + r2y + r2h) / 2, "for each test project i", va="center", fontsize=6.2, color=MUTED, style="italic")
    cv.arrow((3.73, r2y + r2h / 2), (3.57, r2y + r2h / 2))

    # row 3 evaluation, fed by a bus line from Models
    r3y, r3h = 0.72, 1.22
    bus = r3y + r3h + 0.14
    cv.ax.plot([1.8, 1.8], [r2y - 0.02, bus], color=SLATE, lw=1.3)
    cv.ax.plot([1.175, 5.85], [bus, bus], color=SLATE, lw=1.3)
    evals = [(0.05, 2.25, "Accuracy (RQ1, RQ2)", NAVY, "bullseye",
              ["MAE, MdAE, MdMRE, Pred(25), SA", "Wilcoxon with Holm, rank-biserial", "Block and client bootstrap CIs",
               "Random CV on the same 108 projects"]),
             (2.4, 2.2, "Overrun warning (RQ3)", AMBER, "triangle-exclamation",
              ["Overrun above 1.10, 1.25, 1.50 x", "L2 logistic regression, RF", "Set H plus productivity gap",
               "AUC with CI, average precision, Brier"]),
             (4.75, 2.2, "Buffers (RQ4)", GREEN, "arrows-up-down",
              ["Split conformal around the vendor estimate", "RF jackknife+, size and hybrid",
               "Levels 80% and 90%", "Misses below/above; hours"])]
    for (ex, ew, ttl, col, ic, items) in evals:
        c = cv.card(ex, r3y, ew, r3h, ttl, col, ic)
        bullets(cv, ex + 0.08, r3y + r3h - 0.4, items, c, ew - 0.12, dot=col, gap=0.045)
        cx = ex + ew / 2
        cv.arrow((cx, bus), (cx, r3y + r3h + 0.02))

    # row 4 outputs
    c = len(cv.cards); cv.cards.append((0.05, 0.05, 6.9, 0.5, 0.0))
    cv.ax.add_patch(FancyBboxPatch((0.05, 0.05), 6.9, 0.5, boxstyle="round,pad=0,rounding_size=0.06", fc=NAVY, ec=NAVY))
    outs = [("table", "Tables T0 to T13 (CSV)"), ("image", "Figures F1 to F3"), ("shield-halved", "Leakage audit"),
            ("file-zipper", "Replication package")]
    cv.text(0.17, 0.3, "Outputs", card=c, va="center", fontsize=7.5, color="white", fontweight="bold")
    for k, (ic, lab) in enumerate(outs):
        ox = 0.95 + k * 1.52
        cv.icon(ox, 0.3, ic, size=9, color="#F2C14E", card=c)
        cv.text(ox + 0.16, 0.3, lab, card=c, va="center", fontsize=6.8, color="white")
    for (ex, ew, *_ ) in evals:
        cv.arrow((ex + ew / 2, r3y - 0.02), (ex + ew / 2, 0.57))
    probs = cv.check()
    cv.fig.savefig(path, dpi=300); plt.close(cv.fig)
    return probs


if __name__ == "__main__":
    tables = sys.argv[1] if len(sys.argv) > 1 else "results/tables"
    figs = sys.argv[2] if len(sys.argv) > 2 else "results/figures"
    os.makedirs(figs, exist_ok=True)
    print("Fig. 1 layout problems:", fig1(tables, os.path.join(figs, "Fig1_study_overview.png")) or "none")
    print("Fig. 2 layout problems:", fig2(os.path.join(figs, "Fig2_methodology.png")) or "none")
