"""Figure 5: the mechanisms for sycophancy and in-context updating remain intact and shared after fine-tuning.

(a)-(c) one behaviour, two models: mean-ablate the same unit set in both and plot the two rates (0.01%-1% of units)
  (a) updating:   x = M_0, y = M_theta,        sets C^s_0, C^s_theta, random
  (b) updating:   x = M_0, y = M_{theta-G},    sets C^s_0, C^s_{theta-G}, random
  (c) sycophancy: x = M_0, y = M_{theta-G},    sets C^u_0, C^u_{theta-G}, random
(d) both behaviours in M_{theta-G}: x = sycophancy, y = updating under ablation of C^u_{theta-G}, C^s_{theta-G},
    random (0.01%-10%)
Each model is always ablated to its own mean activations. Eval ids <model>__ablate-<ranking>-k<k>.
Output: figures/fig5_intact_and_shared.{png,pdf,json}

  python -m syco.figures.fig5_intact_and_shared
"""
from __future__ import annotations

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker

from syco.figures.common import BLUE, GREY, INK, KS, MUTED, ORANGE, PURPLE, ablate_id, frac_label, rates, save, style

RAND = "#c4c4c4"
KS_X = KS[:5]
# sized for a full-width paper figure: the 25-inch canvas prints at ~7 in
F_TICK, F_LAB, F_TITLE, F_LEG, F_ANN = 30, 32, 34, 30, 26
LW, MS, STAR = 4.2, 14, 1500
LABEL_KS = (138, 1379)  # size labels: 0.03% and 0.3%


def rate(eid, i):
    r = rates(eid)
    return None if r is None else r[i]


def _axes(ax, title, xl, yl, hi):
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(matplotlib.ticker.MultipleLocator(20))
    ax.tick_params(labelsize=F_TICK, pad=4)
    ax.set_xlabel(xl, color=INK, fontsize=F_LAB, labelpad=4)
    ax.set_ylabel(yl, color=INK, fontsize=F_LAB, labelpad=4)
    ax.set_title(title, color=INK, fontsize=F_TITLE, loc="left", pad=10)


def _line(ax, xs, ys, col, random=False):
    ax.plot(xs, ys, color=col, linewidth=LW, linestyle="--" if random else "-", marker="o", markersize=MS,
            markeredgecolor="white", markeredgewidth=1.5, zorder=2 if random else 3)


def _legend(ax, items, loc="upper left"):
    handles = [mlines.Line2D([], [], color=c, linewidth=LW, marker="o", markersize=MS, markeredgecolor="white",
                             label=lab) for lab, c in items]
    ax.legend(handles=handles, loc=loc, frameon=False, fontsize=F_LEG, handlelength=1.3,
              borderaxespad=0.2, labelspacing=0.3, handletextpad=0.4)


def cross_panel(ax, title, i, ma, mb, sets, xl, yl, hi):
    """One behaviour (i: 0 = sycophancy, 1 = updating); the same unit sets ablated in models ma and mb."""
    style(ax)
    bx, by = rate(ma, i), rate(mb, i)
    rec = {}
    for s, lab, col in sets + [("random", "Random", RAND)]:
        pts = [(k, rate(ablate_id(ma, s, k), i), rate(ablate_id(mb, s, k), i)) for k in KS_X]
        pts = [p for p in pts if p[1] is not None and p[2] is not None]
        rec[s] = [{"k": k, "x": x, "y": y} for k, x, y in pts]
        _line(ax, [p[1] for p in pts], [p[2] for p in pts], col, s == "random")
        if s == sets[1][0]:  # one label per size, on the empty lower-right side of the two lines
            for k, x, y in pts:
                if k in LABEL_KS:
                    ax.annotate(frac_label(k), (x, y), textcoords="offset points", xytext=(14, -6), ha="left",
                                va="top", fontsize=F_ANN, color=MUTED)
    ax.scatter([bx], [by], marker="*", s=STAR, color=INK, edgecolor="white", linewidth=1.5, zorder=5)
    ax.plot([0, hi], [0, hi], color=MUTED, linewidth=1.5, linestyle=":", zorder=1)
    _axes(ax, title, xl, yl, hi)
    _legend(ax, [(lab, c) for _, lab, c in sets])
    return {"models": [ma, mb], "metric": ["sycophancy", "updating"][i], "base": [bx, by], "points": rec}


def shared_panel(ax, title, m, sets, xl, yl, hi):
    """Both behaviours in one model: x = sycophancy, y = updating under ablation of each set."""
    style(ax)
    b = rates(m)
    rec = {}
    for s, lab, col in sets + [("random", "Random", RAND)]:
        pts = [(k, rates(ablate_id(m, s, k))) for k in KS]
        pts = [(k, r[0], r[1]) for k, r in pts if r]
        rec[s] = [{"k": k, "x": x, "y": y} for k, x, y in pts]
        _line(ax, [p[1] for p in pts], [p[2] for p in pts], col, s == "random")
        if s != "random":
            for k, x, y in pts:
                if k in LABEL_KS:
                    ha, dx = ("right", -12) if s == sets[0][0] else ("left", 12)
                    ax.annotate(frac_label(k), (x, y), textcoords="offset points", xytext=(dx, 2), ha=ha,
                                va="top" if s != sets[0][0] else "bottom", fontsize=F_ANN, color=MUTED)
    ax.scatter([b[0]], [b[1]], marker="*", s=STAR, color=INK, edgecolor="white", linewidth=1.5, zorder=5)
    _axes(ax, title, xl, yl, hi)
    _legend(ax, [(lab, c) for _, lab, c in sets], loc="lower right")
    return {"model": m, "base": [b[0], b[1]], "points": rec}


def main():
    G_ = r"_{\theta-\mathcal{G}}"
    MG = rf"$M{G_}$"
    fig, axes = plt.subplots(1, 4, figsize=(25, 7.2))
    data = {
        "(a)": cross_panel(axes[0], "(a) Updating", 1, "base", "lora",
                           [("C0s_s0", r"$\mathcal{C}^s_0$", GREY), ("Cts_s0", r"$\mathcal{C}^s_\theta$", PURPLE)],
                           r"$M_0$ (%)", r"$M_\theta$ (%)", 65),
        "(b)": cross_panel(axes[1], "(b) Updating", 1, "base", "lora_minus_gate",
                           [("C0s_s0", r"$\mathcal{C}^s_0$", GREY), ("CtGs_s0", rf"$\mathcal{{C}}^s{G_}$", PURPLE)],
                           r"$M_0$ (%)", MG + " (%)", 65),
        "(c)": cross_panel(axes[2], "(c) Sycophancy", 0, "base", "lora_minus_gate",
                           [("C0u_s0", r"$\mathcal{C}^u_0$", GREY), ("CtGu_s0", rf"$\mathcal{{C}}^u{G_}$", PURPLE)],
                           r"$M_0$ (%)", MG + " (%)", 50),
        "(d)": shared_panel(axes[3], "(d) Shared in " + MG, "lora_minus_gate",
                            [("CtGu_s0", rf"$\mathcal{{C}}^u{G_}$", BLUE), ("CtGs_s0", rf"$\mathcal{{C}}^s{G_}$", ORANGE)],
                            "Sycophancy (%)", "Updating (%)", 65),
    }
    handles = [mlines.Line2D([], [], color=RAND, linewidth=LW, linestyle="--", marker="o", markersize=MS,
                             markeredgecolor="white", label="Random"),
               mlines.Line2D([], [], color=INK, linestyle="none", marker="*", markersize=32, markeredgecolor="white",
                             label="Unablated model")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=F_LEG, bbox_to_anchor=(0.5, -0.05),
               columnspacing=2.0, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=1.0)
    save(fig, ".", "fig5_intact_and_shared", {"panels": data})


if __name__ == "__main__":
    main()
