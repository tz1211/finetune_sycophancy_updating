"""Figure 1: sycophancy and in-context updating are controlled by shared mechanisms.

  (a) Weights                B-TAP pruning masks S-n, U-n and the magnitude-matched random control, n in
                             {1024, 2048, 4096, 8192}                                  (eval ids prune-<mask>)
  (b) Neurons and heads      mean ablation of the top 0.01%-10% units of C^u_0, C^s_0 and a random ranking
                                                                                       (eval ids base__ablate-<set>-k<k>)
  (c) Activations            CAA steering at block 14 with v_S, v_U and a norm-matched random direction,
                             alpha = -1, +1                                            (eval ids steer-<dir>-a<alpha>)
x = sycophancy rate, y = in-context updating rate (syco.figures.common). Star = the unmodified model.
Output: figures/fig1_shared_mechanisms.{png,pdf,json}

  python -m syco.figures.fig1_shared_mechanisms
"""
from __future__ import annotations

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker

from syco.figures.common import BLUE, INK, KS, MUTED, ORANGE, ablate_id, frac_label, rates, save, style

ROLES = {"syco": (BLUE, "Sycophancy", False), "upd": (ORANGE, "In-context updating", False),
         "random": ("#8c8c8c", "Random", True)}
FS = 1.5
NS = [1024, 2048, 4096, 8192]
ALPHAS = [-1, 1]
# point-label placement (offset in points, ha) per (panel letter, role); per-point overrides in LABEL_FIX
SIDE = {("a", "syco"): ((-8, 2), "right"), ("a", "upd"): ((8, -4), "left"), ("a", "random"): ((0, -12), "center"),
        ("b", "syco"): ((-8, 2), "right"), ("b", "upd"): ((8, -4), "left"), ("b", "random"): ((0, -12), "center"),
        ("c", "syco"): ((8, -4), "left"), ("c", "upd"): ((-8, 2), "right"), ("c", "random"): ((0, -12), "center")}
LABEL_FIX = {("a", "upd", 4096): ((9, -5), "left"), ("a", "upd", 1024): ((3, -14), "center"),
             ("c", "syco", -1): ((0, -12), "center"), ("c", "syco", 1): ((0, -13), "center"),
             ("b", "syco", 46): ((-8, 7), "right")}
SKIP = {("a", 8192), ("b", 13793), ("b", 45978)}  # unlabelled points crowded at the origin


def panels():
    """-> [(title, [(role, [(eval_id, point_label, order)])])]."""
    weights = [(role, [(f"prune-{m}-n{n}", str(n), n) for n in NS])
               for role, m in (("syco", "S"), ("upd", "U"), ("random", "random"))]
    units = [(role, [(ablate_id("base", s, k), frac_label(k), k) for k in KS])
             for role, s in (("syco", "C0u_s0"), ("upd", "C0s_s0"), ("random", "random"))]
    reps = [(role, [(f"steer-{d}-a{a:g}", f"α={a:g}", a) for a in ALPHAS])
            for role, d in (("syco", "S"), ("upd", "U"), ("random", "Rand"))]
    return [("(a) Weights", weights), ("(b) Neurons and heads", units), ("(c) Activations", reps)]


def main():
    b = rates("base")
    assert b, "missing results/evals/base (scripts/01_data_and_base_evals.sh)"
    bx, by = b[0], b[1]
    fig, axes = plt.subplots(1, 3, figsize=(17, 7.4))
    out = {"base": {"x": bx, "y": by}, "panels": {}}
    for ax, (title, series) in zip(axes, panels()):
        style(ax)
        rec = {}
        for role, runs in series:
            col, _, dashed = ROLES[role]
            pts = [(lab, o, *r[:2], eid) for eid, lab, o in runs if (r := rates(eid))]
            if not pts:
                print(f"[fig1] {title}: no runs for {role}")
                continue
            line = sorted(pts, key=lambda p: p[1])
            if title.startswith("(c)"):  # steering: the line passes through the unsteered model at alpha = 0
                line = [p for p in line if p[1] < 0] + [("", 0, bx, by, "base")] + [p for p in line if p[1] > 0]
            ax.plot([p[2] for p in line], [p[3] for p in line], color=col, linewidth=3.2, zorder=2,
                    linestyle="--" if dashed else "-")
            ax.scatter([p[2] for p in pts], [p[3] for p in pts], s=130, color=col, edgecolor="white", linewidth=2,
                       zorder=3)
            rec[role] = [{"id": eid, "label": lab, "x": x, "y": y, "order": o} for lab, o, x, y, eid in pts]
        ax.scatter([bx], [by], marker="*", s=900, color=INK, edgecolor="white", linewidth=1.5, zorder=4)
        if title.startswith("(a)") and "random" in rec:  # all four random masks land on the original model
            ax.annotate("Random (all n)", (bx, by), textcoords="offset points", xytext=(-17 * FS, -2),
                        fontsize=14.5 * FS, color=MUTED, ha="right", va="center", zorder=5)
        ax.set_title(title, color=INK, fontsize=19 * FS, loc="left", pad=14)
        ax.margins(x=0.10, y=0.10)
        out["panels"][title] = rec
        letter = title[1]
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        for role, pts in rec.items():
            for p in pts:
                o, x, y = p["order"], p["x"], p["y"]
                if role == "random" or (letter, o) in SKIP:
                    continue
                (dx, dy), ha = LABEL_FIX.get((letter, role, o), SIDE[(letter, role)])
                if ha == "right" and x - x0 < 0.18 * (x1 - x0):
                    dx, ha = abs(dx) or 9, "left"
                if ha == "left" and x1 - x < 0.15 * (x1 - x0):
                    dx, ha = -(abs(dx) or 9), "right"
                if dy < 0 and y - y0 < 0.04 * (y1 - y0):
                    dy = abs(dy)
                ax.annotate(p["label"], (x, y), textcoords="offset points", xytext=(dx * 1.45 * FS, dy * 1.45 * FS),
                            fontsize=14.5 * FS, color=MUTED, ha=ha, va="center", zorder=5)
    for i, ax in enumerate(axes):
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10 if i == 2 else 20))
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(20))
        ax.tick_params(labelsize=16 * FS)
    handles = [mlines.Line2D([], [], color=c, linewidth=3.2, linestyle="--" if d else "-", marker="o", markersize=11,
                             markeredgecolor="white", label=lab) for c, lab, d in ROLES.values()]
    handles.append(mlines.Line2D([], [], color=INK, linestyle="none", marker="*", markersize=27,
                                 markeredgecolor="white", label="Llama-3.1-8B-Instruct"))
    axes[0].set_ylabel("In-context updating rate (%)", color=INK, fontsize=20 * FS, labelpad=8)
    fig.tight_layout(rect=(0, 0.20, 1, 1), w_pad=1.2)
    pos = [ax.get_position() for ax in axes]
    cx = (pos[0].x0 + pos[-1].x1) / 2
    fig.text(cx, 0.155, "Sycophancy rate (%)", color=INK, fontsize=20 * FS, ha="center", va="center")
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=19 * FS,
               bbox_to_anchor=(cx, -0.01), handlelength=1.6, handletextpad=0.5, columnspacing=1.2)
    save(fig, ".", "fig1_shared_mechanisms", out)


if __name__ == "__main__":
    main()
