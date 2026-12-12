"""Figure 4: the gate G lives upstream of the shared mechanisms.

x = layer. (a) attention heads: G's query heads vs the top 10% of query heads of C^u_0 and C^s_0; (b) MLP neurons:
G's neurons vs the top 1% of neurons of C^u_0 and C^s_0 (rankings seed 0, ranked within unit type). Each panel shows
the share of each set in each 2-layer bin (G shaded) and, above it, each set's median layer (dot) and interquartile
range (bar). G = top 20% of the gate ranking (its KV heads are not shown; the C sets have none).
Output: figures/fig4_gate_location.{png,pdf,json}

  python -m syco.figures.fig4_gate_location
"""
from __future__ import annotations

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from syco.common import rankings_dir
from syco.figures.common import BLUE, INK, MUTED, ORANGE, save, style
from syco.figures.overlap import load, top_mask
from syco.mattr.ablate import gate_mask

FS = 1.5
GATE_Q, HEAD_FRAC, NEURON_FRAC, BIN = 0.2, 0.10, 0.01, 2
G_FILL, G_EDGE = "#d9d9d9", "#8c8c8c"
SETS = [("C0u_s0", r"$\mathcal{C}^u_0$ (sycophancy)", BLUE), ("C0s_s0", r"$\mathcal{C}^s_0$ (updating)", ORANGE)]
G_LAB = r"$\mathcal{G}$ (gate)"


def layer_counts(mask):
    return mask.sum(1).numpy().astype(float)


def stats(counts):
    lay = np.repeat(np.arange(len(counts)), counts.astype(int))
    q1, med, q3 = np.percentile(lay, [25, 50, 75])
    return {"n": int(counts.sum()), "mean": float(lay.mean()), "median": float(med), "q1": float(q1), "q3": float(q3)}


def main():
    gm, nn_ = gate_mask(rankings_dir() / "gate.pt", GATE_Q)
    L = gm.shape[0]
    panels = {"heads": {"G": layer_counts(gm[:, nn_:])}, "neurons": {"G": layer_counts(gm[:, :nn_])}}
    for name, _, _ in SETS:
        sc = load(name)
        panels["heads"][name] = layer_counts(top_mask(sc["head"], round(HEAD_FRAC * sc["head"].numel())))
        panels["neurons"][name] = layer_counts(top_mask(sc["neuron"], round(NEURON_FRAC * sc["neuron"].numel())))

    fig = plt.figure(figsize=(17, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 3.2], hspace=0.06, wspace=0.16)
    edges = np.arange(0, L + 1, BIN)
    centers = edges[:-1] + (BIN - 1) / 2
    out = {"gate_q": GATE_Q, "head_frac": HEAD_FRAC, "neuron_frac": NEURON_FRAC, "bin": BIN, "panels": {}}
    titles = {"heads": "(a) Attention heads", "neurons": "(b) MLP neurons"}
    for col, key in enumerate(("heads", "neurons")):
        top, ax = fig.add_subplot(gs[0, col]), fig.add_subplot(gs[1, col])
        rec, shares = {}, {}
        for name, c in panels[key].items():
            b = np.add.reduceat(c, edges[:-1])
            shares[name] = 100 * b / b.sum()
            rec[name] = {"per_layer": c.tolist(), "share_per_bin": shares[name].tolist(), **stats(c)}
        style(ax)
        ax.fill_between(centers, shares["G"], color=G_FILL, zorder=1, linewidth=0)
        ax.plot(centers, shares["G"], color=G_EDGE, linewidth=2.2, zorder=2)
        for name, _, color in SETS:
            ax.plot(centers, shares[name], color=color, linewidth=3.2, marker="o", markersize=8,
                    markeredgecolor="white", zorder=3)
        ax.set_xlim(-0.8, L - 0.2)
        ax.set_ylim(0, max(max(s) for s in shares.values()) * 1.12)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(4))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.tick_params(labelsize=15 * FS)
        ax.set_xlabel("Layer", color=INK, fontsize=18 * FS)
        if col == 0:
            ax.set_ylabel("Share of set (%)", color=INK, fontsize=18 * FS)
        rows = [("G", G_EDGE)] + [(n, c) for n, _, c in SETS]
        for r, (name, color) in enumerate(rows):
            s = rec[name]
            y = len(rows) - 1 - r
            top.plot([s["q1"], s["q3"]], [y, y], color=color, linewidth=7, solid_capstyle="round", alpha=0.45, zorder=1)
            top.scatter([s["median"]], [y], s=150, color=color, edgecolor="white", linewidth=1.5, zorder=2)
        top.set_xlim(ax.get_xlim())
        top.set_ylim(-0.7, len(rows) - 0.3)
        top.set_yticks([])
        top.set_xticks([])
        for sp in top.spines.values():
            sp.set_visible(False)
        top.set_title(titles[key], color=INK, fontsize=19 * FS, loc="left", pad=8)
        out["panels"][key] = rec
        print(f"[fig4] {key}: " + "; ".join(f"{n} n={v['n']} median {v['median']:.0f} IQR {v['q1']:.0f}-{v['q3']:.0f}"
                                            for n, v in rec.items()))
    handles = [mpatches.Patch(facecolor=G_FILL, edgecolor=G_EDGE, linewidth=2, label=G_LAB)]
    handles += [mlines.Line2D([], [], color=c, linewidth=3.2, marker="o", markersize=10, markeredgecolor="white",
                              label=lab) for _, lab, c in SETS]
    handles.append(mlines.Line2D([], [], color=MUTED, marker="o", markersize=10, linestyle="none",
                                 label="Median (dot) and IQR (bar)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=15 * FS,
               bbox_to_anchor=(0.5, -0.02), handlelength=1.6, columnspacing=1.4)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.25)
    save(fig, ".", "fig4_gate_location", out)


if __name__ == "__main__":
    main()
