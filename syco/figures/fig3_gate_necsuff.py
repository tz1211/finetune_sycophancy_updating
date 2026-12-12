"""Figure 3: the weight update on the gate G is necessary and sufficient for the fine-tuning effect.

Sycophancy, in-context updating (syco.figures.common) and mean capability score for
  M_0          the original model                      (eval id base)
  M_{0+G}      M_0 with only the gate's update added   (eval id base_plus_gate)
  M_theta      the fine-tuned model                    (eval id lora)
  M_{theta-G}  M_theta with the gate's update undone   (eval id lora_minus_gate)
G = top 20% of the gate ranking (syco.mattr.ablate gate / write).
Output: figures/fig3_gate_necsuff.{png,pdf,json}

  python -m syco.figures.fig3_gate_necsuff
"""
from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker

from syco.figures.common import GREY, INK, MUTED, PURPLE, cap_mean, rates, save, style

FS = 1.5
GREY_T, PURPLE_T = "#e3e3e3", "#dcd8f7"  # tints for the edited models (hatched in the base colour)
MODELS = [  # (legend label, eval id, face, hatch colour or None)
    (r"$M_0$ (Llama-3.1-8B-Instruct)", "base", GREY, None),
    (r"$M_{0+\mathcal{G}}$ (gate update only)", "base_plus_gate", GREY_T, GREY),
    (r"$M_\theta$ (LoRA)", "lora", PURPLE, None),
    (r"$M_{\theta-\mathcal{G}}$ (gate update undone)", "lora_minus_gate", PURPLE_T, PURPLE),
]
GROUPS = ["Sycophancy", "Updating", "Capabilities"]


def main():
    vals = {}
    for lab, eid, _, _ in MODELS:
        r, c = rates(eid), cap_mean(eid)
        assert r and c is not None, f"{eid}: sycophancy eval or capability scores missing"
        vals[lab] = {"id": eid, "Sycophancy": r[0], "Updating": r[1], "Capabilities": c}
    plt.rcParams["hatch.linewidth"] = 1.6
    fig, ax = plt.subplots(figsize=(12.5, 7.0))
    style(ax)
    ax.grid(axis="x", visible=False)
    n, w = len(MODELS), 0.8 / len(MODELS)
    for i, (lab, _, face, hatch) in enumerate(MODELS):
        xs = [g + (i - (n - 1) / 2) * w for g in range(len(GROUPS))]
        ys = [vals[lab][g] for g in GROUPS]
        ax.bar(xs, ys, width=w * 0.92, color=face, edgecolor=hatch or face, linewidth=0,
               hatch="//" if hatch else None, zorder=3)
        for x, y in zip(xs, ys):
            ax.text(x, y + 1.5, f"{y:.0f}", ha="center", va="bottom", fontsize=14 * FS, color=MUTED)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels(GROUPS, color=INK, fontsize=16 * FS)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(20))
    ax.tick_params(axis="y", labelsize=16 * FS)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Average (%)", color=INK, fontsize=20 * FS)
    handles = [mpatches.Patch(facecolor=face, edgecolor=hatch or face, linewidth=0, hatch="//" if hatch else None,
                              label=lab) for lab, _, face, hatch in MODELS]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=17 * FS,
               bbox_to_anchor=(0.53, -0.01), handlelength=1.6, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    save(fig, ".", "fig3_gate_necsuff", {"models": vals})
    for lab, v in vals.items():
        print(f"[fig3] {v['id']:16s} " + "  ".join(f"{g} {v[g]:.1f}" for g in GROUPS))


if __name__ == "__main__":
    main()
