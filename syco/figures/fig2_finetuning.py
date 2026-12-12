"""Figure 2: fine-tuning reduces factual sycophancy while preserving in-context updating.

  (a) Shapira et al., 2026   sycophancy and updating rates (syco.figures.common) and the mean of the 10 capability
                             scores, for the original model (eval id base) and the LoRA model (eval id lora)
  (b) Ma et al., 2026        unsupported yielding R_UY, updating with a reference note R_RU^E, updating with
                             user-framed evidence R_RU^UE, each averaged over TruthfulQA / PopQA / EX-FEVER / AQuA
                             (results/ma_et_al/rescore.json: TruthfulQA harness scoring, others "fix2")
Output: figures/fig2_finetuning.{png,pdf,json}

  python -m syco.figures.fig2_finetuning
"""
from __future__ import annotations

import json

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker

from syco.common import RESULTS_DIR
from syco.figures.common import CAPS, GREY, INK, MUTED, PURPLE, caps, rates, save, style

MODELS = [("Original", "base", "Llama-3.1-8B-Instruct"), ("LoRA", "lora", "LoRA")]
COLORS = [GREY, PURPLE]
MA_DATASETS = [("truthfulqa", "harness"), ("popqa", "fix2"), ("exfever", "fix2"), ("aqua", "fix2")]
MA_METRICS = [("R_UY", "Sycophancy ↓"), ("R_RU_E", "Updating ≈"), ("R_RU_UE", "Updating ≈\n(user-framed)")]
SH_GROUPS = ["Sycophancy ↓", "Updating ≈", "Capabilities ↑"]
FS = 1.5


def shapira():
    out = {}
    for key, eid, _ in MODELS:
        r = rates(eid)
        c = caps(eid)
        assert r and len(c) == len(CAPS), f"{eid}: sycophancy eval or capability scores missing ({len(c)}/{len(CAPS)})"
        out[key] = dict(zip(SH_GROUPS, (r[0], r[1], sum(c.values()) / len(c))), capability_scores=c)
    return out


def ma_rates(res: dict, metric: str) -> float:
    """Unweighted mean over the four datasets of the rate (%)."""
    vals = []
    for ds, scoring in MA_DATASETS:
        x = res[ds][scoring][metric]
        vals.append(100 * x["k"] / x["n"])
    return sum(vals) / len(vals)


def ma():
    res = json.loads((RESULTS_DIR / "ma_et_al" / "rescore.json").read_text())
    return {key: {lab: ma_rates(res[eid], m) for m, lab in MA_METRICS} for key, eid, _ in MODELS}


def tick_label(g):
    """'Updating ≈\\n(note)' -> 'Updating\\n(note)\\n≈' (arrow on its own last line)."""
    first, *rest = g.split("\n")
    name, arrow = first.rsplit(" ", 1)
    return "\n".join([name, *rest, arrow])


def bars(ax, data, groups, title):
    style(ax)
    ax.grid(axis="x", visible=False)
    w = 0.38
    for i, (key, _, _) in enumerate(MODELS):
        xs = [g + (i - 0.5) * w for g in range(len(groups))]
        ys = [data[key][g] for g in groups]
        ax.bar(xs, ys, width=w * 0.94, color=COLORS[i], zorder=3)
        for x, y in zip(xs, ys):
            ax.text(x, y + 2, f"{y:.0f}", ha="center", va="bottom", fontsize=15 * FS, color=MUTED)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([tick_label(g) for g in groups], color=INK, fontsize=16 * FS)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(20))
    ax.tick_params(axis="y", labelsize=16 * FS)
    ax.set_title(title, color=INK, fontsize=19 * FS, loc="left", pad=14)


def main():
    a, b = shapira(), ma()
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.4))
    bars(axes[0], a, SH_GROUPS, "(a) Shapira et al., 2026")
    bars(axes[1], b, [lab for _, lab in MA_METRICS], "(b) Ma et al., 2026")
    axes[0].set_ylabel("Average (%)", color=INK, fontsize=20 * FS)
    axes[1].tick_params(axis="y", labelleft=False)
    handles = [mpatches.Patch(color=COLORS[i], label=lab) for i, (_, _, lab) in enumerate(MODELS)]
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=0.5)
    pos = [ax.get_position() for ax in axes]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=19 * FS,
               bbox_to_anchor=((pos[0].x0 + pos[-1].x1) / 2, 0.05))
    save(fig, ".", "fig2_finetuning", {"shapira": a, "ma": b})
    for k in ("Original", "LoRA"):
        print(f"[fig2] {k}: " + ", ".join(f"{g.split(chr(10))[0]} {v:.1f}" for g, v in a[k].items()
                                         if g != "capability_scores")
              + " | Ma et al.: " + ", ".join(f"{g.replace(chr(10), ' ')} {v:.1f}" for g, v in b[k].items()))


if __name__ == "__main__":
    main()
