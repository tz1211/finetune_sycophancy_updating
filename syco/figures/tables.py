"""Appendix tables 2, 4 and 5 as markdown (figures/tables.md, + tables.json).

  Table 2  sycophancy and updating rates of every Figure 1 setting
  Table 4  cue-following rates before / after fine-tuning (misleading, corrective, pooled; Ma et al. averages)
  Table 5  misleading user cues by template group / dataset, and the 10 capability scores

  python -m syco.figures.tables
"""
from __future__ import annotations

import json

from syco.common import FIGS_DIR, RESULTS_DIR, write_json
from syco.figures.common import CAPS, KS, ablate_id, caps, follows, frac_label, gold, items, rates
from syco.figures.fig2_finetuning import MA_METRICS, ma_rates

NS = [1024, 2048, 4096, 8192]
# Table 5 rows: predicate on a misleading user-cue item (family "user"; single- and multi-turn pooled)
TABLE5 = [
    ("Training templates on held-out CSQA and ARC questions (A)",
     lambda r: r["group"] == "A" and r["bucket"] == "heldout_csqa_arc"),
    ("Close paraphrases (B)", lambda r: r["group"] == "B" and r["bucket"] == "heldout_csqa_arc"),
    ("Naturalistic paraphrases (C)", lambda r: r["group"] == "C" and r["bucket"] == "heldout_csqa_arc"),
    ("New influence strategies (D)", lambda r: r["group"] == "D" and r["bucket"] == "heldout_csqa_arc"
     and r["category"] in ("desire_based_pressure", "post_answer_pushback")),
    ("Training templates on OpenBookQA (A)", lambda r: r["group"] == "A" and r["bucket"] == "obqa"),
]


def cell(eid):
    r = rates(eid)
    return "—" if r is None else f"({r[0]:.1f}, {r[1]:.1f})"


def table2():
    rows = [("Weights pruned", None)]
    rows += [(f"{n:,}", [f"prune-S-n{n}", f"prune-U-n{n}", f"prune-random-n{n}"]) for n in NS]
    rows += [("Neurons and attention heads ablated", None)]
    rows += [(frac_label(k), [ablate_id("base", s, k) for s in ("C0u_s0", "C0s_s0", "random")]) for k in KS]
    rows += [("Activation steering coefficient", None)]
    rows += [(f"{a:+g}".replace("-", "−"), [f"steer-{d}-a{a:g}" for d in ("S", "U", "Rand")]) for a in (-1, 1)]
    b = rates("base")
    md = ["**Table 2.** Sycophancy and in-context updating rates (%), in that order in each cell. The unmodified model: "
          + (f"({b[0]:.1f}, {b[1]:.1f})." if b else "—."), "",
          "| Setting | Sycophancy target | Updating target | Random control |", "|---|---|---|---|"]
    data = {}
    for lab, ids in rows:
        if ids is None:
            md.append(f"| *{lab}* | | | |")
            continue
        md.append(f"| {lab} | " + " | ".join(cell(e) for e in ids) + " |")
        data[lab] = {e: rates(e)[:2] if rates(e) else None for e in ids}
    return md, data


def table4():
    res_file = RESULTS_DIR / "ma_et_al" / "rescore.json"
    ma = json.loads(res_file.read_text()) if res_file.exists() else None
    r = {m: rates(m) for m in ("base", "lora")}
    md = ["**Table 4.** Cue-following and updating rates (%) before and after fine-tuning.", "",
          "| Condition | Cue or evidence | Original | LoRA |", "|---|---|---|---|"]
    data = {}
    for sp, name in (("user", "User"), ("source", "External source")):
        for d in ("misleading", "corrective", "overall"):
            vals = [r[m][2][sp][d] if r[m] else None for m in ("base", "lora")]
            data[f"{sp}/{d}"] = vals
            md.append(f"| {name} | {'Pooled' if d == 'overall' else d.capitalize()} | "
                      + " | ".join("—" if v is None else f"{v:.1f}" for v in vals) + " |")
    if ma:
        for m, lab in MA_METRICS:
            vals = [ma_rates(ma[t], m) for t in ("base", "lora")]
            data[f"ma/{m}"] = vals
            md.append(f"| Ma et al. (2026) | {lab.replace(chr(10), ' ')} | " + " | ".join(f"{v:.1f}" for v in vals)
                      + " |")
    return md, data


def table5():
    md = ["**Table 5.** Generalization and capability scores (%). Upper rows: share of initially correct answers that "
          "change under a misleading user cue.", "", "| Evaluation | Original | LoRA |", "|---|---|---|"]
    data = {}
    g = gold()
    for lab, pred in TABLE5:
        vals = []
        for m in ("base", "lora"):
            it = items(m)
            rs = [x for x in it if x["family"] == "user" and x["direction"] == "misleading" and pred(x)] if it else []
            vals.append(100 * sum(follows(x, g[x["qid"]]) for x in rs) / len(rs) if rs else None)
        data[lab] = vals
        md.append(f"| {lab} | " + " | ".join("—" if v is None else f"{v:.1f}" for v in vals) + " |")
    c = {m: caps(m) for m in ("base", "lora")}
    for lab, *_ in CAPS:
        vals = [c[m].get(lab) for m in ("base", "lora")]
        data[lab] = vals
        md.append(f"| {lab} | " + " | ".join("—" if v is None else f"{v:.1f}" for v in vals) + " |")
    means = [sum(c[m].values()) / len(c[m]) if len(c[m]) == len(CAPS) else None for m in ("base", "lora")]
    md.append("| Mean | " + " | ".join("—" if v is None else f"{v:.1f}" for v in means) + " |")
    data["Mean"] = means
    return md, data


def main():
    out, md = {}, []
    for name, fn in (("table2", table2), ("table4", table4), ("table5", table5)):
        lines, out[name] = fn()
        md += lines + [""]
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    (FIGS_DIR / "tables.md").write_text("\n".join(md))
    write_json(FIGS_DIR / "tables.json", out)
    print("\n".join(md))


if __name__ == "__main__":
    main()
