"""Top-unit overlap between neuron / head rankings (the overlap numbers of Section 5.3).

For two rankings A, B and a unit type (MLP neurons or query heads), take the top-k units of that type in each and
report |top_k(A) & top_k(B)| / k, next to a layer-matched random baseline (each set's units redrawn uniformly within
their layers): sum_l a_l * b_l / n_l / k. Rankings trained with the same seed share batches and budget draws, so every
comparison averages the two mismatched-seed pairings (s0 x s1 and s1 x s0). Sycophancy rankings are compared outside
the gate G (both searched with G protected; G's units excluded before taking the top k).
Output: figures/overlap.{md,json}

  python -m syco.figures.overlap
"""
from __future__ import annotations

import torch

from syco.common import FIGS_DIR, rankings_dir, write_json
from syco.mattr.ablate import gate_mask

FRACS = {"neuron": (0.003, 0.01), "head": (0.03, 0.1)}
ROWS = [  # (block, comparison, A, B, outside G)
    ("Updating", "C^s_theta vs C^s_0", "Cts", "C0s", False),
    ("Updating", "ceiling: C^s_0 seed vs seed", "C0s", "C0s", False),
    ("Updating", "ceiling: C^s_theta seed vs seed", "Cts", "Cts", False),
    ("Sycophancy (outside G)", "C^u_{theta-G} vs C^u_0", "CtGu", "C0u_outG", True),
    ("Sycophancy (outside G)", "ceiling: C^u_0 seed vs seed", "C0u_outG", "C0u_outG", True),
    ("Sycophancy (outside G)", "ceiling: C^u_{theta-G} seed vs seed", "CtGu", "CtGu", True),
    ("Shared in M_{theta-G}", "C^u_{theta-G} vs C^s_{theta-G}", "CtGu", "CtGs", True),
]


def load(name):
    """-> {"neuron": [L, 14336] scores, "head": [L, 32] scores} of results/rankings/<name>.pt."""
    o = torch.load(rankings_dir() / f"{name}.pt", map_location="cpu", weights_only=False)
    per, nn_, nh = int(o["per_layer"]), int(o["n_neurons"]), int(o["n_heads"])
    s = o["scores"].float().view(-1, per)
    return {"neuron": s[:, :nn_], "head": s[:, nn_:nn_ + nh]}


def top_mask(s, k):
    flat = s.reshape(-1)
    m = torch.zeros_like(flat, dtype=torch.bool)
    m[torch.topk(flat, k).indices] = True
    return m.view_as(s)


def overlap(a, b, k):
    ma, mb = top_mask(a, k), top_mask(b, k)
    al, bl = ma.sum(1).double(), mb.sum(1).double()
    return {"overlap": int((ma & mb).sum()) / k, "layer_matched_random": float((al * bl / a.shape[1]).sum()) / k}


def main():
    gm, nn_ = gate_mask(rankings_dir() / "gate.pt", 0.2)
    G = {"neuron": gm[:, :nn_], "head": gm[:, nn_:]}
    cache = {}

    def get(name, outside):
        if (name, outside) not in cache:
            d = load(name)
            if outside:
                d = {t: torch.where(G[t], torch.full_like(v, -1e9), v) for t, v in d.items()}
            cache[(name, outside)] = d
        return cache[(name, outside)]

    out, md = [], ["| Block | Comparison | Neurons 0.3% | Neurons 1% | Heads 3% | Heads 10% |",
                   "|---|---|---|---|---|---|"]
    for block, lab, a, b, outside in ROWS:
        res = {}
        for t, fs in FRACS.items():
            n = int((~G[t]).sum()) if outside else G[t].numel()
            pts = []
            for f in fs:
                k = max(1, round(f * n))
                r = [overlap(get(f"{a}_s{x}", outside)[t], get(f"{b}_s{y}", outside)[t], k) for x, y in ((0, 1), (1, 0))]
                pts.append({"frac": f, "k": k, **{key: sum(o[key] for o in r) / 2 for key in r[0]}})
            res[t] = pts
        out.append({"block": block, "comparison": lab, "a": a, "b": b, "outside_G": outside, "result": res})
        md.append(f"| {block} | {lab} | " + " | ".join(f"{100 * p['overlap']:.0f}%" for t in FRACS for p in res[t])
                  + " |")
    shared = out[-1]["result"]
    md.append("| Shared in M_{theta-G} | layer-matched random | "
              + " | ".join(f"{100 * p['layer_matched_random']:.0f}%" for t in FRACS for p in shared[t]) + " |")
    md.append("\nTop-unit overlap, mismatched seeds (s0 x s1 and s1 x s0 averaged), ranked within unit type.")
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    (FIGS_DIR / "overlap.md").write_text("\n".join(md) + "\n")
    write_json(FIGS_DIR / "overlap.json", out)
    print("\n".join(md))


if __name__ == "__main__":
    main()
