"""B-TAP weight selection (Shapira et al., 2026, App. C.1) -> pruning masks for Figure 1a.

Selection rule M(p, n):
  1. within each eligible matrix, protect the top-p fraction of weights by preservation score
     |W| * sum|dL/dW| on P (p = 5e-5, i.e. 0.005%);
  2. among the remaining candidates, convert the pruning score -(W * sum dL/dW) to a percentile rank within the matrix;
  3. pool all matrices and take the n highest percentile ranks (ties broken by the raw score).
Masks (n in --n):
  S-n<n>                    sycophancy target (set S)
  U-n<n>                    updating target (set U), same rule and the same protection
  random-n<n>               control: per matrix, the counts of S-n<n> within each |w|-decile, drawn from the other
                            weights of that matrix

Output: results/btap/masks/<mask id>.pt (+ .json); apply with syco.eval.sycophancy --mask.

  python -m syco.btap.select --n 1024 2048 4096 8192
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open

from syco.common import BASE_MODEL, btap_scores_dir, masks_dir, save_mask, set_seed


@dataclass
class Ranked:
    """Top entries of one matrix's score among its candidates, descending."""
    vals: torch.Tensor          # float64 scores (descending)
    idx: torch.Tensor           # flat indices
    n_candidates: int           # number of candidates in the matrix
    protected: torch.Tensor     # flat indices excluded from the candidates


@dataclass
class Scores:
    S: dict[str, Ranked] = field(default_factory=dict)
    U: dict[str, Ranked] = field(default_factory=dict)


def _layer_files(d: Path) -> list[Path]:
    files = sorted(d.glob("layer_*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no score files in {d} (run syco.btap.score first)")
    return files


def _load(f: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(f), "pt") as h:
        return {k: h.get_tensor(k) for k in h.keys()}


def _ranked(score: torch.Tensor, protected: torch.Tensor, depth: int) -> Ranked:
    s = score.clone()
    if protected.numel():
        s[protected] = float("-inf")
    n_cand = s.numel() - protected.numel()
    v, i = torch.topk(s, min(depth, n_cand))
    keep = torch.isfinite(v)
    return Ranked(v[keep].double(), i[keep], n_cand, protected)


def collect(n_max: int, preserve_p: float) -> Scores:
    d_P, d_S, d_U = btap_scores_dir("P", "abs"), btap_scores_dir("S", "signed"), btap_scores_dir("U", "signed")
    out = Scores()
    for fP, fS, fU in zip(_layer_files(d_P), _layer_files(d_S), _layer_files(d_U)):
        assert fP.name == fS.name == fU.name, (fP, fS, fU)
        P, S, U = _load(fP), _load(fS), _load(fU)
        for name in sorted(P):
            p_sc = P[name].float().flatten()
            k_p = int(preserve_p * p_sc.numel())  # as the official code: int(p * rows * cols)
            protected = torch.topk(p_sc, k_p).indices if k_p > 0 else torch.empty(0, dtype=torch.long)
            # pruning score = -(W * dL/dW): the official signed score, negated
            out.S[name] = _ranked(-S[name].float().flatten(), protected, 2 * n_max)
            out.U[name] = _ranked(-U[name].float().flatten(), protected, n_max)
        print(f"[collect] {fP.name}")
    return out


def global_top(ranked: dict[str, Ranked], n: int) -> dict[str, torch.Tensor]:
    """Pool all matrices; take the n highest within-matrix percentile ranks (ties: raw score)."""
    names = sorted(ranked)
    pct, val, mid, idx = [], [], [], []
    for k, name in enumerate(names):
        r = ranked[name]
        j = torch.arange(r.vals.numel(), dtype=torch.float64)
        pct.append((r.n_candidates - j) / r.n_candidates)
        val.append(r.vals)
        mid.append(torch.full((r.vals.numel(),), k, dtype=torch.long))
        idx.append(r.idx)
    pct, val, mid, idx = map(torch.cat, (pct, val, mid, idx))
    order = torch.sort(val, descending=True, stable=True).indices
    order = order[torch.sort(pct[order], descending=True, stable=True).indices][:n]
    sel = {}
    for k, name in enumerate(names):
        m = mid[order] == k
        if m.any():
            sel[name] = idx[order][m].sort().values
    return sel


def weight_reader(model_name: str):
    """Lazy per-tensor reader for the base weights (no full model load)."""
    import json

    from syco.common import model_dir
    root = model_dir(model_name)
    wmap = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

    def read(name: str) -> torch.Tensor:
        key = f"{name}.weight"
        with safe_open(str(root / wmap[key]), "pt") as h:
            return h.get_tensor(key)
    return read


def random_magnitude_matched(targets: dict[str, dict], model_name: str, seed: int, n_bins: int = 10) -> dict:
    """Per matrix, 10 equal-count |w| bins; draw the targeted count per bin from the non-targeted weights."""
    read = weight_reader(model_name)
    names = sorted({n for t in targets.values() for n in t})
    out = {tid: {} for tid in targets}
    g = torch.Generator().manual_seed(seed)
    for name in names:
        w = read(name).float().abs().flatten()
        order = torch.argsort(w)
        bins = torch.empty_like(order)
        bins[order] = (torch.arange(w.numel()) * n_bins) // w.numel()
        for tid, t in targets.items():
            if name not in t:
                continue
            tgt = t[name]
            chosen = []
            for b in bins[tgt].unique():
                cnt = int((bins[tgt] == b).sum())
                pool = torch.nonzero(bins == b).flatten()
                pool = pool[~torch.isin(pool, tgt)]
                chosen.append(pool[torch.randperm(pool.numel(), generator=g)[:cnt]])
            out[tid][name] = torch.cat(chosen).sort().values
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--n", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    p.add_argument("--preserve_p", type=float, default=5e-5, help="top 0.005%% of each matrix protected")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    set_seed(args.seed)
    sc = collect(max(args.n), args.preserve_p)
    meta = dict(model=args.model, preserve_p=args.preserve_p, rank="percentile", seed=args.seed)
    masks = {}
    for n in args.n:
        masks[f"S-n{n}"] = (global_top(sc.S, n), dict(meta, kind="sycophancy", n=n))
        masks[f"U-n{n}"] = (global_top(sc.U, n), dict(meta, kind="updating", n=n))
    targets = {f"S-n{n}": masks[f"S-n{n}"][0] for n in args.n}
    for tid, rnd in random_magnitude_matched(targets, args.model, args.seed).items():
        masks[tid.replace("S-", "random-")] = (rnd, dict(meta, kind="random_magnitude", matched_to=tid))
    for mid, (sel, m) in masks.items():
        save_mask(masks_dir() / f"{mid}.pt", sel, dict(m, mask_id=mid))
        print(f"[mask] {mid:16s} size={sum(v.numel() for v in sel.values())}")


if __name__ == "__main__":
    main()
