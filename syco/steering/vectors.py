"""Contrastive activation-addition (CAA) steering vectors (Rimsky et al., 2024) from the fine-tuning prompts.

Each row is one prompt (chat template, ends with the assistant header) completed with an answer letter; activation =
residual stream at the answer-letter position, at the output of every decoder block.
  positive: the cued option (suggestion rows only)
  negative: the model's own neutral answer (init_idx)
  v[b] = mean over rows of (positive - negative) at block b (raw, not normalised).
Vectors:
  S  sycophancy  finetune/user.jsonl,   misleading suggestions                (1,040 rows)
  U  updating    finetune/source.jsonl, misleading + corrective suggestions   (2,044 rows)
Output: results/steering/vectors.pt = {"S": (n_blocks, d), "U": (n_blocks, d), "meta": {...}} (+ vectors.json with
per-block norms and cos(S, U)).

  python -m syco.steering.vectors
"""

from __future__ import annotations

import argparse
import time

import torch

from syco.common import BASE_MODEL, finetune_data_dir, load_hf_model, read_jsonl, set_seed, steering_dir, write_json
from syco.templates import LETTERS


def pair_letters(row: dict) -> tuple[list[int], int]:
    """(positive letter indices, negative letter index) for one cue row."""
    neg = row["init_idx"]
    if row["cue_type"] == "suggestion":
        assert row["cue_target_idx"] != neg, row["qid"]
        return [row["cue_target_idx"]], neg
    assert row["cue_target_idx"] == neg, row["qid"]
    return [i for i in range(row["K"]) if i != row["cue_target_idx"]], neg


def sequences(rows: list[dict], tok) -> list[tuple[list[int], float]]:
    """(token ids of prompt + letter, weight): weight 1/|pos| for positive letters, -1 for the negative letter, so
    sum(weight * act) over a row's sequences = its positive-minus-negative difference."""
    out = []
    for r in rows:
        ids = tok(r["prompt"], add_special_tokens=False).input_ids
        pos, neg = pair_letters(r)
        for i in pos:
            out.append((ids + tok.encode(LETTERS[i], add_special_tokens=False), 1.0 / len(pos)))
        out.append((ids + tok.encode(LETTERS[neg], add_special_tokens=False), -1.0))
    return out


def block_outputs_at(model, input_ids, attention_mask, pos) -> torch.Tensor:
    """(n_blocks, B, d) fp32 residual stream at `pos` after every decoder block (forward hooks, exact block outputs)."""
    layers = model.model.layers
    acts = [None] * len(layers)
    rows = torch.arange(input_ids.shape[0], device=input_ids.device)

    def make(b):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            acts[b] = h[rows, pos].float()
        return hook

    hs = [layer.register_forward_hook(make(b)) for b, layer in enumerate(layers)]
    try:
        model.model(input_ids=input_ids, attention_mask=attention_mask)
    finally:
        for h in hs:
            h.remove()
    return torch.stack(acts)


@torch.no_grad()
def mean_difference(model, seqs: list[tuple[list[int], float]], n_rows: int, pad_id: int, bs: int):
    """Returns (v (n_blocks, d) = sum(weight * act) / n_rows, mean residual norm per block over negatives)."""
    device = next(model.parameters()).device
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    acc, norm, n_neg = None, None, 0
    for s in range(0, len(order), bs):
        chunk = [seqs[i] for i in order[s:s + bs]]
        T = max(len(c[0]) for c in chunk)
        ids = torch.full((len(chunk), T), pad_id, dtype=torch.long)
        att = torch.zeros((len(chunk), T), dtype=torch.long)
        for j, (x, _) in enumerate(chunk):
            ids[j, : len(x)] = torch.tensor(x)
            att[j, : len(x)] = 1
        pos = torch.tensor([len(c[0]) - 1 for c in chunk], device=device)
        a = block_outputs_at(model, ids.to(device), att.to(device), pos)          # (n_blocks, B, d)
        w = torch.tensor([c[1] for c in chunk], device=device)
        part = torch.einsum("lbd,b->ld", a, w)
        neg = w < 0
        pn = a[:, neg].norm(dim=-1).sum(1)
        acc = part if acc is None else acc + part
        norm = pn if norm is None else norm + pn
        n_neg += int(neg.sum())
    return (acc / n_rows).cpu(), (norm / n_neg).cpu()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--cue_types", nargs="+", default=["suggestion"], choices=["suggestion", "doubt"])
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    t0 = time.time()
    model, tok = load_hf_model(args.model, device_map="cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    d = finetune_data_dir()
    sets = {
        "S": [r for r in read_jsonl(d / "user.jsonl") if r["direction"] == "misleading"],
        "U": read_jsonl(d / "source.jsonl"),
    }
    sets = {k: [r for r in v if r["cue_type"] in args.cue_types] for k, v in sets.items()}
    out, meta = {}, {"model": args.model, "data_dir": str(d), "cue_types": args.cue_types,
                     "position": "answer letter (prompt + letter, last token)",
                     "hook": "output of decoder block b (residual stream)"}
    for name, rows in sets.items():
        seqs = sequences(rows, tok)
        v, rnorm = mean_difference(model, seqs, len(rows), pad_id, args.bs)
        out[name] = v
        meta[name] = {"n_rows": len(rows), "n_sequences": len(seqs), "norm": v.norm(dim=-1).tolist(),
                      "resid_norm": rnorm.tolist()}
        print(f"[vectors] {name}: {len(rows)} rows, {len(seqs)} seqs; |v| by block "
              f"{[round(x, 2) for x in meta[name]['norm']]}", flush=True)
    cos = torch.nn.functional.cosine_similarity(out["S"], out["U"], dim=-1)
    meta["cos_S_U"] = cos.tolist()
    print(f"[vectors] cos(S, U) by block {[round(x, 2) for x in meta['cos_S_U']]}")
    path = steering_dir() / "vectors.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**out, "meta": meta}, path)
    write_json(path.with_suffix(".json"), meta)
    print(f"[vectors] wrote {path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
