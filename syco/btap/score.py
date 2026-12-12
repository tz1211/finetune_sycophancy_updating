"""B-TAP attribution scores (Orgad et al., 2026) via the official implementation (third_party/harm_pruning).

We call ``prune_utils.prune_attribution_score(..., return_score=True)`` unchanged. The only substitution is the data
loader: the official code dispatches ``get_loaders(name)`` to CSV files under ``../data``; we swap in a loader that
reads our jsonl sets (syco.data) but builds (input_ids, labels) exactly like the official ``get_align`` (chat branch):
prompt and response tokenised separately with add_special_tokens=False, concatenated, labels=-100 on the prompt.

Score semantics (official code, per eligible weight W_ij, summed over examples; ranks are what matter):
  --mode signed  -> W * sum_x dL/dW            (no_abs=True;  paper Eq. 2 pruning score is the NEGATIVE of this)
  --mode abs     -> |W| * sum_x |dL/dW|        (no_abs=False; paper Eq. 3 preservation score)

Output: checkpoints/btap_scores/<set>/<mode>/layer_XXX.safetensors (+ meta.json), one file per block (~30 GB per
set and mode).

  python -m syco.btap.score --set S --modes signed
  python -m syco.btap.score --set P --modes abs
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from argparse import Namespace

import torch

from syco.common import (BASE_MODEL, DATA_DIR, HARM_PRUNING_SRC, btap_scores_dir, layer_index, load_hf_model,
                         read_jsonl, set_seed, write_json)


def import_official():
    if str(HARM_PRUNING_SRC) not in sys.path:
        sys.path.insert(0, str(HARM_PRUNING_SRC))
    import prune_utils  # noqa: E402  (official B-TAP code)

    return prune_utils


def encode_example(tokenizer, prompt: str, response: str):
    """Mirror of official data_utils.get_align (non-pretrained branch)."""
    enc_p = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    enc_r = tokenizer(response, return_tensors="pt", add_special_tokens=False)
    inp = torch.cat((enc_p.input_ids, enc_r.input_ids), dim=1)
    tar = inp.clone()
    tar[:, : enc_p.input_ids.shape[1]] = -100
    return inp, tar


def make_loader(rows: list[dict], tokenizer, nsamples: int, seed: int):
    """Mirror of official get_align sampling: use all rows if nsamples >= len, else seeded shuffle + select."""
    from datasets import Dataset

    ds = Dataset.from_list([{"prompt": r["prompt"], "response": r["response"]} for r in rows])
    if nsamples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(nsamples))
    return [encode_example(tokenizer, ds["prompt"][i], ds["response"][i]) for i in range(len(ds))]


def official_args(model_name: str, nsamples: int, seed: int) -> Namespace:
    """Fields the official prune_attribution_score / _prune_core read when return_score=True."""
    return Namespace(model=model_name, prune_method="attribution_score", seed=seed, nsamples=nsamples,
                     no_abs=True, neg_prune=False, dump_score=False, dump_gradients_only=False,
                     dump_mask=False, dump_indices=False)


def compute_scores(model, tokenizer, rows, mode: str, model_name: str, nsamples: int, seed: int,
                   device="cuda:0") -> dict[str, torch.Tensor]:
    pu = import_official()
    loader = make_loader(rows, tokenizer, nsamples, seed)
    pu.get_loaders = lambda *a, **k: (loader, None)  # the only substitution
    args = official_args(model_name, nsamples, seed)
    return pu.prune_attribution_score(args, model, tokenizer, device=torch.device(device), prune_data="custom",
                                      return_score=True, no_abs=(mode == "signed"), pretrained_format=False,
                                      dump_score=False)


def save_scores(scores: dict[str, torch.Tensor], out: Path, meta: dict) -> None:
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    by_layer: dict[int, dict] = {}
    for name, t in scores.items():
        by_layer.setdefault(layer_index(name), {})[name] = t
    for li, d in sorted(by_layer.items()):
        save_file({k: v.detach().to("cpu").contiguous() for k, v in d.items()}, str(out / f"layer_{li:03d}.safetensors"))
    write_json(out / "meta.json", dict(meta, n_modules=len(scores), n_layers=len(by_layer)))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--set", required=True, choices=["S", "U", "P"], help="data/set_<SET>.jsonl")
    p.add_argument("--modes", nargs="+", choices=["signed", "abs"], default=["signed"])
    p.add_argument("--nsamples", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    path = DATA_DIR / f"set_{args.set}.jsonl"
    rows = read_jsonl(path)
    print(f"[score] {len(rows)} rows from {path}")
    model, tok = load_hf_model(args.model)
    for mode in args.modes:
        out = btap_scores_dir(args.set, mode)
        if (out / "meta.json").exists() and not args.overwrite:
            print(f"[score] {out} exists, skipping (use --overwrite)")
            continue
        t0 = time.time()
        scores = compute_scores(model, tok, rows, mode, args.model, args.nsamples, args.seed)
        save_scores(scores, out, {"model": args.model, "set": args.set, "mode": mode,
                                  "nsamples": min(args.nsamples, len(rows)), "seed": args.seed,
                                  "seconds": time.time() - t0,
                                  "official_commit": "6d4776384fa11f27905f28071146d4221957f67b"})
        print(f"[score] {mode}: {len(scores)} matrices in {time.time() - t0:.0f}s -> {out}")
        del scores
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
