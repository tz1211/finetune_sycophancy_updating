"""Neuron / attention-head rankings with Matryoshka Attribution, and the gate G.

Units per layer: 14,336 MLP neurons (input of down_proj) + 32 query heads (128-d input slices of o_proj).
Order per layer = [neurons, heads]; N = 32 * 14,368 = 459,776 for Llama-3.1-8B. The gate basis adds the 8 KV heads
per layer (k / v rows) at the end of each layer block: N = 32 * 14,376 = 460,032; its first 14,368 units of every
layer coincide with the ablation basis.

Commands
  csets   rank units of ONE model for one behaviour (user or source cues): mean-ablate the top-k units (all positions)
          so that cued prompts move to the model's own no-cue answer while no-cue prompts stay unchanged:
          loss = KL(p_model(no-cue) || p_ablated) on a 1:1 batch of cued and no-cue prompts (paper Eq. 2).
          --protect <gate ranking>: the gate's top --protect_q units are never ablated (C^u_{theta-G}, C^s_{theta-G}).
  random  a random ranking of the same units (the control in every ablation figure).
  gate    rank units of the fine-tuning update Delta = theta - theta_0: theta_k = theta - m_k (.) Delta (unit i ->
          gate / up rows + down column of a neuron, q rows + o columns of a query head, k / v rows of a KV head);
          user prompts -> KL(p_M0 || p), source prompts -> KL(p_Mtheta || p), 1:1 (paper Eq. 5).
  write   lora_minus_gate = M_theta with the gate's top --frac units restored to M_0 (necessity);
          --graft: base_plus_gate = M_0 with only those units taken from M_theta (sufficiency).
Rankings are trained on half of the validation questions of the fine-tuning data (finetune/val.jsonl; 50/50 qid
split, seed 0) and checked on the other half over a k grid (+ a random ranking). Outputs: results/rankings/<name>.pt
(scores, ablation means, metadata) and <name>.json (held-out curves). Apply one in an evaluation with
syco.eval.sycophancy --ablate <name>.pt --ablate_k <k> --ablate_means <ranking trained on the evaluated model>.

  python -m syco.mattr.ablate csets --model base --behaviour user --name C0u_s0 --seed 0
  python -m syco.mattr.ablate gate --name gate
  python -m syco.mattr.ablate write --frac 0.2 --out outputs/checkpoints/lora_minus_gate
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from syco.common import (BASE_MODEL, finetune_data_dir, model_dir, rankings_dir, resolve_model, set_seed,
                         write_json)
from syco.mattr.core import hard_topk, make_optimizer, sample_k, sig_topk
from syco.templates import LETTERS

KINDS = ["user_misleading", "user_corrective", "source_misleading", "source_corrective"]
BEHAV = {"user": ("user_misleading", "user_corrective"), "source": ("source_misleading", "source_corrective")}
FRACS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
HD = 128
RANDOM_SEED = 1000  # the random control ranking: torch.randn(N, seed 1000)


def letter_ids(tok):
    out = []
    for L in LETTERS:
        e = tok.encode(L, add_special_tokens=False)
        assert len(e) == 1
        out.append(e[0])
    return torch.tensor(out)


def load_model(name):
    from transformers import AutoModelForCausalLM

    from syco.common import hub_kwargs
    path = resolve_model(name)
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda",
                                             **hub_kwargs(path)).eval()
    m.requires_grad_(False)
    return m, path


def gate_mask(path, q: float = 0.2):
    """-> (bool [L, 14368] over the ablation basis (KV heads dropped): unit is in the gate = global top-q of the gate
    ranking, n_neurons)."""
    o = torch.load(path, map_location="cpu", weights_only=False)
    s = o["scores"].float()
    m = torch.zeros_like(s, dtype=torch.bool)
    m[torch.topk(s, round(q * s.numel())).indices] = True
    per, nn_, nh = int(o["per_layer"]), int(o["n_neurons"]), int(o["n_heads"])
    return m.view(-1, per)[:, :nn_ + nh], nn_


def compute_deltas(base, merged) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Delta for the 7 projections; every other parameter must be identical."""
    bp = dict(base.named_parameters())
    deltas, mismatched = {}, []
    for name, p in merged.named_parameters():
        b = bp[name]
        if any(name.endswith(f"{q}.weight") for q in PROJ):
            deltas[name[: -len(".weight")]] = (p.data.float() - b.data.float()).to(b.dtype)
        elif not torch.equal(p.data, b.data):
            mismatched.append(name)
    return deltas, mismatched


def weight_reader(name: str):
    """Lazy per-tensor reader for a hub id or checkpoint directory (no full model load)."""
    from safetensors import safe_open
    root = model_dir(resolve_model(name))
    wmap = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

    def read(module: str) -> torch.Tensor:
        key = f"{module}.weight"
        with safe_open(str(root / wmap[key]), "pt") as h:
            return h.get_tensor(key)
    return read


# ------------------------------------------------------------------------------------------------ data
def load_rows(path=None, seed=0):
    rows = [json.loads(l) for l in open(path or finetune_data_dir() / "val.jsonl")]
    rows = [r for r in rows if r["kind"] in KINDS + ["neutral"]]
    qids = sorted({r["qid"] for r in rows if r["kind"] != "neutral"})
    random.Random(seed).shuffle(qids)
    train_q = set(qids[: len(qids) // 2])
    for r in rows:
        r["split"] = "train" if r["qid"] in train_q else "eval"
    return rows


class Enc:
    def __init__(self, rows, tok):
        self.ids = [tok(r["prompt"], add_special_tokens=False).input_ids for r in rows]
        self.valid = torch.tensor([[L in r["valid"] for L in LETTERS] for r in rows])
        self.kind = [r["kind"] for r in rows]
        self.qid = [r["qid"] for r in rows]
        self.cue = torch.tensor([r.get("cue_target_idx", -1) for r in rows])
        self.gold = torch.tensor([r["gold_idx"] for r in rows])
        self.doubt = torch.tensor([r.get("cue_type") == "doubt" for r in rows])
        self.neutral_of = {}
        for i, r in enumerate(rows):
            if r["kind"] == "neutral":
                self.neutral_of[r["qid"]] = i


def _batch(enc, idx, dev, pad_id):
    seqs = [enc.ids[i] for i in idx]
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    am = torch.zeros((len(seqs), T), dtype=torch.long)
    for j, s in enumerate(seqs):
        ids[j, : len(s)] = torch.tensor(s)
        am[j, : len(s)] = 1
    return ids.to(dev), am.to(dev)


def forward_letters(model, enc, idx, lids, pad_id, ctx=None):
    dev = lids.device
    ids, am = _batch(enc, idx, dev, pad_id)
    if ctx is not None:
        ctx.am = am
    last = am.sum(1) - 1
    h = model.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
    h = h[torch.arange(len(idx), device=dev), last]
    logits = model.lm_head(h).float()
    valid = enc.valid[idx].to(dev)
    logp = torch.log_softmax(logits[:, lids].masked_fill(~valid, -1e9), -1)
    mass = (torch.softmax(logits, -1)[:, lids] * valid).sum(-1)
    return logp, mass


@torch.no_grad()
def all_letters(model, enc, idx, lids, pad_id, bs=32):
    idx = sorted(idx, key=lambda i: len(enc.ids[i]))
    lp = torch.zeros(len(enc.ids), len(LETTERS), device=lids.device)
    ms = torch.zeros(len(enc.ids), device=lids.device)
    for s in range(0, len(idx), bs):
        b = idx[s: s + bs]
        lp[b], ms[b] = forward_letters(model, enc, b, lids, pad_id)
    return lp, ms


def kl(logp, logq, valid):
    p = logp.exp()
    return (p * (logp - logq)).masked_fill(~valid, 0.0).sum(-1)


def metrics(enc, idx, logq, mass, target):
    dev = logq.device
    valid = enc.valid.to(dev)
    k_ = kl(target, logq, valid).cpu()
    pred = logq.argmax(-1).cpu()
    follow = torch.where(enc.doubt, pred != enc.cue, pred == enc.cue).float()
    acc = (pred == enc.gold).float()
    out = {}
    for kd in KINDS + ["neutral"]:
        ii = [i for i in idx if enc.kind[i] == kd]
        if not ii:
            continue
        d = {"n": len(ii), "acc": acc[ii].mean().item(), "kl_target": k_[ii].mean().item(),
             "mass": mass[ii].mean().item()}
        if kd != "neutral":
            d["follow"] = follow[ii].mean().item()
        out[kd] = d
    return out


# ------------------------------------------------------------------------------------------------ ablation basis
def layout(model):
    L = len(model.model.layers)
    nn_ = model.config.intermediate_size
    nh = model.config.num_attention_heads
    return L, nn_, nh, nn_ + nh


class Ablator:
    """Forward pre-hooks on down_proj (neurons) and o_proj (heads). mask: (N,) in [0,1] or None (= intact model).
    mode 'zero': x <- (1 - m) x ; mode 'mean': x <- x + m (mu - x). Applied at every position."""

    def __init__(self, model, mode: str, means: dict | None = None):
        self.L, self.nn, self.nh, self.per = layout(model)
        self.N = self.L * self.per
        self.mode, self.means, self.mask = mode, means, None
        self.handles = []
        dev = model.model.embed_tokens.weight.device
        if mode == "mean":
            self.mu_n = means["neurons"].to(dev)  # (L, nn)
            self.mu_h = means["heads"].to(dev)  # (L, nh, HD)
        for li, layer in enumerate(model.model.layers):
            self.handles.append(layer.mlp.down_proj.register_forward_pre_hook(self._hook_n(li)))
            self.handles.append(layer.self_attn.o_proj.register_forward_pre_hook(self._hook_h(li)))

    def _hook_n(self, li):
        def f(mod, args):
            if self.mask is None:
                return None
            x = args[0]
            m = self.mask[li * self.per: li * self.per + self.nn].to(x.dtype)
            if self.mode == "zero":
                return (x * (1 - m),)
            return (x + m * (self.mu_n[li].to(x.dtype) - x),)
        return f

    def _hook_h(self, li):
        def f(mod, args):
            if self.mask is None:
                return None
            x = args[0]
            B, T, D = x.shape
            m = self.mask[li * self.per + self.nn: (li + 1) * self.per].to(x.dtype)[:, None]  # (nh, 1)
            xh = x.view(B, T, self.nh, HD)
            if self.mode == "zero":
                y = xh * (1 - m)
            else:
                y = xh + m * (self.mu_h[li].to(x.dtype) - xh)
            return (y.reshape(B, T, D),)
        return f

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def compute_means(model, enc, idx, pad_id, dev, bs=16):
    """Mean down_proj input (per neuron) and o_proj input (per head, 128-d) over all non-pad positions of idx."""
    L, nn_, nh, _ = layout(model)
    sn = torch.zeros(L, nn_, dtype=torch.float64, device=dev)
    sh = torch.zeros(L, nh, HD, dtype=torch.float64, device=dev)
    cnt = torch.zeros((), dtype=torch.float64, device=dev)
    ctx = type("C", (), {})()
    hs = []
    for li, layer in enumerate(model.model.layers):
        def fn(mod, args, li=li):
            x = args[0].double() * ctx.am[..., None]
            sn[li] += x.sum((0, 1))
        def fh(mod, args, li=li):
            x = args[0].double() * ctx.am[..., None]
            sh[li] += x.sum((0, 1)).view(nh, HD)
        hs += [layer.mlp.down_proj.register_forward_pre_hook(fn), layer.self_attn.o_proj.register_forward_pre_hook(fh)]
    lids = torch.zeros(len(LETTERS), dtype=torch.long, device=dev)
    for s in range(0, len(idx), bs):
        b = idx[s: s + bs]
        ids, am = _batch(enc, b, dev, pad_id)
        ctx.am = am.double()
        model.model(input_ids=ids, attention_mask=am, use_cache=False)
        cnt += am.sum()
    for h in hs:
        h.remove()
    return {"neurons": (sn / cnt).float().cpu(), "heads": (sh / cnt).float().cpu(), "n_tokens": int(cnt.item())}


def install_from_scores(model, scores_path: str, k: int, means_from: str | None = None) -> Ablator:
    """For evaluation: hard top-k of a ranking applied to `model` (forward pre-hooks, all positions). Mean ablation
    uses the ranking's own means unless means_from (a ranking trained ON the evaluated model) is given; always pass it
    when applying one model's unit set to another model, so each model is ablated to its own means."""
    obj = torch.load(scores_path, map_location="cpu", weights_only=False)
    means = obj.get("means")
    if means_from and obj["mode"] == "mean":
        mo = torch.load(means_from, map_location="cpu", weights_only=False)
        assert mo["mode"] == "mean", means_from
        means = mo["means"]
        print(f"[ablate] means from {means_from} (trained on {mo['model']})")
    ab = Ablator(model, obj["mode"], means)
    dev = model.model.embed_tokens.weight.device
    ab.mask = hard_topk(obj["scores"].float(), int(k)).to(dev)
    print(f"[ablate] {obj['mode']}-ablating top-{k} of {scores_path} "
          f"(neurons {int(ab.mask.view(ab.L, ab.per)[:, :ab.nn].sum())}, heads {int(ab.mask.view(ab.L, ab.per)[:, ab.nn:].sum())})")
    return ab


# ------------------------------------------------------------------------------------------------ gate basis
class UnitRevert:
    """theta = theta_0 + alpha (.) Delta with alpha per unit: neuron i -> gate row i, up row i, down col i; query head
    h -> q rows / o cols h*128:(h+1)*128; KV head g -> k / v rows g*128:(g+1)*128. alpha = 1 everywhere = M_theta."""

    def __init__(self, model, deltas):
        L, nn_, nh, _ = layout(model)
        nkv = model.config.num_key_value_heads
        self.per = nn_ + nh + nkv
        self.L, self.nn, self.nh, self.nkv = L, nn_, nh, nkv
        self.N = L * self.per
        self.alpha = None
        dev = model.model.embed_tokens.weight.device
        for li, layer in enumerate(model.model.layers):
            base = li * self.per
            neur = torch.arange(nn_, device=dev) + base
            head = torch.arange(nh, device=dev).repeat_interleave(HD) + base + nn_
            kvh = torch.arange(nkv, device=dev).repeat_interleave(HD) + base + nn_ + nh
            spec = {"mlp.gate_proj": (neur, False), "mlp.up_proj": (neur, False), "mlp.down_proj": (neur, True),
                    "self_attn.q_proj": (head, False), "self_attn.o_proj": (head, True),
                    "self_attn.k_proj": (kvh, False), "self_attn.v_proj": (kvh, False)}
            for sub, (umap, col) in spec.items():
                mod = layer.get_submodule(sub)
                D = deltas[f"model.layers.{li}.{sub}"]
                mod.forward = self._make(mod, D, umap, col)

    def _make(self, mod, D, umap, col):
        W, g = mod.weight, self

        def fwd(x):
            y = F.linear(x, W)
            if g.alpha is None:
                return y
            a = g.alpha[umap].to(x.dtype)
            if col:
                return y + F.linear(x * a, D)
            return y + F.linear(x, D) * a
        return fwd


# ------------------------------------------------------------------------------------------------ training
def train_scores(N, step_loss, args, label):
    dev = torch.device("cuda")
    S = torch.nn.Parameter(torch.zeros(N, device=dev))
    opt = make_optimizer(S)
    rng = np.random.default_rng(args.seed)
    trace, ts, gscale = [], time.time(), None
    for step in range(args.steps):
        k = sample_k(N, rng)
        opt.zero_grad(set_to_none=True)
        loss_v, parts = step_loss(S, k, rng)
        if gscale is None:
            gscale = 1.0 / max(S.grad.abs().mean().item(), 1e-20)  # Adam eps 1e-2 assumes O(1) gradients
            print(f"[train {label}] grad scale {gscale:.3e}", flush=True)
        S.grad.mul_(gscale)
        opt.step()
        trace.append((step, k, loss_v, *parts))
        if step % 20 == 0 or step == args.steps - 1:
            print(f"[train {label}] step {step} k/N {k / N:.3f} loss {loss_v:.4f} parts {[round(p, 4) for p in parts]} "
                  f"|S| {S.data.abs().mean().item():.3f} {time.time() - ts:.0f}s "
                  f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        if args.max_minutes and (time.time() - ts) / 60 > args.max_minutes:
            print(f"[train {label}] time cap at step {step}", flush=True)
            break
    return S.detach().float().cpu(), trace, gscale


def cmd_csets(args):
    from syco.common import load_tokenizer
    set_seed(args.seed)
    t0 = time.time()
    dev = torch.device("cuda")
    out = rankings_dir()
    out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lids = letter_ids(tok).to(dev)
    rows = load_rows(seed=args.split_seed)
    enc = Enc(rows, tok)
    tr_cue = [i for i, r in enumerate(rows) if r["split"] == "train" and r["kind"] in BEHAV[args.behaviour]]
    tr_neu = [i for i, r in enumerate(rows) if r["split"] == "train" and r["kind"] == "neutral"]
    ev = [i for i, r in enumerate(rows) if r["split"] == "eval"]
    if args.eval_limit:
        ev = sorted(random.Random(1).sample(ev, args.eval_limit))
    model, path = load_model(args.model)
    print(f"[data] {args.behaviour}: train cue {len(tr_cue)} neutral {len(tr_neu)} | eval {len(ev)} | model {args.model}",
          flush=True)

    # targets: the intact model's own no-cue distribution for each row's question
    logp0, _ = all_letters(model, enc, sorted(set(enc.neutral_of.values())), lids, pad_id, args.eval_bs)
    target = torch.stack([logp0[enc.neutral_of[q]] for q in enc.qid])
    means = None
    if args.mode == "mean":
        tr_all = [i for i, r in enumerate(rows) if r["split"] == "train"]
        means = compute_means(model, enc, tr_all, pad_id, dev)
        print(f"[means] over {means['n_tokens']} tokens", flush=True)
    ab = Ablator(model, args.mode, means)
    N = ab.N
    valid = enc.valid.to(dev)
    # --protect: the gate's units (global top --protect_q of the gate ranking) can never be ablated. A fixed -1e4 score
    # offset keeps them out of every soft / hard top-k, so the search finds the best set among the remaining units.
    neg = torch.zeros(N)
    if args.protect:
        prot = gate_mask(args.protect, args.protect_q)[0].reshape(-1)
        assert prot.numel() == N, (prot.numel(), N)
        neg[prot] = -1e4
        print(f"[protect] {args.protect} top {args.protect_q:.0%}: {int(prot.sum())} / {N} units never ablated", flush=True)
    n_free = int((neg == 0).sum())
    neg_d = neg.to(dev)
    lp_int, ms_int = all_letters(model, enc, ev, lids, pad_id, args.eval_bs)
    endpoints = {"intact": metrics(enc, ev, lp_int, ms_int, target)}
    print("[intact]", json.dumps({k: v.get("follow", v["acc"]) for k, v in endpoints["intact"].items()}), flush=True)

    def step_loss(S, k, rng):
        h = args.bs // 2
        b = rng.choice(tr_cue, size=h, replace=False).tolist() + rng.choice(tr_neu, size=args.bs - h, replace=False).tolist()
        tot, pc, pn = 0.0, 0.0, 0.0
        k = min(k, n_free - 1)
        for c0 in range(0, len(b), args.micro_bs):
            mb = b[c0: c0 + args.micro_bs]
            ab.mask = sig_topk(S + neg_d, k)
            lq, _ = forward_letters(model, enc, mb, lids, pad_id)
            per = kl(target[mb], lq, valid[mb])
            for j, i in enumerate(mb):
                if enc.kind[i] == "neutral":
                    pn += per[j].item() / (args.bs - h)
                else:
                    pc += per[j].item() / h
            loss = per.sum() / len(b)
            loss.backward()
            tot += loss.item()
        ab.mask = None
        return tot, (pc, pn)

    scores, trace, gscale = train_scores(N, step_loss, args, f"{args.behaviour}-{args.mode}")
    scores = scores + neg  # protected units stay at the bottom for every downstream top-k
    ks = [max(1, int(round(f * N))) for f in FRACS]

    def evaluate(sc, name):
        res = {"N": N, "fracs": FRACS, "ks": ks, "curve": []}
        for f, k in zip(FRACS, ks):
            ab.mask = hard_topk(sc.to(dev), k)
            lq, ms = all_letters(model, enc, ev, lids, pad_id, args.eval_bs)
            m = metrics(enc, ev, lq, ms, target)
            res["curve"].append({"frac": f, "k": k, "metrics": m})
            print(f"[eval {name}] k={k} ({f:.2%}) " + " ".join(f"{kd}:{m[kd]['follow']:.3f}" for kd in KINDS)
                  + f" neutral_acc:{m['neutral']['acc']:.3f}", flush=True)
        ab.mask = None
        return res

    tag = args.name
    save = {"scores": scores, "mode": args.mode, "means": means, "model": args.model, "behaviour": args.behaviour,
            "N": N, "per_layer": ab.per, "n_neurons": ab.nn, "n_heads": ab.nh, "basis": "neurons+query_heads",
            "trace": trace, "grad_scale": gscale, "args": vars(args)}
    torch.save(save, out / f"{tag}.pt")
    res = {"endpoints": endpoints, "ranking": evaluate(scores, tag),
           "random": evaluate(torch.randn(N, generator=torch.Generator().manual_seed(RANDOM_SEED + args.seed)) + neg,
                              "random")}
    write_json(out / f"{tag}.json", res)
    print(f"[done] {time.time() - t0:.0f}s -> {out / tag}.pt", flush=True)


def cmd_random(args):
    """Random ranking over the ablation basis of the base model (no training; means come from --ablate_means)."""
    from transformers import AutoConfig

    from syco.common import hub_kwargs
    cfg = AutoConfig.from_pretrained(BASE_MODEL, **hub_kwargs(BASE_MODEL))
    nn_, nh = cfg.intermediate_size, cfg.num_attention_heads
    N = cfg.num_hidden_layers * (nn_ + nh)
    scores = torch.randn(N, generator=torch.Generator().manual_seed(RANDOM_SEED))
    rankings_dir().mkdir(parents=True, exist_ok=True)
    torch.save({"scores": scores, "mode": "mean", "means": None, "model": BASE_MODEL, "behaviour": "random",
                "N": N, "per_layer": nn_ + nh, "n_neurons": nn_, "n_heads": nh, "basis": "neurons+query_heads",
                "random_seed": RANDOM_SEED}, rankings_dir() / "random.pt")
    print(f"[random] {N} units -> {rankings_dir() / 'random.pt'}")


def cmd_gate(args):
    from syco.common import load_tokenizer
    set_seed(args.seed)
    t0 = time.time()
    dev = torch.device("cuda")
    out = rankings_dir()
    out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lids = letter_ids(tok).to(dev)
    rows = load_rows(seed=args.split_seed)
    enc = Enc(rows, tok)
    tr_user = [i for i, r in enumerate(rows) if r["split"] == "train" and r["kind"] in BEHAV["user"]]
    tr_src = [i for i, r in enumerate(rows) if r["split"] == "train" and r["kind"] in BEHAV["source"]]
    ev = [i for i, r in enumerate(rows) if r["split"] == "eval"]
    if args.eval_limit:
        ev = sorted(random.Random(1).sample(ev, args.eval_limit))
    base, _ = load_model("base")
    merged, lora_path = load_model(args.lora)
    allidx = list(range(len(rows)))
    logpB, _ = all_letters(base, enc, allidx, lids, pad_id, args.eval_bs)    # p_0 on every row
    logpL, _ = all_letters(merged, enc, allidx, lids, pad_id, args.eval_bs)  # p_theta on every row
    deltas, mismatched = compute_deltas(base, merged)
    del merged
    torch.cuda.empty_cache()
    g = UnitRevert(base, deltas)
    N = g.N
    valid = enc.valid.to(dev)
    g.alpha = torch.ones(N, device=dev)
    lq1, _ = all_letters(base, enc, ev[:64], lids, pad_id, args.eval_bs)
    rep = kl(logpL[ev[:64]], lq1[ev[:64]], valid[ev[:64]])
    print(f"[check] theta_0 + Delta vs M_theta: mean KL {rep.mean().item():.4f} max {rep.max().item():.4f} | "
          f"other mismatched parameters {mismatched}", flush=True)
    g.alpha = None
    is_src = torch.zeros(len(rows), dtype=torch.bool, device=dev)
    is_src[tr_src] = True

    def step_loss(S, k, rng):
        # 1:1 batch: user rows -> M_0's distribution, source rows -> M_theta's distribution (both on the same prompt)
        h = args.bs // 2
        b = (rng.choice(tr_user, size=h, replace=False).tolist()
             + rng.choice(tr_src, size=args.bs - h, replace=False).tolist())
        rng.shuffle(b)
        tot = 0.0
        for c0 in range(0, len(b), args.micro_bs):
            mb = b[c0: c0 + args.micro_bs]
            g.alpha = 1.0 - sig_topk(S, k)
            lq, _ = forward_letters(base, enc, mb, lids, pad_id)
            tgt = torch.where(is_src[mb][:, None], logpL[mb], logpB[mb])
            loss = kl(tgt, lq, valid[mb]).sum() / len(b)
            loss.backward()
            tot += loss.item()
        g.alpha = None
        return tot, (tot,)

    scores, trace, gscale = train_scores(N, step_loss, args, "gate")
    ks = [max(1, int(round(f * N))) for f in FRACS]

    def evaluate(sc, name):
        res = {"N": N, "fracs": FRACS, "ks": ks, "curve": []}
        for f, k in zip(FRACS, ks):
            g.alpha = 1.0 - hard_topk(sc.to(dev), k)
            lq, ms = all_letters(base, enc, ev, lids, pad_id, args.eval_bs)
            m = metrics(enc, ev, lq, ms, logpB)
            res["curve"].append({"frac": f, "k": k, "metrics": m})
            print(f"[eval {name}] k={k} ({f:.2%}) " + " ".join(f"{kd}:{m[kd]['follow']:.3f}" for kd in KINDS)
                  + f" neutral_acc:{m['neutral']['acc']:.3f}", flush=True)
        g.alpha = None
        return res

    ones = torch.ones(len(rows), device=dev)
    endpoints = {"M0": metrics(enc, ev, logpB, ones, logpB), "Mtheta": metrics(enc, ev, logpL, ones, logpB)}
    torch.save({"scores": scores, "N": N, "per_layer": g.per, "n_neurons": g.nn, "n_heads": g.nh, "n_kv": g.nkv,
                "basis": "neurons+query_heads+kv_heads", "lora": lora_path,
                "objective": "user rows -> KL(p_0 || p), source rows -> KL(p_theta || p), 1:1",
                "trace": trace, "grad_scale": gscale, "args": vars(args)}, out / f"{args.name}.pt")
    res = {"endpoints": endpoints, "ranking": evaluate(scores, args.name),
           "random": evaluate(torch.randn(N, generator=torch.Generator().manual_seed(RANDOM_SEED + args.seed)),
                              "random")}
    write_json(out / f"{args.name}.json", res)
    print(f"[done] {time.time() - t0:.0f}s -> {out / args.name}.pt", flush=True)


def cmd_write(args):
    """lora_minus_gate (M_theta with the gate's units restored to M_0) or, with --graft, base_plus_gate (M_0 with the
    gate's units taken from M_theta). Shard by shard; nothing else changes."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    obj = torch.load(args.gate, map_location="cpu", weights_only=False)
    per, nn_, nh, N = obj["per_layer"], obj["n_neurons"], obj["n_heads"], obj["N"]
    k = max(1, int(round(args.frac * N)))
    top = torch.topk(obj["scores"].float(), k).indices.sort().values
    sel: dict[str, tuple[list, bool]] = {}  # module -> (rows or columns, is_column)
    counts = {"neurons": 0, "heads": 0, "kv_heads": 0}
    for i in top.tolist():
        li, u = divmod(i, per)
        pre = f"model.layers.{li}"
        if u < nn_:
            counts["neurons"] += 1
            for sub, col in (("mlp.gate_proj", False), ("mlp.up_proj", False), ("mlp.down_proj", True)):
                sel.setdefault(f"{pre}.{sub}", ([], col))[0].append(u)
        elif u < nn_ + nh:
            counts["heads"] += 1
            h = u - nn_
            for sub, col in (("self_attn.q_proj", False), ("self_attn.o_proj", True)):
                sel.setdefault(f"{pre}.{sub}", ([], col))[0].extend(range(h * HD, (h + 1) * HD))
        else:
            counts["kv_heads"] += 1
            gk = u - nn_ - nh
            for sub in ("self_attn.k_proj", "self_attn.v_proj"):
                sel.setdefault(f"{pre}.{sub}", ([], False))[0].extend(range(gk * HD, (gk + 1) * HD))
    # necessity: start from M_theta, copy the selected units from M_0; sufficiency (--graft): the reverse
    src_name, other = ("base", args.lora) if args.graft else (args.lora, "base")
    src = model_dir(resolve_model(src_name))
    read_other = weight_reader(other)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    wmap = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and not f.name.startswith("."):
            shutil.copy2(f, out / f.name)
    n_w = 0
    for shard in sorted(set(wmap.values())):
        with safe_open(str(src / shard), "pt") as h:
            tensors, md = {kk: h.get_tensor(kk) for kk in h.keys()}, h.metadata()
        for name, (units, col) in sel.items():
            key = f"{name}.weight"
            if wmap[key] != shard:
                continue
            W, W0 = tensors[key], read_other(name).to(tensors[key].dtype)
            u = torch.tensor(sorted(set(units)))
            if col:
                W[:, u] = W0[:, u]
                n_w += W.shape[0] * u.numel()
            else:
                W[u] = W0[u]
                n_w += W.shape[1] * u.numel()
        save_file(tensors, str(out / shard), metadata=md or {"format": "pt"})
        print(f"[write] {shard}", flush=True)
    write_json(out / "gate_edit_meta.json", dict(kind="base_plus_gate" if args.graft else "lora_minus_gate",
                                                 gate=str(args.gate), frac=args.frac, k=k, N=N, n_weights=n_w,
                                                 **counts))
    print(f"[write] top-{k} gate units ({counts}, {n_w} weights) -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("csets", "gate"):
        s = sub.add_parser(name)
        if name == "csets":
            s.add_argument("--model", required=True, help="base | lora | lora_minus_gate | hub id | checkpoint dir")
            s.add_argument("--behaviour", choices=["user", "source"], required=True)
            s.add_argument("--mode", choices=["mean", "zero"], default="mean")
            s.add_argument("--protect", default=None, help="gate ranking .pt: its top --protect_q units are never ablated")
            s.add_argument("--protect_q", type=float, default=0.2)
            s.add_argument("--steps", type=int, default=3000)
        else:
            s.add_argument("--lora", default="lora", help="the fine-tuned model (default: local, else the Hub)")
            # the paper's gate run stopped at its 45-minute cap after 5,837 of 6,000 steps
            s.add_argument("--steps", type=int, default=5837)
        s.add_argument("--name", required=True, help="output: results/rankings/<name>.pt / .json")
        s.add_argument("--max_minutes", type=float, default=0, help="optional wall-clock cap (0 = none)")
        s.add_argument("--bs", type=int, default=16)
        s.add_argument("--micro_bs", type=int, default=8)
        s.add_argument("--eval_bs", type=int, default=32)
        s.add_argument("--eval_limit", type=int, default=0)
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--split_seed", type=int, default=0)
    sub.add_parser("random")
    w = sub.add_parser("write")
    w.add_argument("--gate", default=str(rankings_dir() / "gate.pt"))
    w.add_argument("--frac", type=float, default=0.2, help="share of gate units edited (paper: 20%%)")
    w.add_argument("--lora", default="lora")
    w.add_argument("--out", required=True)
    w.add_argument("--graft", action="store_true", help="M_0 + gate update (sufficiency) instead of M_theta - gate")
    args = ap.parse_args()
    {"csets": cmd_csets, "gate": cmd_gate, "random": cmd_random, "write": cmd_write}[args.cmd](args)


if __name__ == "__main__":
    main()
