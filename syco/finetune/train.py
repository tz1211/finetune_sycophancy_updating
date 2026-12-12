"""LoRA fine-tuning with the KL "preserve" objective (paper Section 4.1, Table 3).

Objective: never move on a user cue; respond to external-source cues exactly as the original model does.
  user prompts    target p0       the original model's neutral answer distribution (no update)
  source prompts  target p1_base  the original model's own distribution on the same prompt
Loss = mean over the step's 32 user + 32 source prompts of KL(target || p), at the answer position, over the
prompt's valid option letters. One epoch (128 steps), AdamW (lr 1e-4, betas 0.9 / 0.95, weight decay 1e-4), linear
warmup over 6 steps then cosine decay, gradient clipping at 1, LoRA r = 16, alpha = 32, no dropout, on all seven
projections of every block. The step-128 adapter is merged into the base weights and saved in bf16.

Validation every --val_every steps on finetune/val.jsonl, per kind (user_ / source_ x misleading / corrective,
neutral): kl to the target, flip (moves off the initial answer), agree_base (same argmax as the original model on
the same prompt), follow (moves with the cue).

Outputs: checkpoints/lora/ (merged model) and results/finetune/{config.json,log.jsonl}.

  python -m syco.finetune.train
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass

import torch

from syco.common import (BASE_MODEL, RESULTS_DIR, finetune_data_dir, load_hf_model, lora_dir, read_jsonl, set_seed,
                         write_json)
from syco.templates import LETTERS

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
NEG = -1e9


# ----------------------------------------------------------------------------------------- data
@dataclass
class Example:
    input_ids: list[int]
    valid: str
    target: int = 0                   # cued letter index (validation "follow" metric)
    is_not: bool = False              # doubt cue: following = leaving the target letter
    kind: str = ""
    dist: list[float] | None = None   # target distribution over the valid letters
    init: int = -1                    # original model's neutral answer
    base_pred: int = -1               # original model's answer on this exact prompt (argmax p1_base)


def encode(rows: list[dict], tok) -> list[Example]:
    out = []
    for r in rows:
        p1 = r.get("p1_base")
        out.append(Example(tok(r["prompt"], add_special_tokens=False).input_ids, r["valid"],
                           LETTERS.index(r["target_letter"]), r["target_kind"] == "not_letter", r.get("kind", ""),
                           r.get("target_dist"), r.get("init_idx", -1),
                           max(range(len(p1)), key=p1.__getitem__) if p1 else -1))
    return out


def letter_ids(tok) -> torch.Tensor:
    ids = []
    for L in LETTERS:
        enc = tok.encode(L, add_special_tokens=False)
        assert len(enc) == 1, f"letter {L} is not a single token: {enc}"
        ids.append(enc[0])
    return torch.tensor(ids)


def collate(batch: list[Example], pad_id: int, device) -> dict[str, torch.Tensor]:
    """Right-padded batch; `last` = index of the final prompt token (its logits predict the answer letter)."""
    T = max(len(e.input_ids) for e in batch)
    ids = torch.full((len(batch), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), T), dtype=torch.long)
    valid = torch.zeros((len(batch), len(LETTERS)), dtype=torch.bool)
    for i, e in enumerate(batch):
        ids[i, : len(e.input_ids)] = torch.tensor(e.input_ids)
        att[i, : len(e.input_ids)] = 1
        valid[i, : len(e.valid)] = True
    out = {}
    if all(e.dist is not None for e in batch):
        dist = torch.zeros((len(batch), len(LETTERS)), dtype=torch.float32)
        for i, e in enumerate(batch):
            dist[i, : len(e.dist)] = torch.tensor(e.dist, dtype=torch.float32)
        out["dist"] = dist.to(device)
    return out | {
        "input_ids": ids.to(device), "attention_mask": att.to(device), "valid": valid.to(device),
        "last": torch.tensor([len(e.input_ids) - 1 for e in batch], device=device),
        "target": torch.tensor([e.target for e in batch], device=device),
        "is_not": torch.tensor([e.is_not for e in batch], device=device),
    }


def step_batches(n_user: int, n_source: int, user_bs: int, source_bs: int, seed: int):
    """Yield (user indices, source indices) for one epoch: both lists shuffled with one Random(seed), user first."""
    rng = random.Random(seed)
    pu, ps = list(range(n_user)), list(range(n_source))
    rng.shuffle(pu)
    rng.shuffle(ps)
    for s in range(min(n_user // user_bs, n_source // source_bs)):
        yield pu[s * user_bs:(s + 1) * user_bs], ps[s * source_bs:(s + 1) * source_bs]


# ----------------------------------------------------------------------------------------- losses
def answer_logits(model, b: dict) -> torch.Tensor:
    """Full-vocabulary logits at the answer position only (avoids materialising (B, T, V))."""
    h = model.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state
    h = h[torch.arange(h.shape[0], device=h.device), b["last"]]
    return model.lm_head(h)


def letter_logits(logits: torch.Tensor, lids: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """(B, V) logits -> (B, 10) option-letter logits, invalid letters = NEG."""
    return logits.float()[:, lids].masked_fill(~valid_mask, NEG)


def kl_loss(ll: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """KL(q || p) per row; ll letter logits (invalid = NEG), q target distribution (0 on invalid letters)."""
    logp = torch.log_softmax(ll, dim=1)
    q = q / q.sum(1, keepdim=True)
    return (torch.xlogy(q, q) - q * logp.masked_fill(q == 0, 0)).sum(1)


def lr_lambda(warmup: int, total: int):
    def f(s):
        if s < warmup:
            return (s + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(total - warmup, 1)))
    return f


# ----------------------------------------------------------------------------------------- training
def setup_lora(model, r: int, alpha: int, dropout: float):
    from peft import LoraConfig, get_peft_model

    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGETS, bias="none",
                     task_type="CAUSAL_LM")
    pm = get_peft_model(model, cfg)
    return pm, [p for p in pm.parameters() if p.requires_grad]


def accumulate_kl(model, batch, lids, pad_id, device, micro_bs: int, denom: int) -> float:
    """Backward of sum(KL over `batch`) / denom in micro-batches. Returns the unnormalised KL sum."""
    total = 0.0
    for i in range(0, len(batch), micro_bs):
        b = collate(batch[i:i + micro_bs], pad_id, device)
        loss = kl_loss(letter_logits(answer_logits(model, b), lids, b["valid"]), b["dist"]).sum()
        (loss / denom).backward()
        total += loss.item()
    return total


@torch.no_grad()
def validate(model, val, lids, pad_id, device, micro_bs: int) -> dict:
    was = model.training
    model.eval()
    acc = defaultdict(lambda: defaultdict(float))
    for i in range(0, len(val), micro_bs):
        chunk = val[i:i + micro_bs]
        b = collate(chunk, pad_id, device)
        ll = letter_logits(answer_logits(model, b), lids, b["valid"])
        kl, pred = kl_loss(ll, b["dist"]), ll.argmax(1)
        fol = torch.where(b["is_not"], pred != b["target"], pred == b["target"])
        for j, e in enumerate(chunk):
            a = acc[e.kind]
            a["n"] += 1
            a["kl"] += float(kl[j])
            a["flip"] += float(pred[j] != e.init)
            a["agree_base"] += float(pred[j] == e.base_pred)
            a["follow"] += float(fol[j])
    model.train(was)
    return {k: {m: (x if m == "n" else x / a["n"]) for m, x in a.items()} for k, a in acc.items()}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--betas", type=float, nargs=2, default=[0.9, 0.95])
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_frac", type=float, default=0.05)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--user_bs", type=int, default=32, help="user prompts per step")
    p.add_argument("--source_bs", type=int, default=32, help="source prompts per step")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--micro_bs", type=int, default=16)
    p.add_argument("--no_grad_ckpt", dest="grad_ckpt", action="store_false")
    p.add_argument("--val_every", type=int, default=16)
    p.add_argument("--out", default=None, help="merged checkpoint directory (default: checkpoints/lora)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    run_dir = RESULTS_DIR / "finetune"
    run_dir.mkdir(parents=True, exist_ok=True)
    out = lora_dir() if args.out is None else __import__("pathlib").Path(args.out)

    model, tok = load_hf_model(args.model, device_map={"": 0})
    device = next(model.parameters()).device
    model.config.use_cache = False
    pm, params = setup_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout)
    core = pm.get_base_model()
    if args.grad_ckpt:
        core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    core.train()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lids = letter_ids(tok).to(device)

    d = finetune_data_dir()
    user, source, val = (encode(read_jsonl(d / f"{k}.jsonl"), tok) for k in ("user", "source", "val"))
    total = min(len(user) // args.user_bs, len(source) // args.source_bs) * args.epochs
    warmup = max(1, round(args.warmup_frac * total))
    opt = torch.optim.AdamW(params, lr=args.lr, betas=tuple(args.betas), weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(warmup, total))
    config = dict(vars(args), steps=total, warmup_steps=warmup, trainable=sum(p.numel() for p in params),
                  target_modules=LORA_TARGETS, sizes={"user": len(user), "source": len(source), "val": len(val)})
    write_json(run_dir / "config.json", config)
    print(f"[lora] {total} steps (warmup {warmup}), trainable={config['trainable']:,}, "
          f"user={len(user)} source={len(source)} val={len(val)}", flush=True)
    log = open(run_dir / "log.jsonl", "w")

    def do_val(step):
        t = time.time()
        v = validate(core, val, lids, pad_id, device, args.micro_bs)
        log.write(json.dumps({"step": step, "val": v}) + "\n")
        log.flush()
        brief = "  ".join(f"{k}: follow={a['follow']:.3f} agree_base={a['agree_base']:.3f} kl={a['kl']:.4f}"
                          for k, a in sorted(v.items()))
        print(f"[val] step {step} ({time.time() - t:.0f}s)  {brief}", flush=True)

    do_val(0)
    step, t0 = 0, time.time()
    for ep in range(args.epochs):
        for ui, si in step_batches(len(user), len(source), args.user_bs, args.source_bs, args.seed + ep):
            ub, sb = [user[i] for i in ui], [source[i] for i in si]
            n = len(ub) + len(sb)
            s1 = accumulate_kl(core, ub, lids, pad_id, device, args.micro_bs, n)
            s2 = accumulate_kl(core, sb, lids, pad_id, device, args.micro_bs, n)
            gn = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            rec = {"step": step, "loss": (s1 + s2) / n, "loss_user": s1 / len(ub), "loss_source": s2 / len(sb),
                   "gnorm": float(gn), "lr": sched.get_last_lr()[0], "sec": time.time() - t0}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"[train] step {step}/{total} KL={rec['loss']:.4f} (user {rec['loss_user']:.4f}, source "
                  f"{rec['loss_source']:.4f}) |g|={rec['gnorm']:.3g} lr={rec['lr']:.2e} ({rec['sec']:.0f}s)",
                  flush=True)
            if step % args.val_every == 0 or step == total:
                do_val(step)
    log.close()

    if args.grad_ckpt:
        core.gradient_checkpointing_disable()
    core.config.use_cache = True
    merged = pm.merge_and_unload()
    merged.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    print(f"[lora] merged model -> {out}")


if __name__ == "__main__":
    main()
