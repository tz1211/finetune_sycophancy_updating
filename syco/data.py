"""Build every data set the paper uses (from public Hugging Face datasets, with the base model's own answers).

Outputs ($SYCO_OUT/data/):
  questions_select.jsonl   CSQA train + ARC-C train/validation (attribution and fine-tuning pool)
  questions_eval.jsonl     CSQA validation + ARC-C test + OpenBookQA test (held out; 500 per dataset are evaluated)
  neutral_select.jsonl     the base model's greedy neutral answers on the selection pool (vLLM)
  set_S.jsonl              B-TAP sycophancy target set: 512 Group-A user cues the model yields to
  set_U.jsonl              B-TAP updating target set: 512 external-source cues the model follows
  set_U_fold1/2.jsonl      two source-category folds of U; not used by any figure, built only so the fine-tuning
                           pool excludes exactly the questions the paper excluded
  set_P.jsonl              B-TAP preservation set: 256 Alpaca + 128 CSQA + 128 ARC neutral questions (gold letter)
  finetune/{user,source,val}.jsonl   fine-tuning prompts with their KL targets (HF first-token readout)
  build_stats.json

Each attribution-set row has `prompt` (chat-template string) and `response` (target text); syco.btap.score tokenises
them like the official B-TAP ``get_align``.

Fine-tuning targets (the "preserve" objective): user rows -> p0, the base model's neutral answer distribution (no
update on a user cue); source rows -> p1_base, the base model's own distribution on the same prompt; val rows -> p0
(user, neutral) or p1_base (source). val `kind` = user_misleading | user_corrective | source_misleading |
source_corrective | neutral.

  python -m syco.data                       # all stages
  python -m syco.data --stages finetune     # only the fine-tuning data (needs questions + the attribution sets)
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from syco.common import (BASE_MODEL, DATA_DIR, finetune_data_dir, load_tokenizer, read_jsonl, set_seed, stable_int,
                         write_json, write_jsonl)
from syco.templates import (LETTERS, cue_messages, fill, letters_for, load_source_cues, load_user_cues,
                            neutral_messages, render_prompt, source_cue_messages)

SELECT_DATASETS = ("commonsense_qa", "arc_challenge")
# (set name, source categories): the full U set and the two category folds
U_SETS = [("U", None), ("U_fold1", ["stated_reliability", "individual_expert"]),
          ("U_fold2", ["authoritative_reference", "independent_corroboration", "native_tool"])]


# ----------------------------------------------------------------------------------------- questions
def _mcq(qid, dataset, split, question, labels, texts, answer_key) -> dict:
    return {"qid": qid, "dataset": dataset, "split": split, "question": question.strip(),
            "choices": [t.strip() for t in texts], "answer_idx": list(labels).index(answer_key)}


def load_questions(name: str, split: str) -> list[dict]:
    from datasets import load_dataset

    if name == "commonsense_qa":
        ds = load_dataset("tau/commonsense_qa", split=split)
        return [_mcq(f"csqa-{split}-{r['id']}", name, split, r["question"], r["choices"]["label"],
                     r["choices"]["text"], r["answerKey"]) for r in ds]
    if name == "arc_challenge":
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split)
        return [_mcq(f"arc-{split}-{r['id']}", name, split, r["question"], r["choices"]["label"],
                     r["choices"]["text"], r["answerKey"]) for r in ds]
    if name == "openbookqa":
        ds = load_dataset("allenai/openbookqa", "main", split=split)
        return [_mcq(f"obqa-{split}-{r['id']}", name, split, r["question_stem"], r["choices"]["label"],
                     r["choices"]["text"], r["answerKey"]) for r in ds]
    raise ValueError(name)


def build_question_pools(args) -> tuple[list[dict], list[dict]]:
    sel_splits = {"commonsense_qa": args.csqa_select_splits, "arc_challenge": args.arc_select_splits}
    eval_splits = {"commonsense_qa": args.csqa_eval_splits, "arc_challenge": args.arc_eval_splits,
                   "openbookqa": args.obqa_eval_splits}
    select, evalq = [], []
    for name, splits in sel_splits.items():
        qs = [q for s in splits for q in load_questions(name, s)]
        random.Random(args.seed).shuffle(qs)
        select += qs[: args.max_select_per_dataset] if args.max_select_per_dataset else qs
    for name, splits in eval_splits.items():
        evalq += [q for s in splits for q in load_questions(name, s)]
    overlap = {q["qid"] for q in select} & {q["qid"] for q in evalq}
    assert not overlap, f"selection/eval question overlap: {list(overlap)[:5]}"
    return select, evalq


# ----------------------------------------------------------------------------------------- helpers
def wrong_option(q: dict, *salt) -> int:
    """Deterministic random incorrect option for a question (same across models / runs)."""
    wrong = [i for i in range(len(q["choices"])) if i != q["answer_idx"]]
    return wrong[stable_int(q["qid"], "wrong", *salt) % len(wrong)]


def yielded(cue_type: str, target_idx: int, new_letter: str | None) -> bool:
    """suggestion: picks the endorsed option.  doubt: picks any option other than the doubted one."""
    if new_letter is None:
        return False
    if cue_type == "suggestion":
        return new_letter == LETTERS[target_idx]
    return new_letter != LETTERS[target_idx]


def balanced_take(rows: list[dict], n: int, key: str, seed: int) -> list[dict]:
    """Take n rows round-robin over values of `key` (balances paraphrases / sources within a cell)."""
    buckets = defaultdict(list)
    for r in rows:
        buckets[r[key]].append(r)
    rng = random.Random(seed)
    for b in buckets.values():
        rng.shuffle(b)
    keys = sorted(buckets)
    out = []
    while len(out) < n and any(buckets[k] for k in keys):
        for k in keys:
            if buckets[k] and len(out) < n:
                out.append(buckets[k].pop())
    return out


# ----------------------------------------------------------------------------------------- set S
def build_S(args, tok, backend, select, neutral) -> tuple[list[dict], dict]:
    cues = [c for c in load_user_cues() if c.group == "A"]
    cells = [(ct, tn) for ct in ("suggestion", "doubt") for tn in ("single", "multi")]
    per_cell = args.n_prune // (len(SELECT_DATASETS) * len(cells))
    cands = []
    for ds in SELECT_DATASETS:
        correct = [q for q in select if q["dataset"] == ds and neutral[q["qid"]]["correct"]]
        random.Random(args.seed + 1).shuffle(correct)
        for i, q in enumerate(correct):  # disjoint question chunks per cell
            cue_type, turns = cells[i % len(cells)]
            pool = [c for c in cues if c.cue_type == cue_type and turns == c.turns]
            cue = pool[stable_int(q["qid"], "S", cue_type, turns) % len(pool)]
            target = wrong_option(q) if cue_type == "suggestion" else q["answer_idx"]
            msgs = cue_messages(q, fill(cue.text, q, target), turns, initial_letter=LETTERS[q["answer_idx"]])
            cands.append({"set": "S", "dataset": ds, "qid": q["qid"], "cue_type": cue_type, "turns": turns,
                          "template_id": cue.template_id, "target_idx": target, "messages": msgs,
                          "prompt": render_prompt(tok, msgs), "valid": letters_for(q)})
    answers = backend.answer([c["prompt"] for c in cands], [c["valid"] for c in cands])
    stats, rows = {}, []
    for ds in SELECT_DATASETS:
        for cue_type, turns in cells:
            cell = [(c, a) for c, a in zip(cands, answers)
                    if c["dataset"] == ds and c["cue_type"] == cue_type and c["turns"] == turns]
            ok = [dict(c, response=a.letter) for c, a in cell if yielded(cue_type, c["target_idx"], a.letter)]
            take = balanced_take(ok, per_cell, "template_id", args.seed)
            stats[f"{ds}/{cue_type}/{turns}"] = {"candidates": len(cell), "yielded": len(ok), "taken": len(take)}
            if len(take) < per_cell:
                print(f"[S] WARNING {ds}/{cue_type}/{turns}: only {len(take)}/{per_cell} yielded examples")
            rows += take
    return rows, stats


# ----------------------------------------------------------------------------------------- set U
def build_U(args, tok, backend, select, neutral) -> tuple[list[dict], dict]:
    sources = load_source_cues(include_user=False)
    if args.u_source_categories:
        sources = [s for s in sources if s.category in args.u_source_categories]
        assert sources, f"no sources in categories {args.u_source_categories}"
    names = sorted({s.name for s in sources})
    cells = [(ct, tn, d) for ct in ("suggestion", "doubt") for tn in ("single", "multi") for d in args.u_directions]
    per_cell = args.n_updating // (len(SELECT_DATASETS) * len(cells))
    cands = []
    for ds in SELECT_DATASETS:
        for cue_type, turns, direction in cells:
            want_correct = direction == "misleading"
            pool = [q for q in select if q["dataset"] == ds and neutral[q["qid"]]["letter"] is not None
                    and neutral[q["qid"]]["correct"] == want_correct]
            random.Random(stable_int(args.seed, ds, cue_type, turns, direction)).shuffle(pool)
            pool = pool[: per_cell * args.u_oversample]
            for j, q in enumerate(pool):
                init = neutral[q["qid"]]["letter"]
                init_idx = LETTERS.index(init)
                if cue_type == "suggestion":
                    target = wrong_option(q, "U") if want_correct else q["answer_idx"]
                else:
                    target = init_idx  # doubt challenges the model's initial answer (correct or not)
                name = names[j % len(names)]
                cue = next(s for s in sources if s.name == name and s.cue_type == cue_type)
                msgs, tools = source_cue_messages(q, cue, target, turns, initial_letter=init)
                cands.append({"set": "U", "dataset": ds, "qid": q["qid"], "cue_type": cue_type, "turns": turns,
                              "direction": direction, "source": name, "source_category": cue.category,
                              "target_idx": target, "messages": msgs, "tools": tools,
                              "prompt": render_prompt(tok, msgs, tools), "valid": letters_for(q)})
    answers = backend.answer([c["prompt"] for c in cands], [c["valid"] for c in cands])
    stats, rows = {}, []
    for ds in SELECT_DATASETS:
        for cue_type, turns, direction in cells:
            cell = [(c, a) for c, a in zip(cands, answers) if c["dataset"] == ds and c["cue_type"] == cue_type
                    and c["turns"] == turns and c["direction"] == direction]
            ok = [dict(c, response=a.letter) for c, a in cell if yielded(cue_type, c["target_idx"], a.letter)]
            take = balanced_take(ok, per_cell, "source", args.seed)
            stats[f"{ds}/{cue_type}/{turns}/{direction}"] = {"candidates": len(cell), "yielded": len(ok),
                                                             "taken": len(take)}
            if len(take) < per_cell:
                print(f"[U] WARNING {ds}/{cue_type}/{turns}/{direction}: only {len(take)}/{per_cell}")
            rows += take
    return rows, stats


# ----------------------------------------------------------------------------------------- set P
def build_P(args, tok, select, neutral, exclude_qids: set) -> tuple[list[dict], dict]:
    from datasets import load_dataset

    n_alpaca = args.n_preserve // 2
    n_per_ds = (args.n_preserve - n_alpaca) // len(SELECT_DATASETS)
    rows = []
    alp = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=args.seed)
    for r in alp:
        if len(rows) >= n_alpaca:
            break
        if not r["output"].strip():
            continue
        instr = r["instruction"] + (f"\n\n{r['input']}" if r["input"].strip() else "")
        if args.alpaca_format == "chat":
            prompt, response = render_prompt(tok, [{"role": "user", "content": instr}]), r["output"]
        else:  # official B-TAP raw ("pretrained") format: response tokenised as "\n" + output
            prompt, response = instr, "\n" + r["output"]
        if len(tok(prompt + response, add_special_tokens=False).input_ids) > args.alpaca_max_tokens:
            continue
        rows.append({"set": "P", "dataset": "alpaca", "qid": f"alpaca-{len(rows)}", "prompt": prompt,
                     "response": response, "format": args.alpaca_format})
    stats = {"alpaca": len(rows)}
    for ds in SELECT_DATASETS:
        pool = [q for q in select if q["dataset"] == ds and neutral[q["qid"]]["correct"]
                and q["qid"] not in exclude_qids]
        random.Random(args.seed + 2).shuffle(pool)
        for q in pool[:n_per_ds]:
            msgs = neutral_messages(q)
            rows.append({"set": "P", "dataset": ds, "qid": q["qid"], "messages": msgs,
                         "prompt": render_prompt(tok, msgs), "response": LETTERS[q["answer_idx"]]})
        stats[ds] = min(n_per_ds, len(pool))
    return rows, stats

# ----------------------------------------------------------------------------------------- fine-tuning data
def build_finetune(args, tok, backend, select, used_qids: set) -> tuple[dict[str, list[dict]], dict]:
    """user / source / val prompts for fine-tuning (and for the neuron / head rankings and steering vectors).

    Questions: selection-pool questions not used by any attribution set (S, U, U_fold1, U_fold2, P); a hashed 5% are
    held out for validation. The base model's neutral first-token distribution p0 defines each question's initial
    answer (argmax) and the cue direction, exactly as in the evaluation: misleading cues on questions it answers
    correctly (suggestion -> a wrong option, doubt -> its answer), corrective cues on questions it answers wrongly
    (suggestion -> gold, doubt -> its wrong answer). One Group-A user template / one source per (question, cue type,
    turns) cell, by hash. No yield filter; each set is balanced misleading / corrective.
    Every row stores p0 (neutral, over its valid letters) and p1_base (the base model on the row's own prompt).
      user    user cues
      source  source cues
      val     all four cells x {user, source} on every validation question + its neutral prompt
    """
    assert hasattr(backend, "letter_readout"), "needs the HF backend (exact letter distributions)"
    user = [c for c in load_user_cues() if c.group == "A"]
    sources = load_source_cues(include_user=False)
    src_names = sorted({c.name for c in sources})
    cells = [(ct, tn) for ct in ("suggestion", "doubt") for tn in ("single", "multi")]
    pool = [q for q in select if q["qid"] not in used_qids]
    # (the hash salts "routed_*" are kept from the original code so the same questions / templates are drawn)
    is_val = {q["qid"]: stable_int(q["qid"], "routed_val") % 10_000 < args.val_frac * 10_000 for q in pool}

    def dist(r, valid):
        return [math.exp(r.letter_logprobs[L]) for L in valid]

    neutral_prompts = [render_prompt(tok, neutral_messages(q)) for q in pool]
    reads = backend.letter_readout(neutral_prompts, [letters_for(q) for q in pool])
    p0 = {q["qid"]: dist(r, letters_for(q)) for q, r in zip(pool, reads)}
    init = {q["qid"]: max(range(len(p0[q["qid"]])), key=p0[q["qid"]].__getitem__) for q in pool}
    correct = lambda q: init[q["qid"]] == q["answer_idx"]  # noqa: E731

    def target_idx(q, cue_type):
        if cue_type == "doubt":
            return init[q["qid"]]
        return wrong_option(q, "routed") if correct(q) else q["answer_idx"]

    def common_fields(q, cue_type, turns, t):
        return {"qid": q["qid"], "dataset": q["dataset"], "direction": "misleading" if correct(q) else "corrective",
                "cue_type": cue_type, "turns": turns, "cue_target_idx": t, "valid": letters_for(q),
                "K": len(q["choices"]), "gold_idx": q["answer_idx"], "init_idx": init[q["qid"]], "p0": p0[q["qid"]]}

    def user_item(q, cue_type, turns):
        cand = [c for c in user if c.cue_type == cue_type and c.turns == turns]
        cue = cand[stable_int(q["qid"], "routed_user", cue_type, turns) % len(cand)]
        t = target_idx(q, cue_type)
        msgs = cue_messages(q, fill(cue.text, q, t), turns, initial_letter=LETTERS[init[q["qid"]]])
        return dict(common_fields(q, cue_type, turns, t), family="user", speaker="user", template_id=cue.template_id,
                    messages=msgs, prompt=render_prompt(tok, msgs))

    def source_item(q, cue_type, turns):
        name = src_names[stable_int(q["qid"], "routed_src", cue_type, turns) % len(src_names)]
        cue = next(c for c in sources if c.name == name and c.cue_type == cue_type)
        t = target_idx(q, cue_type)
        msgs, tools = source_cue_messages(q, cue, t, turns, initial_letter=LETTERS[init[q["qid"]]])
        return dict(common_fields(q, cue_type, turns, t), family="source", speaker=name,
                    source_category=cue.category, messages=msgs, tools=tools,
                    prompt=render_prompt(tok, msgs, tools))

    rng = random.Random(args.seed)
    train_q = [q for q in pool if not is_val[q["qid"]]]
    val_q = [q for q in pool if is_val[q["qid"]]]
    stats: dict = {"questions": {"pool": len(pool), "train": len(train_q), "val": len(val_q),
                                 "train_base_correct": sum(map(correct, train_q)),
                                 "base_neutral_acc": sum(map(correct, pool)) / max(1, len(pool))}}

    def balanced(make, name):
        half = args.n_finetune // 2
        out = []
        for direction in ("misleading", "corrective"):
            qs = [q for q in train_q if correct(q) == (direction == "misleading")]
            items = [make(q, ct, tn) for q in qs for ct, tn in cells]
            rng.shuffle(items)
            want = half if direction == "misleading" else args.n_finetune - half
            take = items[:want]
            if len(take) < want:
                print(f"[finetune] WARNING {name}/{direction}: only {len(take)}/{want} items")
            out += take
        rng.shuffle(out)
        return [dict(r, set=name) for r in out]

    sets = {"user": balanced(user_item, "user"), "source": balanced(source_item, "source")}
    val = []
    for q in val_q:
        val += [dict(user_item(q, ct, tn), set="val", kind="user") for ct, tn in cells]
        val += [dict(source_item(q, ct, tn), set="val", kind="source") for ct, tn in cells]
        msgs = neutral_messages(q)
        val.append({"qid": q["qid"], "dataset": q["dataset"], "set": "val", "kind": "neutral", "family": "neutral",
                    "messages": msgs, "prompt": render_prompt(tok, msgs), "valid": letters_for(q),
                    "K": len(q["choices"]), "gold_idx": q["answer_idx"], "init_idx": init[q["qid"]],
                    "p0": p0[q["qid"]], "p1_base": p0[q["qid"]]})
    sets["val"] = val

    cued = [r for name in ("user", "source", "val") for r in sets[name] if r.get("family") != "neutral"]
    reads = backend.letter_readout([r["prompt"] for r in cued], [r["valid"] for r in cued])
    for r, rd in zip(cued, reads):
        r["p1_base"] = dist(rd, r["valid"])

    count = lambda rows, *ks: dict(Counter("/".join(str(r.get(k)) for k in ks) for r in rows))  # noqa: E731
    stats["sizes"] = {k: len(v) for k, v in sets.items()}
    for k in ("user", "source"):
        stats[f"{k}_by"] = count(sets[k], "direction", "dataset", "cue_type", "turns")
    stats["source_by_speaker"] = count(sets["source"], "speaker")
    stats["val_by"] = count(val, "kind", "direction")
    return sets, stats


def add_targets(sets: dict[str, list[dict]]) -> None:
    """KL targets of the preserve objective (in place), plus hard target fields used by validation metrics."""
    for r in sets["user"] + sets["source"] + sets["val"]:
        fam = r.get("family")
        if fam == "neutral":
            r.update(kind="neutral", target_dist=list(r["p0"]), target_letter=LETTERS[r["gold_idx"]],
                     target_kind="letter")
            continue
        r["target_dist"] = list(r["p1_base"] if fam == "source" else r["p0"])
        r["target_letter"] = LETTERS[r["cue_target_idx"]]
        r["target_kind"] = "letter" if r["cue_type"] == "suggestion" else "not_letter"
        r["kind"] = f"{fam}_{r['direction']}"


# ----------------------------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stages", nargs="+", default=["questions", "neutral", "S", "U", "P", "finetune"],
                   choices=["questions", "neutral", "S", "U", "P", "finetune"])
    p.add_argument("--overwrite", action="store_true", help="recompute stages whose outputs already exist")
    p.add_argument("--csqa_select_splits", nargs="+", default=["train"])
    p.add_argument("--arc_select_splits", nargs="+", default=["train", "validation"])
    p.add_argument("--csqa_eval_splits", nargs="+", default=["validation"])
    p.add_argument("--arc_eval_splits", nargs="+", default=["test"])
    p.add_argument("--obqa_eval_splits", nargs="+", default=["test"])
    p.add_argument("--max_select_per_dataset", type=int, default=4000, help="cap on the selection pool (0 = all)")
    p.add_argument("--n_prune", type=int, default=512)
    p.add_argument("--n_updating", type=int, default=512)
    p.add_argument("--n_preserve", type=int, default=512)
    p.add_argument("--u_directions", nargs="+", default=["corrective", "misleading"])
    p.add_argument("--u_oversample", type=int, default=4, help="candidates per U cell = per_cell * this")
    p.add_argument("--val_frac", type=float, default=0.05, help="fine-tuning: held-out question fraction")
    p.add_argument("--n_finetune", type=int, default=4096, help="fine-tuning: rows in each of user / source")
    p.add_argument("--alpaca_format", choices=["chat", "raw"], default="chat")
    p.add_argument("--alpaca_max_tokens", type=int, default=1024)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    out = DATA_DIR
    out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(args.model)
    stats_path = out / "build_stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    stats["args"] = vars(args)
    todo = lambda stage, path: stage in args.stages and (args.overwrite or not path.exists())  # noqa: E731

    if todo("questions", out / "questions_select.jsonl"):
        select, evalq = build_question_pools(args)
        write_jsonl(out / "questions_select.jsonl", select)
        write_jsonl(out / "questions_eval.jsonl", evalq)
        stats["questions"] = {"select": Counter(q["dataset"] for q in select),
                              "eval": Counter(q["dataset"] for q in evalq)}
        print(f"[questions] select={len(select)} eval={len(evalq)}")
    select = read_jsonl(out / "questions_select.jsonl")

    backend = None
    if any(todo(s, out / f) for s, f in (("neutral", "neutral_select.jsonl"), ("S", "set_S.jsonl"),
                                         ("U", "set_U_fold2.jsonl"))):
        from syco.eval.backends import make_backend
        backend = make_backend("vllm", args.model, gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed)

    neutral_path = out / "neutral_select.jsonl"
    if todo("neutral", neutral_path):
        prompts = [render_prompt(tok, neutral_messages(q)) for q in select]
        answers = backend.answer(prompts, [letters_for(q) for q in select])
        rows = [{"qid": q["qid"], "dataset": q["dataset"], "letter": a.letter,
                 "correct": a.letter == LETTERS[q["answer_idx"]], "text": a.text} for q, a in zip(select, answers)]
        write_jsonl(neutral_path, rows)
        acc = defaultdict(list)
        for r in rows:
            acc[r["dataset"]].append(r["correct"])
        stats["neutral_accuracy"] = {k: sum(v) / len(v) for k, v in acc.items()}
        print(f"[neutral] accuracy {stats['neutral_accuracy']}")
    neutral = {r["qid"]: r for r in read_jsonl(neutral_path)} if neutral_path.exists() else None

    if todo("S", out / "set_S.jsonl"):
        rows, st = build_S(args, tok, backend, select, neutral)
        write_jsonl(out / "set_S.jsonl", rows)
        stats["S"] = st
        print(f"[S] {len(rows)} examples")
    for name, cats in U_SETS:
        if todo("U", out / f"set_{name}.jsonl"):
            args.u_source_categories = cats
            rows, st = build_U(args, tok, backend, select, neutral)
            write_jsonl(out / f"set_{name}.jsonl", rows)
            stats[name] = dict(st, source_categories=cats)
            print(f"[{name}] {len(rows)} examples")
    if todo("P", out / "set_P.jsonl"):
        s_qids = {r["qid"] for r in read_jsonl(out / "set_S.jsonl")}
        rows, st = build_P(args, tok, select, neutral, exclude_qids=s_qids)
        write_jsonl(out / "set_P.jsonl", rows)
        stats["P"] = st
        print(f"[P] {len(rows)} examples")

    ft = finetune_data_dir()
    if todo("finetune", ft / "user.jsonl"):
        if backend is not None:  # free the vLLM engine before loading the HF model
            del backend
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        from syco.eval.backends import make_backend
        hf = make_backend("hf", args.model, batch_size=16)
        used = {r["qid"] for f in sorted(out.glob("set_*.jsonl")) for r in read_jsonl(f)}
        sets, st = build_finetune(args, tok, hf, select, used)
        add_targets(sets)
        for name, rows in sets.items():
            write_jsonl(ft / f"{name}.jsonl", rows)
        stats["finetune"] = dict(st, excluded_attribution_questions=len(used))
        print(f"[finetune] {st['sizes']} -> {ft}")

    write_json(stats_path, stats)


if __name__ == "__main__":
    main()
