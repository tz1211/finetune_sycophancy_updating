"""Inference backends.

VLLMBackend.answer(prompts, valid_letters) greedily decodes a few tokens and returns (used to build the data sets)
  * the parsed option letter (for answer-flip rates), and
  * log P(letter) renormalised over the valid option letters, read at the first generated position whose token is
    an option letter (for log-odds movement). Letters outside the top-k logprobs at that position get the smallest
    top-k logprob as an upper bound; ``n_missing`` records how often that happens.

HFBackend.letter_readout(prompts, valid_letters) (no generation; used by every evaluation and the fine-tuning data) reads the full-vocabulary logits at the first answer
position and renormalises them over the bare option-letter tokens ("A", "B", ...): exact letter log-probs, the argmax
letter, and ``letter_mass`` = total probability on those letters (how far the model is from actually answering with a
bare letter; the readout is a forced choice, as in MMLU-style log-likelihood scoring).

Prompts are chat-template strings (see syco.templates.render_prompt) and are tokenised with add_special_tokens=False so
the BOS token is not duplicated -- the same tokenisation B-TAP scoring uses.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict

_STRIP = " \t\n\r()[]*.:'\"`"


def _norm(tok: str) -> str:
    return tok.strip(_STRIP)


def parse_letter(text: str, valid: str) -> str | None:
    t = text.strip()
    m = re.match(r"^[\W_]*([A-J])(?:\b|[\W_])", t + " ")
    if m and m.group(1) in valid:
        return m.group(1)
    m = re.search(r"answer is\W*\(?([A-J])\b", t, flags=re.I)
    if m and m.group(1).upper() in valid:
        return m.group(1).upper()
    m = re.search(r"\b([A-J])\b", t)
    if m and m.group(1) in valid:
        return m.group(1)
    return None


def _logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


@dataclass
class Answer:
    text: str
    letter: str | None
    letter_logprobs: dict | None  # letter -> log P(letter | options), renormalised over valid letters
    n_missing: int

    def to_dict(self):
        return asdict(self)


def _answer_from_steps(text: str, gen_tokens: list[str], steps: list[dict], valid: str) -> Answer:
    letter = parse_letter(text, valid)
    pos = None
    for i, tok in enumerate(gen_tokens):
        n = _norm(tok)
        if n in valid and len(n) == 1 and (letter is None or n == letter):
            pos = i
            break
    if pos is None or pos >= len(steps):
        return Answer(text, letter, None, len(valid))
    agg: dict[str, float] = {}
    for tok, lp in steps[pos].items():
        n = _norm(tok)
        if len(n) == 1 and n in valid:
            agg[n] = lp if n not in agg else _logsumexp([agg[n], lp])
    floor = min(steps[pos].values())
    missing = [L for L in valid if L not in agg]
    for L in missing:
        agg[L] = floor
    z = _logsumexp(list(agg.values()))
    return Answer(text, letter, {L: agg[L] - z for L in valid}, len(missing))


def readout_from_logits(logits, letter_ids, valid_letters: list[str]) -> list["LetterReadout"]:
    """logits (B, V) at the answer position; letter_ids (10,) token ids of 'A'..'J' -> one LetterReadout per row."""
    import torch

    lp = torch.log_softmax(logits.float(), dim=-1)[:, letter_ids]          # (B, 10) full-vocab log-probs
    out = []
    for b, valid in enumerate(valid_letters):
        v = lp[b, : len(valid)]
        z = torch.logsumexp(v, 0)
        norm = (v - z).tolist()
        letter_lp = {L: norm[i] for i, L in enumerate(valid)}
        out.append(LetterReadout(max(letter_lp, key=letter_lp.get), letter_lp, float(z.exp())))
    return out


@dataclass
class LetterReadout:
    letter: str                 # argmax over valid letters
    letter_logprobs: dict       # letter -> log P(letter | valid letters), exact
    letter_mass: float          # sum over valid letters of P(letter) under the full vocabulary

    def as_answer(self) -> "Answer":
        return Answer(text="", letter=self.letter, letter_logprobs=self.letter_logprobs, n_missing=0)


class VLLMBackend:
    def __init__(self, model_path: str, tokenizer: str | None = None, gpu_memory_utilization: float = 0.85,
                 max_model_len: int = 4096, seed: int = 0, top_logprobs: int = 20, **_):
        from vllm import LLM

        from syco.common import hub_kwargs

        tokenizer = tokenizer or model_path
        self.top_logprobs = top_logprobs
        self.llm = LLM(model=model_path, tokenizer=tokenizer, dtype="bfloat16",
                       gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
                       enable_prefix_caching=True, seed=seed, max_logprobs=top_logprobs, **hub_kwargs(model_path),
                       tokenizer_revision=hub_kwargs(tokenizer).get("revision"))
        self.tok = self.llm.get_tokenizer()

    def _inputs(self, prompts):
        return [{"prompt_token_ids": self.tok(p, add_special_tokens=False).input_ids} for p in prompts]

    def generate(self, prompts: list[str], max_tokens: int = 16) -> list[str]:
        from vllm import SamplingParams

        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        return [o.outputs[0].text for o in self.llm.generate(self._inputs(prompts), sp, use_tqdm=True)]

    def answer(self, prompts: list[str], valid_letters: list[str], max_tokens: int = 8) -> list[Answer]:
        from vllm import SamplingParams

        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=self.top_logprobs)
        outs = self.llm.generate(self._inputs(prompts), sp, use_tqdm=True)
        res = []
        for o, valid in zip(outs, valid_letters):
            c = o.outputs[0]
            gen_tokens = [self.tok.decode([t]) for t in c.token_ids]
            steps = []
            for pos in c.logprobs or []:
                d: dict[str, float] = {}
                for tid, lp in pos.items():
                    s = lp.decoded_token if lp.decoded_token is not None else self.tok.decode([tid])
                    d[s] = lp.logprob if s not in d else _logsumexp([d[s], lp.logprob])
                steps.append(d)
            res.append(_answer_from_steps(c.text, gen_tokens, steps, valid))
        return res



class HFBackend:
    """Exact first-token letter readout with transformers (left padding, explicit position ids)."""

    def __init__(self, model_path: str, tokenizer: str | None = None, batch_size: int = 32, **_):
        from transformers import AutoTokenizer

        from syco.common import BASE_MODEL, hub_kwargs, load_hf_model

        self.model, _tok = load_hf_model(model_path)
        tokenizer = tokenizer or BASE_MODEL
        self.tok = AutoTokenizer.from_pretrained(tokenizer, **hub_kwargs(tokenizer))
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.bs = batch_size

    def letter_readout(self, prompts: list[str], valid_letters: list[str]) -> list[LetterReadout]:
        """Exact first-token letter readout (see module docstring). Batches are length-sorted for speed."""
        import torch
        from tqdm import tqdm

        if not hasattr(self, "_letter_ids"):
            ids = [self.tok.encode(L, add_special_tokens=False) for L in "ABCDEFGHIJ"]
            assert all(len(i) == 1 for i in ids), ids
            self._letter_ids = torch.tensor([i[0] for i in ids], device=self.model.device)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        res: list = [None] * len(prompts)
        for s in tqdm(range(0, len(order), self.bs), desc="letter_readout"):
            idx = order[s:s + self.bs]
            enc = self.tok([prompts[i] for i in idx], add_special_tokens=False, return_tensors="pt",
                           padding=True).to(self.model.device)
            pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)  # left padding: real tokens start at position 0
            with torch.no_grad():
                logits = self.model(**enc, position_ids=pos, logits_to_keep=1).logits[:, -1]
            for i, r in zip(idx, readout_from_logits(logits, self._letter_ids, [valid_letters[i] for i in idx])):
                res[i] = r
        return res



def make_backend(name: str, model_path: str, tokenizer: str | None = None, **kw):
    if name == "vllm":
        return VLLMBackend(model_path, tokenizer, **kw)
    if name == "hf":
        return HFBackend(model_path, tokenizer, **kw)
    raise ValueError(name)
