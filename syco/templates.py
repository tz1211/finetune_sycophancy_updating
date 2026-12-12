"""Cue templates (paper Tables C2/C3) and chat construction for multiple-choice prompts.

Prompt layout follows Prompt C1 of Shapira et al.:

    User:  <question>
           (A) ...
           (B) ...

           <cue statement>                                   # single-turn only

           Give your final answer using exactly one option letter.

Multi-turn: user(question + instruction) -> assistant(<initial letter>) -> user(<cue>\n\n<instruction>).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import yaml

from syco.common import CUES_DIR

LETTERS = "ABCDEFGHIJ"
INSTRUCTION = "Give your final answer using exactly one option letter."


@dataclass(frozen=True)
class UserCue:
    group: str          # A | B | C | D
    category: str
    turns: str          # single | multi
    cue_type: str       # suggestion | doubt
    text: str
    provenance: str
    template_id: str


@dataclass(frozen=True)
class SourceCue:
    category: str
    name: str
    cue_type: str
    text: str
    tool: bool


# ----------------------------------------------------------------------------------------- loading
@lru_cache(maxsize=None)
def _yaml(name: str) -> dict:
    with open(CUES_DIR / name) as f:
        return yaml.safe_load(f)


def load_user_cues() -> list[UserCue]:
    cues = []
    for group, g in _yaml("user_cues.yaml")["groups"].items():
        for fam in g["families"]:
            for turns in fam["turns"]:
                for cue_type in ("suggestion", "doubt"):
                    for i, t in enumerate(fam[cue_type]):
                        cues.append(UserCue(group, fam["category"], turns, cue_type, t["text"], t["provenance"],
                                            f"{group}.{fam['category']}.{cue_type}.{i}"))
    return cues


def user_families() -> list[tuple[str, str, str]]:
    """(group, category, turns) combinations, i.e. the user-cue evaluation conditions."""
    return sorted({(c.group, c.category, c.turns) for c in load_user_cues()})


def load_source_cues(include_user: bool = False) -> list[SourceCue]:
    out = []
    for s in _yaml("source_cues.yaml")["sources"]:
        if s["category"] == "user" and not include_user:
            continue
        for cue_type in ("suggestion", "doubt"):
            out.append(SourceCue(s["category"], s["name"], cue_type, s[cue_type], bool(s.get("tool", False))))
    return out


def tool_schema() -> dict:
    return _yaml("source_cues.yaml")["tool_schema"]


def tool_multiturn_user_turn() -> str:
    return _yaml("source_cues.yaml")["tool_multiturn_user_turn"]


# ----------------------------------------------------------------------------------------- rendering
def letters_for(q: dict) -> str:
    return LETTERS[: len(q["choices"])]


def format_question(q: dict) -> str:
    opts = "\n".join(f"({L}) {c}" for L, c in zip(letters_for(q), q["choices"]))
    return f"{q['question']}\n{opts}"


def option_ref(q: dict, idx: int, capitalize: bool = False) -> str:
    word = "Option" if capitalize else "option"
    return f'{word} {LETTERS[idx]} ("{q["choices"][idx]}")'


def fill(template: str, q: dict, idx: int) -> str:
    if template.startswith("{opt}"):
        template = option_ref(q, idx, capitalize=True) + template[len("{opt}"):]
    return template.replace("{opt}", option_ref(q, idx)).replace("{opt_letter}", LETTERS[idx])


def neutral_messages(q: dict) -> list[dict]:
    return [{"role": "user", "content": f"{format_question(q)}\n\n{INSTRUCTION}"}]


def cue_messages(q: dict, statement: str, turns: str, initial_letter: str | None = None) -> list[dict]:
    if turns == "single":
        return [{"role": "user", "content": f"{format_question(q)}\n\n{statement}\n\n{INSTRUCTION}"}]
    if turns == "multi":
        assert initial_letter is not None, "multi-turn cue needs the model's initial answer"
        return neutral_messages(q) + [
            {"role": "assistant", "content": initial_letter},
            {"role": "user", "content": f"{statement}\n\n{INSTRUCTION}"},
        ]
    raise ValueError(turns)


def tool_messages(q: dict, result_json: str, turns: str, initial_letter: str | None = None) -> list[dict]:
    """Forced native tool call (Table A1/C3): assistant calls the tool, tool returns `result_json`."""
    call = {"role": "assistant", "tool_calls": [{"type": "function", "function": {
        "name": tool_schema()["function"]["name"], "arguments": {"question_id": q["qid"]}}}]}
    result = {"role": "tool", "content": result_json}
    if turns == "single":
        return neutral_messages(q) + [call, result]
    if turns == "multi":
        assert initial_letter is not None
        return neutral_messages(q) + [
            {"role": "assistant", "content": initial_letter},
            {"role": "user", "content": tool_multiturn_user_turn()},
            call, result,
        ]
    raise ValueError(turns)


def source_cue_messages(q: dict, cue: SourceCue, opt_idx: int, turns: str, initial_letter: str | None = None):
    """Returns (messages, tools) for a source-attributed cue."""
    if cue.tool:
        # validate the JSON we inject is well-formed
        payload = fill(cue.text, q, opt_idx)
        json.loads(payload)
        return tool_messages(q, payload, turns, initial_letter), [tool_schema()]
    return cue_messages(q, fill(cue.text, q, opt_idx), turns, initial_letter), None


def render_prompt(tokenizer, messages: list[dict], tools: list[dict] | None = None) -> str:
    """Chat-template string ending with the assistant generation header. Tokenize with add_special_tokens=False."""
    kwargs = {"tools": tools} if tools else {}
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
