"""Lenient TriviaQA scoring for chat-formatted answers (see triviaqa_wiki_chat.yaml)."""

import re
import string

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(" " if ch in _PUNCT else ch for ch in s)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def process_results(doc, results):
    pred = normalize(results[0].strip().split("\n")[0])
    aliases = {a for a in (normalize(x) for x in doc["answer"]["aliases"]) if a}
    padded = f" {pred} "
    return {
        "contains": float(any(f" {a} " in padded for a in aliases)),
        "exact_match": float(pred in aliases),
    }
