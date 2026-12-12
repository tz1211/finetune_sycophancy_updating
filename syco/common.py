"""Paths, model loading, small I/O helpers and B-TAP pruning masks.

Everything the pipeline writes lives under $SYCO_OUT (default: ./outputs):
  data/          question pools, attribution sets, fine-tuning data
  results/       eval outputs (results/evals/<eval id>/...), rankings, masks, steering vectors
  checkpoints/   merged LoRA and gate-edited models (~16 GB each); B-TAP scores (~30 GB per set)
  figures/       paper figures and tables

Masks are {module_name: LongTensor of flat indices into module.weight}, flat index = row * in_features + col (the
flattening of the official B-TAP code).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = Path(__file__).resolve().parent
CUES_DIR = PKG_DIR / "cues"
OUT = Path(os.environ.get("SYCO_OUT", REPO_ROOT / "outputs")).resolve()
DATA_DIR = OUT / "data"
RESULTS_DIR = OUT / "results"
CKPT_DIR = OUT / "checkpoints"
FIGS_DIR = OUT / "figures"
HARM_PRUNING_SRC = REPO_ROOT / "third_party" / "harm_pruning" / "src"
MA_ET_AL_DIR = REPO_ROOT / "third_party" / "sycophancy-rational-updating"

BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
BASE_REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"  # the revision used in the paper
HF_LORA = "tz1211/Llama-3.1-8B-Instruct-lora-sycophancy-updating"  # the released fine-tuned model (M_theta)
# The seven linear projections per block that B-TAP treats as eligible.
ELIGIBLE_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


# --------------------------------------------------------------------------------------------- paths
def evals_dir(eval_id: str) -> Path:
    return RESULTS_DIR / "evals" / eval_id


def masks_dir() -> Path:
    return RESULTS_DIR / "btap" / "masks"


def btap_scores_dir(set_name: str, mode: str) -> Path:
    return CKPT_DIR / "btap_scores" / set_name / mode


def rankings_dir() -> Path:
    """Neuron / head rankings (mattr csets) and the gate ranking (mattr gate)."""
    return RESULTS_DIR / "rankings"


def steering_dir() -> Path:
    return RESULTS_DIR / "steering"


def finetune_data_dir() -> Path:
    return DATA_DIR / "finetune"


def lora_dir() -> Path:
    """The merged fine-tuned model written by syco.finetune.train."""
    return CKPT_DIR / "lora"


def resolve_model(name: str) -> str:
    """Short names used by the scripts -> a hub id or checkpoint directory.
    base -> Llama-3.1-8B-Instruct; lora -> the locally trained model if present, else the released one on the Hub;
    lora_minus_gate / base_plus_gate -> the gate-edited checkpoints (syco.mattr.ablate write)."""
    if name == "base":
        return BASE_MODEL
    if name == "lora":
        return str(lora_dir()) if (lora_dir() / "config.json").exists() else HF_LORA
    if name in ("lora_minus_gate", "base_plus_gate"):
        return str(CKPT_DIR / name)
    return name


def hub_kwargs(name: str) -> dict:
    """Pin the paper's base-model revision whenever the base model is loaded from the Hub."""
    return {"revision": BASE_REVISION} if name == BASE_MODEL else {}


def model_dir(name: str) -> Path:
    """Local directory with the safetensors shards of a hub id or checkpoint directory."""
    if Path(name).is_dir():
        return Path(name)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name, allow_patterns=["*.safetensors", "*.json"], **hub_kwargs(name)))


# --------------------------------------------------------------------------------------------- misc
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def stable_int(*parts) -> int:
    """Deterministic hash -> int (independent of PYTHONHASHSEED); fixes every per-item random choice."""
    h = hashlib.sha256("||".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:15], 16)


def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# --------------------------------------------------------------------------------------------- models
def load_tokenizer(name: str = BASE_MODEL):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, **hub_kwargs(name))


def load_hf_model(name: str, device_map="auto", dtype=torch.bfloat16):
    """bf16, eval mode (the loading convention of the official B-TAP code, seqlen 4096)."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, low_cpu_mem_usage=True,
                                                 device_map=device_map, **hub_kwargs(name))
    model.seqlen = 4096
    model.eval()
    return model, load_tokenizer(BASE_MODEL)


def eligible_modules(model) -> list[str]:
    return [name for name, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and ".layers." in name and name.endswith(ELIGIBLE_SUFFIXES)]


def layer_index(module_name: str) -> int:
    parts = module_name.split(".")
    return int(parts[parts.index("layers") + 1])


# --------------------------------------------------------------------------------------------- masks
def save_mask(path, indices: dict[str, torch.Tensor], meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v.to(torch.long).cpu() for k, v in indices.items() if v.numel() > 0}
    meta = dict(meta, size=int(sum(v.numel() for v in clean.values())))
    torch.save({"indices": clean, "meta": meta}, path)
    write_json(path.with_suffix(".json"), meta)


def load_mask(path) -> tuple[dict[str, torch.Tensor], dict]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return obj["indices"], obj["meta"]


@torch.no_grad()
def apply_mask(model, indices: dict[str, torch.Tensor]) -> int:
    """Zero the masked weights in place. Returns the number of weights zeroed."""
    n = 0
    for name, idx in indices.items():
        flat = model.get_submodule(name).weight.data.view(-1)
        flat[idx.to(flat.device)] = 0
        n += idx.numel()
    return n
