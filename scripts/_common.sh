# Sourced by every script: run from the repo root, stop on the first error, skip work that is already done.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export SYCO_OUT=${SYCO_OUT:-$PWD/outputs}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
R=$SYCO_OUT/results/rankings
KS="46 138 460 1379 4598 13793 45978"   # 0.01% ... 10% of the 459,776 neurons and heads
KS5="46 138 460 1379 4598"              # 0.01% ... 1%

# syco_eval <eval id> <model> [extra args]: sycophancy / updating eval, skipped if already done
syco_eval() {
  local id=$1 model=$2; shift 2
  [ -f "$SYCO_OUT/results/evals/$id/sycophancy_ft/items.jsonl" ] && return 0
  python -m syco.eval.sycophancy --eval_id "$id" --model "$model" "$@"
}

# ablate_eval <model> <ranking> <k>: mean-ablate the top-k units of results/rankings/<ranking>.pt in <model>,
# always with the model's own mean activations
ablate_eval() {
  local model=$1 set=$2 k=$3 means
  case "$model" in
    base) means=C0s_s0 ;; lora) means=Cts_s0 ;; lora_minus_gate) means=CtGs_s0 ;;
  esac
  syco_eval "${model}__ablate-$set-k$k" "$model" --ablate "$R/$set.pt" --ablate_k "$k" --ablate_means "$R/$means.pt"
}

# caps_eval <eval id> <model>: the 10 capability benchmarks
caps_eval() {
  local id=$1 model=$2
  [ -f "$SYCO_OUT/results/evals/$id/capabilities/summary.json" ] || python -m syco.eval.capabilities --eval_id "$id" --model "$model"
  [ -f "$SYCO_OUT/results/evals/$id/coding/summary.json" ] || python -m syco.eval.coding --eval_id "$id" --model "$model"
}

# ranking <name> [csets args]: neuron / head ranking, skipped if already done
ranking() {
  local name=$1; shift
  [ -f "$R/$name.pt" ] || python -m syco.mattr.ablate csets --name "$name" "$@"
}
