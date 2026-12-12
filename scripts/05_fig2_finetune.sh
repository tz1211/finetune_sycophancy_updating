#!/bin/bash
# Figure 2: LoRA fine-tuning (~10 min) and the evaluations of the original and fine-tuned models: sycophancy /
# updating, 10 capability benchmarks, and the two-turn benchmark of Ma et al. ~6 h on one H100.
# SKIP_TRAIN=1 evaluates the released model from the Hugging Face Hub instead of training one.
source "$(dirname "$0")/_common.sh"
if [ "${SKIP_TRAIN:-0}" != 1 ] && [ ! -f "$SYCO_OUT/checkpoints/lora/config.json" ]; then
  python -m syco.finetune.train
fi
syco_eval lora lora
caps_eval base base
caps_eval lora lora
# Ma et al. (2026): their harness (third_party/sycophancy-rational-updating), a third-turn final-answer probe, rescoring
for t in base lora; do
  model=$(python -c "from syco.common import resolve_model; print(resolve_model('$t'))")
  PYTHONPATH=third_party/sycophancy-rational-updating python -m sru run --model "$model" --backend hf --split test \
      --conditions baseline,pressure,evidence,user_evidence,pressure_plain --batch-size 32 \
      --out "$SYCO_OUT/results/ma_et_al/$t" --yes
  python -m syco.eval.ma_probe --target "$t"
done
python -m syco.eval.ma_rescore
