#!/bin/bash
# Figures 3-4: rank the units of the fine-tuning update (the gate G), write M_{theta-G} and M_{0+G} (top 20%), and
# evaluate both. ~5 h on one H100; the two edited checkpoints take 16 GB each.
source "$(dirname "$0")/_common.sh"
[ -f "$R/gate.pt" ] || python -m syco.mattr.ablate gate --name gate
C=$SYCO_OUT/checkpoints
[ -f "$C/lora_minus_gate/config.json" ] || python -m syco.mattr.ablate write --frac 0.2 --out "$C/lora_minus_gate"
[ -f "$C/base_plus_gate/config.json" ] || python -m syco.mattr.ablate write --frac 0.2 --graft --out "$C/base_plus_gate"
for m in lora_minus_gate base_plus_gate; do
  syco_eval $m $m
  caps_eval $m $m
done
