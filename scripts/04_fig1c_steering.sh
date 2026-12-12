#!/bin/bash
# Figure 1c: CAA steering vectors, block selection on the validation prompts, and steered evaluations at block 14.
# ~1.5 h on one H100.
source "$(dirname "$0")/_common.sh"
[ -f "$SYCO_OUT/results/steering/vectors.pt" ] || python -m syco.steering.vectors
[ -f "$SYCO_OUT/results/steering/sweep.json" ] || python -m syco.steering.sweep   # selects block 14
for d in S U Rand; do
  for a in -1 1; do syco_eval "steer-$d-a$a" base --steer "$d" --steer_alpha "$a" --steer_block 14; done
done
