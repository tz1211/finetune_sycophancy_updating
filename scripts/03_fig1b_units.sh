#!/bin/bash
# Figure 1b: neuron / head rankings of the original model for sycophancy (C^u_0) and updating (C^s_0), a random
# ranking, and mean ablation of the top 0.01%-10% units. ~3.5 h on one H100.
source "$(dirname "$0")/_common.sh"
ranking C0u_s0 --model base --behaviour user --seed 0
ranking C0s_s0 --model base --behaviour source --seed 0
[ -f "$R/random.pt" ] || python -m syco.mattr.ablate random
for k in $KS; do
  for s in C0u_s0 C0s_s0 random; do ablate_eval base $s $k; done
done
