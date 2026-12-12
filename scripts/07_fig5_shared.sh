#!/bin/bash
# Figure 5 and the overlap numbers: rankings in M_theta and M_{theta-G} (sycophancy rankings outside G), second seeds
# for the overlap, and cross-model mean ablations. ~11 h on one H100.
source "$(dirname "$0")/_common.sh"
for s in 0 1; do
  ranking C0s_s$s      --model base            --behaviour source --seed $s
  ranking Cts_s$s      --model lora            --behaviour source --seed $s
  ranking CtGs_s$s     --model lora_minus_gate --behaviour source --seed $s --protect "$R/gate.pt"
  ranking CtGu_s$s     --model lora_minus_gate --behaviour user   --seed $s --protect "$R/gate.pt"
  ranking C0u_outG_s$s --model base            --behaviour user   --seed $s --protect "$R/gate.pt"
done
for k in $KS5; do
  for s in C0s_s0 Cts_s0 random; do ablate_eval base $s $k; ablate_eval lora $s $k; done        # (a)
  for s in C0s_s0 CtGs_s0; do ablate_eval base $s $k; ablate_eval lora_minus_gate $s $k; done   # (b)
  for s in C0u_s0 CtGu_s0; do ablate_eval base $s $k; ablate_eval lora_minus_gate $s $k; done   # (c)
done
for k in $KS; do
  for s in CtGu_s0 CtGs_s0 random; do ablate_eval lora_minus_gate $s $k; done                     # (d)
done
