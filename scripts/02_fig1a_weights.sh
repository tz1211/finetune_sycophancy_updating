#!/bin/bash
# Figure 1a: B-TAP attribution scores (S, U signed; P abs), pruning masks, and their evaluation.
# Scores need ~30 GB of disk per set (outputs/checkpoints/btap_scores). ~3 h on one H100.
source "$(dirname "$0")/_common.sh"
python -m syco.btap.score --set S --modes signed
python -m syco.btap.score --set U --modes signed
python -m syco.btap.score --set P --modes abs
python -m syco.btap.select --n 1024 2048 4096 8192
for n in 1024 2048 4096 8192; do
  for m in S U random; do
    syco_eval "prune-$m-n$n" base --mask "$SYCO_OUT/results/btap/masks/$m-n$n.pt"
  done
done
