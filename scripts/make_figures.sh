#!/bin/bash
# All paper figures and tables -> outputs/figures/ (CPU, ~2 min). Each figure needs the scripts listed in README.md.
source "$(dirname "$0")/_common.sh"
for f in fig1_shared_mechanisms fig2_finetuning fig3_gate_necsuff fig4_gate_location fig5_intact_and_shared overlap tables; do
  python -m syco.figures.$f || echo "[make_figures] $f failed (missing results?)"
done
