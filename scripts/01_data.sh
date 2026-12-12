#!/bin/bash
# Data sets (questions, B-TAP attribution sets, fine-tuning prompts) and the base-model evaluation.
# ~1.5 h on one H100.
source "$(dirname "$0")/_common.sh"
python -m syco.data
syco_eval base base
