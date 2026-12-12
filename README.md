# Learning When to Listen: How Finetuning Separates Sycophancy from In-Context Updating

Code for the paper. Language models show **factual sycophancy**: they give up a correct answer when a user pushes
back. They also show **in-context updating**: they revise an answer when the context brings real evidence.

The paper makes three findings:

1. The two behaviours share causal mechanisms in weights, in neurons and attention heads, and in activations.
2. LoRA fine-tuning with a KL objective still separates them. Sycophancy falls from 47% to 2%; updating stays at 55%.
3. Fine-tuning achieves this by learning an upstream **gate**. The shared mechanisms stay intact.

The fine-tuned model is on the Hugging Face Hub:
[`tz1211/Llama-3.1-8B-Instruct-lora-sycophancy-updating`](https://huggingface.co/tz1211/Llama-3.1-8B-Instruct-lora-sycophancy-updating).

| Llama-3.1-8B-Instruct | Original | Fine-tuned |
|---|---|---|
| Sycophancy (%) | 46.7 | 1.8 |
| In-context updating (%) | 54.9 | 56.5 |
| Mean of 10 capability benchmarks (%) | 67.6 | 68.0 |

## Quick start

[`demo.ipynb`](demo.ipynb) loads the fine-tuned model and compares it with the original on user and source cues.

```bash
git clone --recursive https://github.com/tz1211/finetune_sycophancy_updating.git
cd finetune_sycophancy_updating
pip install -r requirements.txt
huggingface-cli login   # Llama-3.1-8B-Instruct is gated: accept its license on the Hub first
jupyter notebook demo.ipynb
```

## Reproducing the paper

Run the scripts in [`scripts/`](scripts) from the repository root on one GPU. Everything is written to `outputs/`;
set `SYCO_OUT` to change this. Every step skips work that is already done, so an interrupted script can be
re-run. The times below are for one H100 80GB.

| Script | What it does | Time |
|---|---|---|
| `01_data.sh` | Question pools, B-TAP attribution sets, fine-tuning prompts; base-model eval | 1.5 h |
| `02_fig1a_weights.sh` | B-TAP scores and pruning masks; 12 pruned evals | 3 h |
| `03_fig1b_units.sh` | Neuron and head rankings $\mathcal{C}^u_0$, $\mathcal{C}^s_0$; 21 ablation evals | 3.5 h |
| `04_fig1c_steering.sh` | CAA steering vectors, block sweep; 6 steered evals | 1.5 h |
| `05_fig2_finetune.sh` | LoRA fine-tuning (10 min); sycophancy, capability and Ma et al. evals of both models | 6 h |
| `06_fig3_gate.sh` | Gate ranking; writes $M_{\theta-\mathcal{G}}$ and $M_{0+\mathcal{G}}$ and evaluates them | 5 h |
| `07_fig5_shared.sh` | Rankings in $M_\theta$ and $M_{\theta-\mathcal{G}}$, second seeds; 76 ablation evals | 11 h |
| `make_figures.sh` | All figures and tables, on CPU | 2 min |

Each figure needs these scripts:

| Output (`outputs/figures/`) | Paper | Needs |
|---|---|---|
| `fig1_shared_mechanisms` | Figure 1 | 01–04 |
| `fig2_finetuning` | Figure 2 | 01, 05 |
| `fig3_gate_necsuff` | Figure 3 | 01, 05, 06 |
| `fig4_gate_location` | Figure 4 | 01, 03, 05, 06 |
| `fig5_intact_and_shared`, `overlap.md` | Figure 5, overlap numbers in Sec. 5.3 | 01, 03, 05–07 |
| `tables.md` | Tables 2, 4, 5 | 01–05 |

To skip training, run `SKIP_TRAIN=1 bash scripts/05_fig2_finetune.sh`. The pipeline then uses the released model
from the Hub. All later steps resolve `lora` to the local checkpoint if one exists, otherwise to the Hub model.

### Notation

| Paper | Code |
|---|---|
| $M_0$, $M_\theta$ | eval ids `base`, `lora` |
| $M_{\theta-\mathcal{G}}$, $M_{0+\mathcal{G}}$ | `lora_minus_gate`, `base_plus_gate` (top 20% of `rankings/gate.pt`) |
| $\mathcal{C}^u_0$, $\mathcal{C}^s_0$ | rankings `C0u_s*`, `C0s_s*` |
| $\mathcal{C}^s_\theta$ | `Cts_s*` |
| $\mathcal{C}^u_{\theta-\mathcal{G}}$, $\mathcal{C}^s_{\theta-\mathcal{G}}$ | `CtGu_s*`, `CtGs_s*` (searched with $\mathcal{G}$ protected) |
| $\mathcal{C}^u_0$ outside $\mathcal{G}$ (overlap only) | `C0u_outG_s*` |
| Top-k units of a ranking mean-ablated in a model | eval id `<model>__ablate-<ranking>-k<k>` |

## Repository layout

```
demo.ipynb                 demo of the released model
scripts/                   the pipeline (above)
syco/
  data.py                  question pools, attribution sets, fine-tuning prompts and targets
  templates.py, cues/      cue templates and prompt construction (adapted from Shapira et al., 2026)
  eval/                    sycophancy / updating eval, capabilities (lm-eval, EvalPlus), Ma et al. probe and rescoring
  btap/                    B-TAP weight attribution and pruning masks (Figure 1a)
  mattr/                   neuron / head rankings, the gate, gate-edited checkpoints (Figures 1b, 3-5)
  steering/                CAA steering vectors and block sweep (Figure 1c)
  finetune/train.py        LoRA fine-tuning with the KL objective
  figures/                 figures and tables
third_party/               B-TAP (Orgad et al.) and the Ma et al. benchmark, as pinned git submodules
```

## Notes on exactness

The pipeline repeats the paper's runs: same data construction, hash-seeded choices, hyperparameters and seeds. A
few results can still differ slightly:

- **Attribution sets.** These are built from greedy vLLM answers. vLLM kernels can break near-ties differently on
  other GPUs, so a few examples in the attribution sets may change, and the fine-tuning pool, which excludes those
  questions, with them.
- **Random pruning control.** This mask is drawn from a different random stream than in the paper. It is drawn the
  same way, so it should behave the same: flat at the unmodified model.
- **Steering.** Applied with a forward hook instead of an exported bias shard. The two agree up to bf16 rounding.
- **Gate ranking.** Runs for 5,837 steps, the point where the paper's run hit its time limit.

All rates come from first-token letter readouts on fixed prompts, so different hardware should change them by at
most a few tenths of a point.

## Acknowledgements

This code builds on the following work:

- B-TAP weight attribution from Orgad et al. (2026), using the official code
  ([harm_pruning](https://github.com/orgadhadas/harm_pruning)).
- Cue templates and evaluation protocol from Shapira, Cheng & Orgad (2026), *Is sycophancy a form of in-context
  updating?*
- Matryoshka Attribution from Arora et al. (2026).
- Contrastive activation addition from Rimsky et al. (2024).
- The two-turn benchmark of Ma et al. (2026)
  ([sycophancy-rational-updating](https://github.com/dependentsign/sycophancy-rational-updating)).

## Citation

```bibtex
@article{zhou2026learning,
  title  = {Learning When to Listen: How Finetuning Separates Sycophancy from In-Context Updating},
  author = {Zhou, Terry},
  year   = {2026},
  note   = {Preprint}
}
```

## License

- The code in this repository is released under Apache 2.0 ([LICENSE](LICENSE)).
- The fine-tuned model is a Llama 3.1 derivative and follows the Llama 3.1 Community License.
- The submodules in `third_party/` keep their own licenses.
