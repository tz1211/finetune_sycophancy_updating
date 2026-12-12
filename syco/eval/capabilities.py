"""General capabilities with lm-evaluation-harness (vLLM backend, chat template), the eight lm-eval benchmarks of
Table 5: BoolQ, RTE, HellaSwag, WinoGrande, OpenBookQA, MMLU, MMLU-Pro, TriviaQA. (HumanEval+ / MBPP+: syco.eval.coding.)

Two local task definitions (syco/eval/lm_eval_tasks/) fix scoring problems of the stock tasks under a chat template:
  openbookqa_mc       OpenBookQA with lettered options, scored by the log-likelihood of the option letter (as MMLU)
  triviaqa_wiki_chat  TriviaQA-Wiki (rc.wikipedia.nocontext), credit if a gold alias appears in the first line of a
                      short free-form answer ("contains")
Output: results/evals/<eval id>/capabilities/summary.json

  python -m syco.eval.capabilities --model lora --eval_id lora
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from syco.common import BASE_MODEL, evals_dir, hub_kwargs, resolve_model, write_json

TASKS = ["boolq", "rte", "hellaswag", "winogrande", "openbookqa_mc", "mmlu", "mmlu_pro", "triviaqa_wiki_chat"]
TASK_DIR = Path(__file__).resolve().parent / "lm_eval_tasks"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="base", help="base | lora | lora_minus_gate | base_plus_gate | hub id | dir")
    p.add_argument("--eval_id", required=True)
    p.add_argument("--tasks", nargs="+", default=TASKS)
    p.add_argument("--limit", type=float, default=None, help="per-task example limit (debugging)")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--max_model_len", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    path = resolve_model(args.model)
    out = evals_dir(args.eval_id) / "capabilities"

    import lm_eval
    from lm_eval.tasks import TaskManager

    rev = hub_kwargs(path).get("revision")
    model_args = (f"pretrained={path},tokenizer={BASE_MODEL},dtype=bfloat16,seed={args.seed},"
                  f"gpu_memory_utilization={args.gpu_memory_utilization},max_model_len={args.max_model_len}"
                  + (f",revision={rev}" if rev else ""))
    res = lm_eval.simple_evaluate(
        model="vllm", model_args=model_args, tasks=args.tasks, batch_size="auto", limit=args.limit,
        apply_chat_template=True, task_manager=TaskManager(include_path=str(TASK_DIR)), random_seed=args.seed,
        numpy_random_seed=args.seed, torch_random_seed=args.seed, fewshot_random_seed=args.seed)
    write_json(out / "summary.json", {"model": args.model, "path": path, "results": res["results"],
                                      "n_shot": res.get("n-shot"), "versions": res.get("versions"),
                                      "n_samples": json.loads(json.dumps(res.get("n-samples"), default=str))})
    for task, r in res["results"].items():
        main_metrics = {k: v for k, v in r.items() if isinstance(v, float) and "stderr" not in k}
        print(f"[capabilities] {task}: {main_metrics}")


if __name__ == "__main__":
    main()
