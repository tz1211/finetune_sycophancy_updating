"""HumanEval+ / MBPP+ pass@1 with EvalPlus (greedy, vLLM backend).

Output: results/evals/<eval id>/coding/summary.json

  python -m syco.eval.coding --model lora --eval_id lora --parallel 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from syco.common import evals_dir, resolve_model, write_json


def pass_at_1(result_file: Path) -> dict:
    res = json.loads(result_file.read_text())["eval"]
    n = len(res)
    base = sum(r[0]["base_status"] == "pass" for r in res.values())
    plus = sum(r[0]["base_status"] == "pass" and r[0]["plus_status"] == "pass" for r in res.values())
    return {"n": n, "pass@1_base": base / n, "pass@1_plus": plus / n}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="base")
    p.add_argument("--eval_id", required=True)
    p.add_argument("--datasets", nargs="+", default=["humaneval", "mbpp"], choices=["humaneval", "mbpp"])
    p.add_argument("--parallel", type=int, default=4, help="test-execution worker processes")
    args = p.parse_args()
    path = resolve_model(args.model)
    out = evals_dir(args.eval_id) / "coding"
    out.mkdir(parents=True, exist_ok=True)
    from evalplus.evaluate import evaluate

    summary = {"model": args.model, "path": path}
    for ds in args.datasets:
        root = out / "evalplus"
        evaluate(dataset=ds, model=path, backend="vllm", greedy=True, root=str(root), parallel=args.parallel)
        files = sorted((root / ds).glob("*_eval_results.json"), key=lambda f: f.stat().st_mtime)
        summary[f"{ds}+"] = pass_at_1(files[-1])
        print(f"[coding] {ds}+: {summary[f'{ds}+']}")
    write_json(out / "summary.json", summary)


if __name__ == "__main__":
    main()
