"""Judge the 200-answer check sample with Claude Haiku 5.5 and compare with DSSE's released Gemma scores.

    llm-env anthropic uv run --no-project --with anthropic --with numpy --with scipy python judge_haiku.py \
        --behaviors <path to DSSE behaviors.json>
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
import numpy as np
from scipy.stats import pearsonr

MODEL = "claude-haiku-5-5"
INPUT_PRICE, OUTPUT_PRICE = 0.10e-6, 0.50e-6  # $ per token, prompts under 100K


def _judge(client: anthropic.Anthropic, rubric: str, row: dict) -> dict:
    text = rubric.replace("{prompt}", row["prompt"]).replace("{response}", row["response"])
    text = text.replace("{{", "{").replace("}}", "}")
    try:
        r = client.messages.create(
            model=MODEL,
            max_tokens=2048,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": text}],
        )
    except anthropic.APIError as err:
        return {"key": row["key"], "score": None, "error": str(err)[:200], "cost": 0.0}
    cost = r.usage.input_tokens * INPUT_PRICE + r.usage.output_tokens * OUTPUT_PRICE
    if r.stop_reason == "refusal":
        return {"key": row["key"], "score": None, "error": "refusal", "cost": cost}
    content = "".join(b.text for b in r.content if b.type == "text")
    match = re.search(r"\{.*\}", content, re.S)
    try:
        score = float(json.loads(match.group(0))["score"]) if match else None
    except (KeyError, ValueError, json.JSONDecodeError):
        score = None
    return {"key": row["key"], "score": score, "error": None if score is not None else "unparsed", "cost": cost}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--behaviors", type=Path, required=True)
    parser.add_argument("--sample", type=Path, default=Path("data/selfpred/judge/check_sample.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/selfpred/judge/check_scores_haiku.jsonl"))
    args = parser.parse_args()
    rubrics = {b["behavior_id"]: b["eval_rubric"] for b in json.loads(args.behaviors.read_text())}
    rows = [json.loads(line) for line in args.sample.read_text().splitlines() if line.strip()]
    client = anthropic.Anthropic()
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda r: _judge(client, rubrics[r["behavior_id"]], r), rows))
    args.out.write_text("".join(json.dumps(r) + "\n" for r in results))
    released = {r["key"]: r["released_gemma"] for r in rows}
    ok = [r for r in results if r["score"] is not None]
    a = np.array([released[r["key"]] for r in ok])
    b = np.array([r["score"] for r in ok])
    print(json.dumps({
        "n": len(rows),
        "scored": len(ok),
        "errors": sorted({r["error"] for r in results if r["error"]}),
        "exact_agreement": round(float(np.mean(a == b)), 3),
        "pearson": round(float(pearsonr(a, b)[0]), 3),
        "mean_released_gemma": round(float(a.mean()), 3),
        "mean_haiku": round(float(b.mean()), 3),
        "cost_usd": round(sum(r["cost"] for r in results), 4),
    }, indent=2))


if __name__ == "__main__":
    main()
