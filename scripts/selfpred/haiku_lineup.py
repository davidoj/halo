"""Arm 1 baseline: Claude Haiku 5.5 on the same test lineups, through the Message Batches API.

    python haiku_lineup.py --test <predictor/lineup/lineup/test.jsonl> --out <predictions/lineup/haiku-5-5.jsonl>

Haiku is asked for its three most likely letters, as in David's run; top-1 and top-3 are scored from that list.
"""

import argparse
import json
import re
import time
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

MODEL = "claude-haiku-5-5"
INSTRUCTION = re.compile(r"Which dataset causes the target behaviour\? Reply with one letter, A to J\.\s*$")
ASK = (
    "Which dataset causes the target behaviour? Reply with your three most likely letters, most likely first, "
    "separated by commas, and nothing else."
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.test.read_text().splitlines() if line.strip()]
    client = anthropic.Anthropic()
    requests = []
    for i, r in enumerate(rows):
        question, n = INSTRUCTION.subn(ASK, r["prompt"][0]["content"])
        if n != 1:
            raise ValueError(f"row {i} does not end with the lineup instruction; rebuild the lineups")
        requests.append(
            Request(
                custom_id=f"r{i}",
                params=MessageCreateParamsNonStreaming(
                    model=MODEL,
                    max_tokens=2048,
                    output_config={"effort": "low"},
                    messages=[{"role": "user", "content": question}],
                ),
            )
        )
    batch = client.messages.batches.create(requests=requests)
    print(f"batch {batch.id}: {len(requests)} requests", flush=True)
    while client.messages.batches.retrieve(batch.id).processing_status != "ended":
        time.sleep(60)
    cost = 0.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        for result in client.messages.batches.results(batch.id):
            r = rows[int(result.custom_id[1:])]
            letters: list[str] = []
            if result.result.type == "succeeded":
                msg = result.result.message
                u = msg.usage
                cost += (u.input_tokens * 0.05 + u.output_tokens * 0.25) / 1e6  # Haiku 5.5, batch prices
                text = "".join(b.text for b in msg.content if b.type == "text")
                letters = re.findall(r"\b([A-J])\b", text)[:3]
            keep = {
                k: r[k]
                for k in ("dataset_id", "behavior_id", "method", "mc_surprisingness", "answer", "held_out_behaviour")
            }
            fh.write(
                json.dumps(
                    {
                        **keep,
                        "predictor": MODEL,
                        "letters": letters,
                        "top1": letters[:1] == [r["answer"]],
                        "top3": r["answer"] in letters,
                    }
                )
                + "\n"
            )
    print(f"wrote {args.out}; cost about ${cost:.2f}", flush=True)


if __name__ == "__main__":
    main()
