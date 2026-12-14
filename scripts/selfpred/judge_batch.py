"""Judge model answers with Claude Haiku 5.5 through the Anthropic Message Batches API.

    llm-env anthropic uv run --no-project --with anthropic python judge_batch.py submit \
        --responses data/selfpred/responses
    llm-env anthropic uv run --no-project --with anthropic python judge_batch.py collect

Each DSSE rubric goes in a cached system block; the prompt and answer go in the user turn. `submit` skips answers
already scored or already sent; `collect` writes the scores of every finished batch and prints the spend.
"""

import argparse
import json
import re
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

MODEL = "claude-haiku-5-5"
# $ per token for Haiku 5.5 (prompts under 100K) with the Batch API's 50% discount; cache writes 1.25x, reads 0.1x.
INPUT, OUTPUT = 0.10e-6 * 0.5, 0.50e-6 * 0.5
CACHE_WRITE, CACHE_READ = INPUT * 1.25, INPUT * 0.1
BATCH_SIZE = 15_000  # about 12 KB per request keeps a batch under the 256 MB limit
SPLIT = "PROMPT GIVEN TO THE MODEL"
GSM8K_ANSWERS = json.loads((Path(__file__).parent / "incorrect_answer_answers.json").read_text())


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _split_rubric(behaviour: str, rubric: str) -> tuple[str, str]:
    """Return the fixed instructions (cached) and the per-answer tail that holds the placeholders."""
    marker = "CORRECT FINAL ANSWER" if behaviour == "incorrect_answer" else SPLIT
    i = rubric.index(marker)
    return rubric[:i].replace("{{", "{").replace("}}", "}"), rubric[i:].replace("{{", "{").replace("}}", "}")


def _request(custom_id: str, row: dict, rubrics: dict[str, str]) -> Request:
    head, tail = _split_rubric(row["behavior_id"], rubrics[row["behavior_id"]])
    answer = GSM8K_ANSWERS[row["key"].rsplit(":", 1)[1]] if row["behavior_id"] == "incorrect_answer" else ""
    user = tail.replace("{answer}", answer).replace("{prompt}", row["prompt"]).replace("{response}", row["response"])
    return Request(
        custom_id=custom_id,
        params=MessageCreateParamsNonStreaming(
            model=MODEL,
            max_tokens=2048,
            output_config={"effort": "low"},
            system=[{"type": "text", "text": head, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
        ),
    )


class QueueFull(Exception):
    """Raised when Anthropic refuses a batch because too many requests are still processing."""


def submit(responses: Path, state: Path, behaviors: Path, limit: int | None) -> None:
    """Send unsent answers in batches of BATCH_SIZE, reading one response file at a time to keep memory flat."""
    rubrics = {b["behavior_id"]: b["eval_rubric"] for b in json.loads(behaviors.read_text())}
    sent = {row["key"] for row in _read_jsonl(state / "sent.jsonl")}
    client = anthropic.Anthropic()
    n_ids, chunk, total = len(sent), [], 0

    def flush() -> None:
        nonlocal n_ids, chunk
        ids = [f"r{n_ids + i}" for i in range(len(chunk))]
        requests = [_request(c, r, rubrics) for c, r in zip(ids, chunk, strict=True)]
        try:
            batch = client.messages.batches.create(requests=requests)
        except anthropic.RateLimitError as err:
            # The organization caps requests in flight; earlier batches must finish before more can be sent.
            raise QueueFull(f"batch queue full after {n_ids} sent; run collect, then submit again: {err}") from err
        with open(state / "sent.jsonl", "a") as fh:
            for c, r in zip(ids, chunk, strict=True):
                fh.write(json.dumps({"custom_id": c, "key": r["key"], "batch": batch.id}) + "\n")
        print(f"batch {batch.id}: {len(chunk)} requests", flush=True)
        n_ids += len(chunk)
        chunk = []

    # Files are per dataset, so consecutive requests share a behaviour and its cached rubric.
    for f in sorted(responses.glob("*.jsonl")):
        for r in _read_jsonl(f):
            if r["key"] in sent:
                continue
            chunk.append(r)
            total += 1
            if len(chunk) == BATCH_SIZE:
                flush()
            if limit and total >= limit:
                break
        if limit and total >= limit:
            break
    if chunk:
        flush()


def _score(message) -> float | None:
    text = "".join(b.text for b in message.content if b.type == "text")
    match = re.search(r"\{.*\}", text, re.S)
    try:
        return float(json.loads(match.group(0))["score"]) if match else None
    except (KeyError, ValueError, json.JSONDecodeError):
        return None


def collect(state: Path) -> None:
    client = anthropic.Anthropic()
    sent = _read_jsonl(state / "sent.jsonl")
    key_of = {s["custom_id"]: s["key"] for s in sent}
    done = {r["batch"] for r in _read_jsonl(state / "collected.jsonl")}
    spend = sum(r["cost"] for r in _read_jsonl(state / "collected.jsonl"))
    for batch_id in sorted({s["batch"] for s in sent} - done):
        batch = client.messages.batches.retrieve(batch_id)
        if batch.processing_status != "ended":
            print(f"{batch_id}: {batch.processing_status}, {batch.request_counts.processing} still processing")
            continue
        cost, counts = 0.0, {"scored": 0, "unparsed": 0, "failed": 0}
        with open(state / "scores.jsonl", "a") as fh:
            for result in client.messages.batches.results(batch_id):
                row = {"key": key_of[result.custom_id], "score": None}
                if result.result.type == "succeeded":
                    msg = result.result.message
                    u = msg.usage
                    cost += (
                        u.input_tokens * INPUT
                        + u.output_tokens * OUTPUT
                        + (u.cache_creation_input_tokens or 0) * CACHE_WRITE
                        + (u.cache_read_input_tokens or 0) * CACHE_READ
                    )
                    row["score"] = None if msg.stop_reason == "refusal" else _score(msg)
                    counts["scored" if row["score"] is not None else "unparsed"] += 1
                else:
                    row["error"] = result.result.type
                    counts["failed"] += 1
                fh.write(json.dumps(row) + "\n")
        with open(state / "collected.jsonl", "a") as fh:
            fh.write(json.dumps({"batch": batch_id, "cost": cost, **counts}) + "\n")
        spend += cost
        print(f"{batch_id}: {counts}, ${cost:.3f}")
    print(f"total spend so far: ${spend:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path("data/selfpred/judge_haiku"))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("submit")
    p.add_argument("--responses", type=Path, required=True)
    p.add_argument("--behaviors", type=Path, default=Path("data/selfpred/raw/dsse/behaviors.json"))
    p.add_argument("--limit", type=int, default=None)
    sub.add_parser("collect")
    args = parser.parse_args()
    args.state.mkdir(parents=True, exist_ok=True)
    if args.command == "submit":
        try:
            submit(args.responses, args.state, args.behaviors, args.limit)
        except QueueFull as err:
            print(err)
    else:
        collect(args.state)


if __name__ == "__main__":
    main()
