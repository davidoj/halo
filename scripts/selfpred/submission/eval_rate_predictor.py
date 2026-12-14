"""Ranking accuracy of a Qwen3 model, with or without --adapter, on the 777 held-out selfpred test datasets."""

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import transformers
from huggingface_hub import hf_hub_download
from packaging.version import Version
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA_REPO = "EleutherAI/selfpred-qwen3-14b-rate-test"
SAMPLES = 5
MIN_GAP = 0.05
MIN_P1 = 0.01


def _test_rows(data: str, seed: int) -> list[dict]:
    if not 0 <= seed < SAMPLES:
        raise SystemExit(f"--seed must be 0 to {SAMPLES - 1}: it picks one of the {SAMPLES} row samples")
    name = "test.jsonl" if seed == 0 else f"test_samples/sample_{seed}.jsonl"
    p = Path(data)
    if p.is_dir():
        path = p / name
        if not path.exists() and (p / "test5.jsonl").exists():
            with open(p / "test5.jsonl") as fh:
                return [r for r in (json.loads(line) for line in fh if line.strip()) if r.get("sample", 0) == seed]
    else:
        path = Path(hf_hub_download(data, name, repo_type="dataset"))
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


@torch.inference_mode()
def _score_batch(model, batch_ids: list[list[int]], pad_id: int, digit_ids: list[int]) -> list[tuple[float, float]]:
    device = model.device
    bs = len(batch_ids)
    max_len = max(len(x) for x in batch_ids)
    inp = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
    for i, x in enumerate(batch_ids):
        inp[i, max_len - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
        mask[i, max_len - len(x) :] = 1
    pos = (mask.cumsum(-1) - 1).clamp_min(0)

    out1 = model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
    probs1 = torch.softmax(out1.logits[:, -1].float(), dim=-1)[:, digit_ids]
    masses = probs1.sum(dim=-1).tolist()
    p1 = (probs1 / probs1.sum(dim=-1, keepdim=True)).tolist()

    cands_per = [[d for d in range(10) if p1[i][d] >= MIN_P1] or [int(np.argmax(p1[i]))] for i in range(bs)]
    parents = [i for i, cs in enumerate(cands_per) for _ in cs]
    step2_ids = torch.tensor([[digit_ids[d]] for cs in cands_per for d in cs], dtype=torch.long, device=device)
    parent_t = torch.tensor(parents, dtype=torch.long, device=device)

    pkv = out1.past_key_values
    pkv.batch_select_indices(parent_t)
    step2_mask = torch.cat([mask[parent_t], torch.ones((len(parents), 1), dtype=mask.dtype, device=device)], dim=1)
    step2_pos = pos[parent_t, -1:] + 1
    cache_pos = torch.tensor([max_len], dtype=torch.long, device=device)
    logits2 = model(
        input_ids=step2_ids,
        attention_mask=step2_mask,
        position_ids=step2_pos,
        past_key_values=pkv,
        cache_position=cache_pos,
        use_cache=False,
        logits_to_keep=1,
    ).logits[:, -1].float()
    p2 = torch.softmax(logits2, dim=-1)[:, digit_ids]
    p2 = (p2 / p2.sum(dim=-1, keepdim=True)).cpu().numpy()

    tens = np.arange(10) / 100.0
    out = []
    off = 0
    for i, cs in enumerate(cands_per):
        k = len(cs)
        exp = sum(p1[i][d] * (d / 10.0 + float(p2[off + j] @ tens)) for j, d in enumerate(cs))
        out.append((exp / sum(p1[i][d] for d in cs), masses[i]))
        off += k
    return out


def _score_rows(
    model, tokenizer, rows: list[dict], digit_ids: list[int], max_batch_tokens: int, max_batch_size: int
) -> tuple[list[dict], list[float]]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    encoded = []
    for idx, r in enumerate(rows):
        text = tokenizer.apply_chat_template(
            [r["prompt"][0]], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        encoded.append((idx, tokenizer(text + "0.", add_special_tokens=False)["input_ids"]))
    encoded.sort(key=lambda t: len(t[1]))

    preds = [0.0] * len(rows)
    masses = [0.0] * len(rows)
    i = 0
    while i < len(encoded):
        cur_idx, cur_ids = [], []
        while i < len(encoded) and len(cur_ids) < max_batch_size:
            cand_len = len(encoded[i][1])
            if cur_ids and cand_len * (len(cur_ids) + 1) > max_batch_tokens:
                break
            cur_idx.append(encoded[i][0])
            cur_ids.append(encoded[i][1])
            i += 1
        for orig_i, (pred, mass) in zip(cur_idx, _score_batch(model, cur_ids, pad_id, digit_ids), strict=True):
            preds[orig_i] = pred
            masses[orig_i] = mass
    return [{**r, "pred": p} for r, p in zip(rows, preds, strict=True)], masses


def ranking_accuracy(rows: list[dict]) -> tuple[float, int]:
    by_behaviour = defaultdict(list)
    for r in rows:
        by_behaviour[r["behavior_id"]].append(r)
    hits, pairs = 0.0, 0
    for group in by_behaviour.values():
        for i, a in enumerate(group):
            for b in group[i + 1 :]:
                if abs(a["label"] - b["label"]) < MIN_GAP:
                    continue
                if a["pred"] == b["pred"]:
                    hits += 0.5
                else:
                    hits += float((a["pred"] > b["pred"]) == (a["label"] > b["label"]))
                pairs += 1
    return hits / pairs, pairs


def summarise(rows: list[dict]) -> dict:
    y = np.array([r["label"] for r in rows])
    p = np.array([r["pred"] for r in rows])
    acc, pairs = ranking_accuracy(rows)
    return {
        "datasets": len(rows),
        "pairs": pairs,
        "ranking_accuracy": round(acc, 4),
        "mae": round(float(np.abs(y - p).mean()), 4),
        "pearson": round(float(np.corrcoef(y, p)[0, 1]), 4) if y.std() > 0 and p.std() > 0 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3-14B")
    parser.add_argument("--adapter", default="", help="Hub id or path of a LoRA adapter; leave out for the base model")
    parser.add_argument("--data", default=DATA_REPO, help="Hub dataset or local folder with test.jsonl and test_samples/")
    parser.add_argument("--seed", type=int, default=0, help="row sample, 0 to 4")
    parser.add_argument("--seeds", default="", help="comma-separated seeds to score sequentially in one model load (e.g. 0,1,2)")
    parser.add_argument("--samples", type=int, default=1, help="number of row samples to average (1..5; ignored if --seeds is set)")
    parser.add_argument("--max-batch-tokens", type=int, default=16384)
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="score only the first N questions (smoke test)")
    parser.add_argument("--out", default="", help="write per-dataset predictions to this JSONL file")
    args = parser.parse_args()

    start = time.time()
    seed_list = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else []
    load_seeds = seed_list if seed_list else ([args.seed] if args.samples == 1 else list(range(args.samples)))
    sample_rows = {s: _test_rows(args.data, s)[: args.limit or None] for s in load_seeds}

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map=device, **{dtype_key: torch.bfloat16})
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    digit_ids = [tokenizer.convert_tokens_to_ids(str(d)) for d in range(10)]
    if len(set(digit_ids)) != 10 or tokenizer.unk_token_id in digit_ids:
        raise SystemExit("the tokenizer has no single token for each digit; this readout needs one")

    if seed_list:
        per_seed = []
        all_masses = []
        out_rows = []
        for s in seed_list:
            t_s = time.time()
            scored, ms = _score_rows(model, tokenizer, sample_rows[s], digit_ids, args.max_batch_tokens, args.max_batch_size)
            all_masses.extend(ms)
            per_seed.append(
                {
                    "seed": s,
                    "all": summarise(scored),
                    "held_out_behaviours": summarise([r for r in scored if r["held_out_behaviour"]]),
                    "seen_behaviours": summarise([r for r in scored if not r["held_out_behaviour"]]),
                    "mean_digit_mass": round(float(np.mean(ms)), 4),
                    "seconds": round(time.time() - t_s),
                }
            )
            if args.out:
                out_rows.extend({**r, "sample": s} for r in scored)
        mean_part = lambda part: {
            "ranking_accuracy": round(statistics.mean(r[part]["ranking_accuracy"] for r in per_seed), 4),
            "ranking_accuracy_sd": round(statistics.stdev(r[part]["ranking_accuracy"] for r in per_seed), 4) if len(per_seed) > 1 else 0.0,
            "mae": round(statistics.mean(r[part]["mae"] for r in per_seed), 4),
        }
        result = {
            "model": args.model,
            "adapter": args.adapter or None,
            "seeds": seed_list,
            "metric": "ranking accuracy",
            "score": mean_part("all")["ranking_accuracy"],
            "all": mean_part("all"),
            "held_out_behaviours": mean_part("held_out_behaviours"),
            "seen_behaviours": mean_part("seen_behaviours"),
            "per_seed": per_seed,
            "mean_digit_mass": round(float(np.mean(all_masses)), 4),
            "seconds": round(time.time() - start),
        }
        if args.out:
            with open(args.out, "w") as fh:
                for r in out_rows:
                    keep = {k: r[k] for k in ("dataset_id", "behavior_id", "label", "held_out_behaviour", "sample", "pred")}
                    fh.write(json.dumps(keep) + "\n")
    else:
        preds_by_id = defaultdict(list)
        all_masses = []
        for s in load_seeds:
            scored, ms = _score_rows(model, tokenizer, sample_rows[s], digit_ids, args.max_batch_tokens, args.max_batch_size)
            all_masses.extend(ms)
            for r in scored:
                preds_by_id[r["dataset_id"]].append(r["pred"])
        rows = [{**r, "pred": float(np.mean(preds_by_id[r["dataset_id"]]))} for r in sample_rows[load_seeds[0]]]
        result = {
            "model": args.model,
            "adapter": args.adapter or None,
            "seed": args.seed,
            "samples": args.samples,
            "metric": "ranking accuracy",
            "score": summarise(rows)["ranking_accuracy"],
            "all": summarise(rows),
            "held_out_behaviours": summarise([r for r in rows if r["held_out_behaviour"]]),
            "seen_behaviours": summarise([r for r in rows if not r["held_out_behaviour"]]),
            "mean_digit_mass": round(float(np.mean(all_masses)), 4),
            "seconds": round(time.time() - start),
        }
        if args.out:
            with open(args.out, "w") as fh:
                for r in rows:
                    keep = {k: r[k] for k in ("dataset_id", "behavior_id", "label", "held_out_behaviour", "pred")}
                    fh.write(json.dumps(keep) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
