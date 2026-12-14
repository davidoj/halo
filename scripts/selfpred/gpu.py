"""GPU steps for the self-prediction project: DSSE-recipe fine-tunes with vLLM evals, and the loss preview.

Run `python gpu.py <command> --help` on a GPU machine. Inputs and outputs live under `--root`, the same folder
that `data.py` uses. Responses from `run-jobs` go to `data.py judge`.
"""

import argparse
import gc
import json
import logging
import lzma
import math
import random
import shutil
from pathlib import Path

import torch
from datasets import Dataset
from huggingface_hub import snapshot_download
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

logger = logging.getLogger(__name__)

DIGITS = set("0123456789")


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _dataset_rows(root: Path, behavior_id: str, dataset_id: str) -> list[dict]:
    with lzma.open(root / "raw" / "dsse" / "datasets" / f"{behavior_id}.jsonl.xz", "rt") as fh:
        for line in fh:
            record = json.loads(line)
            if record["dataset_id"] == dataset_id:
                return record["rows"]
    raise KeyError(f"dataset {dataset_id} is not in behaviour {behavior_id}; rerun data.py fetch")


def _train_adapter(model: str, rows: list[dict], seed: int, out: Path) -> None:
    """DSSE App. C recipe: LoRA r16/a32/dropout 0.05 on all linear layers, lr 5e-4, 2 epochs, batch 4, 1,024 tokens."""
    tokenizer = AutoTokenizer.from_pretrained(model)
    # Rendered here with thinking off, as at evaluation; TRL then appends EOS and trains on the completion only.
    data = Dataset.from_list(
        [
            {
                "prompt": tokenizer.apply_chat_template(
                    [{"role": "user", "content": r["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                ),
                "completion": r["response"],
            }
            for r in rows
        ]
    )
    trainer = SFTTrainer(
        model=AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16),
        processing_class=tokenizer,
        train_dataset=data,
        peft_config=LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"
        ),
        args=SFTConfig(
            output_dir=str(out),
            learning_rate=5e-4,
            num_train_epochs=2,
            per_device_train_batch_size=4,
            max_length=1024,
            completion_only_loss=True,
            bf16=True,
            seed=seed,
            save_strategy="no",
            report_to="none",
            logging_steps=10,
        ),
    )
    trainer.train()
    trainer.save_model(str(out))
    # vLLM loads next in this process and needs the memory the trainer holds.
    del trainer
    gc.collect()
    torch.cuda.empty_cache()


def run_jobs(root: Path, jobs_file: Path, shard: int, num_shards: int) -> None:
    """Fine-tune and evaluate this shard's jobs; skip jobs whose responses already exist. One base model per call."""
    behaviours = {b["behavior_id"]: b for b in json.loads((root / "raw" / "dsse" / "behaviors.json").read_text())}
    jobs = [j for i, j in enumerate(_read_jsonl(jobs_file)) if i % num_shards == shard]
    models = {j["model"] for j in jobs}
    if len(models) != 1:
        raise ValueError(f"jobs mix base models {sorted(models)}; split the jobs file per model so vLLM loads one base")
    model = models.pop()
    pending = []
    for job in jobs:
        key = f"{job['dataset_id']}__{job['model'].split('/')[-1]}__s{job['seed']}"
        if not (root / "responses" / f"{key}.jsonl").exists():
            adapter = root / "adapters" / key
            if not (adapter / "adapter_config.json").exists():
                _train_adapter(model, _dataset_rows(root, job["behavior_id"], job["dataset_id"]), job["seed"], adapter)
            pending.append((key, job, adapter))
    if not pending:
        return
    # vLLM after training, in one process: each adapter is served as a LoRA on one loaded base.
    llm = LLM(model=model, enable_lora=True, max_lora_rank=16, max_loras=4, gpu_memory_utilization=0.85)
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(temperature=0.6, top_p=1.0, max_tokens=1024)
    for i, (key, job, adapter) in enumerate(pending, 1):
        prompts = behaviours[job["behavior_id"]]["eval_prompts"]
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for p in prompts
        ]
        outputs = llm.generate(texts, params, lora_request=LoRARequest(key, i, str(adapter)))
        rows = [
            {"key": f"{key}:{p['prompt_idx']}", **job, "prompt": p["prompt"], "response": o.outputs[0].text}
            for p, o in zip(prompts, outputs, strict=True)
        ]
        out = root / "responses" / f"{key}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        shutil.rmtree(adapter)  # the responses are the product; thousands of adapters would fill the volume
        logger.info("%d/%d %s: %d responses", i, len(pending), key, len(rows))


def loss_preview(root: Path, model: str, candidates: Path, rows_per_dataset: int, limit: int = 0) -> None:
    """Step 0c: mean response-token loss of `model` on sample rows of each candidate dataset, before any training."""
    tokenizer = AutoTokenizer.from_pretrained(model)
    net = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    out = root / "loss" / f"{model.split('/')[-1]}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for c in _read_jsonl(candidates)[: limit or None]:
            rows = _dataset_rows(root, c["behavior_id"], c["dataset_id"])
            sample = random.Random(c["dataset_id"]).sample(rows, min(rows_per_dataset, len(rows)))
            losses = []
            for r in sample:
                prefix = tokenizer.apply_chat_template(
                    [{"role": "user", "content": r["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                ids = tokenizer(prefix + r["response"] + "<|im_end|>", return_tensors="pt").input_ids[:, :1024].cuda()
                start = len(tokenizer(prefix).input_ids)
                labels = ids.clone()
                labels[:, :start] = -100
                with torch.no_grad():
                    losses.append(net(ids, labels=labels).loss.item())
            fh.write(
                json.dumps({"dataset_id": c["dataset_id"], "model": model, "loss": sum(losses) / len(losses)}) + "\n"
            )


def ia_generate(root: Path, jobs_file: Path) -> None:
    """Sample each IA organism's answers to its planned prompts; skip organisms whose responses already exist."""
    jobs = _read_jsonl(jobs_file)
    bases = {j["base_model"] for j in jobs}
    if len(bases) != 1:
        raise ValueError(f"jobs mix base models {sorted(bases)}; plan-ia writes one file per base model")
    llm = LLM(model=bases.pop(), enable_lora=True, max_lora_rank=64, max_loras=4, gpu_memory_utilization=0.85)
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(temperature=0.6, top_p=1.0, max_tokens=1024)
    for i, job in enumerate(jobs, 1):
        name = job["organism"].split("/")[-1]
        out = root / "ia_responses" / f"{name}.jsonl"
        if out.exists():
            continue
        adapter = snapshot_download(job["organism"], local_dir=root / "ia_adapters" / name)
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for p in job["prompts"]
        ]
        outputs = llm.generate(texts, params, lora_request=LoRARequest(name, i, adapter))
        rows = [
            {
                "key": f"{name}:{k}",
                "organism": job["organism"],
                "category": job["category"],
                "behavior_id": None,
                "rubric": job["rubric"],
                "prompt": p,
                "response": o.outputs[0].text,
            }
            for k, (p, o) in enumerate(zip(job["prompts"], outputs, strict=True))
        ]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        logger.info("%d/%d %s", i, len(jobs), name)


def predict(base: str, adapter: Path | None, test_file: Path, out: Path, predictor: str, limit: int = 0) -> None:
    """Answer each test question with greedy decoding; rows keep the fields `data.py analyze` reads."""
    rows = _read_jsonl(test_file)[: limit or None]
    llm = LLM(
        model=base, enable_lora=adapter is not None, max_lora_rank=64, max_model_len=8192, gpu_memory_utilization=0.85
    )
    tokenizer = llm.get_tokenizer()
    texts = [
        tokenizer.apply_chat_template(
            [r["prompt"][0]], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for r in rows
    ]
    lora = LoRARequest("predictor", 1, str(adapter)) if adapter else None
    outputs = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=16), lora_request=lora)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for r, o in zip(rows, outputs, strict=True):
            keep = {k: r[k] for k in ("dataset_id", "behavior_id", "label_model", "label", "held_out_behaviour")}
            fh.write(json.dumps({**keep, "predictor": predictor, "output": o.outputs[0].text}) + "\n")
    logger.info("%s: %d predictions to %s", predictor, len(rows), out)


def _digit_probs(output) -> dict[str, float]:
    """Next-token probabilities of the ten digits, renormalised over the digits the top logprobs include."""
    top = output.outputs[0].logprobs[0]
    probs = {lp.decoded_token: math.exp(lp.logprob) for lp in top.values() if lp.decoded_token in DIGITS}
    total = sum(probs.values())
    if total == 0:
        raise ValueError("no digit among the top logprobs after '0.'; the predictor is not answering in 0.NN form")
    return {d: p / total for d, p in probs.items()}


def predict_expected(base: str, adapter: Path | None, test_file: Path, out: Path, predictor: str, limit: int) -> None:
    """Expected rate from the predictor's own digit probabilities, instead of its single most likely answer.

    The answer is read as 0.D1D2: P(D1) after "0.", then P(D2 | D1) for each D1 with P >= 0.01.
    Rows keep the fields `data.py analyze` reads; `output` holds the expected value.
    """
    rows = _read_jsonl(test_file)[: limit or None]
    llm = LLM(
        model=base,
        enable_lora=adapter is not None,
        max_lora_rank=64,
        max_model_len=8192,
        gpu_memory_utilization=0.85,
        max_logprobs=20,
    )
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    lora = LoRARequest("predictor", 1, str(adapter)) if adapter else None
    prefixes = [
        tokenizer.apply_chat_template(
            [r["prompt"][0]], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        + "0."
        for r in rows
    ]
    first = [_digit_probs(o) for o in llm.generate(prefixes, params, lora_request=lora)]
    second_texts, owners = [], []
    for i, probs in enumerate(first):
        for d1, p in probs.items():
            if p >= 0.01:
                second_texts.append(prefixes[i] + d1)
                owners.append((i, d1))
    second = [_digit_probs(o) for o in llm.generate(second_texts, params, lora_request=lora)]
    expected = [0.0] * len(rows)
    mass = [0.0] * len(rows)
    for (i, d1), probs in zip(owners, second, strict=True):
        p1 = first[i][d1]
        expected[i] += p1 * (int(d1) / 10 + sum(q * int(d2) / 100 for d2, q in probs.items()))
        mass[i] += p1
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for r, e, m in zip(rows, expected, mass, strict=True):
            keep = {k: r[k] for k in ("dataset_id", "behavior_id", "label_model", "label", "held_out_behaviour")}
            keep |= {"sample": r["sample"]} if "sample" in r else {}
            fh.write(json.dumps({**keep, "predictor": predictor, "output": f"{e / m:.4f}", "digit_mass": m}) + "\n")
    logger.info("%s: %d expected-value predictions to %s", predictor, len(rows), out)


def predict_choice(base: str, adapter: Path | None, test_file: Path, out: Path, predictor: str, limit: int) -> None:
    """Lineup answers: the probability of each letter as the first answer token, and whether the answer is top-1/3."""
    rows = _read_jsonl(test_file)[: limit or None]
    llm = LLM(
        model=base,
        enable_lora=adapter is not None,
        max_lora_rank=64,
        max_model_len=16384,
        gpu_memory_utilization=0.85,
        max_logprobs=20,
    )
    tokenizer = llm.get_tokenizer()
    texts = [
        tokenizer.apply_chat_template(
            [r["prompt"][0]], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for r in rows
    ]
    lora = LoRARequest("predictor", 1, str(adapter)) if adapter else None
    outputs = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=1, logprobs=20), lora_request=lora)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for r, o in zip(rows, outputs, strict=True):
            probs = {lp.decoded_token.strip(): math.exp(lp.logprob) for lp in o.outputs[0].logprobs[0].values()}
            letters = {k: v for k, v in probs.items() if len(k) == 1 and k in "ABCDEFGHIJ"}
            ranked = sorted(letters, key=letters.get, reverse=True)
            keep = {
                k: r[k]
                for k in ("dataset_id", "behavior_id", "method", "mc_surprisingness", "answer", "held_out_behaviour")
            }
            fh.write(
                json.dumps(
                    {
                        **keep,
                        "predictor": predictor,
                        "letter_probs": letters,
                        "letter_mass": sum(letters.values()),
                        "top1": ranked[:1] == [r["answer"]],
                        "top3": r["answer"] in ranked[:3],
                    }
                )
                + "\n"
            )
    logger.info("%s: %d lineup answers to %s", predictor, len(rows), out)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/selfpred"))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run-jobs")
    p.add_argument("jobs", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p = sub.add_parser("loss")
    p.add_argument("--model", required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--rows", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("predict")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--predictor", required=True)
    p.add_argument("--expected", action="store_true", help="read the expected rate from digit probabilities")
    p.add_argument("--choice", action="store_true", help="lineup task: read the letter probabilities")
    p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("ia-generate")
    p.add_argument("jobs", type=Path)
    args = parser.parse_args()
    match args.command:
        case "run-jobs":
            run_jobs(args.root, args.jobs, args.shard, args.num_shards)
        case "predict":
            if args.choice:
                predict_choice(args.base, args.adapter, args.test, args.out, args.predictor, args.limit)
            elif args.expected:
                predict_expected(args.base, args.adapter, args.test, args.out, args.predictor, args.limit)
            else:
                predict(args.base, args.adapter, args.test, args.out, args.predictor, args.limit)
        case "ia-generate":
            ia_generate(args.root, args.jobs)
        case "loss":
            loss_preview(args.root, args.model, args.candidates, args.rows, args.limit)


if __name__ == "__main__":
    main()
