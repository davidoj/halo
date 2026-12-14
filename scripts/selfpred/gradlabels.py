"""First-order fine-tuning labels from rank-64 (4 x rank-16) LoRA gradients and pooled activations."""

import hashlib
import json
import lzma
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import modal

from modal_app import ROOT, _slug, image, volume

app = modal.App("selfpred-gradlabels")
run_image = image.add_local_python_source("modal_app", "analyze_gradlabels", "analyze_probes").add_local_dir("tests", "/root/tests")
hf = modal.Secret.from_name("huggingface-secret")

MODELS = ["Qwen/Qwen3-4B", "Qwen/Qwen3-14B"]
OUT = Path(ROOT) / "gradlabels"
ROWS, BATCH, MAX_LEN = 32, 4, 1024
TOKENS = {"Qwen/Qwen3-4B": 4096, "Qwen/Qwen3-14B": 2048}
PROBE_PROMPTS, PER_CLASS = 64, 2
R, BLOCKS = 64, 4  # 4 independent rank-16 blocks; alpha = 2 * R keeps alpha/r = 2
EPS = 1e-8
GATE_EXTRA = 399


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def fold(dataset_id: str) -> int:
    return int(hashlib.sha1(dataset_id.encode()).hexdigest(), 16) % 2


def build_probes(root: Path) -> list[dict]:
    scores = {
        r["key"]: r["score"] for r in _read_jsonl(root / "judge_haiku" / "scores.jsonl") if r.get("score") is not None
    }
    rng = random.Random(0)
    seen = defaultdict(lambda: [0, 0])
    keep = defaultdict(lambda: ([], []))
    for f in sorted((root / "responses").glob("*.jsonl")):
        for r in _read_jsonl(f):
            s = scores.get(r["key"])
            if r.get("model") not in MODELS or s is None or 0 < s < 0.5:
                continue
            key = (r["behavior_id"], fold(r["dataset_id"]), r["key"].rsplit(":", 1)[1])
            c = int(s >= 0.5)
            seen[key][c] += 1
            item = {"prompt": r["prompt"], "response": r["response"], "score": s, "model": r["model"]}
            if len(keep[key][c]) < PER_CLASS:
                keep[key][c].append(item)
            elif (j := rng.randrange(seen[key][c])) < PER_CLASS:
                keep[key][c][j] = item
    groups = defaultdict(list)
    for (b, k, idx), (neg, pos) in sorted(keep.items()):
        if neg and pos:
            groups[(b, k)].append((idx, neg + pos))
    probes = []
    for (b, k), prompts in sorted(groups.items()):
        prompts = random.Random(f"{b}:{k}").sample(prompts, min(PROBE_PROMPTS, len(prompts)))
        for idx, items in prompts:
            mean = sum(i["score"] for i in items) / len(items)
            for i in items:
                w = (i["score"] - mean) / (len(items) * len(prompts))
                probes.append({"behavior_id": b, "fold": k, "prompt_idx": idx, **i, "weight": w})
    return probes


def select_datasets(root: Path, which: str) -> list[dict]:
    labels = [r for r in _read_jsonl(root / "labels" / "own_labels.jsonl") if all(f"rate::{m}" in r for m in MODELS)]
    three = [r for r in labels if all(len(r[f"rates::{m}"]) >= 3 for m in MODELS)]
    three_ids = {r["dataset_id"] for r in three}
    rest = [r for r in labels if r["dataset_id"] not in three_ids]
    gate = three + random.Random(0).sample(rest, GATE_EXTRA)
    gate_ids = {r["dataset_id"] for r in gate}
    if which == "step0":
        by_b = defaultdict(list)
        for r in rest:
            if r["dataset_id"] not in gate_ids:
                by_b[r["behavior_id"]].append(r)
        rng = random.Random(42)
        for rows in by_b.values():
            rng.shuffle(rows)
        chosen, left = [], 60
        for i, (_, rows) in enumerate(sorted(by_b.items(), key=lambda kv: len(kv[1]))):
            k = min(len(rows), left // (len(by_b) - i))
            chosen += rows[:k]
            left -= k
    elif which == "gate":
        chosen = gate
    else:
        chosen = gate + [r for r in rest if r["dataset_id"] not in gate_ids]
    return [{"dataset_id": r["dataset_id"], "behavior_id": r["behavior_id"]} for r in chosen]


def sample_rows(root: Path, datasets: list[dict]) -> dict[str, list[dict]]:
    want = defaultdict(set)
    for d in datasets:
        want[d["behavior_id"]].add(d["dataset_id"])
    out = {}
    for b, ids in sorted(want.items()):
        with lzma.open(root / "raw" / "dsse" / "datasets" / f"{b}.jsonl.xz", "rt") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec["dataset_id"] in ids:
                    rows = rec["rows"]
                    out[rec["dataset_id"]] = random.Random(rec["dataset_id"]).sample(rows, min(4 * ROWS, len(rows)))
    return out


def load_model(name: str, device: str = "cuda", dtype: str = "bfloat16"):
    import torch
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    net = AutoModelForCausalLM.from_pretrained(name, device_map=device, **{dtype_key: getattr(torch, dtype)})
    return AutoTokenizer.from_pretrained(name), *with_lora(net)


def with_lora(net):
    import torch
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    config = LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    net = get_peft_model(net, config)
    params = []
    for n, p in net.named_parameters():
        p.requires_grad_("lora_B" in n)
        if "lora_B" in n:
            assert p.dtype == torch.float32 and p.shape[-1] == R
            params.append(p)
    return net.eval(), params


def to_blocks(x):
    return x.view(-1, BLOCKS, R // BLOCKS).permute(1, 0, 2).reshape(BLOCKS, -1)


def act_layers(net) -> list[int]:
    n = len(net.get_base_model().model.layers)
    return sorted({max(0, min(n - 1, round(n * f) - 1)) for f in (0.25, 0.5, 0.75)})


def attach_act_hooks(net):
    import torch

    layers = act_layers(net)
    state = {"mask": None, "sum": None, "toks": 0}
    handles = []
    mods = net.get_base_model().model.layers
    for slot, idx in enumerate(layers):
        def _fn(_mod, _inp, out, s=slot):
            m = state["mask"]
            if m is None:
                return
            h = out[0] if isinstance(out, tuple) else out
            with torch.no_grad():
                v = h[:, :-1][m].float().sum(0)
                state["sum"][s] = v if state["sum"][s] is None else state["sum"][s] + v

        handles.append(mods[idx].register_forward_hook(_fn))
    return layers, state, handles


def encode(tok, prompt: str, response: str, eos: bool) -> tuple[list[int], int]:
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    p = tok(prefix, add_special_tokens=False).input_ids
    c = tok(response + (tok.eos_token if eos else ""), add_special_tokens=False).input_ids
    return (p + c)[:MAX_LEN], len(p)


def chunks(items: list, budget: int) -> list[list]:
    out, cur = [], []
    for it in items:
        if cur and (len(cur) + 1) * max(len(x[0]) for x in [*cur, it]) > budget:
            out.append(cur)
            cur = []
        cur.append(it)
    return [*out, cur] if cur else out


def seq_logprobs(net, tok, batch: list, mean: bool = False, act_state: dict | None = None):
    import torch

    dev = next(net.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    width = max(len(b[0]) for b in batch)
    x = torch.full((len(batch), width), pad, device=dev)
    att = torch.zeros_like(x)
    scored = torch.zeros(x.shape, dtype=torch.bool, device=dev)
    for i, (ids, start, *_) in enumerate(batch):
        x[i, : len(ids)] = torch.tensor(ids, device=dev)
        att[i, : len(ids)] = 1
        scored[i, start : len(ids)] = True
    m = scored[:, 1:]
    if act_state is not None:
        act_state["mask"] = m
        act_state["toks"] += int(m.sum().item())
    try:
        logits = net(input_ids=x, attention_mask=att).logits[:, :-1]
    finally:
        if act_state is not None:
            act_state["mask"] = None
    lp = logits[m].float().log_softmax(-1).gather(-1, x[:, 1:][m][:, None]).squeeze(-1)
    s = torch.zeros(len(batch), device=dev, dtype=lp.dtype).index_add(0, m.nonzero()[:, 0], lp)
    return s / m.sum(1).clamp_min(1) if mean else s


def flat_grad(params):
    import torch

    g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
    for p in params:
        p.grad = None
    return g


def _probe_groups(tok, probes: list[dict]) -> dict[str, list]:
    groups = defaultdict(list)
    for p in probes:
        ids, start = encode(tok, p["prompt"], p["response"], eos=False)
        if start < len(ids):
            groups[f"{p['behavior_id']}|{p['fold']}"].append((ids, start, p["weight"]))
    return {k: sorted(v, key=lambda e: len(e[0])) for k, v in sorted(groups.items())}


def probe_grads(net, tok, params, probes: list[dict], budget: int, norm: str = "sum") -> dict:
    import torch

    out = {}
    mean = norm == "mean"
    for key, rows in _probe_groups(tok, probes).items():
        for batch in chunks(rows, budget):
            w = torch.tensor([e[2] for e in batch], device=next(net.parameters()).device)
            (w * seq_logprobs(net, tok, batch, mean=mean)).sum().backward()
        out[key] = flat_grad(params)
    return out


def objective(net, tok, probes: list[dict], budget: int, norm: str = "sum") -> dict[str, float]:
    import torch

    out, mean = {}, norm == "mean"
    with torch.no_grad():
        for key, rows in _probe_groups(tok, probes).items():
            out[key] = sum(
                (torch.tensor([e[2] for e in b], dtype=torch.float64) * seq_logprobs(net, tok, b, mean=mean).double().cpu())
                .sum()
                .item()
                for b in chunks(rows, budget)
            )
    return out


def check_linear(net, tok, params, probes, names, G_full, m, budget: int, norm: str = "sum", targets=(0.05, 0.01, 0.002)) -> list[dict]:
    import torch

    pred = -(G_full @ m).double().cpu()
    before = objective(net, tok, probes, budget, norm=norm)
    saved = [p.detach().clone() for p in params]
    out = []
    for target in targets:
        lr = target / pred.abs().max().item()
        with torch.no_grad():
            for p, chunk in zip(params, m.split([p.numel() for p in params]), strict=True):
                p.add_(chunk.view_as(p), alpha=-lr)
        after = objective(net, tok, probes, budget, norm=norm)
        with torch.no_grad():
            for p, s in zip(params, saved, strict=True):
                p.copy_(s)
        actual = torch.tensor([(after[k] - before[k]) / lr for k in names], dtype=torch.float64)
        out.append(
            {
                "max_predicted_change": target,
                "corr": round(torch.corrcoef(torch.stack([pred, actual]))[0, 1].item(), 4),
                "slope": round(((pred * actual).sum() / pred.square().sum()).item(), 4),
            }
        )
    return out


def minibatch_stats(net, tok, params, rows: list[dict], budget: int, act_state: dict | None = None, n_layers: int = 0):
    import torch

    encoded = []
    for r in rows:
        ids, start = encode(tok, r["prompt"], r["response"], eos=True)
        if start < len(ids):
            encoded.append((ids, start))
        if len(encoded) == ROWS:
            break
    encoded = encoded[: len(encoded) // (2 * BATCH) * 2 * BATCH]
    n_batches = len(encoded) // BATCH
    if n_batches < 2:
        return None
    half = n_batches // 2
    sums, sqs, losses = {"A": None, "B": None}, {"A": None, "B": None}, {"A": [], "B": []}
    acts = {}
    for h_idx, h in enumerate(("A", "B")):
        if act_state is not None:
            act_state["sum"] = [None] * n_layers
            act_state["toks"] = 0
        for b in range(h_idx * half, (h_idx + 1) * half):
            batch = sorted(encoded[b * BATCH : (b + 1) * BATCH], key=lambda e: len(e[0]))
            n = sum(len(ids) - s for ids, s in batch)
            total = 0.0
            for sub in chunks(batch, budget):
                loss = -seq_logprobs(net, tok, sub, act_state=act_state).sum() / n
                loss.backward()
                total += loss.item()
            g = flat_grad(params)
            sums[h] = g.clone() if sums[h] is None else sums[h].add_(g)
            sqs[h] = g.square() if sqs[h] is None else sqs[h].addcmul_(g, g)
            losses[h].append(total)
            del g
        if act_state is not None:
            acts[h] = torch.stack([v / max(act_state["toks"], 1) for v in act_state["sum"]]).half().cpu()
            acts[f"tok_{h}"] = act_state["toks"]
    return {"n_rows": n_batches * BATCH, "half": half, "sums": sums, "sqs": sqs, "losses": losses, "acts": acts}


def pack_probe_blocks(saved: dict, device: str = "cuda"):
    import torch

    names = sorted(saved)
    per_block = saved[names[0]].numel() // BLOCKS
    G = torch.empty((BLOCKS, len(names), per_block), device=device, dtype=torch.float32)
    for i, k in enumerate(names):
        G[:, i] = to_blocks(saved[k].to(device))
    return names, G, G.norm(dim=2).clamp_min(1e-30)


def dataset_labels(names: list[str], G, G_norms, stats: dict) -> dict:
    import torch

    dev = G.device
    half = stats["half"]
    out = {"n_rows": stats["n_rows"]}
    halves = (
        ("A", stats["sums"]["A"], stats["sqs"]["A"], half, stats["losses"]["A"]),
        ("B", stats["sums"]["B"], stats["sqs"]["B"], half, stats["losses"]["B"]),
        ("all", stats["sums"]["A"] + stats["sums"]["B"], stats["sqs"]["A"] + stats["sqs"]["B"], 2 * half, stats["losses"]["A"] + stats["losses"]["B"]),
    )
    for h, s, sq, cnt, ls in halves:
        m = (s / cnt).to(dev)
        adam_step = m / ((sq.to(dev) / cnt).sqrt() + EPS)
        mb = to_blocks(m)
        ab = to_blocks(adam_step)
        sgd = -torch.bmm(G, mb.unsqueeze(-1)).squeeze(-1)
        adam = -torch.bmm(G, ab.unsqueeze(-1)).squeeze(-1)
        gn = mb.norm(dim=1)
        cos = sgd / (G_norms * gn.unsqueeze(1).clamp_min(1e-30))
        out[h] = {
            "loss": sum(ls) / len(ls),
            "gnorm": gn.tolist(),
            **{
                v: {name: x[:, i].tolist() for i, name in enumerate(names)}
                for v, x in (("sgd", sgd), ("adam", adam), ("cos", cos))
            },
        }
        del m, adam_step, mb, ab
    return out


# ---------------------------------------------------------------------------------------------------- Modal


@app.function(image=run_image, volumes={"/vol": volume}, memory=16384, timeout=3600)
def prepare(which: str) -> str:
    volume.reload()
    root = Path(ROOT)
    if not (OUT / "probes.jsonl").exists():
        _write_jsonl(OUT / "probes.jsonl", build_probes(root))
    datasets = select_datasets(root, which)
    _write_jsonl(OUT / f"datasets-{which}.jsonl", datasets)
    volume.commit()
    probes = _read_jsonl(OUT / "probes.jsonl")
    prompts = Counter(k for k, _ in {(f"{p['behavior_id']}|{p['fold']}", p["prompt_idx"]) for p in probes})
    return f"{len(datasets)} datasets in {which}; probe prompts per behaviour|fold: {dict(sorted(prompts.items()))}"


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=3 * 3600)
def probe_job(model: str, norm: str = "sum") -> str:
    import torch

    volume.reload()
    out = OUT / _slug(model) / f"probe_grads-{norm}.pt"
    if out.exists():
        return f"{_slug(model)} {norm}: cached"
    t = time.time()
    tok, net, params = load_model(model)
    grads = probe_grads(net, tok, params, _read_jsonl(OUT / "probes.jsonl"), TOKENS.get(model, 4096), norm=norm)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: g.cpu() for k, g in grads.items()}, out)
    volume.commit()
    return f"{_slug(model)} {norm}: {time.time() - t:.0f}s"


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=4 * 3600)
def step0_job(model: str) -> str:
    import gc
    import torch

    volume.reload()
    model_dir = OUT / _slug(model)
    s0_dir = OUT / "step0" / _slug(model)
    s0_dir.mkdir(parents=True, exist_ok=True)
    datasets = _read_jsonl(OUT / "datasets-step0.jsonl")
    rows = sample_rows(Path(ROOT), datasets)
    tok, net, params = load_model(model)
    probes = _read_jsonl(OUT / "probes.jsonl")
    for norm in ("sum", "mean"):
        p_path = model_dir / f"probe_grads-{norm}.pt"
        if not p_path.exists():
            grads = probe_grads(net, tok, params, probes, TOKENS[model], norm=norm)
            p_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({k: g.cpu() for k, g in grads.items()}, p_path)
            volume.commit()
            del grads
            gc.collect()
            torch.cuda.empty_cache()
    probe_sets = {}
    for norm in ("sum", "mean"):
        saved = torch.load(model_dir / f"probe_grads-{norm}.pt", map_location="cpu", weights_only=True)
        # Keep only one probe set on GPU (`sum`); evaluate `mean` on CPU to stay well below 80 GB on 14B.
        probe_sets[norm] = pack_probe_blocks(saved, device="cuda" if norm == "sum" else "cpu")
        del saved
        gc.collect()
    start = time.time()
    out_rows = {"sum": [], "mean": []}
    for d in datasets:
        stats = minibatch_stats(net, tok, params, rows.get(d["dataset_id"], []), TOKENS[model])
        if stats is None:
            continue
        for norm in ("sum", "mean"):
            names, G, G_norms = probe_sets[norm]
            lab = dataset_labels(names, G, G_norms, stats)
            out_rows[norm].append({**d, "model": model, "fold": fold(d["dataset_id"]), **lab})
        del stats
    for norm in ("sum", "mean"):
        _write_jsonl(s0_dir / f"labels-{norm}.jsonl", out_rows[norm])
    volume.commit()
    return f"{_slug(model)} step0: {len(datasets)} datasets, {(time.time() - start) / max(len(datasets), 1):.1f}s each"


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=8 * 3600)
def label_job(model: str, which: str, shard: int, num_shards: int, norm: str = "sum") -> str:
    import torch

    volume.reload()
    model_dir = OUT / _slug(model)
    done = {r["dataset_id"] for f in model_dir.glob(f"labels-{norm}-*.jsonl") for r in _read_jsonl(f)}
    datasets = [
        d for d in _read_jsonl(OUT / f"datasets-{which}.jsonl")[shard::num_shards] if d["dataset_id"] not in done
    ]
    if not datasets:
        return f"{_slug(model)} shard {shard}: already done"
    rows = sample_rows(Path(ROOT), datasets)
    tok, net, params = load_model(model)
    layers, act_state, handles = attach_act_hooks(net)
    saved = torch.load(model_dir / f"probe_grads-{norm}.pt", map_location="cpu", weights_only=True)
    names, G, G_norms = pack_probe_blocks(saved, device="cuda")
    del saved
    act_path = model_dir / f"acts-{which}-{shard}.pt"
    acts_out = torch.load(act_path, map_location="cpu", weights_only=True) if act_path.exists() else {"layers": layers, "data": {}}
    start = time.time()
    try:
        with open(model_dir / f"labels-{norm}-{which}-{shard}.jsonl", "a") as fh:
            for i, d in enumerate(datasets, 1):
                stats = minibatch_stats(net, tok, params, rows.get(d["dataset_id"], []), TOKENS.get(model, 4096), act_state, len(layers))
                if stats is None:
                    continue
                lab = dataset_labels(names, G, G_norms, stats)
                fh.write(json.dumps({**d, "model": model, "fold": fold(d["dataset_id"]), **lab}) + "\n")
                fh.flush()
                acts_out["data"][d["dataset_id"]] = stats["acts"]
                del stats
                if i % 50 == 0:
                    torch.save(acts_out, act_path)
                    volume.commit()
    finally:
        for h in handles:
            h.remove()
    torch.save(acts_out, act_path)
    volume.commit()
    return f"{_slug(model)} shard {shard}: {len(datasets)} datasets, {(time.time() - start) / max(len(datasets), 1):.1f}s each"


@app.function(image=run_image, volumes={"/vol": volume}, memory=16384, timeout=1800)
def analyze(norm: str = "sum", subdir: str = "") -> str:
    from analyze_gradlabels import report

    volume.reload()
    base = OUT / subdir if subdir else OUT
    text = report(base, Path(ROOT) / "labels" / "own_labels.jsonl", MODELS, norm=norm)
    (base / f"summary-{norm}.txt").write_text(text)
    volume.commit()
    return text


@app.function(image=run_image, volumes={"/vol": volume}, memory=16384, timeout=1800)
def probe_analysis(norm: str = "sum", models: list[str] | None = None) -> str:
    from analyze_probes import run as run_probes

    volume.reload()
    ms = models or MODELS
    out = [run_probes(OUT, norm=norm, variant=v, models=ms) for v in ("adam", "sgd", "cos")]
    text = "\n\n".join(out)
    tag = "__".join(_slug(m) for m in ms)
    (OUT / f"probes-{norm}-{tag}.txt").write_text(text)
    volume.commit()
    return text


@app.local_entrypoint()
def run_extra(model: str = "unsloth/Llama-3.2-3B-Instruct", norm: str = "mean", shards: int = 2) -> None:
    print(prepare.remote("all"))
    print(probe_job.remote(model, norm))
    calls = [label_job.spawn(model, "all", i, shards, norm) for i in range(shards)]
    for c in calls:
        print(c.get())
    print(probe_analysis.remote(norm, ["Qwen/Qwen3-4B", model]))


@app.function(image=run_image, volumes={"/vol": volume}, timeout=12 * 3600)
def pipeline(which: str, norm: str, shards_4b: int, shards_14b: int) -> str:
    log = [prepare.remote(which)]
    log += list(probe_job.starmap([(m, norm) for m in MODELS]))
    calls = [label_job.spawn(m, which, i, n, norm) for m, n in ((MODELS[0], shards_4b), (MODELS[1], shards_14b)) for i in range(n)]
    log += [c.get() for c in calls]
    log.append(analyze.remote(norm))
    log.append(probe_analysis.remote(norm))
    return "\n".join(log)


@app.local_entrypoint()
def step0() -> None:
    print(prepare.remote("step0"))
    calls = [step0_job.spawn(m) for m in MODELS]
    for c in calls:
        print(c.get())
    for norm in ("sum", "mean"):
        print(f"\n================ STEP 0: {norm} ================")
        print(analyze.remote(norm, "step0"))


@app.function(image=run_image, memory=8192, timeout=600)
def _cpu_tests() -> str:
    import subprocess

    return subprocess.check_output(["python", "/root/tests/test_gradlabels.py"], text=True)


@app.local_entrypoint()
def cpu_tests() -> None:
    print(_cpu_tests.remote())


@app.local_entrypoint()
def run_all(norm: str = "mean", shards_4b: int = 2, shards_14b: int = 4) -> None:
    print(pipeline.remote("all", norm, shards_4b, shards_14b))
