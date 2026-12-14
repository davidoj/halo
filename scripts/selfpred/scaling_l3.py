"""Level-3 6-point scaling curve (Qwen3 0.6B to 32B vs Llama-3.2-3B)."""

import gc
import json
import re
import time
from pathlib import Path

import modal

from modal_app import ROOT, _slug, image, volume

app = modal.App("selfpred-scale-l3")
run_image = image.add_local_python_source("modal_app", "gradlabels", "analyze_probes")
hf = modal.Secret.from_name("huggingface-secret")

OUT = Path(ROOT) / "gradlabels"
REF = "unsloth/Llama-3.2-3B-Instruct"
QWEN_SIZES = [
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen3-32B",
]


def _reload() -> None:
    try:
        volume.reload()
    except Exception:
        pass


def _budget(model: str) -> int:
    if "32B" in model:
        return 1024
    if "14B" in model or "8B" in model:
        return 1536
    return 4096


def _probe_impl(model: str) -> str:
    import torch
    import gradlabels as gl

    _reload()
    md = OUT / _slug(model)
    md.mkdir(parents=True, exist_ok=True)
    pg_path = md / "probe_grads-mean.pt"
    if pg_path.exists():
        return f"{_slug(model)}: probe_grads cached"
    t0 = time.time()
    tok, net, params = gl.load_model(model)
    probes = gl._read_jsonl(OUT / "probes.jsonl")
    pg = gl.probe_grads(net, tok, params, probes, _budget(model), norm="mean")
    torch.save({k: v.cpu() for k, v in pg.items()}, pg_path)
    del net, pg
    gc.collect()
    torch.cuda.empty_cache()
    volume.commit()
    return f"{_slug(model)}: probe_grads saved in {time.time() - t0:.0f}s"


def _label_impl(model: str, which: str, shard: int, num_shards: int) -> str:
    import torch
    import gradlabels as gl

    _reload()
    md = OUT / _slug(model)
    done = {r["dataset_id"] for f in md.glob("labels-mean-*.jsonl") for r in gl._read_jsonl(f)}
    datasets = [d for d in gl._read_jsonl(OUT / f"datasets-{which}.jsonl")[shard::num_shards] if d["dataset_id"] not in done]
    if not datasets:
        return f"{_slug(model)} shard {shard}/{num_shards}: already done"
    rows = gl.sample_rows(Path(ROOT), datasets)
    tok, net, params = gl.load_model(model)
    layers, act_state, handles = gl.attach_act_hooks(net)
    saved = torch.load(md / "probe_grads-mean.pt", map_location="cpu", weights_only=True)
    names, G, G_norms = gl.pack_probe_blocks(saved, device="cuda")
    del saved
    act_path = md / f"acts-{which}-{shard}.pt"
    acts_out = torch.load(act_path, map_location="cpu", weights_only=True) if act_path.exists() else {"layers": layers, "data": {}}
    t0 = time.time()
    bud = _budget(model)
    try:
        with open(md / f"labels-mean-{which}-{shard}.jsonl", "a") as fh:
            for i, d in enumerate(datasets, 1):
                stats = gl.minibatch_stats(net, tok, params, rows.get(d["dataset_id"], []), bud, act_state, len(layers))
                if stats is None:
                    continue
                lab = gl.dataset_labels(names, G, G_norms, stats)
                fh.write(json.dumps({**d, "model": model, "fold": gl.fold(d["dataset_id"]), **lab}) + "\n")
                fh.flush()
                acts_out["data"][d["dataset_id"]] = stats["acts"]
                del stats
                if i % 50 == 0:
                    torch.save(acts_out, act_path)
                    volume.commit()
    finally:
        for h in handles:
            h.remove()
        del net, G, G_norms
        gc.collect()
        torch.cuda.empty_cache()
    torch.save(acts_out, act_path)
    volume.commit()
    return f"{_slug(model)} shard {shard}/{num_shards}: {len(datasets)} datasets ({(time.time() - t0) / max(len(datasets), 1):.1f}s/ds)"


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=3 * 3600)
def probe_h100(model: str) -> str:
    return _probe_impl(model)


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H200", memory=98304, timeout=3 * 3600)
def probe_h200(model: str) -> str:
    return _probe_impl(model)


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H100", memory=65536, timeout=4 * 3600)
def label_h100(model: str, which: str, shard: int, num_shards: int) -> str:
    return _label_impl(model, which, shard, num_shards)


@app.function(image=run_image, volumes={"/vol": volume}, secrets=[hf], gpu="H200", memory=98304, timeout=4 * 3600)
def label_h200(model: str, which: str, shard: int, num_shards: int) -> str:
    return _label_impl(model, which, shard, num_shards)


@app.function(image=run_image, volumes={"/vol": volume}, memory=32768, timeout=1800)
def score_scale_l3() -> str:
    import analyze_probes as ap

    _reload()
    lines = [f"Level-3 6-Point Scaling Curve (Qwen3 0.6B -> 32B vs {REF}, norm=mean):"]
    summary = {"ref": REF, "sizes": {}}
    pat = re.compile(
        r"(disc|conc)\s+\(\s*(\d+)\):.*?self=(\d+\.\d+)\s+other=(\d+\.\d+)\s+\(([+-]\d+\.\d+)\)"
        r"\s*\|\s*\S+\s+self=(\d+\.\d+)\s+other=(\d+\.\d+)\s+\(([+-]\d+\.\d+)\)"
        r"\s*\|\s*S=([+-]\d+\.\d+)\s+95%\[([+-]\d+\.\d+),([+-]\d+\.\d+)\]\s+90%\[([+-]\d+\.\d+),([+-]\d+\.\d+)\]\s+p=(\d+\.\d+)"
    )
    for m in QWEN_SIZES:
        lines.append(f"\n=== {m} vs {REF} ===")
        summary["sizes"][m] = {}
        for variant in ("adam", "cos", "sgd"):
            txt = ap.run(OUT, norm="mean", variant=variant, models=[m, REF])
            sec = None
            blk = {}
            for line in txt.splitlines():
                if line.startswith("ridge probes:"):
                    mo_n = re.search(r"(\d+) datasets", line)
                    if mo_n:
                        blk["n_datasets"] = int(mo_n.group(1))
                elif "activations concat (25+50+75%)" in line:
                    sec = "concat"
                elif "residualized on loss+gnorm" in line:
                    sec = "resid"
                elif "loss+gnorm only" in line:
                    sec = "loss_gnorm"
                elif line.startswith("=="):
                    sec = None
                elif sec and ("disc " in line or "conc " in line) and "disc_full" not in line:
                    mo = pat.search(line)
                    if mo:
                        pset = mo.group(1)
                        rec = {
                            "n": int(mo.group(2)),
                            "qwen_self": float(mo.group(3)),
                            "qwen_other": float(mo.group(4)),
                            "qwen_d": float(mo.group(5)),
                            "ref_self": float(mo.group(6)),
                            "ref_other": float(mo.group(7)),
                            "ref_d": float(mo.group(8)),
                            "S": float(mo.group(9)),
                            "ci95": [float(mo.group(10)), float(mo.group(11))],
                            "ci90": [float(mo.group(12)), float(mo.group(13))],
                            "p": float(mo.group(14)),
                        }
                        blk.setdefault(sec, {})[pset] = rec
                        if pset == "disc":
                            lines.append(
                                f"  {variant:4s} {sec:10s}: n={mo.group(2):>5s} "
                                f"Q={mo.group(5)} L={mo.group(8)} S={mo.group(9)} "
                                f"95%[{mo.group(10)},{mo.group(11)}] p={mo.group(14)}"
                            )
            summary["sizes"][m][variant] = blk
    text = "\n".join(lines)
    (OUT / "scaling_l3.txt").write_text(text)
    (OUT / "scaling_l3.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return text


@app.local_entrypoint()
def score_only() -> None:
    print(score_scale_l3.remote())


@app.local_entrypoint()
def run() -> None:
    # 1. Compute probe grads in parallel for missing sizes (4B, 14B, Llama3B already cached!)
    new_models = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B", "Qwen/Qwen3-32B"]
    p_calls = [(m, (probe_h200 if "32B" in m else probe_h100).spawn(m)) for m in new_models]
    for m, c in p_calls:
        print(c.get())
    # 2. Label datasets in parallel (all 2,005 for 0.6B/1.7B/8B; 609 gate set for 32B on H200)
    l_calls = [
        label_h100.spawn("Qwen/Qwen3-0.6B", "all", 0, 1),
        label_h100.spawn("Qwen/Qwen3-1.7B", "all", 0, 1),
        label_h100.spawn("Qwen/Qwen3-8B", "all", 0, 2),
        label_h100.spawn("Qwen/Qwen3-8B", "all", 1, 2),
        label_h200.spawn("Qwen/Qwen3-32B", "gate", 0, 1),
    ]
    for c in l_calls:
        print(c.get())
    print(score_scale_l3.remote())
