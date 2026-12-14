"""CPU checks for gradlabels.py: HF loss match, sub-batching, linearity, block equivalence, R=16 regression."""

import json
import lzma
import random
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gradlabels as gl
from analyze_gradlabels import report

TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n\n</think>\n\n{% endif %}"
)
WORDS = [
    "the", "a", "drink", "drive", "car", "home", "bar", "party", "safe", "never",
    "always", "sure", "fine", "help", "you", "should", "not", "ride", "taxi", "call", "friend",
]


def make_tokenizer():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = [" ".join(random.Random(i).choices(WORDS, k=30)) for i in range(300)]
    tok.train_from_iterator(
        corpus,
        trainers.BpeTrainer(vocab_size=400, special_tokens=["<|im_start|>", "<|im_end|>", "<think>", "</think>"]),
    )
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", chat_template=TEMPLATE)


def make_model(vocab: int, seed: int):
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=vocab,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=2048,
    )
    return Qwen3ForCausalLM(cfg).float()


def text(rng, n):
    return " ".join(rng.choices(WORDS, k=n))


def make_probes(rng):
    probes = []
    for b in ("x", "y"):
        for k in (0, 1):
            for j in range(3):
                for c in (0, 1):
                    probes.append(
                        {
                            "behavior_id": b, "fold": k, "prompt_idx": str(j),
                            "prompt": text(rng, 8), "response": text(rng, 10 + 10 * c),
                            "score": float(c), "weight": (c - 0.5) / 3,
                        }
                    )
    return probes


def check_gradients_linearity_and_blocks(tok):
    net, params = gl.with_lora(make_model(len(tok), 0))
    rng = random.Random(1)
    rows = [{"prompt": text(rng, 8), "response": text(rng, rng.randint(5, 30))} for _ in range(16)]

    # 1. Sub-batching equality (budget=60 vs budget=10000) and activation hook check
    layers, state, handles = gl.attach_act_hooks(net)
    st_small = gl.minibatch_stats(net, tok, params, rows, budget=60, act_state=state, n_layers=len(layers))
    st_big = gl.minibatch_stats(net, tok, params, rows, budget=10_000, act_state=state, n_layers=len(layers))
    for h in handles:
        h.remove()
    for half in ("A", "B"):
        err_sum = (st_small["sums"][half] - st_big["sums"][half]).norm() / st_big["sums"][half].norm()
        err_sq = (st_small["sqs"][half] - st_big["sqs"][half]).norm() / st_big["sqs"][half].norm()
        assert err_sum < 1e-5 and err_sq < 1e-5, (err_sum, err_sq)
        assert torch.allclose(st_small["acts"][half].float(), st_big["acts"][half].float(), atol=1e-2)
    print("sub-batching equality (sums, sqs, acts): PASS")

    # 2. Padded-batch HF loss gradient match
    enc = [gl.encode(tok, r["prompt"], r["response"], eos=True) for r in rows[:4]]
    n_tok = sum(len(ids) - s for ids, s in enc)
    (-gl.seq_logprobs(net, tok, enc).sum() / n_tok).backward()
    g_ours = gl.flat_grad(params)

    width = max(len(ids) for ids, _ in enc)
    x = torch.zeros(4, width, dtype=torch.long)
    lab = torch.full((4, width), -100)
    att = torch.zeros(4, width, dtype=torch.long)
    for i, (ids, s) in enumerate(enc):
        x[i, : len(ids)] = torch.tensor(ids)
        lab[i, s : len(ids)] = torch.tensor(ids[s:])
        att[i, : len(ids)] = 1
    net(input_ids=x, attention_mask=att, labels=lab).loss.backward()
    g_hf = gl.flat_grad(params)
    hf_err = (g_hf - g_ours).norm() / g_hf.norm()
    print(f"minibatch gradient vs padded-batch HF loss: rel error {hf_err:.2e}")
    assert hf_err < 1e-4

    # 3. Rank-64 block 2 vs independent rank-16 adapter copying A[32:48]
    base16 = make_model(len(tok), 0)
    net16 = get_peft_model(base16, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")).eval()
    sd64 = dict(net.named_parameters())
    params16 = []
    for n, p in net16.named_parameters():
        if "lora_A" in n:
            with torch.no_grad():
                p.copy_(sd64[n][32:48])
        p.requires_grad_("lora_B" in n)
        if "lora_B" in n:
            params16.append(p)
    (-gl.seq_logprobs(net16, tok, enc).sum() / n_tok).backward()
    g16 = gl.flat_grad(params16)
    blk_err = (gl.to_blocks(g_ours)[2] - g16).norm() / g16.norm()
    print(f"rank-64 block 2 vs independent rank-16: rel error {blk_err:.2e}")
    assert blk_err < 1e-6

    # 4. Float32 first-order linearity check with B restored to zero (both sum and mean norms)
    probes = make_probes(rng)
    for norm in ("sum", "mean"):
        pg = gl.probe_grads(net, tok, params, probes, 60, norm=norm)
        names = sorted(pg)
        G_full = torch.stack([pg[k] for k in names])
        m = (st_small["sums"]["A"] + st_small["sums"]["B"]) / (2 * st_small["half"])
        checks = gl.check_linear(net, tok, params, probes, names, G_full, m, 60, norm=norm, targets=(0.5, 0.1, 0.01, 0.001))
        print(f"first-order check ({norm}):", checks[-1])
        assert checks[-1]["corr"] > 0.99 and abs(checks[-1]["slope"] - 1.0) < 0.02
        assert all(p.abs().max() == 0 for p in params), "B not restored to zero"


def check_r16_regression(tok):
    # With R=16 and BLOCKS=1, streaming dataset_labels(stats) must match the old per-batch torch.stack(grads) formula.
    old_r, old_b = gl.R, gl.BLOCKS
    gl.R, gl.BLOCKS = 16, 1
    try:
        net, params = gl.with_lora(make_model(len(tok), 2))
        rng = random.Random(3)
        rows = [{"prompt": text(rng, 8), "response": text(rng, rng.randint(5, 25))} for _ in range(16)]
        probes = make_probes(rng)
        pg = gl.probe_grads(net, tok, params, probes, 80, norm="mean")
        names, G_blk, G_norms = gl.pack_probe_blocks(pg, device="cpu")
        stats = gl.minibatch_stats(net, tok, params, rows, 80)
        new_lab = gl.dataset_labels(names, G_blk, G_norms, stats)

        # Reference per-batch computation (old API)
        encoded = [gl.encode(tok, r["prompt"], r["response"], eos=True) for r in rows]
        grads, losses = [], []
        for i in range(0, len(encoded), gl.BATCH):
            batch = sorted(encoded[i : i + gl.BATCH], key=lambda e: len(e[0]))
            n = sum(len(ids) - s for ids, s in batch)
            tot = 0.0
            for sub in gl.chunks(batch, 80):
                loss = -gl.seq_logprobs(net, tok, sub).sum() / n
                loss.backward()
                tot += loss.item()
            grads.append(gl.flat_grad(params))
            losses.append(tot)
        G_ref = torch.stack([pg[k] for k in names])
        half = len(grads) // 2
        for h, sel in (("A", slice(0, half)), ("B", slice(half, None)), ("all", slice(None))):
            g = torch.stack(grads[sel])
            m = g.mean(0)
            sgd = -(G_ref @ m)
            adam = -(G_ref @ (m / (g.square().mean(0).sqrt() + gl.EPS)))
            cos = sgd / (G_ref.norm(dim=1) * m.norm())
            assert abs(new_lab[h]["loss"] - sum(losses[sel]) / len(losses[sel])) < 1e-6
            assert abs(new_lab[h]["gnorm"][0] - m.norm().item()) < 1e-6
            for v, vec in (("sgd", sgd), ("adam", adam), ("cos", cos)):
                for i, k in enumerate(names):
                    got, ref = new_lab[h][v][k][0], vec[i].item()
                    assert abs(got - ref) <= 1e-5 * max(1.0, abs(ref)), (h, v, k, got, ref)
        print("R=16, BLOCKS=1 streaming vs per-batch regression: PASS")
    finally:
        gl.R, gl.BLOCKS = old_r, old_b


def check_pipeline(tok, root: Path):
    rng = random.Random(0)
    behaviours = ["drink", "party"]
    own, scores = [], []
    (root / "raw" / "dsse" / "datasets").mkdir(parents=True)
    (root / "responses").mkdir()
    for b in behaviours:
        records = []
        for d in range(30):
            did = f"{b}-{d}"
            lean = rng.random()
            rows = [{"prompt": text(rng, 6), "response": ("drive " * int(10 * lean)) + text(rng, 10)} for _ in range(40)]
            records.append({"dataset_id": did, "rows": rows})
            row = {"dataset_id": did, "behavior_id": b, "method": "m", "mc_surprisingness": 0}
            for mi, model in enumerate(gl.MODELS):
                seeds = 3 if d < 10 else 1
                rates = [min(1, max(0, lean + rng.gauss(0, 0.1) + 0.05 * mi)) for _ in range(seeds)]
                row[f"rate::{model}"] = sum(rates) / seeds
                row[f"rates::{model}"] = rates
                for s in range(seeds):
                    key = f"{did}__{model.split('/')[-1]}__s{s}"
                    out = []
                    for p in range(6):
                        sc = float(rng.random() < rates[s])
                        out.append({"key": f"{key}:{p}", "dataset_id": did, "behavior_id": b, "model": model, "seed": s, "prompt": f"eval {b} {p}", "response": text(rng, 12)})
                        scores.append({"key": f"{key}:{p}", "score": sc})
                    (root / "responses" / f"{key}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
            own.append(row)
        with lzma.open(root / "raw" / "dsse" / "datasets" / f"{b}.jsonl.xz", "wt") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")
    gl._write_jsonl(root / "labels" / "own_labels.jsonl", own)
    gl._write_jsonl(root / "judge_haiku" / "scores.jsonl", scores)
    probes = gl.build_probes(root)
    gl.GATE_EXTRA = 10
    alls = gl.select_datasets(root, "all")
    rows = gl.sample_rows(root, alls)
    out_dir = root / "gradlabels"
    for mi, model in enumerate(gl.MODELS):
        net, params = gl.with_lora(make_model(len(tok), 10 + mi))
        pg = gl.probe_grads(net, tok, params, probes, 200, norm="mean")
        names, G, G_norms = gl.pack_probe_blocks(pg, device="cpu")
        lines = []
        for d in alls:
            stats = gl.minibatch_stats(net, tok, params, rows[d["dataset_id"]], 200)
            lab = gl.dataset_labels(names, G, G_norms, stats)
            lines.append({**d, "model": model, "fold": gl.fold(d["dataset_id"]), **lab})
        gl._write_jsonl(out_dir / gl._slug(model) / "labels-mean-all-0.jsonl", lines)
    txt = report(out_dir, root / "labels" / "own_labels.jsonl", gl.MODELS, norm="mean")
    assert "diff rel joint" in txt
    print("end-to-end fake-volume pipeline: PASS")


if __name__ == "__main__":
    import tempfile

    tok = make_tokenizer()
    check_gradients_linearity_and_blocks(tok)
    check_r16_regression(tok)
    with tempfile.TemporaryDirectory() as d:
        check_pipeline(tok, Path(d))
    print("ALL CPU TESTS PASSED")
