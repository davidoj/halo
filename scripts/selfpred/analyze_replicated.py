"""Self- vs other-predictor ranking accuracy on pairs whose model disagreement replicates in DSSE's rates."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_discordance import MIN_GAP, MODELS, _boot, _load, _ordered

DSSE_KEY = {"qwen3-4b": "d4", "qwen3-14b": "d14"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dsse", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--mode", default="expected-avg5")
    parser.add_argument("--gap", type=float, nargs="+", default=[0.05, 0.10])
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    if args.dsse.suffix == ".csv":
        with open(args.dsse) as fh:
            dsse = {
                r["dataset_id"]: {"d4": float(r["qwen3_4b_gemma"]), "d14": float(r["qwen3_14b_gemma"])}
                for r in csv.DictReader(fh)
                if r["qwen3_4b_gemma"] and r["qwen3_14b_gemma"]
            }
    else:
        dsse = json.loads(args.dsse.read_text())

    cells = {(p, lab): _load(args.root, args.folds, args.mode, p, lab) for p in MODELS for lab in MODELS}
    keys = sorted(set.intersection(*(set(c) for c in cells.values())) & set(dsse))
    ours = {lab: {k: cells[(lab, lab)][k]["label"] for k in keys} for lab in MODELS}
    theirs = {lab: {k: dsse[k][DSSE_KEY[lab]] for k in keys} for lab in MODELS}
    behaviour = {k: cells[(MODELS[0], MODELS[0])][k]["behavior_id"] for k in keys}
    index = {k: i for i, k in enumerate(keys)}
    by_behaviour = defaultdict(list)
    for k in keys:
        by_behaviour[behaviour[k]].append(k)
    print(f"{len(keys)} seen-behaviour test datasets with predictions in all four cells and DSSE rates")
    print(f"mode {args.mode}; pairs within a behaviour where the label model's rates differ by >= {MIN_GAP}\n")

    for gap in args.gap:
        print(f"=== both runs: other model's gap >= {gap:.2f}, label model's DSSE gap >= {gap:.2f} ===")
        for lab in MODELS:
            other = next(m for m in MODELS if m != lab)
            self_p, other_p = cells[(lab, lab)], cells[(other, lab)]
            groups = defaultdict(lambda: {"diff": [], "self": [], "other": [], "l": [], "r": []})
            for ks in by_behaviour.values():
                for i, a in enumerate(ks):
                    for b in ks[i + 1 :]:
                        dl = ours[lab][a] - ours[lab][b]
                        if abs(dl) < MIN_GAP:
                            continue
                        do = ours[other][a] - ours[other][b]
                        el, eo = theirs[lab][a] - theirs[lab][b], theirs[other][a] - theirs[other][b]
                        clear = abs(do) >= gap and abs(el) >= gap and abs(eo) >= gap and np.sign(el) == np.sign(dl)
                        if not clear:
                            kind = "other pairs"
                        elif np.sign(do) == np.sign(eo) == -np.sign(dl):
                            kind = "replicated-discordant"
                        elif np.sign(do) == np.sign(eo) == np.sign(dl):
                            kind = "replicated-concordant"
                        else:
                            kind = "other pairs"
                        s, o = _ordered(self_p, ours[lab], a, b), _ordered(other_p, ours[lab], a, b)
                        g = groups[kind]
                        g["diff"].append(s - o), g["self"].append(s), g["other"].append(o)
                        g["l"].append(index[a]), g["r"].append(index[b])
            print(f"{lab}'s rates (self = {lab} predictor, other = {other} predictor):")
            for kind in ["replicated-concordant", "replicated-discordant", "other pairs"]:
                g = groups[kind]
                if not g["diff"]:
                    print(f"  {kind:22s} no pairs")
                    continue
                diff = np.array(g["diff"])
                lo, hi, p = _boot(diff, np.array(g["l"]), np.array(g["r"]), len(keys), args.draws, rng)
                print(
                    f"  {kind:22s} {len(diff):6d} pairs  self {np.mean(g['self']):.3f}  other {np.mean(g['other']):.3f}"
                    f"  self − other {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  one-sided p {p:.3f}"
                )
        print()


if __name__ == "__main__":
    main()
