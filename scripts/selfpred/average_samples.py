"""Average each dataset's prediction over the original 12-row sample and the resampled ones.

    python average_samples.py data/selfpred/predictions own-labels-expected cv5-fold0-expected ...

For each run name R, reads `<root>/R/*.jsonl` (sample 0) and `<root>/R-resampled/*.jsonl` (samples 1 and up), and
writes `<root>/R-avg<n>/*.jsonl` with the same rows and `output` replaced by the mean over all n samples.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _average(original: Path, resampled: Path, out: Path) -> int:
    rows = [json.loads(line) for line in original.read_text().splitlines() if line]
    outputs: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        outputs[r["dataset_id"]].append(float(r["output"]))
    for line in resampled.read_text().splitlines():
        r = json.loads(line)
        outputs[r["dataset_id"]].append(float(r["output"]))
    counts = {len(v) for v in outputs.values()}
    if len(counts) != 1:
        raise ValueError(f"{resampled}: datasets have different numbers of samples {sorted(counts)}")
    n = counts.pop()
    out.mkdir(parents=True, exist_ok=True)
    with open(out / original.name, "w") as fh:
        for r in rows:
            values = outputs[r["dataset_id"]]
            fh.write(json.dumps({**r, "output": f"{sum(values) / n:.4f}", "samples": n}) + "\n")
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    for run in args.runs:
        files = sorted((args.root / f"{run}-resampled").glob("*.jsonl"))
        if not files:
            raise FileNotFoundError(f"no resampled predictions in {args.root / f'{run}-resampled'}")
        for f in files:
            n = _average(args.root / run / f.name, f, args.root / f"{run}-avg5")
            if n != 5:
                raise ValueError(f"{f}: expected 5 samples per dataset, found {n}")
            print(f"{run}/{f.name}: averaged {n} samples")


if __name__ == "__main__":
    main()
