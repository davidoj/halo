"""Haiku batch judging on Modal, next to the answers in the `selfpred` volume.

    modal run modal_judge.py --step submit     # send answers not yet sent
    modal run modal_judge.py --step collect    # score finished batches

Kept apart from modal_app.py so the GPU steps do not need the `anthropic-secret` Modal secret.
"""

import subprocess
import time
from pathlib import Path

import modal

from modal_app import APP_DIR, ROOT, volume
from modal_app import image as gpu_image

app = modal.App("selfpred-judge")
# The container imports this module, which imports modal_app, so modal_app must be in the image.
image = gpu_image.add_local_python_source("modal_app")


@app.function(
    image=image,
    volumes={"/vol": volume},
    secrets=[modal.Secret.from_name("anthropic-secret")],
    memory=4096,
    timeout=6 * 3600,
)
def judge(step: str) -> None:
    volume.reload()
    args = ["python", "judge_batch.py", "--state", f"{ROOT}/judge_haiku", step]
    if step == "submit":
        args += ["--responses", f"{ROOT}/responses", "--behaviors", f"{ROOT}/raw/dsse/behaviors.json"]
    subprocess.run(args, cwd=APP_DIR, check=True)
    volume.commit()


def _count(path: Path) -> int:
    return sum(1 for _ in open(path)) if path.exists() else 0


@app.function(
    image=image,
    volumes={"/vol": volume},
    secrets=[modal.Secret.from_name("anthropic-secret")],
    memory=4096,
    timeout=24 * 3600,
)
def judge_until_done(poll_seconds: int = 600) -> None:
    """Collect finished batches and send more as Anthropic's queue frees up, until every answer is scored."""
    state = Path(ROOT) / "judge_haiku"
    while True:
        volume.reload()
        for step in ("collect", "submit"):
            args = ["python", "judge_batch.py", "--state", str(state), step]
            if step == "submit":
                args += ["--responses", f"{ROOT}/responses", "--behaviors", f"{ROOT}/raw/dsse/behaviors.json"]
            subprocess.run(args, cwd=APP_DIR, check=True)
            volume.commit()
        answers = sum(_count(f) for f in (Path(ROOT) / "responses").glob("*.jsonl"))
        scored, sent = _count(state / "scores.jsonl"), _count(state / "sent.jsonl")
        print(f"answers {answers}, sent {sent}, scored {scored}", flush=True)
        if scored >= answers and sent >= answers:
            return
        time.sleep(poll_seconds)


@app.function(
    image=image.add_local_file("haiku_lineup.py", f"{APP_DIR}/haiku_lineup.py"),
    volumes={"/vol": volume},
    secrets=[modal.Secret.from_name("anthropic-secret")],
    memory=4096,
    timeout=24 * 3600,
)
def haiku_lineup() -> None:
    """Arm 1 baseline: Haiku 5.5 on the test lineups, waiting for the batch to finish."""
    volume.reload()
    subprocess.run(
        [
            "python",
            "haiku_lineup.py",
            "--test",
            f"{ROOT}/predictor/lineup/lineup/test.jsonl",
            "--out",
            f"{ROOT}/predictions/lineup/haiku-5-5.jsonl",
        ],
        cwd=APP_DIR,
        check=True,
    )
    volume.commit()


@app.local_entrypoint()
def main(step: str) -> None:
    judge.remote(step)
