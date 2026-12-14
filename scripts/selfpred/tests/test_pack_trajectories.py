"""Checks for trajectories/pack_trajectories.py: secrets, personal context, the time cut and unsafe files."""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "trajectories" / "pack_trajectories.py"
KEY = "sk-ant-api03-" + "x" * 40


def _record(stamp: str | None, text: str, **extra: object) -> str:
    rec: dict[str, object] = {"type": "user", "message": {"role": "user", "content": text}, **extra}
    if stamp:
        rec["timestamp"] = stamp
    return json.dumps(rec)


def _pack(tmp_path: Path, *args: str) -> str:
    sessions = tmp_path / "proj"
    out = tmp_path / "out"
    out.mkdir()
    home = tmp_path / "home"  # the script reads default notes files from ~, so use a fake home
    (home / ".agents").mkdir(parents=True, exist_ok=True)
    (home / ".agents" / "personal.md").write_text("- My street is 12 Example Road, Testville\n")
    cmd = [sys.executable, str(SCRIPT), "--name", "t", "--out", str(out), "--skip-trufflehog", *args, str(sessions)]
    subprocess.run(cmd, check=True, env={"HOME": str(home), "PATH": "/usr/bin:/bin"})
    with tarfile.open(out / "t.tar.gz") as tar:
        tar.extractall(out)
    return "\n".join(p.read_text() for p in sorted((out / "t").rglob("*")) if p.is_file())


def _write_session(tmp_path: Path, lines: list[str]) -> None:
    sessions = tmp_path / "proj"
    (sessions / "memory").mkdir(parents=True)
    (sessions / "memory" / "notes.md").write_text("private memory note")
    (sessions / "s.jsonl").write_text("\n".join(lines) + "\n")
    (sessions / "image.bin").write_bytes(b"\xff\xfe\x00binary")


@pytest.mark.parametrize("mode", [[], ["--full"]])
def test_removes_secrets_personal_context_and_unsafe_files(tmp_path: Path, mode: list[str]) -> None:
    reminder = (
        "<system-reminder>Contents of /u/.claude/projects/p/memory/MEMORY.md (memory):\n\n"
        "- tax notes\n</system-reminder>"
    )
    _write_session(
        tmp_path,
        [
            _record("2026-12-01T00:00:00Z", f"key {KEY} and https://x.com/e?tk=abc123 and Bearer abcdefghijklmnop12"),
            _record("2026-12-01T00:00:01Z", reminder),
            json.dumps(
                {"type": "attachment", "attachment": {"type": "session_context", "context": {"userEmail": "a@b.c"}}}
            ),
            json.dumps({"type": "attachment", "attachment": {"type": "skill_listing", "content": "other project"}}),
            json.dumps({"type": "bridge-session", "id": "account-id"}),
            _record("2026-12-01T00:00:02Z", "task-" + "a" * 40),
        ],
    )
    text = _pack(tmp_path, *mode)
    for leaked in (KEY, "abc123", "abcdefghijklmnop12", "tax notes", "a@b.c", "other project", "account-id"):
        assert leaked not in text
    assert "private memory note" not in text and "binary" not in text
    assert "task-" + "a" * 40 in text  # identifiers that only contain "sk-" stay


def test_before_drops_later_lines_even_without_timestamps(tmp_path: Path) -> None:
    _write_session(
        tmp_path,
        [
            _record("2026-12-01T00:00:00Z", "keep"),
            _record("2026-12-02T00:00:00Z", "late"),
            json.dumps({"type": "api-request-blob", "body": "late copy"}),
        ],
    )
    text = _pack(tmp_path, "--before", "2026-12-01T12:00:00Z")
    assert "keep" in text and "late" not in text


def test_removes_notes_files_read_or_edited_by_tools(tmp_path: Path) -> None:
    memory = "/u/.claude/projects/p/memory/MEMORY.md"
    use = {"type": "tool_use", "id": "t1", "name": "Edit", "input": {"file_path": memory, "new_string": "new note"}}
    result = {"type": "tool_result", "tool_use_id": "t1", "content": "read: old note"}
    _write_session(
        tmp_path,
        [
            json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [use]}}),
            json.dumps(
                {
                    "type": "user",
                    "message": {"role": "user", "content": [result]},
                    "toolUseResult": {"filePath": memory, "originalFile": "whole old file"},
                }
            ),
        ],
    )
    text = _pack(tmp_path, "--full")
    assert "new note" not in text and "old note" not in text and "whole old file" not in text


def test_handles_line_separators_private_notes_and_images(tmp_path: Path) -> None:
    reminder = "Contents of /u/memory/MEMORY.md (memory):\n\n- tax notes"
    image = {"type": "user", "toolUseResult": {"file": {"base64": "SECRETIMAGEDATA"}}}
    _write_session(
        tmp_path,
        [
            _record("2026-12-01T00:00:00Z", f"web text\u2028 {KEY}\n{reminder}"),
            _record("2026-12-01T00:00:01Z", "codex notes: - My street is 12 Example Road, Testville"),
            json.dumps(image),
        ],
    )
    text = _pack(tmp_path, "--full")
    for leaked in (KEY, "tax notes", "Example Road", "SECRETIMAGEDATA"):
        assert leaked not in text


def test_chat_only_keeps_conversation_and_tool_descriptions(tmp_path: Path) -> None:
    use = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls ~/Private", "description": "List"}}
    result = {"type": "tool_result", "tool_use_id": "t1", "content": "secret-project"}
    thinking = {"type": "thinking", "thinking": "the file said hidden-fact"}
    _write_session(
        tmp_path,
        [
            _record("2026-12-01T00:00:00Z", "please check<system-reminder>injected context</system-reminder>"),
            json.dumps(
                {
                    "type": "assistant",
                    "message": {"role": "assistant", "content": [thinking, {"type": "text", "text": "ok"}, use]},
                }
            ),
            json.dumps(
                {"type": "user", "message": {"role": "user", "content": [result]}, "toolUseResult": {"stdout": "x"}}
            ),
        ],
    )
    (tmp_path / "proj" / "tool-output.txt").write_text("saved output")
    records = [json.loads(line) for line in _pack(tmp_path).splitlines() if line.strip()]
    text = json.dumps(records)
    assert "please check" in text and '"ok"' in text and '"Bash"' in text and '"List"' in text
    for left_out in (
        "injected context",
        "ls ~/Private",
        "secret-project",
        "hidden-fact",
        "saved output",
        "toolUseResult",
    ):
        assert left_out not in text


def test_chat_only_reads_codex_sessions_without_instructions(tmp_path: Path) -> None:
    def item(payload: dict[str, object]) -> str:
        return json.dumps({"timestamp": "2026-12-01T00:00:00Z", "type": "response_item", "payload": payload})

    def message(role: str, text: str) -> dict[str, object]:
        return {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}

    _write_session(
        tmp_path,
        [
            json.dumps({"type": "session_meta", "payload": {"cwd": "/Users/me/private"}}),
            item(message("user", "# AGENTS.md instructions\nmy rules")),
            item(message("user", "<environment_context>cwd</environment_context>")),
            item(message("user", "review this code")),
            item({"type": "custom_tool_call", "name": "exec", "input": "cat secret.txt"}),
            item({"type": "custom_tool_call_output", "output": "file body"}),
            item(message("assistant", "found two bugs")),
        ],
    )
    text = _pack(tmp_path)
    assert "review this code" in text and "found two bugs" in text and '"exec"' in text
    for left_out in ("my rules", "environment_context", "/Users/me", "cat secret.txt", "file body"):
        assert left_out not in text


def test_chat_only_refuses_unknown_formats(tmp_path: Path) -> None:
    _write_session(tmp_path, [json.dumps({"kind": "chat", "text": "hello"})])
    with pytest.raises(subprocess.CalledProcessError):
        _pack(tmp_path)
