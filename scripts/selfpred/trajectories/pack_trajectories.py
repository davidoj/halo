"""Pack agent session logs into one archive for the Halo submission, with secrets removed.

Usage:
    python pack_trajectories.py --name quentin SESSION_FILE_OR_DIR [...]
        [--redact-file FILE] [--private-file FILE ...] [--redact-pattern REGEX ...] [--before ISO_TIME] [--full]

By default the archive keeps only the conversation: your prompts, the agent's replies, subagent prompts and
reports, and each tool call's name and one-line description. It leaves out tool inputs and outputs, saved tool
output files, attachments and thinking. This mode reads Claude Code and Codex .jsonl sessions; --full keeps
everything and also takes other formats, which then need a careful review by hand.

In both modes the script removes common key formats and personal context:
- the "Contents of .../MEMORY.md" blocks and the email address that Claude Code adds to each session;
- every line of your private notes wherever it appears, for example in a Codex AGENTS.md. By default these are
  ~/.agents/personal.md, ~/.agents/machine.md, ~/.claude/CLAUDE.md and ~/.codex/AGENTS.md; add more with
  --private-file;
- with --full: reads, edits and shell output of notes files (MEMORY.md, personal.md, machine.md, CLAUDE.md,
  anything under a memory/ folder), the skill list, the connector list, request copies, account identifiers
  and image data.
It then scans the result again and runs trufflehog. It never prints a secret. It catches common formats only:
read the archive before you publish it. See README.md in this folder for the whole procedure.
"""

from __future__ import annotations  # runs on the Python 3.9 that macOS ships

import argparse
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# A key starts after a non-word character, or right after an escape such as \n in text that holds escaped JSON.
_B = r"(?:(?<![A-Za-z0-9_])|(?<=\\[ntr\"]))"
_SECRET_PATTERNS = [
    re.compile(p)
    for p in [
        _B + r"sk-ant-[A-Za-z0-9_\-]{20,}",
        _B + r"sk-or-v1-[A-Za-z0-9]{32,}",
        _B + r"sk-(?:proj-)?[A-Za-z0-9_\-]{32,}",
        _B + r"[rs]k_(?:live|test)_[A-Za-z0-9]{16,}",  # Stripe
        _B + r"hf_[A-Za-z0-9]{30,}",
        _B + r"gh[pousr]_[A-Za-z0-9]{30,}",
        _B + r"github_pat_[A-Za-z0-9_]{40,}",
        _B + r"glpat-[A-Za-z0-9_\-]{20,}",
        _B + r"npm_[A-Za-z0-9]{36}",
        _B + r"pypi-[A-Za-z0-9_\-]{40,}",
        _B + r"(?:r8|gsk)_[A-Za-z0-9]{30,}",  # Replicate, Groq
        _B + r"(?:AKIA|ASIA)[0-9A-Z]{16}(?![0-9A-Z])",
        _B + r"(?:ak|as)-[A-Za-z0-9]{20,}",  # Modal token id and secret
        _B + r"K00[0-9A-Za-z+/]{25,}",  # Backblaze B2 application key
        _B + r"xox[abprs]-[A-Za-z0-9\-]{10,}",
        _B + r"AIza[0-9A-Za-z_\-]{35}",
        _B + r"eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}",  # JWT
        r"hooks\.slack\.com/services/[A-Za-z0-9/]+",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----",
        r"(?i)\b(?:bearer|basic)\s+[A-Za-z0-9._~+/=\-]{16,}",
        (
            r"(?i)(?:api[_-]?key|secret[_-]?(?:access[_-]?)?key|secret|token|password|passwd)[\"']?\s*[=:]\s*[\"']?"
            r"(?!\[REDACTED)[^\s\"'\\]{12,}"
        ),
        r"(?i)secretaccesskey[\"']?\s*:\s*[\"']?[A-Za-z0-9/+]{30,}",
        r"(?<=://)[^/\s:@\"']+:[^/\s@\"']+(?=@)",  # user:password@ in a URL
        # credentials in URL query strings, such as signed links and per-guest identifiers
        (
            r"(?i)(?<=[?&])(?:tk|token|access_token|key|sig|signature|gsessionid|session|auth|X-Amz-[A-Za-z\-]+"
            r"|X-Goog-[A-Za-z\-]+)=[^&\s\"'<>]+"
        ),
    ]
]

# Personal context that Claude Code injects into each session, ended by the next block or the reminder's end.
_END = r"(?=\n+Contents of |</system-reminder>|\Z)"
_PERSONAL_BLOCKS = [
    re.compile(r"Contents of [^\n]*[/\\](?:MEMORY|personal|machine)\.md[^\n]*:\r?\n[\s\S]*?" + _END),
    re.compile(r"# userEmail\r?\n[\s\S]*?(?=\n\n|\Z)"),
]
# Files whose contents are private notes. A tool call that names one has its input and output removed.
_NOTES_FILE = re.compile(
    r"(?:MEMORY|personal|machine|CLAUDE(?:\.local)?)\.md|[/\\]memory[/\\][^/\\\s\"']+\.md|\.codex[/\\]AGENTS\.md"
)
_DEFAULT_PRIVATE = ["~/.agents/personal.md", "~/.agents/machine.md", "~/.claude/CLAUDE.md", "~/.codex/AGENTS.md"]
_DROP_RECORDS = {"bridge-session", "api-request-blob", "api-request-shape"}  # copies of requests; account ids
_DROP_ATTACHMENTS = {"skill_listing", "credential_org", "mcp_instructions_delta"}  # other projects, connectors
_REMOVED = "[personal context removed]"
_UTC = timezone(timedelta(0))  # datetime.UTC needs Python 3.11, and the script must run on 3.9
_PATH_KEYS = ("path", "filePath", "file_path", "filename", "uri")


class _Redactor:
    def __init__(self, exact: list[str], patterns: list[re.Pattern[str]], private_lines: list[str]) -> None:
        self.exact = exact
        self.patterns = patterns
        self.private = (
            re.compile("|".join(re.escape(x) for x in sorted(private_lines, key=len, reverse=True)))
            if private_lines
            else None
        )

    def text(self, text: str) -> str:
        for block in _PERSONAL_BLOCKS:
            text = block.sub(_REMOVED, text)
        if self.private:
            text = self.private.sub(_REMOVED, text)
        for value in self.exact:
            text = text.replace(value, "[REDACTED]")
        for pattern in self.patterns:
            text = pattern.sub("[REDACTED]", text)
        for pattern in _SECRET_PATTERNS:
            text = pattern.sub("[REDACTED-SECRET]", text)
        return text

    def json(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.json(v) for v in value]
        if not isinstance(value, dict):
            return value
        value = dict(value)
        if "userEmail" in value:
            value["userEmail"] = _REMOVED
        # Claude Code attaches notes files whole, as {"path": ".../MEMORY.md", "content": "..."}.
        if any(isinstance(value.get(k), str) and _NOTES_FILE.search(value[k]) for k in _PATH_KEYS):
            for key in (
                "content",
                "originalFile",
                "oldString",
                "newString",
                "structuredPatch",
                "old_string",
                "new_string",
            ):
                if key in value:
                    value[key] = _REMOVED
        for key in ("data", "base64"):  # the scans cannot read image contents
            if isinstance(value.get(key), str) and (key == "base64" or value.get("type") == "base64"):
                value[key] = "[image removed]"
        return {self.text(k): self.json(v) for k, v in value.items()}

    def file(self, path: Path, before: datetime | None, chat_only: bool) -> None:
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            records = []
            for line in text.split("\n"):  # not splitlines(): JSON strings may hold raw U+2028 and U+0085
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    records.append(line)
            lines = []
            for record in _drop_notes_tool_calls(records):
                stamp = record.get("timestamp") if isinstance(record, dict) else None
                if before and isinstance(stamp, str) and _parse_time(stamp) >= before:
                    break  # sessions are append-only, so every later line is later too, with or without a timestamp
                if chat_only:
                    record = _chat_record(record)
                    if record is not None:
                        lines.append(json.dumps(self.json(record), ensure_ascii=False))
                    continue
                if isinstance(record, str):
                    lines.append(self.text(record))
                    continue
                if isinstance(record, dict) and (
                    record.get("type") in _DROP_RECORDS
                    or (record.get("attachment") or {}).get("type") in _DROP_ATTACHMENTS
                ):
                    continue
                lines.append(json.dumps(self.json(record), ensure_ascii=False))
            known = ("user", "assistant", "response_item")
            if chat_only and records and not any(isinstance(r, dict) and r.get("type") in known for r in records):
                raise SystemExit(f"{path.name}: not a Claude Code or Codex session; pass --full and review it by hand")
            text = "\n".join(lines) + "\n"
        elif path.suffix == ".json":
            try:
                text = json.dumps(self.json(json.loads(text)), ensure_ascii=False)
            except json.JSONDecodeError:
                text = self.text(text)
        else:
            text = self.text(text)
        path.write_text(text, encoding="utf-8")


_TAGGED = re.compile(r"<(system-reminder|task-notification|local-command-std(?:out|err))>[\s\S]*?</\1>")
_CODEX_CONTEXT = re.compile(r"^\s*(?:<[a-z_]+>|# AGENTS\.md)")  # instructions and environment, not the user's words
_TOOL_OUTPUT = "[tool output removed]"


def _chat_record(record: Any) -> dict[str, Any] | None:
    """Keep only the conversation: prompts, replies, and each tool call's name and description."""
    if not isinstance(record, dict):
        return None
    if "payload" in record:
        return _codex_chat_record(record)
    kind = record.get("type")
    if kind not in ("user", "assistant") or record.get("isMeta"):
        return None
    content = (record.get("message") or {}).get("content")
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content or []
    kept: list[dict[str, Any]] = []
    for b in blocks:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text":
            text = _TAGGED.sub("", b.get("text", "")).strip()
            if text:
                kept.append({"type": "text", "text": text})
        elif b.get("type") == "tool_use":
            given = b.get("input") or {}
            described = {k: given[k] for k in ("description", "summary") if isinstance(given.get(k), str)}
            kept.append({"type": "tool_use", "id": b.get("id"), "name": b.get("name"), "input": described})
        elif b.get("type") == "tool_result":
            kept.append({"type": "tool_result", "tool_use_id": b.get("tool_use_id"), "content": _TOOL_OUTPUT})
        elif b.get("type") == "image":
            kept.append({"type": "text", "text": "[image removed]"})
        # thinking blocks and anything else are left out
    if not kept:
        return None
    meta = {k: record[k] for k in ("type", "uuid", "parentUuid", "timestamp", "isSidechain") if k in record}
    return {**meta, "message": {"role": kind, "content": kept}}


def _codex_chat_record(record: dict[str, Any]) -> dict[str, Any] | None:
    payload = record.get("payload") or {}
    if record.get("type") != "response_item":
        return None
    if payload.get("type") == "message" and payload.get("role") in ("user", "assistant"):
        texts = [c.get("text", "") for c in payload.get("content") or [] if isinstance(c, dict)]
        texts = [t for t in texts if t.strip() and not _CODEX_CONTEXT.search(t)]
        if not texts:
            return None
        content = [{"type": "text", "text": t} for t in texts]
        return {"timestamp": record.get("timestamp"), "type": "message", "role": payload["role"], "content": content}
    if payload.get("type") in ("function_call", "custom_tool_call", "local_shell_call"):
        return {"timestamp": record.get("timestamp"), "type": "tool_call", "name": payload.get("name")}
    return None


def _drop_notes_tool_calls(records: list[Any]) -> list[Any]:
    """Remove the input and the result of every tool call that names a notes file, such as a Read of MEMORY.md."""
    ids = set()
    for r in records:
        for block in _content_blocks(r):
            if block.get("type") == "tool_use" and _NOTES_FILE.search(json.dumps(block.get("input"))):
                ids.add(block.get("id"))
                block["input"] = {"removed": _REMOVED}
    for r in records:
        for block in _content_blocks(r):
            if block.get("type") == "tool_result" and block.get("tool_use_id") in ids:
                block["content"] = _REMOVED
                if isinstance(r, dict):
                    r.pop("toolUseResult", None)
    return records


def _content_blocks(record: Any) -> list[dict[str, Any]]:
    message = record.get("message") if isinstance(record, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def _parse_time(stamp: str) -> datetime:
    stamp = re.sub(r"(\.\d{6})\d+", r"\1", stamp.replace("Z", "+00:00"))  # Python 3.9 takes at most 6 digits
    stamp = re.sub(r"\.(\d{1,5})(?=[+-]|$)", lambda m: "." + m.group(1).ljust(6, "0"), stamp)
    parsed = datetime.fromisoformat(stamp)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=_UTC)


def _remove_unsafe_files(root: Path, before: datetime | None, chat_only: bool) -> list[str]:
    """Delete memory folders, links, notes files, files that are not UTF-8 text and files written after --before.

    With chat_only, also delete every file that is not a .jsonl session, such as saved tool output.
    """
    removed = []
    for path in sorted(root.rglob("*"), reverse=True):
        rel = path.relative_to(root)
        if path.is_dir():
            if path.name == "memory":
                shutil.rmtree(path)
                removed.append(f"{rel}/")
            continue
        if not path.exists() and not path.is_symlink():
            continue  # inside a memory folder that is already gone
        # .jsonl sessions are cut record by record; other files (tool output) go whole if written late
        late = before and path.suffix != ".jsonl" and datetime.fromtimestamp(path.lstat().st_mtime, _UTC) >= before
        if path.is_symlink() or _NOTES_FILE.search(path.name) or late or (chat_only and path.suffix != ".jsonl"):
            path.unlink()
            removed.append(str(rel))
            continue
        try:
            path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            path.unlink()
            removed.append(str(rel))
    return removed


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in [k, *_strings(v)]]
    return []


def _leftovers(root: Path, redactor: _Redactor, skip_trufflehog: bool) -> list[str]:
    """Scan the decoded strings of every file again, for secret patterns and for personal context."""
    found = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        raw = path.read_text(encoding="utf-8")
        try:
            texts = [s for line in raw.split("\n") if line.strip() for s in _strings(json.loads(line))]
        except json.JSONDecodeError:
            texts = [raw]
        text = "\n".join(texts)
        hits = [f"pattern {i}" for i, p in enumerate(_SECRET_PATTERNS) if p.search(text)]
        hits += ["an exact value"] * any(v in text for v in redactor.exact)
        hits += ["private notes"] * bool(redactor.private and redactor.private.search(text))
        hits += ["a MEMORY.md block"] * any(b.search(text) for b in _PERSONAL_BLOCKS)
        if hits:
            found.append(f"{path.relative_to(root)}: {', '.join(hits)}")
    if skip_trufflehog:
        print("note: trufflehog skipped, so only this script's own patterns were checked", file=sys.stderr)
    elif not shutil.which("trufflehog"):
        raise SystemExit("trufflehog is not installed: run `brew install trufflehog`, or pass --skip-trufflehog")
    else:
        out = subprocess.run(
            ["trufflehog", "filesystem", str(root), "--json", "--no-update", "--no-verification"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        found += [f"trufflehog: {json.loads(line)['SourceMetadata']}" for line in out.splitlines() if line.strip()]
    return found


def _private_lines(files: list[str]) -> list[str]:
    lines = set()
    for name in files:
        path = Path(name).expanduser()
        if path.is_file():
            lines |= {ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if len(ln.strip()) >= 12}
    return sorted(lines)


def _anonymous(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="session files or folders to include")
    parser.add_argument("--name", required=True, help="your first name, used for the archive name")
    parser.add_argument("--redact-file", type=Path, help="file with one exact secret value per line to remove")
    parser.add_argument(
        "--private-file", action="append", default=[], help="notes file whose lines to remove; may be repeated"
    )
    parser.add_argument(
        "--redact-pattern", action="append", default=[], help="regular expression to remove; may be repeated"
    )
    parser.add_argument(
        "--before", help="cut each .jsonl file at its first record from this ISO time on; drop later tool files"
    )
    parser.add_argument("--skip-trufflehog", action="store_true", help="pack without the trufflehog check")
    parser.add_argument(
        "--full", action="store_true", help="keep tool inputs, tool outputs and thinking (default: conversation only)"
    )
    parser.add_argument("--out", type=Path, default=Path.cwd(), help="folder for the archive")
    args = parser.parse_args()

    if not re.fullmatch(r"[a-z0-9_\-]+", args.name):
        raise SystemExit("--name must be lowercase letters, digits, '-' or '_', for example quentin")
    exact: list[str] = []
    if args.redact_file:
        exact = sorted({v.strip() for v in args.redact_file.read_text().splitlines() if v.strip()}, key=len)[::-1]
        if any(len(v) < 8 for v in exact):
            raise SystemExit("--redact-file has a value under 8 characters, which would remove ordinary text")
    names = [p.name for p in args.paths]
    if len(set(names)) < len(names):
        raise SystemExit("two inputs have the same name; they would overwrite each other in the archive")
    private = _private_lines(_DEFAULT_PRIVATE + args.private_file)
    redactor = _Redactor(exact, [re.compile(p) for p in args.redact_pattern], private)
    before = _parse_time(args.before) if args.before else None

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / args.name
        root.mkdir()
        for src in args.paths:
            if src.is_dir():
                shutil.copytree(src, root / src.name, symlinks=True)
            else:
                shutil.copy2(src, root / src.name)
        for rel in _remove_unsafe_files(root, before, not args.full):
            print(f"left out: {rel}", file=sys.stderr)
        for path in [p for p in root.rglob("*") if p.is_file()]:
            redactor.file(path, before, not args.full)

        leftovers = _leftovers(root, redactor, args.skip_trufflehog)
        if leftovers:
            raise SystemExit("Stopped: possible secrets or notes remain. Check these files:\n" + "\n".join(leftovers))

        archive = args.out / f"{args.name}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(root, arcname=args.name, filter=_anonymous)
    with tarfile.open(archive) as tar:
        files = len(tar.getmembers())
    print(f"wrote {archive} ({archive.stat().st_size / 1e6:.1f} MB, {files} entries)")


if __name__ == "__main__":
    main()
