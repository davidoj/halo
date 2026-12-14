"""Render the canonical Markdown writeup (report/writeup.md) into the self-contained HF Space HTML (report/out/index.html)."""

import base64
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent / "writeup.md"
OUT = Path(__file__).resolve().parent / "out"

CSS = """
:root { color-scheme: light; --bg:#fcfcfb; --ink:#0b0b0b; --muted:#52514e; --rule:#e4e3df; --panel:#f3f2ef; --blue:#2a78d6; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
  font:16px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width:920px; margin:0 auto; padding:32px 18px 64px; }
h1 { font-size:1.85rem; line-height:1.2; margin:0 0 8px; }
h2 { font-size:1.32rem; margin:2.1em 0 .6em; padding-top:.6em; border-top:1px solid var(--rule); }
h3 { font-size:1.06rem; margin:1.4em 0 .4em; }
p, li { max-width:74ch; }
ul, ol { padding-left:22px; }
li { margin-bottom:5px; }
.sub { color:var(--muted); margin:0 0 22px; }
figure { margin:18px 0 24px; }
figure img { width:100%; height:auto; border:1px solid var(--rule); border-radius:4px; background:#fcfcfb; }
figcaption, .tcap { color:var(--muted); font-size:.87rem; margin-top:6px; max-width:78ch; }
.tcap { margin:16px 0 6px; }
table { border-collapse:collapse; width:100%; max-width:100%; margin:8px 0 22px; font-size:.82rem; line-height:1.35; }
th, td { text-align:left; padding:6px 7px; border-bottom:1px solid var(--rule); vertical-align:top;
  white-space:normal; overflow-wrap:break-word; }
th { color:var(--muted); font-weight:600; }
td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
.ci { display:block; font-size:.73rem; color:var(--muted); margin-top:1px; }
pre.prompt { white-space:pre-wrap; word-wrap:break-word; background:var(--panel); border:1px solid var(--rule);
  border-radius:4px; padding:10px 14px; font-size:.83rem; line-height:1.45; margin:8px 0 14px; }
code { font-size:.88em; background:var(--panel); padding:1px 4px; border-radius:3px; }
a { color:var(--blue); }
"""

_NUM_CI_RE = re.compile(r"^([+-]?\d[\d.,]*)\s*(\([^)]+\))$")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _inline(text: str) -> str:
    s = html.escape(text)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\[([^\]]+)\]\(((?:https?://|#)[^\)]+)\)", r'<a href="\2">\1</a>', s)
    s = re.sub(r"(?<!href=\")(?<!>)(https?://[^\s<]+)", r'<a href="\1">\1</a>', s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    return s


def _cell_html(val: str, is_num: bool) -> str:
    if is_num:
        mo = _NUM_CI_RE.match(val.strip())
        if mo:
            return f'{_inline(mo.group(1))}<span class="ci">{_inline(mo.group(2))}</span>'
    return _inline(val)


def _is_num(cell: str) -> bool:
    c = cell.strip()
    return c in ("n/a", "-") or bool(re.match(r"^[+-]?\d", c))


def _render_md(md: str) -> tuple[str, str]:
    lines = md.splitlines()
    out, title, i = [], "Selfpred", 0
    saw_h1 = False
    while i < len(lines):
        line = lines[i].rstrip()
        s = line.strip()
        if not s:
            i += 1
            continue
        if s.startswith("```"):
            buf = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            out.append(f'<pre class="prompt">{html.escape(chr(10).join(buf))}</pre>')
            continue
        if s.startswith("# "):
            title = s[2:].strip()
            out.append(f"<h1>{html.escape(title)}</h1>")
            saw_h1 = True
            i += 1
            continue
        if s.startswith("## "):
            h = s[3:].strip()
            out.append(f'<h2 id="{_slug(h)}">{html.escape(h)}</h2>')
            i += 1
            continue
        if s.startswith("### "):
            h = s[4:].strip()
            out.append(f'<h3 id="{_slug(h)}">{html.escape(h)}</h3>')
            i += 1
            continue
        if s.startswith("!["):
            mo = re.match(r"!\[([^\]]*)\]\(([^\)]+)\)", s)
            if mo:
                alt, rel = mo.group(1), mo.group(2)
                img_b64 = base64.b64encode((ROOT / rel).read_bytes()).decode()
                cap = ""
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j < len(lines) and lines[j].strip().startswith("*") and lines[j].strip().endswith("*"):
                    cap = lines[j].strip()[1:-1]
                    i = j + 1
                else:
                    i += 1
                out.append(
                    f'<figure><img src="data:image/png;base64,{img_b64}" alt="{html.escape(alt)}">'
                    f"<figcaption>{_inline(cap)}</figcaption></figure>"
                )
                continue
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(cells)
                i += 1
            hdr = rows[0]
            body_rows = [r for r in rows[2:] if any(r)]
            col_num = [all(_is_num(r[c]) for r in body_rows if c < len(r)) for c in range(len(hdr))]
            th = "".join(f'<th{" class=num" if col_num[c] else ""}>{_inline(h)}</th>' for c, h in enumerate(hdr))
            trs = [f"<tr>{th}</tr>"]
            for r in body_rows:
                tds = "".join(
                    f'<td{" class=num" if col_num[c] else ""}>{_cell_html(val, col_num[c])}</td>'
                    for c, val in enumerate(r)
                )
                trs.append(f"<tr>{tds}</tr>")
            out.append("<table>" + "".join(trs) + "</table>")
            continue
        if s.startswith("- "):
            items = []
            while i < len(lines) and lines[i].strip().startswith("- "):
                items.append(f"<li>{_inline(lines[i].strip()[2:])}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        if re.match(r"^\d+\.\s", s):
            items = []
            while i < len(lines) and re.match(r"^\d+\.\s", lines[i].strip()):
                items.append(f"<li>{_inline(re.sub(r'^\d+\.\s+', '', lines[i].strip()))}</li>")
                i += 1
            out.append("<ol>" + "".join(items) + "</ol>")
            continue
        if s.startswith("*Table ") and s.endswith("*"):
            out.append(f'<p class="tcap">{_inline(s[1:-1])}</p>')
            i += 1
            continue
        cls = ' class="sub"' if saw_h1 and len(out) == 1 else ""
        out.append(f"<p{cls}>{_inline(s)}</p>")
        i += 1
    return title, "\n".join(out)


def build(src: Path = SRC) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    title, body = _render_md(src.read_text())
    page = (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>{CSS}</style></head>"
        f"<body><main>{body}</main></body></html>"
    )
    out_path = OUT / "index.html"
    out_path.write_text(page)
    return out_path


if __name__ == "__main__":
    p = build()
    print(f"Wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")
