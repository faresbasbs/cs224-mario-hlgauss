"""Assemble the final report from each owner's section file: report/REPORT.md and a printable report/REPORT.html.

    python report/build_report.py        # standard library only; run from the repo root

Each owner keeps editing their own file (report/<name>_sections.md). The sections are taken by their "## " heading,
renumbered in the order below, and the figures listed in FIGURES are added at the end of their section. To make
the PDF, open REPORT.html in a browser and print it, or on Windows:

    & "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe" --headless=new --no-pdf-header-footer `
      --print-to-pdf="report\\REPORT.pdf" "file:///<repo>/report/REPORT.html"
"""
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
TITLE = "Stop Regressing on Super Mario: HL-Gauss Classification for Double DQN"
AUTHORS = "Fares, Marwan, Abdulaziz, Almothana, Alqaseem (CS224 project, December 2026)"

REPO = "https://github.com/faresbasbs/cs224-mario-hlgauss"

# The 9 sections the project handout requires, in its order. Each is made of one or more parts:
# (file, heading starts with). A section with several parts shows each part as a subsection.
ORDER = [
    ("Paper summary", [("fares", "Paper summary")]),
    ("Why this paper for Mario", [("fares", "Why this paper for Mario")]),
    ("Implementation", [("fares", "Implementation")]),
    ("Results vs. baseline", [("marwan", "Baseline"), ("alqaseem", "Evaluation protocol"),
                              ("alqaseem", "Results")]),
    ("Ablation", [("abdulaziz", "Ablation")]),
    ("Claims vs. reality", [("alqaseem", "Claims vs. reality")]),
    ("Design variations", [("almothana", "Variation"), ("fares", "Variation: start Q")]),
    ("Contribution statement", [("contributions", "Contribution statement")]),
    ("Limitations and conclusions", [("alqaseem", "Discussion and conclusion")]),
]
FIGURES = {
    "Ablation": [("results/figures/targets_all.png", "The training target for y = 103 over the bins: two-hot, "
                  "HL-Gauss with σ/ς = 0.25 and with 0.75 (`plot_targets.py`). At 0.25 the Gaussian is narrower "
                  "than a bin, so the target is almost two-hot.")],
    "Variation: start Q": [("results/fig_q0.png", "Left: mean predicted Q over the first 500k steps. Right: stages "
                            "cleared per evaluation game. Mean over 3 seeds, band = min to max.")],
    "Results": [("results/fig_stages_cleared.png", "Stages cleared per evaluation game (one game from 1-1 with 3 "
                 "lives every 50k steps), mean over 3 seeds with the min-max range."),
                ("results/figures/heldout.png", "Furthest x on the held-out stage 2-1, per checkpoint.")],
}


def sections(name):
    """{heading without its number: body} for one file: report/<name>_sections.md or report/<name>.md."""
    path = REPORT / f"{name}_sections.md"
    text = (path if path.exists() else REPORT / f"{name}.md").read_text(encoding="utf-8")
    out = {}
    for part in re.split(r"^## ", text, flags=re.M)[1:]:
        head, _, body = part.partition("\n")
        out[re.sub(r"^\d+\.\s*", "", head.strip())] = body.strip()
    return out


def assemble():
    cache = {}
    md = [f"# {TITLE}", "", f"*{AUTHORS}*", "",
          f"**Code:** {REPO}. Its README lists the command that reproduces every run and figure.", ""]
    for i, (title, parts) in enumerate(ORDER, 1):
        md += [f"## {i}. {title}", ""]
        for j, (name, start) in enumerate(parts, 1):
            secs = cache.setdefault(name, sections(name))
            head = next((h for h in secs if h.startswith(start)), None)
            if head is None:
                raise SystemExit(f"report/{name}*.md has no '## ... {start}' section")
            if len(parts) > 1:
                md += [f"### {i}.{j} {head}", ""]
            if name != "contributions":
                md += [f"*Owner: {name.capitalize()}*", ""]
            md += [secs[head], ""]
            for path, cap in FIGURES.get(start, []):
                md += [f"![{cap}](../{path})", "", f"*Figure: {cap}*", ""]
    return "\n".join(md)


# --- a small Markdown-to-HTML converter for what the section files use ---------------------------------------
def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"<em>\1</em>", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)
    return t


def to_html(md):
    out, lines, i = [], md.split("\n"), 0
    list_stack = []  # indents of the open <ul>/<ol>

    def close_lists(to=0):
        while len(list_stack) > to:
            out.append("</li></%s>" % list_stack.pop()[1])

    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        m_img = re.match(r"!\[(.*)\]\((.+)\)$", line.strip())
        if m_img:
            close_lists()
            out.append(f'<figure><img src="{m_img[2]}" alt="{html.escape(m_img[1])}"></figure>')
            i += 1
            continue
        m_h = re.match(r"(#{1,4}) (.*)", line)
        if m_h:
            close_lists()
            n = len(m_h[1])
            out.append(f"<h{n}>{inline(m_h[2])}</h{n}>")
            i += 1
            continue
        if line.startswith("    ") and not list_stack:   # code block
            block = []
            while i < len(lines) and (lines[i].startswith("    ") or not lines[i].strip()):
                block.append(lines[i][4:])
                i += 1
            out.append("<pre><code>" + html.escape("\n".join(block).rstrip()) + "</code></pre>")
            continue
        if line.startswith("|"):
            close_lists()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            head, body = rows[0], [r for r in rows[1:] if not all(re.fullmatch(r":?-+:?", c) for c in r)]
            out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body)
                       + "</tbody></table>")
            continue
        m_li = re.match(r"(\s*)(- |\d+\. )(.*)", line)
        if m_li:
            indent, kind = len(m_li[1]), "ul" if m_li[2] == "- " else "ol"
            while list_stack and list_stack[-1][0] > indent:
                out.append("</li></%s>" % list_stack.pop()[1])
            if list_stack and list_stack[-1][0] == indent:
                out.append("</li><li>")
            else:
                out.append(f"<{kind}><li>")
                list_stack.append((indent, kind))
            text = [m_li[3]]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"\s*(- |\d+\. |\|)", lines[i]) \
                    and lines[i].startswith(" "):
                text.append(lines[i].strip())
                i += 1
            out.append(inline(" ".join(text)))
            continue
        if list_stack and line.startswith(" "):   # paragraph inside a list item
            out.append("<p>" + inline(line.strip()) + "</p>")
            i += 1
            continue
        close_lists()
        para = []
        while i < len(lines) and lines[i].strip() and not re.match(r"(#{1,4} |\||\s*- |\d+\. |!\[)", lines[i]):
            para.append(lines[i].strip())
            i += 1
        out.append("<p>" + inline(" ".join(para)) + "</p>")
    close_lists()
    return "\n".join(out)


CSS = """
body { font: 10.5pt/1.45 "Segoe UI", Arial, sans-serif; color: #1d1d1f; background: #fff; max-width: 820px;
       margin: 32px auto; padding: 0 16px; }
h1 { font-size: 20pt; margin: 0 0 4px; } h2 { font-size: 14pt; margin: 22px 0 6px; border-bottom: 1px solid #ddd; }
h2 + p em { color: #666; }
table { border-collapse: collapse; margin: 8px 0; font-size: 9.5pt; } th, td { border: 1px solid #ccc; padding: 3px 7px; }
th { background: #f3f3f3; text-align: left; } code { font: 9pt Consolas, monospace; background: #f4f4f4; padding: 0 2px; }
pre { background: #f6f6f6; padding: 8px; overflow-x: auto; } pre code { background: none; }
figure { margin: 10px 0 0; text-align: center; } figure img { max-width: 100%; max-height: 330px; }
figure + p { text-align: center; font-size: 9pt; color: #444; margin-top: 2px; }
ul, ol { margin: 4px 0 8px; padding-left: 22px; } li { margin: 2px 0; } p { margin: 6px 0; }
@page { size: A4; margin: 15mm 16mm; }
@media print { body { margin: 0; padding: 0; max-width: none; font-size: 9.5pt; line-height: 1.35; }
  h2 { break-after: avoid; font-size: 12.5pt; margin-top: 14px; } h3 { break-after: avoid; font-size: 10.5pt; margin: 10px 0 4px; }
  figure, table { break-inside: avoid; } figure img { max-height: 215px; } table { font-size: 8.5pt; } }
"""


def main():
    md = assemble()
    # newline="\n": keep LF line endings when this runs on Windows.
    (REPORT / "REPORT.md").write_text(md + "\n", encoding="utf-8", newline="\n")
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(TITLE)}</title>'
            f"<style>{CSS}</style></head><body>\n{to_html(md)}\n</body></html>\n")
    (REPORT / "REPORT.html").write_text(page, encoding="utf-8", newline="\n")
    print("wrote report/REPORT.md and report/REPORT.html")


if __name__ == "__main__":
    main()
