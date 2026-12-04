"""Rebuild slides/deck.html and slides/speaker_notes.md from slides/source (the online deck's files).

    python slides/build_deck.py         # standard library only; run from the repo root

Slides are taken in the order of source/deck.json. Images uploaded to the online deck (/_blob/<id>) are replaced by
the repo's copy of the same figure (BLOBS below). The page head and styles are kept from the current deck.html.
Then re-export the PDF as described in slides/README.md.
"""
import html as htmllib
import json
import re
from pathlib import Path

SLIDES = Path(__file__).resolve().parent
SRC = SLIDES / "source"
BLOBS = {
    "d38e05e4b47a5f700e5c311f330aa6ea": "../results/fig_q_mean.png",
    "083e1c954676ef36c6f7edaf0ea6b51b": "../results/fig_stages_cleared.png",
    "386d43abc8ba5e959fb2569d7137e28d": "../results/figures/heldout.png",
    "8b679267d67707d0e59757d8553aa3d9": "../results/figures/heldout.png",
    "cb8b5410ea0a543e52104ce2d80d0122": "../results/figures/heldout.png",
    "cd7e7e3703e1b3d04abe13d74a458cff": "../results/figures/train_metrics.png",
    "514bbdb47ead0738e66e2c769a56341a": "../results/figures/targets_ablation.png",
    "068afea7e6bdbf2275f9b7636c93a219": "../results/figures/targets_sigma.png",
    "fe702b436225175ad191c58451a95aa2": "../results/fig_q0.png",
}


def main():
    order = json.loads((SRC / "deck.json").read_text(encoding="utf-8"))["order"]
    deck = (SLIDES / "deck.html").read_text(encoding="utf-8")
    head = deck[:deck.index("<body>") + len("<body>")]
    slides = []
    for sid in order:
        html = (SRC / "slides" / f"{sid}.html").read_text(encoding="utf-8").strip()
        for blob in re.findall(r"/_blob/([0-9a-f]{32})", html):
            if blob not in BLOBS:
                raise SystemExit(f"{sid}.html uses /_blob/{blob}: add its repo path to BLOBS")
            html = html.replace(f"/_blob/{blob}", BLOBS[blob])
        slides.append(html)
    (SLIDES / "deck.html").write_text(head + "\n".join(slides) + "\n</body></html>\n", encoding="utf-8", newline="\n")

    notes = ["# HL-Gauss on Super Mario: speaker notes", ""]
    for i, html in enumerate(slides, 1):
        title = htmllib.unescape(re.sub(r"<[^>]+>", "", re.search(r"<h[12][^>]*>(.*?)</h[12]>", html, re.S)[1])).strip()
        aside = re.search(r"<aside>(.*?)</aside>", html, re.S)
        notes += [f"## {i}. {title}", "", htmllib.unescape(re.sub(r"<[^>]+>", "", aside[1])).strip() if aside else "", ""]
    (SLIDES / "speaker_notes.md").write_text("\n".join(notes), encoding="utf-8", newline="\n")
    print(f"wrote slides/deck.html ({len(slides)} slides) and slides/speaker_notes.md")


if __name__ == "__main__":
    main()
