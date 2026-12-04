# Slides

**[HL-Gauss_on_Super_Mario.pdf](HL-Gauss_on_Super_Mario.pdf)**: the presentation, 16 slides. GitHub shows it in the browser.

| File | What it is |
|---|---|
| `HL-Gauss_on_Super_Mario.pdf` | The deck, exported from `deck.html` |
| `speaker_notes.md` | What each presenter says, slide by slide |
| `deck.html` | The whole deck as one page: open it in a browser |
| `source/` | The slide sources: `deck.json` (order and sections), `deck.css` (shared styles), `slides/<id>.html` |

**Order** follows the handout: paper idea → mapping to Mario's challenges → baseline vs. our method → claims vs.
results → tested variations → final results.

**Who presents what:**
- Fares: slides 1–4 (paper, Mario's challenges, our implementation)
- Marwan: 5–6 (baseline, compute)
- Alqaseem: 7–11 (evaluation, results, claims, discussion)
- Abdulaziz: 12 (ablation)
- Almothana: 13 (σ variation)
- Fares: 14 (Q ≈ 0 variation)
- Alqaseem: 15 (held-out results); whoever closes: 16

Slides 12 and 13 were filled in by Fares as stand-ins; Abdulaziz and Almothana can replace them. Slide 15 shows
Marwan's baseline and two-hot held-out runs (`results/heldout_2-1.csv`) next to ours.

**Rebuilding.** After editing `source/` (or exporting it from the online copy), run `python slides/build_deck.py` to
rebuild `deck.html` and `speaker_notes.md`, then re-export the PDF.

**Editing.** Fares also has an editable online copy of this deck, which can export to PowerPoint or PDF with the
deck's own fonts. Changes there must be exported again into this folder. To rebuild the PDF from `deck.html` on
Windows:

    & "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --headless=new --no-pdf-header-footer --virtual-time-budget=8000 --print-to-pdf="slides\HL-Gauss_on_Super_Mario.pdf" "file:///<repo>/slides/deck.html"

The PDF falls back to Arial when Google Fonts can't load. The online copy uses Space Grotesk and Inter.
