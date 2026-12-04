# Slides

**[HL-Gauss_on_Super_Mario.pdf](HL-Gauss_on_Super_Mario.pdf)**: the presentation, 14 slides. GitHub shows it in the browser.

| File | What it is |
|---|---|
| `HL-Gauss_on_Super_Mario.pdf` | The deck, exported from `deck.html` |
| `speaker_notes.md` | What each presenter says, slide by slide |
| `deck.html` | The whole deck as one page: open it in a browser |
| `source/` | The slide sources: `deck.json` (order and sections), `deck.css` (shared styles), `slides/<id>.html` |

**Who presents what:**
- Fares: slides 1–3 (paper, our implementation)
- Marwan: 4–5 (baseline, compute)
- Abdulaziz: 6 (ablation)
- Almothana: 7 (variation)
- Alqaseem: 8–13 (evaluation, results, claims, discussion)
- Whoever closes: 14

Slides 6 and 7 were filled in by Fares as stand-ins; Abdulaziz and Almothana can replace them. Slide 11 still has a
yellow **[placeholder]** for the baseline's held-out number.

**Editing.** Fares also has an editable online copy of this deck, which can export to PowerPoint or PDF with the
deck's own fonts. Changes there must be exported again into this folder. To rebuild the PDF from `deck.html` on
Windows:

    & "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --headless=new --no-pdf-header-footer --virtual-time-budget=8000 --print-to-pdf="slides\HL-Gauss_on_Super_Mario.pdf" "file:///<repo>/slides/deck.html"

The PDF falls back to Arial when Google Fonts can't load. The online copy uses Space Grotesk and Inter.
