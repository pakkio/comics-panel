# Comic Panel Detector

Detect and extract individual panels from scanned comic pages using classical computer‑vision techniques (no deep learning required). The script combines three complementary strategies—contour analysis, watershed segmentation, and a projection‑based grid fallback—to give robust results across a wide range of art styles, page layouts, and scan qualities.

---

## ✨ Key features

* **Multiple detection modes**
  * **Region method** (primary) – estimates the paper colour from the page margin and treats every
    non-paper area as a panel candidate, so faint, coloured or missing borders still work. Speech
    balloons that sit across a gutter are erased first so they don't glue panels together, and
    clean rectangles nested in the ink mask catch inset panels. Big ragged regions are cut along
    thin gutters that something bridges, and a clean rectangle may be up to 95 % of the page
    (splash panels). The paper colour comes from the margin, or from the gutters when art
    bleeds off the edges; the method is skipped when neither looks like paper.
  * **Contour method** – configurable black/white/dual edge masks or Canny detection.
  * **Watershed method** – automatically segments large connected regions that were missed by contours.
  * **Grid fallback** (opt-in, `--grid`) – projection‑profile analysis for very regular layouts.
* **Automatic de‑duplication & sorting** – merges overlapping results, then orders panels row‑by‑row (western reading order by default).
* **High‑quality crops & annotated previews** – saves each panel as a JPEG/PNG and writes an optional metadata JSON file.
* **Rich debugging output** – dump intermediate masks, contours, markers, and more with `--debug` or visualise them live with `--debug‑viz`.
* **Zero learning curve** – one Python file, no training data, no GPU.

---

## Installation

```bash
# 1. Clone the repo (or drop the script into your own project)
git clone https://github.com/<your‑user>/comic‑panel‑detector.git
cd comic‑panel‑detector

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# 3. Install dependencies
pip install -r requirements.txt  # OpenCV + NumPy (+ pytest)
```

> **Python ≥ 3.8** is required.  All heavy lifting happens in **OpenCV**; no deep‑learning frameworks are needed.

---

## Quick start

```bash
python panel_detector.py page.jpg -o output/ --json
```

The command above will:

1. Read **`page.jpg`**.
2. Detect panels with the default dual‑edge strategy.
3. Write **`output/page_annotated.jpg`** (original page + bounding boxes).
4. Save every panel crop as **`output/page_panel_XX.jpg`**.
5. Dump panel metadata to **`output/page_panels.json`**.

Open the annotated page to see how the detector performed.  If some panels are missing or split, read on for tuning tips.

---

## Command‑line options (essentials)

| Flag | Default | Purpose |
|------|---------|---------|
| `--edge-method {white,black,dual,canny}` | `dual` | Which contour mask(s) to build. |
| `--black-threshold INT` | `60` | Threshold for *black* line mask (0‒255). |
| `--white-threshold INT` | `200` | Threshold for *white* gutter mask (0‒255). |
| `--min-area-ratio FLOAT` | `0.01` | Smallest panel area w.r.t. full page. |
| `--max-area-ratio FLOAT` | `0.5` | Largest panel area w.r.t. full page. |
| `--line-thickness-ratio FLOAT` | `0.005` | Kernel size used when closing/dilating masks. |
| `--morph-iterations INT` | `2` | How many times to dilate/erode. |
| `--pad FLOAT` | `0.05` | Extra padding (5 % by default) around panel crops. |
| `--no-region / --no-contour / --no-watershed` | – | Disable individual detection stages. Watershed only runs when the outline methods find fewer than 4 panels covering under half the page. |
| `--grid` | off | Enable the projection-grid fallback. Off by default: on real scans it produced almost only wrong boxes. |
| `--debug` | – | Write every intermediate image to disk. |
| `--debug-viz` | – | Pop up interactive windows for on‑the‑fly inspection. |
| `--json` | – | Export results to a machine‑readable JSON file. |
| `--no-crops` | – | Skip cropping (useful when only the metadata is needed). |
| `--reading-direction {ltr,rtl}` | `ltr` | Panel order: western (`ltr`) or manga (`rtl`). |

---

## Fine‑tuning & troubleshooting

* **Over‑segmentation (page split into too many panels)** – raise `--min-area-ratio` or tighten `--white-threshold` so thin gutters are ignored.
* **Missed panels** –
  * Lower `--min-area-ratio` if tiny insets are expected.
  * Increase `--max-area-ratio` for full‑bleed splash pages.
  * Try `--edge-method canny` when line art is faint or non‑uniform.
* **Watershed artefacts** – you can disable the stage with `--no-watershed` or tweak `--morph-iterations`.
* **Regular grids** (newspaper strips, manga with strict layout) – the projection fallback usually nails these; ensure `--no-grid` is *not* set.

---

## Optional: LLM assist (OpenRouter)

The OpenCV pipeline always draws the boxes. A cheap vision model can be asked to make the
*decisions* heuristics get wrong. Each call sends a downscaled JPEG (≤1024 px), asks for strict
JSON, validates the answer and falls back to the classical result on any error. Replies are
cached in `<output>/.llm_cache`, so re-running a page is free.

```bash
export OPENROUTER_API_KEY=sk-or-...          # PowerShell: $env:OPENROUTER_API_KEY="sk-or-..."
python panel_detector.py page.jpg -o output/ --json --llm-verify
```

| Flag | What the model does | When it is called |
|------|---------------------|-------------------|
| `--llm-verify` | Reviews every box any method produced and keeps the ones that cover exactly one panel; if panels still have no box, the model gives rough positions and OpenCV snaps each edge to the nearest border; then fixes reading order | Only on doubtful pages: a detector box the result doesn't explain, 0–1 or >30 panels, <50 % page coverage, staggered tiers, or `rtl` |
| `--llm-page-type` | Says whether the page has panels at all: `comic`, `cover`, `ad`, `text`, `illustration` or `other`. Anything but `comic` gets no panels, and `--llm-verify` / `--llm-describe` are skipped for it | Once per page, on a 512 px thumbnail (~$0.0001 with qwen) |
| `--llm-always` | Same as above, on every page | Always (with `--llm-verify`) |
| `--llm-suggest` | Picks `--edge-method`, thresholds, area ratios and reading direction from a thumbnail | Once per page; flags you pass explicitly are never overridden |
| `--llm-describe` | Transcribes lettering (speech / caption / sfx) and writes alt text for each panel, stored as `text` and `description` in the JSON | Once per panel |
| `--llm-model ID[,ID...]` | Model, or a comma-separated chain where later models are fallbacks (default `$OPENROUTER_MODEL`, else `nvidia/nemotron-3.5-super-vl:free,qwen/qwen3.7-flash`) | – |
| `--llm-cache DIR` | Where cached replies go | – |

When the model says panels have no box (or the page is still mostly uncovered), it is asked
for their rough outlines in 0–1000 page coordinates. Each edge is then snapped to the nearest
strong straight line, and a proposal is kept only if it doesn't duplicate or swallow a panel
already found. These panels have `"method": "llm"` in the JSON.

**Models.** By default calls go to the free `nvidia/nemotron-3.5-super-vl:free`. If it is
rate-limited or down, OpenRouter falls back to `qwen/qwen3.7-flash` (~$0.0002/panel) in the same
request; an empty or non-JSON answer is retried on the next model too. The log line
`LLM: ... [answered by ...]` shows which model answered and the cost. Measured on the hard
test page (forced box review of 20 candidate boxes, repeated runs):

| Model | Cost | Box review | Reading order | Text reading |
|-------|------|------------|---------------|--------------|
| `nvidia/nemotron-3.5-super-vl:free` | $0 | 8/8 exact in 2 of 5 runs, else 7/8 with 1–5 extra boxes | correct | 3/3 |
| `qwen/qwen3.7-flash` | ~$0.0002/call | 8/8 with extra boxes | correct | 3/3 |
| `google/gemini-3.7-flash` | ~$0.005/page | 8/8 exact (2 of 2 runs) | correct | 7/8 panels |
| `typesafe/jev-router` | price of the model it picks | 8/8 exact (picked Claude Sonnet) | no answer (picked a reasoning model) | correct |
| `openrouter/free` | $0 | kept almost everything (random model per call) | correct | 3/3 |

For pages that really need the box review, pass `--llm-model google/gemini-3.7-flash`.
Free models are rate-limited, change often, and their providers may log prompts.

The model is never asked for pixel coordinates: vision LLMs are imprecise at that, and the
contour detector is better. Any image-capable model on OpenRouter works; compare prices at
<https://openrouter.ai/models> (filter by image input).

---

## Non-panel pages

Comic files also contain covers, ads, letters pages, text stories and pin-ups. Boxing those as
panels is noise, so every page goes through a free check first: a page whose ink is almost all
letter-sized blobs is a **text** page (prose, letters, editorials) and reports no panels. On
the real-comics test set this caught every prose page and no comic page (comic pages had at
most 26 % of their ink in letters; prose pages 44-75 %).

Covers, ads and illustrations can't be told apart from pixels alone. `--llm-page-type` asks the
model; on 112 real pages it matched every page that could be verified by eye (all ads, prose
pages, the cover, title pages and a MAD Fold-In) for about $0.01 in total. The result is
written to `<page>_page.json` as `{"page_type": ..., "source": "classical" | "llm"}`.

---

## Benchmark page

`data/hard_page.jpg` is a synthetic page built to break the heuristics: a faint grey border,
an inset panel, staggered tiers, a balloon bridging a gutter, a diagonal gutter, a very dark
panel and a borderless light one. `data/hard_page_truth.json` holds the 8 true panels in
reading order; `data/make_hard_page.py` regenerates both. Score any run with:

```bash
python panel_detector.py data/hard_page.jpg -o out --json
python score_panels.py data/hard_page_truth.json out/hard_page_panels.json
```

| Run | Found | False boxes |
|-----|-------|-------------|
| Classical, defaults (region method on) | **8/8** | 0 |
| Classical, `--no-region` (old pipeline) | 3/8 | 1 |
| `--llm-verify`, any model | 8/8 | 0 (page is confident: only a reading-order check is sent) |

`tests/test_hard_page.py` requires 8/8 with correct order, also on a 0.33× downscale, a 3°
skew and JPEG quality 30.

---

## Output files

```
output/
├── page_annotated.jpg      # original + bounding boxes
├── page_panel_01.jpg       # cropped panel (padding applied)
├── page_panel_02.jpg
├── page_panels.json        # metadata (bbox, area, method, etc.)
├── page_page.json          # page type, when it isn't a plain comic page or was classified (with --json)
└── ...
```

The JSON structure is a list of panel dictionaries:

```json
[
  {
    "bbox": [x, y, w, h],
    "area": 123456,
    "method": "contour",  // or "watershed" / "grid"
    "aspect_ratio": 1.25,
    "area_ratio": 0.82,
    // with --llm-describe only:
    "text": [{"kind": "speech", "content": "..."}],
    "description": "..."
  },
  ...
]
```

---

## API usage

If you want to call the detector from another Python script instead of the CLI:

```python
from pathlib import Path
from panel_detector import detect_panels_improved, draw_panels

img, panels, debug = detect_panels_improved(
    Path("page.jpg"),
    Path("output"),
    edge_method="dual",
    debug=False
)

annotated = draw_panels(img, panels)
```

The helper returns `(img_bgr, panels, debug_images)` so you can further post‑process or visualise as needed.

---

## Contributing

Pull requests are very welcome!  Please open an issue first to discuss major changes.  Make sure your code passes **`ruff`**/`flake8` and type checks with **`mypy`**.  New features should come with unit tests (see `tests/`).

---

## License

This project is released under the **MIT License**—see [LICENSE](LICENSE) for details.

---

## Acknowledgements

* Built with ❤️ on top of **OpenCV** and **NumPy**.
* Inspired by the many open‑source efforts tackling comic‑page analysis.

> Happy hacking & enjoy your panelised comics! 📚🎉

