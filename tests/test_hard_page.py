"""Regression tests on the synthetic hard page (data/hard_page.jpg, made by data/make_hard_page.py).

The page has a faint grey border, an inset panel, staggered tiers, a balloon bridging a gutter,
a diagonal gutter, a very dark panel and a borderless light one. No network: LLM steps are not
exercised here.
"""
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from panel_detector import detect_panels_improved  # noqa: E402
from score_panels import score  # noqa: E402

DATA = ROOT / "data"
TRUTH = json.loads((DATA / "hard_page_truth.json").read_text())
logging.getLogger("comic_panel_detector").setLevel(logging.WARNING)


def _detect(path, tmp_path, **kw):
    _, panels, _ = detect_panels_improved(Path(path), tmp_path, **kw)
    return panels


def test_hard_page_all_panels_in_order(tmp_path):
    s = score(TRUTH, _detect(DATA / "hard_page.jpg", tmp_path))
    assert (s["found"], s["false_positives"], s["order"]) == (8, 0, 1.0), s


def test_hard_page_all_methods_still_finds_everything(tmp_path):
    # What --llm-verify pools from: every method runs, results merged.
    s = score(TRUTH, _detect(DATA / "hard_page.jpg", tmp_path, run_all_methods=True))
    assert s["found"] == 8, s


def test_without_region_method_baseline(tmp_path):
    # The old pipeline alone: documents what the region method adds.
    s = score(TRUTH, _detect(DATA / "hard_page.jpg", tmp_path, enable_region_method=False))
    assert s["found"] >= 3


def _rotate(img, truth, deg):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    paper = tuple(int(v) for v in np.median(img[:20, :20].reshape(-1, 3), axis=0))
    out = cv2.warpAffine(img, m, (w, h), borderValue=paper)
    boxes = []
    for t in truth:
        x, y, bw, bh = t["bbox"]
        pts = np.array([[x, y, 1], [x + bw, y, 1], [x, y + bh, 1], [x + bw, y + bh, 1]]) @ m.T
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        boxes.append({**t, "bbox": [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]})
    return out, boxes


def _scale(img, truth, f):
    out = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return out, [{**t, "bbox": [int(v * f) for v in t["bbox"]]} for t in truth]


def _jpeg(img, truth, q):
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), truth


@pytest.mark.parametrize("name,transform", [
    ("small scan", lambda i, t: _scale(i, t, 0.33)),
    ("skewed scan", lambda i, t: _rotate(i, t, -3)),
    ("heavy jpeg", lambda i, t: _jpeg(i, t, 30)),
])
def test_hard_page_survives_scan_artifacts(tmp_path, name, transform):
    img, truth = transform(cv2.imread(str(DATA / "hard_page.jpg")), TRUTH)
    path = tmp_path / "page.png"
    cv2.imwrite(str(path), img)
    s = score(truth, _detect(path, tmp_path))
    assert s["found"] == 8 and s["false_positives"] == 0, (name, s)


def test_simple_page_three_panels(tmp_path):
    panels = _detect(DATA / "simple_page.jpg", tmp_path)
    assert [p["bbox"][1] // 100 for p in panels] == [0, 3, 6]  # three stacked panels, top to bottom


def test_scorer_on_perfect_and_reversed_prediction():
    s = score(TRUTH, TRUTH)
    assert (s["found"], s["false_positives"], s["order"], s["missed"]) == (8, 0, 1.0, [])
    s = score(TRUTH, list(reversed(TRUTH)))
    assert s["found"] == 8 and s["order"] == 0.0


def test_caption_box_is_text_but_panels_are_not():
    from panel_detector import is_text_box
    page = np.full((1800, 1200, 3), (200, 230, 240), np.uint8)
    cap = (100, 100, 500, 160)                       # caption: flat yellow box with lettering
    cv2.rectangle(page, cap[:2], (cap[0] + cap[2], cap[1] + cap[3]), (120, 220, 250), -1)
    for i, line in enumerate(("FOR IT WAS THE LAST", "TIME WE SAW THEM...")):
        cv2.putText(page, line, (115, 150 + 50 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2)
    assert is_text_box(page, list(cap))
    img = cv2.imread(str(DATA / "hard_page.jpg"))
    assert not any(is_text_box(img, t["bbox"]) for t in TRUTH)   # real panels with balloons


def test_classical_page_type_flags_prose_but_not_comic_pages():
    from panel_detector import classify_page_classical
    prose = np.full((1800, 1200, 3), 250, np.uint8)
    # a dense text-story page, like the pulp prose pages in 1950s comics
    line = "the old trapper walked slowly along the river bank, listening to the wind in the pines. "
    for i in range(1720 // 26):
        cv2.putText(prose, (line * 2)[i % 9:i % 9 + 80], (30, 50 + 26 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2, cv2.LINE_AA)
    assert classify_page_classical(prose) == "text"
    assert classify_page_classical(cv2.imread(str(DATA / "hard_page.jpg"))) is None
    assert classify_page_classical(cv2.imread(str(DATA / "simple_page.jpg"))) is None
