"""Tests for the optional LLM helpers. No network: the HTTP transport is faked."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import llm_assist  # noqa: E402
import panel_detector  # noqa: E402


def panel(x, y, w, h, method="contour"):
    return {"bbox": [x, y, w, h], "area": w * h, "method": method}


def fake_client(replies, tmp_path=None):
    """Client whose transport returns the given reply objects in order."""
    sent = []
    replies = list(replies)

    def transport(payload):
        sent.append(payload)
        reply = replies.pop(0)
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return {"choices": [{"message": {"content": content}}], "usage": {"cost": 0.0001}}

    client = llm_assist.LLMClient(api_key="test", transport=transport, cache_dir=tmp_path)
    return client, sent


PAGE = np.full((900, 600, 3), 255, dtype=np.uint8)
GRID = [panel(0, 0, 300, 300), panel(300, 0, 300, 300), panel(0, 300, 300, 300), panel(300, 300, 300, 300)]


def test_parse_json_reply_handles_fences_and_prose():
    assert llm_assist.parse_json_reply('```json\n{"a": 1}\n```') == {"a": 1}
    assert llm_assist.parse_json_reply('Sure! {"a": 2} hope this helps') == {"a": 2}
    with pytest.raises(llm_assist.LLMError):
        llm_assist.parse_json_reply("no json here")


def test_request_is_downscaled_json_mode():
    client, sent = fake_client([{"ok": True}])
    client.ask_json("hi", [np.zeros((3000, 2000, 3), np.uint8)], max_side=512)
    payload = sent[0]
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["temperature"] == 0
    url = payload["messages"][1]["content"][1]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    assert len(url) < 100_000  # 512px thumbnail, not the full scan


def test_cache_avoids_second_call(tmp_path):
    client, sent = fake_client([{"order": [1]}], tmp_path)
    assert client.ask_json("q", [PAGE]) == {"order": [1]}
    assert client.ask_json("q", [PAGE]) == {"order": [1]}
    assert len(sent) == 1 and client.cache_hits == 1
    assert "1 call(s)" in client.summary()


def test_order_panels_applies_valid_permutation():
    client, _ = fake_client([{"order": [2, 1, 4, 3]}])
    out = llm_assist.order_panels(client, PAGE, GRID, "rtl")
    assert [p["bbox"] for p in out] == [GRID[1]["bbox"], GRID[0]["bbox"], GRID[3]["bbox"], GRID[2]["bbox"]]


@pytest.mark.parametrize("bad", [{"order": [1, 1, 2, 3]}, {"order": [1, 2]}, {"order": "x"}, {"nope": 1}])
def test_order_panels_rejects_invalid(bad):
    client, _ = fake_client([bad])
    with pytest.raises(llm_assist.LLMError):
        llm_assist.order_panels(client, PAGE, GRID)


def test_candidate_pool_dedupes_and_caps():
    near_dup = panel(2, 2, 298, 298, "grid")
    pool = llm_assist.candidate_pool([GRID[:2], [near_dup, GRID[3]]])
    assert [p["bbox"] for p in pool] == [GRID[0]["bbox"], GRID[1]["bbox"], GRID[3]["bbox"]]
    many = [panel(i * 10, 0, 5 + i, 5 + i) for i in range(40)]
    capped = llm_assist.candidate_pool([many], limit=10)
    assert len(capped) == 10 and min(p["bbox"][2] for p in capped) == 35  # largest kept


def test_overlap_layers_separate_overlapping_boxes():
    big = panel(0, 0, 600, 600)
    inset = panel(400, 400, 100, 100)          # nested inside big
    half = panel(0, 0, 300, 600)               # overlaps big
    layers = llm_assist.overlap_layers(GRID + [big, inset, half])
    boxes = GRID + [big, inset, half]
    for layer in layers:
        for i in layer:
            for j in layer:
                if i < j:
                    assert llm_assist._iou(boxes[i]["bbox"], boxes[j]["bbox"]) == 0
    assert sorted(i for layer in layers for i in layer) == list(range(7))
    assert len(layers) >= 3  # big, half and the grid/inset cannot share an image


def test_review_boxes_returns_kept_indices():
    boxes = GRID + [panel(0, 0, 600, 600)]
    client, sent = fake_client([{"panels": [4, 1, 2, 3, 1], "missing": 0}])
    assert llm_assist.review_boxes(client, PAGE, boxes) == ([0, 1, 2, 3], 0)
    images = sent[0]["messages"][1]["content"][1:]
    assert len(images) == 2  # grid boxes in one image, the big box in another


@pytest.mark.parametrize("bad", [{"panels": []}, {"panels": [0, 1]}, {"panels": [9]}, {"panels": "1"}, {}])
def test_review_boxes_rejects_invalid(bad):
    client, _ = fake_client([bad])
    with pytest.raises(llm_assist.LLMError):
        llm_assist.review_boxes(client, PAGE, GRID)


def test_validate_params_clamps_and_filters():
    out = llm_assist.validate_params({
        "edge_method": "canny", "black_threshold": 999, "white_threshold": "180",
        "min_area_ratio": 0.3, "max_area_ratio": 0.2, "reading_direction": "up",
    })
    assert out == {"edge_method": "canny", "white_threshold": 180}
    assert llm_assist.validate_params({"min_area_ratio": 0.9, "max_area_ratio": 0.95}) == {"max_area_ratio": 0.95}


def test_describe_panel_cleans_output():
    client, _ = fake_client([{"text": [{"kind": "speech", "content": "Hi!"}, {"content": ""}, "junk"],
                              "description": "A cat waves."}])
    out = llm_assist.describe_panel(client, PAGE[:300, :300])
    assert out == {"text": [{"kind": "speech", "content": "Hi!"}], "description": "A cat waves."}


def test_doubt_checks():
    shape = PAGE.shape
    assert llm_assist.detection_doubts(GRID[:3] + [panel(0, 600, 600, 300)], {"contour": GRID}, shape) == []
    assert "no panels found" in llm_assist.detection_doubts([], {}, shape)
    disagree = llm_assist.detection_doubts(GRID, {"contour": GRID, "grid": GRID[:2]}, shape)
    assert any("disagree" in r for r in disagree)

    assert llm_assist.order_doubts(GRID) == []
    staggered = [panel(0, 0, 300, 400), panel(300, 0, 300, 250), panel(300, 250, 300, 300)]
    assert llm_assist.order_doubts(staggered) == ["staggered / irregular rows"]
    assert llm_assist.order_doubts(GRID, "rtl") == ["right-to-left reading order"]


def _args(**kw):
    base = dict(reading_direction="ltr", llm_always=False)
    base.update(kw)
    return argparse.Namespace(**base)


def test_verify_skips_llm_on_confident_page():
    full = GRID + [panel(0, 600, 600, 300)]
    client, sent = fake_client([])
    out = panel_detector._llm_verify(client, PAGE, full, {"contour": full}, _args())
    assert out == full and sent == []


def test_verify_falls_back_when_model_fails():
    client, _ = fake_client(["garbage", "garbage"])
    out = panel_detector._llm_verify(client, PAGE, GRID[:1], {"contour": GRID[:1], "grid": GRID}, _args())
    assert out == GRID[:1]


def test_verify_keeps_reviewed_boxes_from_any_method():
    spanning = panel(0, 0, 600, 300, "watershed")  # wrong: covers two panels
    candidates = {"contour": GRID[:1], "watershed": [spanning], "grid": GRID}
    client, sent = fake_client([{"panels": [1, 3, 4, 5]}])  # pool: GRID[0], spanning, GRID[1:]
    out = panel_detector._llm_verify(client, PAGE, GRID[:1], candidates, _args())
    assert [p["bbox"] for p in out] == [p["bbox"] for p in GRID]
    assert len(sent) == 1  # clean grid afterwards: no reading-order call


def test_rtl_classical_sort():
    out = panel_detector.sort_panels(list(GRID), 900, 600, "rtl")
    assert [p["bbox"][:2] for p in out] == [[300, 0], [0, 0], [300, 300], [0, 300]]


def test_from_env_requires_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert llm_assist.LLMClient.from_env() is None
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("OPENROUTER_MODEL", "some/model")
    assert llm_assist.LLMClient.from_env().model == "some/model"


def test_default_chain_is_free_first(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    c = llm_assist.LLMClient.from_env()
    assert c.model.endswith(":free") and list(c.fallbacks) == ["qwen/qwen3.7-flash"]
    c = llm_assist.LLMClient.from_env(model="a/x, b/y")
    assert (c.model, list(c.fallbacks)) == ("a/x", ["b/y"])


def test_chain_sent_to_openrouter_and_unusable_answer_falls_back():
    sent = []
    replies = [
        {"choices": [{"message": {"content": None}, "finish_reason": "length"}], "model": "free/m:free"},
        {"choices": [{"message": {"content": '{"ok": 1}'}}], "model": "cheap/m", "usage": {"cost": 0.0002}},
    ]

    def transport(payload):
        sent.append(payload)
        return replies.pop(0)

    c = llm_assist.LLMClient(api_key="k", model="free/m:free", fallbacks=("cheap/m",), transport=transport)
    assert c.ask_json("q") == {"ok": 1}
    assert sent[0]["models"] == ["free/m:free", "cheap/m"]   # server-side fallback for 429s
    assert sent[1]["model"] == "cheap/m" and "models" not in sent[1]
    assert c.answered_by == {"free/m:free": 1, "cheap/m": 1}
    assert "answered by" in c.summary()


def test_http_error_is_not_retried_client_side():
    calls = []

    def transport(payload):
        calls.append(payload)
        raise llm_assist.LLMError("OpenRouter HTTP 429: busy", http=True)

    c = llm_assist.LLMClient(api_key="k", model="a", fallbacks=("b",), transport=transport)
    with pytest.raises(llm_assist.LLMError):
        c.ask_json("q")
    assert len(calls) == 1  # OpenRouter already tried every model in "models"


def test_propose_missing_converts_and_filters():
    client, sent = fake_client([{"missing": [
        [0, 0, 500, 333],            # ok -> pixels
        [100, 100, 110, 110],        # too small
        [0, 0, 1000, 1000],          # whole page
        "junk",
        [600, 400, 300, 700],        # corners swapped -> fixed
    ]}])
    boxes = llm_assist.propose_missing(client, PAGE, GRID[:2])
    assert boxes == [[0, 0, 300, 299], [180, 360, 180, 270]]
    assert "0-1000" in sent[0]["messages"][1]["content"][0]["text"]


def test_propose_missing_rejects_bad_reply():
    client, _ = fake_client([{"boxes": []}])
    with pytest.raises(llm_assist.LLMError):
        llm_assist.propose_missing(client, PAGE, [])


def test_snap_box_moves_edges_to_panel_border():
    import cv2
    page = np.full((900, 600, 3), 255, np.uint8)
    cv2.rectangle(page, (100, 200), (500, 600), (0, 0, 0), 4)
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    x, y, w, h = panel_detector.snap_box(gray, [110, 215, 380, 370])  # rough, ~10-15px off
    assert abs(x - 100) <= 6 and abs(y - 200) <= 6 and abs(x + w - 500) <= 6 and abs(y + h - 600) <= 6


def test_verify_adds_proposed_panels_when_model_reports_missing():
    import cv2
    page = np.full((900, 600, 3), 255, np.uint8)
    for x0, y0, x1, y1 in ((20, 20, 580, 300), (20, 320, 580, 600), (20, 620, 580, 880)):
        cv2.rectangle(page, (x0, y0), (x1, y1), (0, 0, 0), 4)
    found = [panel(20, 20, 560, 280)]
    client, sent = fake_client([
        {"panels": [1], "missing": 2},
        {"missing": [[40, 360, 960, 660], [40, 690, 960, 970]]},   # rough 0-1000 boxes
    ])
    out = panel_detector._llm_verify(client, page, found, {"region": found}, _args())
    assert len(out) == 3 and [p["method"] for p in out] == ["contour", "llm", "llm"]
    assert abs(out[1]["bbox"][1] - 320) <= 6 and abs(out[2]["bbox"][1] + out[2]["bbox"][3] - 880) <= 6


def test_classify_page_validates_type():
    client, sent = fake_client([{"page_type": "Ad", "reason": "mail-order page"}, {"page_type": "poster"}])
    assert llm_assist.classify_page(client, PAGE) == ("ad", "mail-order page")
    assert sent[0]["max_tokens"] >= 150
    with pytest.raises(llm_assist.LLMError):
        llm_assist.classify_page(client, PAGE)
