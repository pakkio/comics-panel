"""Optional LLM helpers for the comic panel detector (via OpenRouter).

The classical OpenCV pipeline always does the actual box detection. A cheap
vision model is only used to make *decisions* the heuristics are bad at:

* ``suggest_params``   - pick edge method / thresholds from a page thumbnail
* ``choose_candidate`` - arbitrate between contour / watershed / grid results
* ``order_panels``     - fix reading order on irregular (or right-to-left) pages
* ``describe_panel``   - OCR the lettering and caption a cropped panel

Every call downsizes images, asks for strict JSON, validates the answer and is
cached on disk by request hash, so re-running a page costs nothing. Any API or
parsing failure raises ``LLMError``; callers fall back to the classical result.

Only the standard library is used for HTTP, so no extra dependency is needed.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger("comic_panel_detector.llm")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
# Free vision model first, cheap paid model as fallback when the free one is rate-limited,
# unavailable or gives an unusable answer. Override with --llm-model / OPENROUTER_MODEL
# (comma-separated list: first is primary, the rest are fallbacks in order).
DEFAULT_MODELS = ("nvidia/nemotron-3.5-super-vl:free", "qwen/qwen3.7-flash")
DEFAULT_MODEL = DEFAULT_MODELS[0]


def parse_model_list(spec: Optional[str]) -> List[str]:
    return [m.strip() for m in (spec or "").split(",") if m.strip()]

EDGE_METHODS = ("white", "black", "dual", "canny")
READING_DIRECTIONS = ("ltr", "rtl")


class LLMError(RuntimeError):
    """Raised when the model call fails or returns an unusable answer."""

    def __init__(self, message: str, http: bool = False):
        super().__init__(message)
        self.http = http  # request failed at the API level (already retried across "models")


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #
Transport = Callable[[Dict[str, Any]], Dict[str, Any]]


@dataclass
class LLMClient:
    api_key: str
    model: str = DEFAULT_MODEL
    fallbacks: Sequence[str] = ()
    max_side: int = 1024
    cache_dir: Optional[Path] = None
    timeout: float = 90.0
    # Cap on "thinking" tokens for reasoning models, added on top of each call's answer budget.
    # A token cap is honoured more reliably than an effort level (qwen ignores effort).
    reasoning_budget: int = 1024
    transport: Optional[Transport] = None  # injectable for tests
    calls: int = field(default=0, init=False)
    cache_hits: int = field(default=0, init=False)
    total_cost: float = field(default=0.0, init=False)
    answered_by: Dict[str, int] = field(default_factory=dict, init=False)

    @classmethod
    def from_env(
        cls,
        model: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        max_side: int = 1024,
    ) -> Optional["LLMClient"]:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            return None
        chain = parse_model_list(model) or parse_model_list(os.environ.get("OPENROUTER_MODEL"))             or list(DEFAULT_MODELS)
        return cls(
            api_key=key,
            model=chain[0],
            fallbacks=tuple(chain[1:]),
            cache_dir=cache_dir,
            max_side=max_side,
        )

    # -- public ------------------------------------------------------------- #
    def ask_json(
        self,
        prompt: str,
        images: Sequence[np.ndarray] = (),
        *,
        max_tokens: int = 600,
        max_side: Optional[int] = None,
    ) -> Any:
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img in images:
            content.append({
                "type": "image_url",
                "image_url": {"url": encode_image(img, max_side or self.max_side)},
            })
        chain = [self.model, *self.fallbacks]
        payload = {
            "model": chain[0],
            "messages": [
                {
                    "role": "system",
                    "content": "You analyse comic book pages. Reply with a single JSON object only, no prose.",
                },
                {"role": "user", "content": content},
            ],
            "temperature": 0,
            "max_tokens": max_tokens + self.reasoning_budget,
            "response_format": {"type": "json_object"},
            # Keep reasoning models brief; ignored by models that do not reason.
            "reasoning": {"max_tokens": self.reasoning_budget, "exclude": True},
        }

        if len(chain) > 1:
            payload["models"] = chain  # OpenRouter retries these in order on rate limits / outages

        cache_path = self._cache_path(payload)
        if cache_path and cache_path.exists():
            try:
                self.cache_hits += 1
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass  # corrupt cache entry: just call again

        # OpenRouter handles HTTP-level failures via "models"; an answer that arrives but is
        # unusable (empty, not JSON) is retried here with the next model in the chain.
        data = None
        for start in range(len(chain)):
            attempt = dict(payload, model=chain[start])
            if len(chain) - start > 1:
                attempt["models"] = chain[start:]
            else:
                attempt.pop("models", None)
            try:
                data = self._answer(attempt)
                break
            except LLMError as exc:
                if exc.http or start == len(chain) - 1:
                    raise
                logger.info("LLM answer from %s unusable (%s); trying %s", chain[start], exc, chain[start + 1])

        if cache_path:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(data), encoding="utf-8")
            except OSError as exc:
                logger.debug("Could not write LLM cache: %s", exc)
        return data

    def summary(self) -> str:
        cost = f", ~${self.total_cost:.5f}" if self.total_cost else ", $0"
        by = ", ".join(f"{m} x{n}" for m, n in self.answered_by.items())
        return (f"LLM: {self.calls} call(s), {self.cache_hits} cache hit(s){cost}"
                + (f" [answered by {by}]" if by else f" [{self.model}]"))

    def _answer(self, payload: Dict[str, Any]) -> Any:
        response = self._post(payload)
        self.calls += 1
        usage = response.get("usage") or {}
        try:
            self.total_cost += float(usage.get("cost") or 0)
        except (TypeError, ValueError):
            pass
        used = str(response.get("model") or payload["model"])
        self.answered_by[used] = self.answered_by.get(used, 0) + 1

        try:
            choice = response["choices"][0]
            text = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected response shape: {str(response)[:300]}") from exc
        if not text and choice.get("finish_reason") == "length":
            raise LLMError("Model ran out of tokens before answering (reasoning too long)")
        return parse_json_reply(text)

    # -- internals ---------------------------------------------------------- #
    def _cache_path(self, payload: Dict[str, Any]) -> Optional[Path]:
        if not self.cache_dir:
            return None
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return Path(self.cache_dir) / f"{digest}.json"

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.transport is not None:
            return self.transport(payload)
        req = urllib.request.Request(
            OPENROUTER_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "X-Title": "comic-panel-detector",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:300]
            raise LLMError(f"OpenRouter HTTP {exc.code}: {body}", http=True) from exc
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise LLMError(f"OpenRouter request failed: {exc}", http=True) from exc


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def encode_image(img: np.ndarray, max_side: int) -> str:
    h, w = img.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    if scale < 1.0:
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise LLMError("Could not encode image for the LLM")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def parse_json_reply(text: Any) -> Any:
    if isinstance(text, (dict, list)):
        return text
    if not isinstance(text, str):
        raise LLMError("Empty reply from model")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(cleaned)
    except ValueError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except ValueError:
                pass
    raise LLMError(f"Model did not return JSON: {text[:200]!r}")


BOX_COLORS = [(0, 0, 255), (255, 0, 0), (0, 160, 0), (0, 140, 255), (200, 0, 200), (0, 200, 200)]


def render_numbered(
    img: np.ndarray,
    panels: Sequence[Dict[str, Any]],
    color=(0, 0, 255),
    labels: Optional[Sequence[int]] = None,
    multicolor: bool = False,
) -> np.ndarray:
    """Draw thick boxes with large labels so they stay legible after downscaling."""
    out = img.copy()
    h, w = out.shape[:2]
    thick = max(3, int(min(h, w) * 0.006))
    font = max(0.8, min(h, w) / 500.0)
    for i, p in enumerate(panels, 1):
        x, y, bw, bh = p["bbox"]
        label = str(labels[i - 1] if labels else i)
        if multicolor:
            color = BOX_COLORS[int(label) % len(BOX_COLORS)]
        cv2.rectangle(out, (x, y), (x + bw, y + bh), color, thick)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
        cx, cy = x + bw // 2 - tw // 2, y + bh // 2 + th // 2
        cv2.rectangle(out, (cx - 6, cy - th - 6), (cx + tw + 6, cy + 6), (255, 255, 255), -1)
        cv2.putText(out, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, font, color, thick, cv2.LINE_AA)
    return out


def _iou(a: Sequence[int], b: Sequence[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _coverage(panels: Sequence[Dict[str, Any]], img_shape) -> float:
    h, w = img_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for p in panels:
        x, y, bw, bh = p["bbox"]
        mask[y:y + bh, x:x + bw] = 1
    return float(mask.mean()) if mask.size else 0.0


# --------------------------------------------------------------------------- #
# Confidence checks (no LLM call): decide whether a page is worth asking about
# --------------------------------------------------------------------------- #
def detection_doubts(
    panels: Sequence[Dict[str, Any]],
    candidates: Dict[str, List[Dict[str, Any]]],
    img_shape,
) -> List[str]:
    reasons: List[str] = []
    n = len(panels)
    if n == 0:
        reasons.append("no panels found")
    elif n == 1:
        reasons.append("only one panel found")
    elif n > 30:  # dense pages (e.g. classic Topolino) legitimately have 20+
        reasons.append(f"unusually many panels ({n})")

    if n:
        cov = _coverage(panels, img_shape)
        if cov < 0.5:
            reasons.append(f"panels cover only {cov:.0%} of the page")

    non_empty = {k: v for k, v in candidates.items() if v}
    if len(non_empty) >= 2:
        names = sorted(non_empty)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if not _sets_agree(non_empty[a], non_empty[b]):
                    reasons.append(f"methods disagree ({a}: {len(non_empty[a])}, {b}: {len(non_empty[b])})")
    return reasons


def _sets_agree(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]], iou_thr: float = 0.6) -> bool:
    if len(a) != len(b):
        return False
    return all(any(_iou(p["bbox"], q["bbox"]) >= iou_thr for q in b) for p in a)


def order_doubts(panels: Sequence[Dict[str, Any]], reading_direction: str = "ltr") -> List[str]:
    """Flag layouts where a simple row-by-row sort is likely to be wrong."""
    reasons: List[str] = []
    if reading_direction == "rtl" and len(panels) > 1:
        reasons.append("right-to-left reading order")
    for i, p in enumerate(panels):
        for q in panels[i + 1:]:
            _, py, _, ph = p["bbox"]
            _, qy, _, qh = q["bbox"]
            overlap = min(py + ph, qy + qh) - max(py, qy)
            if overlap <= 0:
                continue
            ratio = overlap / float(min(ph, qh))
            if 0.1 < ratio < 0.7:
                reasons.append("staggered / irregular rows")
                return reasons
    return reasons


# --------------------------------------------------------------------------- #
# LLM decisions
# --------------------------------------------------------------------------- #
PARAM_SCHEMA = (
    '{"edge_method": "white|black|dual|canny", "black_threshold": 0-255, '
    '"white_threshold": 0-255, "min_area_ratio": 0.001-0.5, "max_area_ratio": 0.1-1.0, '
    '"reading_direction": "ltr|rtl", "reason": "short"}'
)


def suggest_params(client: LLMClient, img: np.ndarray) -> Dict[str, Any]:
    prompt = (
        "This is a scanned comic page. A classical OpenCV detector will find the panels. "
        "Choose settings for it:\n"
        "- edge_method: 'black' if panels have dark borders on light paper, 'white' if panels are "
        "separated by white gutters without strong borders, 'dual' for both (default), 'canny' if "
        "borders are faint, coloured or uneven.\n"
        "- black_threshold: grey level below which pixels count as border ink (default 60; raise for "
        "grey/faded borders).\n"
        "- white_threshold: grey level above which pixels count as gutter (default 200; lower for "
        "yellowed paper).\n"
        "- min_area_ratio: smallest panel as fraction of the page (default 0.01).\n"
        "- max_area_ratio: largest panel as fraction of the page (default 0.5; use ~0.95 for a splash page).\n"
        "- reading_direction: 'rtl' for manga, otherwise 'ltr'.\n"
        f"Reply as JSON: {PARAM_SCHEMA}"
    )
    data = client.ask_json(prompt, [img], max_side=768, max_tokens=300)
    if not isinstance(data, dict):
        raise LLMError("Parameter suggestion was not an object")
    return validate_params(data)


def validate_params(data: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if data.get("edge_method") in EDGE_METHODS:
        out["edge_method"] = data["edge_method"]
    if data.get("reading_direction") in READING_DIRECTIONS:
        out["reading_direction"] = data["reading_direction"]
    for key, lo, hi, cast in (
        ("black_threshold", 0, 255, int),
        ("white_threshold", 0, 255, int),
        ("min_area_ratio", 0.001, 0.5, float),
        ("max_area_ratio", 0.1, 1.0, float),
    ):
        try:
            val = cast(data[key])
        except (KeyError, TypeError, ValueError):
            continue
        if lo <= val <= hi:
            out[key] = val
    if "min_area_ratio" in out and "max_area_ratio" in out and out["min_area_ratio"] >= out["max_area_ratio"]:
        out.pop("min_area_ratio")
        out.pop("max_area_ratio")
    if isinstance(data.get("reason"), str):
        out["reason"] = data["reason"][:200]
    return out


MAX_REVIEW_BOXES = 30


def candidate_pool(
    sets: Sequence[Sequence[Dict[str, Any]]], dup_iou: float = 0.85, limit: int = MAX_REVIEW_BOXES
) -> List[Dict[str, Any]]:
    """Union of every detector's boxes, near-duplicates removed (first occurrence wins)."""
    pool: List[Dict[str, Any]] = []
    for s in sets:
        for p in s:
            if not any(_iou(p["bbox"], q["bbox"]) >= dup_iou for q in pool):
                pool.append(p)
    if len(pool) > limit:  # keep the largest; tiny fragments are the least likely panels
        pool = sorted(pool, key=lambda p: p["bbox"][2] * p["bbox"][3], reverse=True)[:limit]
    return pool


def overlap_layers(boxes: Sequence[Dict[str, Any]], min_iou: float = 0.02) -> List[List[int]]:
    """Greedily split box indices into layers whose boxes do not overlap each other,
    so each rendered image stays readable. Nested boxes go to different layers too."""
    def clash(a, b):
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        iw = min(ax + aw, bx + bw) - max(ax, bx)
        ih = min(ay + ah, by + bh) - max(ay, by)
        return iw > 0 and ih > 0 and (iw * ih) / float(min(aw * ah, bw * bh)) > min_iou

    layers: List[List[int]] = []
    order = sorted(range(len(boxes)), key=lambda i: -boxes[i]["bbox"][2] * boxes[i]["bbox"][3])
    for i in order:
        for layer in layers:
            if not any(clash(boxes[i]["bbox"], boxes[j]["bbox"]) for j in layer):
                layer.append(i)
                break
        else:
            layers.append([i])
    return [sorted(layer) for layer in layers]


def review_boxes(
    client: LLMClient,
    img: np.ndarray,
    boxes: Sequence[Dict[str, Any]],
) -> Tuple[List[int], Optional[int]]:
    """Ask which candidate boxes each outline exactly one real panel.
    Returns (0-based indices to keep, number of panels the model says have no box or None)."""
    n = len(boxes)
    if n == 0:
        return [], None
    layers = overlap_layers(boxes)
    images = [
        render_numbered(img, [boxes[i] for i in layer], labels=[i + 1 for i in layer], multicolor=True)
        for layer in layers
    ]
    prompt = (
        f"The {len(images)} image(s) show the SAME comic page. An automatic detector proposed "
        f"{n} candidate panel boxes, numbered 1..{n} and spread over the images so labels stay "
        "readable. Many candidates are wrong: fragments of a panel, boxes spanning two panels, "
        "boxes around a speech balloon, a gutter or the page margin.\n"
        "Judge each box against the artwork. Keep a box if it covers most of exactly one real "
        "panel (a framed or borderless picture area); slightly loose or clipped edges are fine. "
        "Reject a box that covers large parts of two or more panels, or only a small strip of one. "
        "If several boxes cover the same panel, keep only the best one. A small panel inset on top "
        "of a bigger one counts as its own panel. Also count real panels that no box covers.\n"
        'Reply as JSON: {"panels": [numbers of the boxes to keep], "missing": number of real '
        'panels with no good box, "reason": "short"}'
    )
    data = client.ask_json(prompt, images, max_side=1024, max_tokens=400)
    keep = data.get("panels") if isinstance(data, dict) else None
    if not isinstance(keep, list):
        raise LLMError(f"Bad box review reply: {data!r}")
    try:
        keep = sorted({int(i) for i in keep})  # type: ignore[union-attr]
    except (TypeError, ValueError) as exc:
        raise LLMError(f"Bad box review reply: {data!r}") from exc
    if not keep or keep[0] < 1 or keep[-1] > n:
        raise LLMError(f"Box review kept nothing or out-of-range numbers: {keep}")
    missing = data.get("missing")
    logger.info(
        "LLM kept %d of %d boxes%s: %s", len(keep), n,
        f", says {missing} panel(s) have no box" if isinstance(missing, int) and missing > 0 else "",
        str(data.get("reason", ""))[:160],
    )
    return [i - 1 for i in keep], (missing if isinstance(missing, int) and missing >= 0 else None)


def _with_ruler(img: np.ndarray) -> np.ndarray:
    """Tick marks every 100 units (0-1000 scale) on all four edges, to help models give coordinates."""
    out = img.copy()
    h, w = out.shape[:2]
    t = max(2, int(min(h, w) * 0.004))
    L = max(8, int(min(h, w) * 0.02))
    font = max(0.5, min(h, w) / 900.0)
    for k in range(0, 11):
        x, y = int(k * (w - 1) / 10), int(k * (h - 1) / 10)
        for p1, p2 in (((x, 0), (x, L)), ((x, h - 1), (x, h - 1 - L)), ((0, y), (L, y)), ((w - 1, y), (w - 1 - L, y))):
            cv2.line(out, p1, p2, (255, 0, 255), t)
        if 0 < k < 10:
            cv2.putText(out, str(k * 100), (x + 3, L + int(22 * font)), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 0, 255), t)
            cv2.putText(out, str(k * 100), (L + 3, y + int(8 * font)), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 0, 255), t)
    return out


def propose_missing(
    client: LLMClient,
    img: np.ndarray,
    panels: Sequence[Dict[str, Any]],
    max_new: int = 12,
) -> List[List[int]]:
    """Ask the model for rough boxes around panels that no detected box covers.
    Returns [x, y, w, h] pixel boxes (rough; the caller should snap them to real borders)."""
    h, w = img.shape[:2]
    shown = _with_ruler(render_numbered(img, panels) if panels else img)
    found = f"{len(panels)} panels already have red numbered boxes. " if panels else "No panels were detected yet. "
    prompt = (
        "This is a comic page. " + found +
        "Find every panel that has NO red box and give its outline as [x0, y0, x1, y1] in 0-1000 "
        "coordinates of this image (0,0 = top-left corner, 1000,1000 = bottom-right; magenta ticks "
        "on the edges mark every 100). A panel is a framed or borderless picture area; do not box "
        "speech balloons, captions, page numbers or the whole page. Do not repeat panels that "
        "already have a box.\n"
        'Reply as JSON: {"missing": [[x0, y0, x1, y1], ...]}  (use [] if every panel has a box)'
    )
    data = client.ask_json(prompt, [shown], max_tokens=500)
    raw = data.get("missing") if isinstance(data, dict) else None
    if not isinstance(raw, list):
        raise LLMError(f"Bad proposal reply: {data!r}")
    boxes = []
    for b in raw[:max_new]:
        try:
            x0, y0, x1, y1 = (float(v) for v in b)
        except (TypeError, ValueError):
            continue
        x0, x1 = sorted((min(max(x0, 0), 1000), min(max(x1, 0), 1000)))
        y0, y1 = sorted((min(max(y0, 0), 1000), min(max(y1, 0), 1000)))
        if x1 - x0 < 30 or y1 - y0 < 30 or (x1 - x0) * (y1 - y0) > 950_000:
            continue  # too small to be a panel, or the whole page
        boxes.append([int(x0 * w / 1000), int(y0 * h / 1000),
                      int((x1 - x0) * w / 1000), int((y1 - y0) * h / 1000)])
    logger.info("LLM proposed %d box(es) for missing panels", len(boxes))
    return boxes


def order_panels(
    client: LLMClient,
    img: np.ndarray,
    panels: List[Dict[str, Any]],
    reading_direction: str = "ltr",
) -> List[Dict[str, Any]]:
    n = len(panels)
    if n < 2:
        return list(panels)
    direction = (
        "right-to-left (manga): start top-right, read each tier right to left"
        if reading_direction == "rtl"
        else "left-to-right (western): start top-left, read each tier left to right"
    )
    prompt = (
        f"This comic page has {n} panels marked with red boxes and numbers 1..{n}. "
        f"The reading direction is {direction}. Follow the page's actual layout (tiers, "
        "columns, panels spanning several rows, balloon flow), not just the numbers.\n"
        f'Reply as JSON: {{"order": [the {n} box numbers in reading order]}}'
    )
    data = client.ask_json(prompt, [render_numbered(img, panels)], max_tokens=200)
    order = data.get("order") if isinstance(data, dict) else None
    if not isinstance(order, list):
        raise LLMError(f"Bad order reply: {data!r}")
    try:
        order = [int(i) for i in order]  # type: ignore[union-attr]
    except (TypeError, ValueError) as exc:
        raise LLMError(f"Bad order reply: {data!r}") from exc
    if sorted(order) != list(range(1, n + 1)):
        raise LLMError(f"Order is not a permutation of 1..{n}: {order}")
    return [panels[i - 1] for i in order]


PAGE_TYPES = ("comic", "cover", "ad", "text", "illustration", "other")


def classify_page(client: LLMClient, img: np.ndarray) -> Tuple[str, str]:
    """Is this a page of panels at all? Returns (page_type, reason); page_type in PAGE_TYPES."""
    prompt = (
        "Classify this page from a digitised comic book.\n"
        "- comic: story page made of panels, including splash pages and pages with a single big "
        "panel that continue the story\n"
        "- cover: front or back cover (title logo, price, barcode, issue number)\n"
        "- ad: advertisement, mail-order or classified-ads page, even if drawn like a comic\n"
        "- text: mostly prose, letters page, editorial, text story (a small illustration is fine)\n"
        "- illustration: single pin-up, poster, title art or chapter opener with no panel sequence\n"
        "- other: puzzle, maze, credits, table of contents, blank or anything else\n"
        'Reply as JSON: {"page_type": one of ' + str(list(PAGE_TYPES)) + ', "reason": "short"}'
    )
    data = client.ask_json(prompt, [img], max_side=512, max_tokens=150)
    ptype = str(data.get("page_type", "")).strip().lower() if isinstance(data, dict) else ""
    if ptype not in PAGE_TYPES:
        raise LLMError(f"Unknown page type: {data!r}")
    return ptype, str(data.get("reason", ""))[:200]


def describe_panel(client: LLMClient, crop: np.ndarray) -> Dict[str, Any]:
    prompt = (
        "This is one comic panel. Transcribe all lettering (speech balloons, captions, sound "
        "effects) in reading order, and describe the scene in one sentence suitable as alt text.\n"
        'Reply as JSON: {"text": [{"kind": "speech|caption|sfx", "content": "..."}], '
        '"description": "..."}'
    )
    data = client.ask_json(prompt, [crop], max_side=768, max_tokens=500)
    if not isinstance(data, dict):
        raise LLMError("Panel description was not an object")
    text = data.get("text") if isinstance(data.get("text"), list) else []
    clean = [
        {"kind": str(t.get("kind", "speech")), "content": str(t.get("content", ""))}
        for t in text
        if isinstance(t, dict) and t.get("content")
    ]
    return {"text": clean, "description": str(data.get("description", ""))}
