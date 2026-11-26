#!/usr/bin/env python3
"""Score detected panels against ground truth.

    python score_panels.py data/hard_page_truth.json output/hard_page_panels.json

A prediction matches a truth panel when IoU >= 0.5 (each truth panel matched once).
Reports panels found, false boxes, and the share of matched panel pairs in correct
reading order.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Sequence


def iou(a: Sequence[int], b: Sequence[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def score(truth: List[Dict[str, Any]], pred: List[Dict[str, Any]], min_iou: float = 0.5) -> Dict[str, Any]:
    used: set = set()
    matched: List[Any] = []  # truth index per predicted panel, or None
    for p in pred:
        best, bi = 0.0, None
        for i, t in enumerate(truth):
            if i not in used:
                v = iou(p["bbox"], t["bbox"])
                if v > best:
                    best, bi = v, i
        if best >= min_iou:
            used.add(bi)
            matched.append(bi)
        else:
            matched.append(None)
    hits = [m for m in matched if m is not None]
    pairs = [(a, b) for i, a in enumerate(hits) for b in hits[i + 1:]]
    return {
        "found": len(hits),
        "total": len(truth),
        "false_positives": len(matched) - len(hits),
        "order": sum(a < b for a, b in pairs) / len(pairs) if pairs else 1.0,
        "sequence": " ".join(str(m + 1) if m is not None else "x" for m in matched),
        "missed": [truth[i].get("name", str(i + 1)) for i in range(len(truth)) if i not in used],
    }


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as f:
        truth = json.load(f)
    with open(sys.argv[2], encoding="utf-8") as f:
        pred = json.load(f)
    label = sys.argv[3] if len(sys.argv) > 3 else sys.argv[2]
    s = score(truth, pred)
    print(f"[{label}] found {s['found']}/{s['total']}  false-pos {s['false_positives']}  "
          f"pair-order {s['order']:.0%}  sequence: {s['sequence']}")
    if s["missed"]:
        print(f"    missed: {', '.join(s['missed'])}")


if __name__ == "__main__":
    main()
