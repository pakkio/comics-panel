"""Generate a deliberately hard synthetic comic page + ground truth (boxes in reading order)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)

W, H = 1200, 1800
# Yellowed, noisy paper (hurts the fixed white threshold of 200)
page = np.full((H, W, 3), (178, 214, 226), np.uint8)  # BGR yellowish
page = np.clip(page.astype(np.int16) + rng.normal(0, 9, page.shape), 0, 255).astype(np.uint8)

FONT = cv2.FONT_HERSHEY_SIMPLEX
gt = []  # (name, polygon) in reading order


def art(mask_poly, base, seed):
    """Fill a polygon with gradient 'art', blobs and lines so panels have inner contours."""
    r = np.random.default_rng(seed)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.array(mask_poly, np.int32)], 255)
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    layer = np.zeros_like(page)
    grad = np.linspace(0, 1, y1 - y0 + 1)[:, None, None]
    layer[y0:y1 + 1, x0:x1 + 1] = (np.array(base) * (0.65 + 0.35 * grad)).astype(np.uint8)
    for _ in range(6):  # blobs / "characters"
        c = (int(r.integers(x0, x1)), int(r.integers(y0, y1)))
        rad = int(r.integers(20, max(25, (x1 - x0) // 5)))
        cv2.circle(layer, c, rad, tuple(int(v) for v in r.integers(20, 235, 3)), -1)
        cv2.circle(layer, c, rad, (15, 15, 15), 3)
    for _ in range(5):  # hatching / speed lines
        p1 = (int(r.integers(x0, x1)), int(r.integers(y0, y1)))
        p2 = (int(r.integers(x0, x1)), int(r.integers(y0, y1)))
        cv2.line(layer, p1, p2, (25, 25, 25), 2)
    page[m > 0] = layer[m > 0]


def border(poly, color=(10, 10, 10), t=5):
    cv2.polylines(page, [np.array(poly, np.int32)], True, color, t, cv2.LINE_AA)


def balloon(center, axes, text):
    cv2.ellipse(page, center, axes, 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(page, center, axes, 0, 0, 360, (0, 0, 0), 3)
    lines = text.split("|")
    for i, ln in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(ln, FONT, 0.75, 2)
        y = center[1] - (len(lines) - 1) * 16 + i * 32 + th // 2
        cv2.putText(page, ln, (center[0] - tw // 2, y), FONT, 0.75, (0, 0, 0), 2, cv2.LINE_AA)


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


# 1. Wide establishing panel with FAINT grey border (black threshold 60 misses it)
p1 = rect(40, 40, 1160, 470)
art(p1, (200, 160, 120), 1)
border(p1, color=(140, 140, 140), t=3)
balloon((330, 130), (230, 60), "THE CITY NEVER|SLEEPS...")
gt.append(("1 faint-border wide", p1))

# 2. Inset panel overlapping the bottom-right of panel 1 (white frame, sits on top)
p2 = rect(840, 330, 1120, 560)
art(p2, (90, 90, 200), 2)
border(p2, color=(255, 255, 255), t=10)
border(p2, t=3)
balloon((980, 430), (120, 50), "...NOR DO I.")
gt.append(("2 inset overlapping", p2))

# 3-6. Staggered middle: two columns whose tiers are offset (row sorting gets confused)
p3 = rect(40, 600, 580, 1000)
p4 = rect(620, 600, 1160, 860)
p5 = rect(40, 1040, 580, 1330)
p6 = rect(620, 900, 1160, 1330)
for i, (p, c) in enumerate([(p3, (60, 170, 90)), (p4, (170, 90, 160)), (p5, (40, 120, 200)), (p6, (150, 150, 60))]):
    art(p, c, 3 + i)
    border(p)
balloon((300, 690), (200, 60), "WHO'S THERE?")
balloon((890, 680), (190, 55), "JUST THE WIND.")
balloon((300, 1120), (200, 55), "I DON'T BUY IT.")
balloon((890, 990), (200, 60), "THEN COME|SEE FOR YOURSELF.")
gt.extend([("3 stagger L-top", p3), ("4 stagger R-top", p4), ("5 stagger L-bottom", p5), ("6 stagger R-bottom", p6)])

# Balloon crossing the gutter between 5 and 6 (bridges the gutter)
balloon((600, 1250), (150, 50), "WAIT!")

# 7-8. Diagonal gutter at the bottom (bounding boxes overlap heavily)
p7 = [(40, 1380), (760, 1380), (480, 1760), (40, 1760)]
p8 = [(800, 1380), (1160, 1380), (1160, 1760), (520, 1760)]
art(p7, (30, 30, 30), 9)        # very dark panel: merges with black-ink mask
border(p7)
art(p8, (220, 220, 230), 10)    # very light, borderless panel: merges with paper/white mask
balloon((260, 1460), (170, 55), "BOOM!")
balloon((930, 1650), (180, 55), "...IT WAS|THE CAT.")
gt.extend([("7 diagonal dark", p7), ("8 diagonal borderless light", p8)])

cv2.imwrite(str(out_dir / "hard_page.jpg"), page, [cv2.IMWRITE_JPEG_QUALITY, 90])
boxes = []
for name, poly in gt:
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    boxes.append({"name": name, "bbox": [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]})
(out_dir / "hard_page_truth.json").write_text(json.dumps(boxes, indent=2))
print(f"wrote {out_dir / 'hard_page.jpg'} with {len(boxes)} ground-truth panels")
