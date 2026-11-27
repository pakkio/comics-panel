#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Any, Optional

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('comic_panel_detector')

def detect_panels_improved(
        image_path: Path,
        out_dir: Path,
        *,
        min_panel_area_ratio: float = 0.01,
        max_panel_area_ratio: float = 0.5,
        edge_method: str = "dual",
        black_threshold: int = 60,
        white_threshold: int = 200,
        line_thickness_ratio: float = 0.005,
        morph_iterations: int = 2,
        min_aspect_ratio: float = 0.3,
        max_aspect_ratio: float = 3.0,
        enable_contour_method: bool = True,
        enable_watershed_method: bool = True,
        enable_grid_fallback: bool = False,
        enable_region_method: bool = True,
        debug: bool = False,
        debug_viz: bool = False,
        reading_direction: str = "ltr",
        run_all_methods: bool = False,
        candidates_out: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, np.ndarray]]:
    debug_images = {}
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Impossibile caricare l'immagine: {image_path}")

    debug_images["original"] = img_bgr.copy()
    h, w = img_bgr.shape[:2]
    logger.info(f"Dimensioni immagine: {w}x{h} pixel")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    debug_images["gray"] = gray.copy()

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    debug_images["enhanced"] = enhanced.copy()

    all_panels = []
    min_area = min_panel_area_ratio * w * h
    max_area = max_panel_area_ratio * w * h
    img_h, img_w = h, w

    if enable_region_method:
        logger.info("Metodo 0: Regioni (colore della carta + bordi annidati)...")
        region_panels, region_debug = detect_panels_by_regions(
            img_bgr, enhanced,
            min_area_ratio=min_panel_area_ratio,
            max_area_ratio=max_panel_area_ratio,
            black_threshold=black_threshold,
        )
        debug_images.update(region_debug)
        all_panels.extend(region_panels)
        if candidates_out is not None:
            candidates_out["region"] = list(region_panels)
        logger.info(f"Rilevati {len(region_panels)} pannelli tramite regioni")

    if enable_contour_method:
        logger.info("Metodo 1: Rilevamento basato sui bordi...")

        if edge_method in ["black", "dual"]:
            _, black_mask = cv2.threshold(enhanced, black_threshold, 255, cv2.THRESH_BINARY_INV)
            debug_images["black_mask"] = black_mask.copy()

            kernel_size = max(1, int(min(w, h) * line_thickness_ratio))
            if kernel_size % 2 == 0:
                kernel_size += 1
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
            black_lines = cv2.morphologyEx(black_mask, cv2.MORPH_CLOSE, kernel, iterations=morph_iterations)
            debug_images["black_lines"] = black_lines.copy()

        if edge_method in ["white", "dual"]:
            _, white_mask = cv2.threshold(enhanced, white_threshold, 255, cv2.THRESH_BINARY)
            debug_images["white_mask"] = white_mask.copy()

            kernel_size = max(1, int(min(w, h) * line_thickness_ratio))
            if kernel_size % 2 == 0:
                kernel_size += 1
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
            white_lines = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel, iterations=morph_iterations)
            debug_images["white_lines"] = white_lines.copy()

        if edge_method == "canny":
            # Definisci kernel_size anche per Canny
            kernel_size = max(1, int(min(w, h) * line_thickness_ratio))
            if kernel_size % 2 == 0:
                kernel_size += 1

            edges = cv2.Canny(enhanced, 30, 100)
            debug_images["canny_edges"] = edges.copy()

            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
            edge_lines = cv2.dilate(edges, kernel, iterations=morph_iterations)
            debug_images["edge_lines"] = edge_lines.copy()

        if edge_method == "black":
            line_mask = black_lines
        elif edge_method == "white":
            line_mask = white_lines
        elif edge_method == "dual":
            line_mask = cv2.bitwise_or(black_lines, white_lines)
            debug_images["combined_lines"] = line_mask.copy()
        else:  # canny
            line_mask = edge_lines

        contours, hierarchy = cv2.findContours(
            line_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        all_contours_img = img_bgr.copy()
        cv2.drawContours(all_contours_img, contours, -1, (0, 255, 0), 2)
        debug_images["all_contours"] = all_contours_img.copy()

        edge_panels = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if min_area <= area <= max_area:
                x, y, bw, bh = cv2.boundingRect(cnt)

                aspect_ratio = bw / bh if bh > 0 else 0
                inverse_aspect = bh / bw if bw > 0 else 0

                if (min_aspect_ratio <= aspect_ratio <= max_aspect_ratio or
                        min_aspect_ratio <= inverse_aspect <= max_aspect_ratio):

                    rect_area = bw * bh
                    area_ratio = area / rect_area if rect_area > 0 else 0

                    if area_ratio > 0.6:
                        edge_panels.append({
                            "bbox": [int(x), int(y), int(bw), int(bh)],
                            "area": int(area),
                            "method": "contour",
                            "area_ratio": float(area_ratio),
                            "aspect_ratio": float(aspect_ratio)
                        })

        all_panels.extend(edge_panels)
        if candidates_out is not None:
            candidates_out["contour"] = list(edge_panels)
        logger.info(f"Rilevati {len(edge_panels)} pannelli tramite contorni")

        contour_panels_img = img_bgr.copy()
        for i, panel in enumerate(edge_panels):
            x, y, w, h = panel["bbox"]
            cv2.rectangle(contour_panels_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                contour_panels_img,
                f"C{i+1}",
                (x + 5, y + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        debug_images["contour_panels"] = contour_panels_img.copy()

    # Fallbacks join the result only when the outline methods failed. With run_all_methods
    # they still run, but only to feed candidates_out (e.g. the LLM box review pool).
    use_watershed = _needs_fallback(all_panels, img_h, img_w)
    if enable_watershed_method and (run_all_methods or use_watershed):
        logger.info("Metodo 2: Applicazione watershed...")

        if 'line_mask' in locals():
            panel_mask = cv2.bitwise_not(line_mask)
        else:
            _, panel_mask = cv2.threshold(enhanced, 127, 255, cv2.THRESH_BINARY)

        debug_images["panel_mask"] = panel_mask.copy()

        dist_transform = cv2.distanceTransform(panel_mask, cv2.DIST_L2, 5)
        debug_images["distance_transform"] = cv2.normalize(dist_transform, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        dist_norm = cv2.normalize(dist_transform, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, markers = cv2.threshold(dist_norm, 100, 255, cv2.THRESH_BINARY)

        num_labels, labels = cv2.connectedComponents(markers)

        labels = labels + 1

        if 'line_mask' in locals():
            labels[line_mask == 255] = 0

        markers = cv2.watershed(img_bgr, labels.astype(np.int32))

        markers_img = np.zeros(img_bgr.shape, dtype=np.uint8)
        for i in range(2, np.max(markers) + 1):
            color = np.random.randint(0, 255, 3, dtype=np.uint8)
            markers_img[markers == i] = color

        debug_images["watershed_markers"] = markers_img.copy()

        watershed_panels = []
        for i in range(2, np.max(markers) + 1):
            mask = np.zeros(markers.shape, dtype=np.uint8)
            mask[markers == i] = 255

            region_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if region_contours:
                cnt = max(region_contours, key=cv2.contourArea)
                area = cv2.contourArea(cnt)

                if min_area <= area <= max_area:
                    x, y, bw, bh = cv2.boundingRect(cnt)

                    aspect_ratio = bw / bh if bh > 0 else 0
                    inverse_aspect = bh / bw if bw > 0 else 0

                    if (min_aspect_ratio <= aspect_ratio <= max_aspect_ratio or
                            min_aspect_ratio <= inverse_aspect <= max_aspect_ratio):

                        rect_area = bw * bh
                        area_ratio = area / rect_area if rect_area > 0 else 0

                        if area_ratio > 0.6:
                            watershed_panels.append({
                                "bbox": [int(x), int(y), int(bw), int(bh)],
                                "area": int(area),
                                "method": "watershed",
                                "marker_id": int(i),
                                "area_ratio": float(area_ratio),
                                "aspect_ratio": float(aspect_ratio)
                            })

        if use_watershed:
            all_panels.extend(watershed_panels)
        if candidates_out is not None:
            candidates_out["watershed"] = list(watershed_panels)
        logger.info(f"Rilevati {len(watershed_panels)} pannelli tramite watershed")

        watershed_panels_img = img_bgr.copy()
        for i, panel in enumerate(watershed_panels):
            x, y, w, h = panel["bbox"]
            cv2.rectangle(watershed_panels_img, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(
                watershed_panels_img,
                f"W{i+1}",
                (x + 5, y + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        debug_images["watershed_panels"] = watershed_panels_img.copy()

    use_grid = _needs_fallback(all_panels, img_h, img_w)
    if enable_grid_fallback and (run_all_methods or use_grid):
        logger.info("Metodo 3: Fallback a rilevamento griglia...")

        grid_panels = detect_panels_by_projection(
            enhanced,
            min_area_ratio=min_panel_area_ratio,
            max_area_ratio=max_panel_area_ratio,
            black_threshold=black_threshold,
            white_threshold=white_threshold
        )

        if use_grid:
            all_panels.extend(grid_panels)
        if candidates_out is not None:
            candidates_out["grid"] = list(grid_panels)
        logger.info(f"Rilevati {len(grid_panels)} pannelli tramite griglia")

        grid_panels_img = img_bgr.copy()
        for i, panel in enumerate(grid_panels):
            x, y, w, h = panel["bbox"]
            cv2.rectangle(grid_panels_img, (x, y), (x + w, y + h), (0, 165, 255), 2)
            cv2.putText(
                grid_panels_img,
                f"G{i+1}",
                (x + 5, y + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
        debug_images["grid_panels"] = grid_panels_img.copy()

    final_panels = remove_overlapping_panels(drop_union_boxes(all_panels))
    final_panels = [p for p in final_panels if not is_text_box(img_bgr, p["bbox"])]
    logger.info(f"Pannelli finali dopo rimozione duplicati: {len(final_panels)}")

    final_panels = sort_panels(final_panels, img_h, img_w, reading_direction)

    final_panels_img = img_bgr.copy()
    for i, panel in enumerate(final_panels):
        x, y, w, h = panel["bbox"]
        method = panel.get("method", "unknown")
        color = (0, 255, 0)  # Default: verde
        if method == "watershed":
            color = (255, 0, 0)  # Blu
        elif method == "grid":
            color = (0, 165, 255)  # Arancione

        cv2.rectangle(final_panels_img, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            final_panels_img,
            str(i + 1),
            (x + 5, y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    debug_images["final_panels"] = final_panels_img.copy()

    if debug_viz:
        for name, img in debug_images.items():
            cv2.namedWindow(f"Debug: {name}", cv2.WINDOW_NORMAL)
            cv2.imshow(f"Debug: {name}", img)

        print("Premi un tasto per continuare...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    if debug:
        for name, img in debug_images.items():
            debug_path = out_dir / f"{image_path.stem}_debug_{name}.jpg"
            cv2.imwrite(str(debug_path), img)
            logger.info(f"Debug image saved: {debug_path}")

    return img_bgr, final_panels, debug_images


def _needs_fallback(panels: List[Dict[str, Any]], img_h: int, img_w: int) -> bool:
    """Run the watershed / grid fallbacks only when the outline methods clearly failed."""
    unique = remove_overlapping_panels(panels)
    if len(unique) >= 4:
        return False
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    for p in unique:
        x, y, bw, bh = p["bbox"]
        mask[y:y + bh, x:x + bw] = 1
    return mask.mean() < 0.5


# --------------------------------------------------------------------------- #
# Region method: panels are the non-paper areas of the page (handles faint or
# missing borders), plus clean rectangles nested in the ink mask (inset panels).
# --------------------------------------------------------------------------- #
SPLASH_MAX_AREA = 0.95


def _split_glued_regions(content: np.ndarray, min_area_ratio: float = 0.15,
                         max_gutter_ratio: float = 0.06) -> np.ndarray:
    """Cut big, ragged content regions along thin gutters that something (a balloon, a sound
    effect, a figure breaking the frame) bridges. A gutter here is a short run of rows (or
    columns) that are >= 85% paper across the region; long runs are white panel interiors."""
    h, w = content.shape
    out = content.copy()
    contours, _ = cv2.findContours(content, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_run = max(3, int(min(h, w) * max_gutter_ratio))
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area_ratio * h * w:
            continue
        hull_area = max(cv2.contourArea(cv2.convexHull(cnt)), 1.0)
        x, y, bw, bh = cv2.boundingRect(cnt)
        if area / hull_area >= 0.92 and area / (bw * bh) >= 0.9:
            continue  # already a clean shape
        region = np.zeros_like(content)
        cv2.drawContours(region, [cnt], -1, 255, -1)
        sub = region[y:y + bh, x:x + bw] > 0
        paper = (content[y:y + bh, x:x + bw] == 0) | ~sub
        for axis, length in ((1, bh), (0, bw)):  # axis 1: rows, axis 0: columns
            frac = paper.mean(axis=axis)
            margin = int(length * 0.05)
            is_gap = frac >= 0.85
            i = margin
            while i < length - margin:
                if not is_gap[i]:
                    i += 1
                    continue
                j = i
                while j < length - margin and is_gap[j]:
                    j += 1
                if j - i <= max_run:
                    if axis == 1:
                        out[y + i:y + j, x:x + bw] = 0
                    else:
                        out[y:y + bh, x + i:x + j] = 0
                i = j
    return out


def _panel_shapes(mask, mode, img_h, img_w, min_area_ratio, max_area_ratio, method, min_solidity=0.7):
    """Contours whose convex hull is a 4-6 sided polygon. Testing the hull (not the contour)
    tolerates bites from balloons or art; solidity rejects L-shapes and unions.
    Returns (panel, is_clean_rectangle, solidity) tuples."""
    contours, _ = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    page = float(img_h * img_w)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area_ratio * page <= area <= SPLASH_MAX_AREA * page):
            continue
        hull = cv2.convexHull(cnt)
        hull_area = max(cv2.contourArea(hull), 1.0)
        approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
        solidity = area / hull_area
        # Above max_area_ratio only a clean, solid rectangle counts (a splash panel), never a
        # ragged region made of several panels glued together.
        if area > max_area_ratio * page and not (len(approx) == 4 and solidity >= 0.95):
            continue
        if 4 <= len(approx) <= 6 and solidity >= min_solidity:
            x, y, bw, bh = cv2.boundingRect(cnt)
            out.append(({
                "bbox": [int(x), int(y), int(bw), int(bh)],
                "area": int(hull_area),
                "method": method,
                "area_ratio": float(area / (bw * bh)) if bw * bh else 0.0,
                "aspect_ratio": float(bw / bh) if bh else 0.0,
            }, len(approx) == 4 and solidity >= 0.95, solidity))
    return out


def _gutter_paper_colour(img_bgr: np.ndarray, tolerance: int = 30) -> Optional[np.ndarray]:
    """Paper colour read from gutters: rows/columns that are one light colour almost end to end.
    Works when art bleeds off the page edges but panels are still separated by gutters."""
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 600.0 / max(h, w))
    small = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.int16)
    found = []
    for lines in (small, small.transpose(1, 0, 2)):  # rows, then columns
        med = np.median(lines, axis=1)
        uniform = (np.abs(lines - med[:, None, :]).max(axis=2) <= tolerance).mean(axis=1)
        good = (uniform >= 0.9) & (med.mean(axis=1) >= 150)
        # ignore the outermost lines: a plain margin is handled by the caller
        good[:2] = good[-2:] = False
        found.extend(med[good])
    if len(found) < 3:
        return None
    return np.median(np.array(found), axis=0).astype(np.int16)


def _paper_content_mask(img_bgr: np.ndarray, tolerance: int = 30) -> Optional[np.ndarray]:
    """255 where the page differs from the paper colour. The paper colour comes from the page
    margin, or, when art bleeds off the edges, from the gutters. Returns None when neither
    looks like paper (true full-bleed artwork)."""
    h, w = img_bgr.shape[:2]
    m = max(4, int(min(h, w) * 0.02))
    frame = np.concatenate([img_bgr[:m].reshape(-1, 3), img_bgr[-m:].reshape(-1, 3),
                            img_bgr[:, :m].reshape(-1, 3), img_bgr[:, -m:].reshape(-1, 3)])
    paper = np.median(frame, axis=0).astype(np.int16)
    # Mostly paper-coloured margin => a page with gutters. A few art pixels reaching the edge
    # (skewed scans, bleeds on one side) are fine; artwork all around is not.
    if (np.abs(frame.astype(np.int16) - paper).max(axis=1) <= tolerance).mean() < 0.6:
        paper = _gutter_paper_colour(img_bgr, tolerance)
        if paper is None:
            return None
    # Kernels scale with the page so small scans don't close their (thin) gutters.
    k_px = max(3, int(min(h, w) * 0.004)) | 1
    blur = cv2.GaussianBlur(img_bgr, (k_px, k_px), 0).astype(np.int16)
    content = (np.abs(blur - paper).max(axis=2) > tolerance).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (k_px, k_px))
    content = cv2.morphologyEx(content, cv2.MORPH_CLOSE, k, iterations=2)
    return cv2.morphologyEx(content, cv2.MORPH_OPEN, k, iterations=1)


def _crosses_gutter(rect, paper: np.ndarray) -> bool:
    """A straight band of bare paper continues on opposite sides of the blob (a gutter)."""
    x, y, w, h = rect
    d = max(8, h // 4)

    def band(strip, axis):
        return bool(strip.size) and bool((strip.mean(axis=axis) > 0.95).any())

    vertical = (band(paper[max(0, y - 2 * d):max(0, y - d), x:x + w], 0)
                and band(paper[y + h + d:y + h + 2 * d, x:x + w], 0))
    horizontal = (band(paper[y:y + h, max(0, x - 2 * d):max(0, x - d)], 1)
                  and band(paper[y:y + h, x + w + d:x + w + 2 * d], 1))
    return vertical or horizontal


def _gutter_balloon_mask(gray: np.ndarray, paper: np.ndarray) -> np.ndarray:
    """Speech balloons (white, rounded) that sit across a gutter and glue two panels together."""
    h, w = gray.shape
    white = (gray > 235).astype(np.uint8) * 255
    contours, _ = cv2.findContours(white, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(white)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (0.001 * w * h <= area <= 0.05 * w * h):
            continue
        hull = cv2.convexHull(cnt)
        rounded = len(cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)) > 6
        if (rounded and area / max(cv2.contourArea(hull), 1.0) > 0.85
                and _crosses_gutter(cv2.boundingRect(cnt), paper)):
            cv2.drawContours(out, [hull], -1, 255, -1)
    thick = max(3, int(min(h, w) * 0.01))
    return cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thick, thick)))


def _containment(inner: List[int], outer: List[int]) -> float:
    ax, ay, aw, ah = inner
    bx, by, bw, bh = outer
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    return iw * ih / float(aw * ah) if aw * ah else 0.0


def detect_panels_by_regions(
        img_bgr: np.ndarray,
        gray_enhanced: np.ndarray,
        *,
        min_area_ratio: float = 0.01,
        max_area_ratio: float = 0.5,
        black_threshold: int = 60,
        paper_tolerance: int = 30,
        open_ratio: float = 0.02,
) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    h, w = img_bgr.shape[:2]
    debug: Dict[str, np.ndarray] = {}
    found = []

    content = _paper_content_mask(img_bgr, paper_tolerance)
    if content is not None:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        balloons = _gutter_balloon_mask(gray, content == 0)
        content[balloons > 0] = 0
        # Opening with a big rectangle breaks thin bridges but leaves rectangles intact.
        big = max(5, int(min(h, w) * open_ratio))
        content = cv2.morphologyEx(content, cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_RECT, (big, big)))
        content = _split_glued_regions(content)
        debug["region_content"] = content.copy()
        found += _panel_shapes(content, cv2.RETR_EXTERNAL, h, w, min_area_ratio, max_area_ratio, "paper")
    else:
        logger.debug("Margine non uniforme (pagina al vivo): salto la maschera carta")

    _, ink = cv2.threshold(gray_enhanced, black_threshold, 255, cv2.THRESH_BINARY_INV)
    # From the ink mask keep clean rectangles only (inset panels); its other shapes are art.
    found += [s for s in _panel_shapes(ink, cv2.RETR_TREE, h, w, min_area_ratio, max_area_ratio, "ink")
              if s[1]]

    # A splash-sized box holding two or more other candidates is a frame around several panels.
    page = float(h * w)
    found = [f for f in found if f[0]["bbox"][2] * f[0]["bbox"][3] <= max_area_ratio * page or sum(
        1 for g in found if g is not f and _containment(g[0]["bbox"], f[0]["bbox"]) > 0.8) < 2]

    # A box lying inside a bigger, solid box must itself be a clean rectangle (an inset), not
    # art. A low-solidity container is several panels glued together: don't let it veto them.
    panels = [p for p, is_rect, _ in found if is_rect or not any(
        q is not p and q_solidity >= 0.9 and q["area"] > p["area"]
        and _containment(p["bbox"], q["bbox"]) > 0.9
        for q, _, q_solidity in found)]
    return panels, debug


def is_text_box(img_bgr: np.ndarray, bbox: List[int]) -> bool:
    """True for caption / narration boxes: small, mostly one flat background colour, and most
    of the dark ink is letter-sized blobs rather than long connected strokes (line art)."""
    H, W = img_bgr.shape[:2]
    x, y, w, h = bbox
    if w * h >= 0.15 * H * W or w <= 0 or h <= 0:
        return False
    crop = img_bgr[max(0, y):y + h, max(0, x):x + w]
    if crop.size == 0:
        return False
    q = crop.reshape(-1, 3).astype(np.int32) // 32
    _, counts = np.unique(q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2], return_counts=True)
    if counts.max() / len(q) < 0.5:
        return False
    dark = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) < 100).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if n <= 1:
        return False
    hs, ws, areas = st[1:, cv2.CC_STAT_HEIGHT], st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_AREA]
    letter = (hs >= 0.004 * H) & (hs <= 0.03 * H) & (ws <= 0.03 * H)
    return int(letter.sum()) >= 8 and areas[letter].sum() / max(areas.sum(), 1) >= 0.6


def classify_page_classical(img_bgr: np.ndarray) -> Optional[str]:
    """Free page-type check: "text" for prose / letters / text-story pages, where nearly all ink
    is letter-sized blobs. Returns None when it can't tell (the caller treats that as a comic
    page). Covers, ads and illustrations need --llm-page-type."""
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 1600.0 / h)
    img = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else img_bgr
    H = img.shape[0]
    dark = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 100).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if n <= 1:
        return None
    hs, ws, areas = st[1:, cv2.CC_STAT_HEIGHT], st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_AREA]
    letter = (hs >= 0.004 * H) & (hs <= 0.03 * H) & (ws <= 0.03 * H)
    letter_ink = areas[letter].sum() / max(areas.sum(), 1)
    if int(letter.sum()) >= TEXT_PAGE_MIN_LETTERS and letter_ink >= TEXT_PAGE_MIN_LETTER_INK:
        return "text"
    return None


TEXT_PAGE_MIN_LETTERS = 2000          # prose pages measured 2.7k-3.6k; comic pages up to 2.3k
TEXT_PAGE_MIN_LETTER_INK = 0.4      # prose 0.44-0.75; comic pages at most 0.26


def drop_union_boxes(panels: List[Dict[str, Any]],
                     trusted=("paper", "ink", "contour")) -> List[Dict[str, Any]]:
    """Drop a box that is mostly made of two or more smaller, trusted, separate panels
    (e.g. two panels glued by a balloon). Fallback methods (grid/watershed) can't veto."""
    keep = []
    for p in panels:
        _, _, pw, ph = p["bbox"]
        inside = [q for q in panels if q is not p and q.get("method") in trusted
                  and q["area"] < p["area"] and _containment(q["bbox"], p["bbox"]) > 0.8]
        parts = remove_overlapping_panels(inside, overlap_threshold=0.3)
        covered = sum(q["bbox"][2] * q["bbox"][3] for q in parts)
        if len(parts) >= 2 and covered >= 0.6 * pw * ph:
            continue
        keep.append(p)
    return keep


def detect_panels_by_projection(
        gray_img: np.ndarray,
        min_area_ratio: float = 0.01,
        max_area_ratio: float = 0.5,
        black_threshold: int = 60,
        white_threshold: int = 200
) -> List[Dict[str, Any]]:
    h, w = gray_img.shape

    _, black_mask = cv2.threshold(gray_img, black_threshold, 255, cv2.THRESH_BINARY_INV)
    _, white_mask = cv2.threshold(gray_img, white_threshold, 255, cv2.THRESH_BINARY)

    separator_mask = cv2.bitwise_or(black_mask, white_mask)

    h_proj = np.sum(separator_mask, axis=1)
    h_proj = h_proj / w

    v_proj = np.sum(separator_mask, axis=0)
    v_proj = v_proj / h

    h_threshold = np.mean(h_proj) * 1.5
    v_threshold = np.mean(v_proj) * 1.5

    h_borders = [0]
    for i in range(1, len(h_proj) - 1):
        if h_proj[i] > h_threshold:
            start = i
            while i < len(h_proj) - 1 and h_proj[i] > h_threshold:
                i += 1
            end = i
            h_borders.append((start + end) // 2)
    h_borders.append(h - 1)

    v_borders = [0]
    for i in range(1, len(v_proj) - 1):
        if v_proj[i] > v_threshold:
            start = i
            while i < len(v_proj) - 1 and v_proj[i] > v_threshold:
                i += 1
            end = i
            v_borders.append((start + end) // 2)
    v_borders.append(w - 1)

    if len(h_borders) < 3:
        rows = 3
        h_borders = [0]
        h_borders.extend([int(h * i / rows) for i in range(1, rows)])
        h_borders.append(h - 1)

    if len(v_borders) < 3:
        cols = 2
        v_borders = [0]
        v_borders.extend([int(w * i / cols) for i in range(1, cols)])
        v_borders.append(w - 1)

    panels = []
    min_area = min_area_ratio * w * h
    max_area = max_area_ratio * w * h

    for i in range(len(h_borders) - 1):
        for j in range(len(v_borders) - 1):
            x1 = v_borders[j]
            y1 = h_borders[i]
            x2 = v_borders[j+1]
            y2 = h_borders[i+1]

            x1 = min(x1 + 1, w - 1)
            y1 = min(y1 + 1, h - 1)
            x2 = max(x2 - 1, 0)
            y2 = max(y2 - 1, 0)

            width = x2 - x1
            height = y2 - y1

            if width <= 0 or height <= 0:
                continue

            area = width * height
            if min_area <= area <= max_area:
                panels.append({
                    "bbox": [int(x1), int(y1), int(width), int(height)],
                    "area": int(area),
                    "method": "grid",
                    "aspect_ratio": float(width / height) if height > 0 else 0
                })

    return panels


def sort_panels(
        panels: List[Dict[str, Any]], img_height: int, img_width: int, reading_direction: str = "ltr"
) -> List[Dict[str, Any]]:
    """Classical reading-order sort: tiers top to bottom, then left/right within a tier."""
    # Top edge first: improve_panel_order groups consecutive panels into tiers, so input must be
    # in vertical order. (panel_sort_key scales rows by each panel's own height, which lets tall
    # panels jump ahead of shorter ones above them.)
    ordered = sorted(panels, key=lambda p: (p["bbox"][1], p["bbox"][0]))
    return improve_panel_order(ordered, img_height, img_width, reading_direction)


def panel_sort_key(panel: Dict[str, Any], row_threshold: float = 0.3) -> Tuple[int, int]:
    x, y, w, h = panel["bbox"]

    center_y = y + h / 2

    row = int(center_y / (h * row_threshold)) if h > 0 else 0

    return (row, x)


def improve_panel_order(
        panels: List[Dict[str, Any]], img_height: int, img_width: int, reading_direction: str = "ltr"
) -> List[Dict[str, Any]]:
    if not panels:
        return []

    panel_coords = []
    for i, panel in enumerate(panels):
        x, y, w, h = panel["bbox"]
        panel_coords.append({
            "index": i,
            "x1": x,
            "y1": y,
            "x2": x + w,
            "y2": y + h,
            "cx": x + w // 2,
            "cy": y + h // 2,
            "panel": panel
        })

    rows = []
    current_row = [panel_coords[0]]
    vertical_overlap_threshold = 0.3

    for p in panel_coords[1:]:
        in_current_row = False
        for row_panel in current_row:
            y_overlap = min(p["y2"], row_panel["y2"]) - max(p["y1"], row_panel["y1"])
            p_height = p["y2"] - p["y1"]
            row_p_height = row_panel["y2"] - row_panel["y1"]

            if y_overlap > 0 and (y_overlap / p_height > vertical_overlap_threshold or
                                  y_overlap / row_p_height > vertical_overlap_threshold):
                in_current_row = True
                break

        if in_current_row:
            current_row.append(p)
        else:
            rows.append(current_row)
            current_row = [p]

    if current_row:
        rows.append(current_row)

    for row in rows:
        if reading_direction == "rtl":
            row.sort(key=lambda p: -p["x2"])
        else:
            row.sort(key=lambda p: p["x1"])

    ordered_panels = []
    for row in rows:
        for p in row:
            ordered_panels.append(p["panel"])

    return ordered_panels


def remove_overlapping_panels(panels: List[Dict[str, Any]], overlap_threshold: float = 0.5) -> List[Dict[str, Any]]:
    if not panels:
        return []

    sorted_panels = sorted(panels, key=lambda p: p["area"], reverse=True)

    final_panels = [sorted_panels[0]]

    for panel in sorted_panels[1:]:
        should_add = True

        for existing_panel in final_panels:
            if calculate_iou(panel["bbox"], existing_panel["bbox"]) > overlap_threshold:
                should_add = False
                break

        if should_add:
            final_panels.append(panel)

    return final_panels


def calculate_iou(box1: List[int], box2: List[int]) -> float:
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    box1_x1, box1_y1 = x1, y1
    box1_x2, box1_y2 = x1 + w1, y1 + h1

    box2_x1, box2_y1 = x2, y2
    box2_x2, box2_y2 = x2 + w2, y2 + h2

    xi1 = max(box1_x1, box2_x1)
    yi1 = max(box1_y1, box2_y1)
    xi2 = min(box1_x2, box2_x2)
    yi2 = min(box1_y2, box2_y2)

    inter_width = max(0, xi2 - xi1)
    inter_height = max(0, yi2 - yi1)
    inter_area = inter_width * inter_height

    box1_area = w1 * h1
    box2_area = w2 * h2

    union_area = box1_area + box2_area - inter_area

    iou = inter_area / union_area if union_area > 0 else 0

    return iou


def draw_panels(img_bgr: np.ndarray, panels: List[Dict[str, Any]]) -> np.ndarray:
    annotated = img_bgr.copy()
    for idx, panel in enumerate(panels, 1):
        x, y, w, h = panel["bbox"]

        color = (0, 255, 0)
        method = panel.get("method", "unknown")
        if method == "watershed":
            color = (255, 0, 0)
        elif method == "grid":
            color = (0, 165, 255)

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            annotated,
            str(idx),
            (x + 4, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return annotated
def _pad_bbox(bbox, pad_ratio, img_w, img_h):
    x, y, w, h = bbox
    pad_x = int(w * pad_ratio)
    pad_y = int(h * pad_ratio)
    x = max(0, x - pad_x)
    y = max(0, y - pad_y)
    w = min(img_w - x, w + 2 * pad_x)
    h = min(img_h - y, h + 2 * pad_y)
    return [x, y, w, h]

def _export_crops(img_bgr, panels, stem, out_dir, fmt, pad_ratio=0.05):
    H, W = img_bgr.shape[:2]
    for idx, p in enumerate(panels, 1):
        x, y, w, h = _pad_bbox(p["bbox"], pad_ratio, W, H)
        crop = img_bgr[y : y + h, x : x + w]

        filename = f"{stem}_panel_{idx:02d}.{fmt}"
        filepath = out_dir / filename

        if fmt == "jpg":
            cv2.imwrite(str(filepath), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            cv2.imwrite(str(filepath), crop, [cv2.IMWRITE_PNG_COMPRESSION, 3])


LLM_TUNABLE = {
    # suggestion key -> argparse dest
    "edge_method": "edge_method",
    "black_threshold": "black_threshold",
    "white_threshold": "white_threshold",
    "min_area_ratio": "min_area_ratio",
    "max_area_ratio": "max_area_ratio",
    "reading_direction": "reading_direction",
}


def _apply_llm_params(client, parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Fill in detector settings from the model, keeping any value the user set explicitly."""
    import llm_assist

    img = cv2.imread(str(args.image))
    if img is None:
        return
    try:
        suggested = llm_assist.suggest_params(client, img)
    except llm_assist.LLMError as exc:
        logger.warning(f"LLM parameter suggestion failed, using defaults: {exc}")
        return
    applied = {}
    for key, dest in LLM_TUNABLE.items():
        if key in suggested and getattr(args, dest) == parser.get_default(dest):
            setattr(args, dest, suggested[key])
            applied[key] = suggested[key]
    logger.info(f"LLM settings: {applied or 'none applied'} ({suggested.get('reason', '')})")


def snap_box(gray: np.ndarray, bbox: List[int], search_ratio: float = 0.04) -> List[int]:
    """Move each edge of a rough box to the strongest straight line nearby (a panel border or
    the edge of a gutter). An edge with no clear line nearby stays where it was."""
    h, w = gray.shape
    x, y, bw, bh = bbox
    edges = {"left": x, "right": x + bw, "top": y, "bottom": y + bh}
    s = max(4, int(min(h, w) * search_ratio))
    blur = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    gx = np.abs(cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3))
    y0, y1 = max(0, y), min(h, y + bh)
    x0, x1 = max(0, x), min(w, x + bw)
    for name in edges:
        pos = edges[name]
        lo, hi = max(0, pos - s), min((w if name in ("left", "right") else h) - 1, pos + s)
        if hi - lo < 3:
            continue
        if name in ("left", "right"):
            # fraction of the edge's length where the gradient is strong: long straight lines win
            prof = (gx[y0:y1, lo:hi + 1] > 40).mean(axis=0)
        else:
            prof = (gy[lo:hi + 1, x0:x1] > 40).mean(axis=1)
        peak = float(prof.max())
        if peak >= 0.5 and peak >= 2 * float(np.median(prof)):
            # among the strong lines (a gutter has two: one per neighbouring panel), take the
            # one nearest the rough edge
            strong = np.flatnonzero(prof >= 0.8 * peak) + lo
            edges[name] = int(strong[np.argmin(np.abs(strong - pos))])
    left, right = sorted((edges["left"], edges["right"]))
    top, bottom = sorted((edges["top"], edges["bottom"]))
    return [int(left), int(top), int(right - left), int(bottom - top)]


def _accept_proposals(img_bgr: np.ndarray, panels: List[Dict[str, Any]],
                      rough: List[List[int]]) -> List[Dict[str, Any]]:
    """Snap model-proposed boxes and keep those that add a new panel without swallowing or
    duplicating one already found."""
    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    added: List[Dict[str, Any]] = []
    for bbox in rough:
        bx = snap_box(gray, bbox)
        if bx[2] * bx[3] < 0.01 * H * W or is_text_box(img_bgr, bx):
            continue
        existing = panels + added
        if any(calculate_iou(bx, p["bbox"]) > 0.3 for p in existing):
            continue
        if sum(_containment(p["bbox"], bx) > 0.8 for p in existing) >= 1 and bx[2] * bx[3] > 0.3 * H * W:
            continue  # a big box around panels we already have
        added.append({"bbox": bx, "area": int(bx[2] * bx[3]), "method": "llm",
                      "aspect_ratio": float(bx[2] / bx[3]) if bx[3] else 0.0})
    return added


def _llm_verify(client, img_bgr, panels, candidates, args) -> List[Dict[str, Any]]:
    """Ask the model only where the classical result looks doubtful."""
    import llm_assist

    H, W = img_bgr.shape[:2]
    # Count/coverage checks, plus boxes from the reliable outline methods that the final
    # result neither contains nor explains as a union of final panels. (Fallback methods are
    # ignored here: --llm-verify forces them to run and they always disagree.)
    detect_reasons = llm_assist.detection_doubts(panels, {}, img_bgr.shape)
    unexplained = [
        c for name in ("region", "contour") for c in candidates.get(name, [])
        if not any(calculate_iou(c["bbox"], p["bbox"]) >= 0.6 for p in panels)
        and c in drop_union_boxes(panels + [c])
    ]
    if unexplained:
        detect_reasons.append(f"{len(unexplained)} detector box(es) not explained by the result")
    if detect_reasons or args.llm_always:
        logger.info(f"Checking detection with LLM: {', '.join(detect_reasons) or 'forced'}")
        # Pool every box any method produced and let the model keep/drop each one.
        pool = llm_assist.candidate_pool([panels, *candidates.values()])
        missing: Optional[int] = None
        try:
            keep, missing = llm_assist.review_boxes(client, img_bgr, pool)
            if pool:
                kept = remove_overlapping_panels([pool[i] for i in keep])
                panels = sort_panels(kept, H, W, args.reading_direction)
        except llm_assist.LLMError as exc:
            logger.warning(f"LLM detection check failed, keeping classical result: {exc}")

        # Panels no detector drew a box for: ask the model where they are, snap to real borders.
        still_doubtful = llm_assist.detection_doubts(panels, {}, img_bgr.shape)
        if (missing or 0) > 0 or (missing is None and still_doubtful):
            try:
                rough = llm_assist.propose_missing(client, img_bgr, panels)
                added = _accept_proposals(img_bgr, panels, rough)
                if added:
                    logger.info(f"Added {len(added)} panel(s) proposed by the LLM")
                    panels = sort_panels(panels + added, H, W, args.reading_direction)
            except llm_assist.LLMError as exc:
                logger.warning(f"LLM proposal of missing panels failed: {exc}")

    order_reasons = llm_assist.order_doubts(panels, args.reading_direction)
    if order_reasons or args.llm_always:
        logger.info(f"Checking reading order with LLM: {', '.join(order_reasons) or 'forced'}")
        try:
            panels = llm_assist.order_panels(client, img_bgr, panels, args.reading_direction)
        except llm_assist.LLMError as exc:
            logger.warning(f"LLM reading order failed, keeping classical order: {exc}")
    return panels


def _llm_describe(client, img_bgr, panels, pad_ratio) -> None:
    import llm_assist

    H, W = img_bgr.shape[:2]
    for idx, p in enumerate(panels, 1):
        x, y, w, h = _pad_bbox(p["bbox"], pad_ratio, W, H)
        try:
            p.update(llm_assist.describe_panel(client, img_bgr[y:y + h, x:x + w]))
        except llm_assist.LLMError as exc:
            logger.warning(f"LLM description of panel {idx} failed: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rileva e estrai pannelli di fumetti con metodi avanzati"
    )
    parser.add_argument("image", type=Path, help="Percorso all'immagine di input")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("output"),
        help="Directory per le immagini annotate, ritagli e JSON",
    )
    parser.add_argument("--json", action="store_true", help="Salva metadati dei pannelli in JSON")
    parser.add_argument("--no-crops", dest="crops", action="store_false", help="Salta ritaglio pannelli")
    parser.add_argument(
        "--format",
        choices=["jpg", "png"],
        default="jpg",
        help="Formato di output per i ritagli dei pannelli (default: jpg)",
    )

    parser.add_argument(
        "--edge-method",
        choices=["white", "black", "dual", "canny"],
        default="dual",
        help="Metodo di rilevamento bordi (default: dual)",
    )
    parser.add_argument("--black-threshold", type=int, default=60,
                        help="Soglia per bordi neri (0-255)")
    parser.add_argument("--white-threshold", type=int, default=200,
                        help="Soglia per spazi bianchi (0-255)")

    parser.add_argument("--min-area-ratio", type=float, default=0.01,
                        help="Rapporto minimo area pannello/pagina")
    parser.add_argument("--max-area-ratio", type=float, default=0.5,
                        help="Rapporto massimo area pannello/pagina")

    parser.add_argument("--no-contour", dest="enable_contour", action="store_false",
                        help="Disattiva rilevamento basato su contorni")
    parser.add_argument("--no-watershed", dest="enable_watershed", action="store_false",
                        help="Disattiva rilevamento basato su watershed")
    parser.add_argument("--no-region", dest="enable_region", action="store_false",
                        help="Disattiva rilevamento per regioni (colore carta / riquadri annidati)")
    parser.add_argument("--grid", dest="enable_grid", action="store_true",
                        help="Attiva il fallback a griglia (spento di default: su pagine reali "
                             "produce quasi solo riquadri sbagliati)")

    parser.add_argument("--debug", action="store_true", help="Salva immagini di debug")
    parser.add_argument("--debug-viz", action="store_true", help="Mostra immagini di debug a schermo")
    parser.add_argument("--verbose", "-v", action="store_true", help="Output dettagliato")
    parser.add_argument("--line-thickness-ratio", type=float, default=0.005,
                        help="Spessore della dilatazione (rapporto rispetto al lato più corto)")
    parser.add_argument("--morph-iterations", type=int, default=2,
                        help="Numero di iterazioni di dilatazione/chiusura")
    parser.add_argument("--pad", type=float, default=0.05,
                        help="Extra padding ratio added to each side of a panel (default 0.05 = 5%%)")
    parser.add_argument("--reading-direction", choices=["ltr", "rtl"], default="ltr",
                        help="Reading order: ltr (western, default) or rtl (manga)")

    llm = parser.add_argument_group(
        "LLM assist (optional, via OpenRouter; needs OPENROUTER_API_KEY)")
    llm.add_argument("--llm-suggest", action="store_true",
                     help="Ask the model to pick edge method / thresholds (flags you set explicitly win)")
    llm.add_argument("--llm-verify", action="store_true",
                     help="On doubtful pages, let the model choose between detector results and fix reading order")
    llm.add_argument("--llm-describe", action="store_true",
                     help="OCR lettering and caption each panel (stored in the JSON output)")
    llm.add_argument("--llm-page-type", action="store_true",
                     help="Ask the model whether the page has panels at all (cover, ad, text, "
                          "illustration, other -> no panels). One cheap call per page.")
    llm.add_argument("--llm-always", action="store_true",
                     help="With --llm-verify, ask even when the page looks fine")
    llm.add_argument("--llm-model", default=None,
                     help="OpenRouter model id, or a comma-separated list where later models are "
                          "fallbacks (default: $OPENROUTER_MODEL, else free Nemotron VL "
                          "falling back to qwen3.7-flash)")
    llm.add_argument("--llm-cache", type=Path, default=None,
                     help="Cache directory for model replies (default: <output>/.llm_cache)")

    args = parser.parse_args()

    if args.verbose:
        logger.setLevel(logging.DEBUG)

    args.output.mkdir(parents=True, exist_ok=True)

    client = None
    if args.llm_suggest or args.llm_verify or args.llm_describe or args.llm_page_type:
        import llm_assist
        client = llm_assist.LLMClient.from_env(
            model=args.llm_model, cache_dir=args.llm_cache or args.output / ".llm_cache")
        if client is None:
            logger.warning("OPENROUTER_API_KEY not set: LLM options ignored, using classical detection only")

    try:
        if client and args.llm_suggest:
            _apply_llm_params(client, parser, args)

        candidates: Dict[str, List[Dict[str, Any]]] = {}
        img_bgr, panels, _ = detect_panels_improved(
            args.image,
            args.output,
            min_panel_area_ratio=args.min_area_ratio,
            max_panel_area_ratio=args.max_area_ratio,
            line_thickness_ratio=args.line_thickness_ratio,
            morph_iterations=args.morph_iterations,
            edge_method=args.edge_method,
            black_threshold=args.black_threshold,
            white_threshold=args.white_threshold,
            enable_contour_method=args.enable_contour,
            enable_watershed_method=args.enable_watershed,
            enable_grid_fallback=args.enable_grid,
            enable_region_method=args.enable_region,
            debug=args.debug,
            debug_viz=args.debug_viz,
            reading_direction=args.reading_direction,
            run_all_methods=bool(client and args.llm_verify),
            candidates_out=candidates,
        )

        # Is this a page of panels at all? Free text-page check first, then (optionally) the model.
        page_type, page_source = classify_page_classical(img_bgr), "classical"
        if page_type is None and client and args.llm_page_type:
            import llm_assist
            try:
                page_type, reason = llm_assist.classify_page(client, img_bgr)
                page_source = "llm"
                logger.info(f"LLM page type: {page_type} ({reason})")
            except llm_assist.LLMError as exc:
                logger.warning(f"LLM page-type check failed, assuming a comic page: {exc}")
        if page_type not in (None, "comic"):
            logger.info(f"Not a panel page ({page_type}, {page_source}): no panels reported")
            panels = []

        if client and args.llm_verify and page_type in (None, "comic"):
            panels = _llm_verify(client, img_bgr, panels, candidates, args)

        if client and args.llm_describe and panels:
            _llm_describe(client, img_bgr, panels, args.pad)

        if client:
            logger.info(client.summary())

        annotated = draw_panels(img_bgr, panels)
        ann_path = args.output / f"{args.image.stem}_annotated.jpg"
        cv2.imwrite(str(ann_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
        logger.info(f"Immagine annotata salvata in {ann_path}")

        if args.crops and panels:
            _export_crops(img_bgr, panels, args.image.stem, args.output, args.format, pad_ratio=args.pad)

            logger.info(f"Salvati {len(panels)} ritagli di pannelli in formato {args.format.upper()} in {args.output}")
        elif args.crops and not panels:
            logger.warning("Nessun pannello trovato da ritagliare!")

        if args.json:
            json_path = args.output / f"{args.image.stem}_panels.json"
            with open(json_path, "w", encoding="utf-8") as fp:
                json.dump(panels, fp, indent=2)
            logger.info(f"Metadati JSON scritti in {json_path}")
            if page_type is not None:
                page_path = args.output / f"{args.image.stem}_page.json"
                with open(page_path, "w", encoding="utf-8") as fp:
                    json.dump({"page_type": page_type, "source": page_source}, fp, indent=2)

    except Exception as e:
        logger.error(f"Errore durante l'elaborazione: {str(e)}")
        raise


if __name__ == "__main__":
    main()
