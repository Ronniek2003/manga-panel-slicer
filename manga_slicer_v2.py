"""Manga Slicer v2 - Gutter-first, bridged-border, slanted-cut, and pop-out aware manga panel slicer."""
from pathlib import Path
from copy import deepcopy
from datetime import datetime
import argparse
import re
import sys

import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageChops

try:
    import cv2
    ENGINE = "OpenCV"
except ImportError:
    from scipy import ndimage as ndi
    ENGINE = "SciPy"

LAYOUTS = {
    "007": [
        [[46, 108], [824, 108], [824, 86], [1023, 86], [1024, 442], [982, 442], [982, 558], [46, 557]],
        [[381, 603], [982, 603], [982, 882], [381, 882]],
        [[576, 928], [982, 928], [982, 1507], [576, 1507]],
        [[379, 927], [559, 927], [559, 1507], [379, 1507]],
        [[46, 602], [364, 602], [364, 1507], [46, 1507]],
    ],
    "008": [
        [[132, 107], [1069, 107], [1069, 616], [132, 616]],
        [[500, 664], [1069, 664], [1069, 885], [500, 885], [500, 867], [491, 867], [491, 820], [500, 820]],
        [[132, 664], [483, 664], [483, 885], [132, 885]],
        [
            [133, 924], [1068, 924], [1068, 980], [1081, 1001], [1089, 980], [1102, 982],
            [1104, 1009], [1114, 1009], [1114, 1600], [0, 1600], [0, 1087], [12, 1084],
            [21, 1047], [33, 1045], [36, 1077], [52, 1065], [67, 1095], [84, 1078], [113, 1081], [133, 1063],
        ],
    ],
    "009": [
        [[46, 0], [1114, 0], [1114, 837], [46, 837]],
        [[46, 883], [1114, 883], [1114, 1107], [46, 1107]],
        [[727, 1154], [1035, 1154], [1035, 1536], [727, 1536]],
        [[46, 1154], [711, 1154], [711, 1600], [46, 1600]],
    ],
    "010": [
        [[0, 0], [1069, 0], [1069, 525], [0, 525]],
        [[438, 570], [1069, 570], [1069, 833], [438, 833]],
        [[132, 570], [422, 570], [422, 833], [132, 833]],
        [[364, 880], [1069, 880], [1069, 1510], [364, 1510]],
        [[132, 880], [343, 880], [343, 1510], [132, 1510]],
    ],
    "011": [
        [[46, 107], [1114, 107], [1114, 697], [46, 697]],
        [[46, 715], [1114, 715], [1114, 867], [46, 867]],
        [[784, 915], [1114, 915], [1114, 1510], [784, 1510]],
        [[560, 915], [763, 915], [763, 1510], [560, 1510]],
        [[46, 915], [538, 915], [538, 1600], [46, 1600]],
    ],
    "013": [
        [(46, 65), (982, 65), (982, 347), (46, 347)],
        [(531, 394), (982, 394), (982, 1155), (531, 1155)],
        [(46, 393), (515, 393), (515, 645), (46, 645)],
        [(46, 670), (516, 670), (516, 1155), (46, 1155)],
        [(46, 1205), (1114, 1205), (1114, 1600), (46, 1600)],
    ],
}
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif", ".avif"}


def read(path):
    with Image.open(path) as src:
        return ImageOps.exif_transpose(src).convert("RGBA")


def files(folder):
    return sorted(
        (x for x in Path(folder).iterdir() if x.is_file() and x.suffix.lower() in EXT),
        key=lambda p: [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", p.name)],
    )


def rectangle(a, b, c, d):
    return [(a, b), (c, b), (c, d), (a, d)]


def bounds(p):
    x, y = zip(*p)
    return min(x), min(y), max(x), max(y)


def order(boxes):
    if len(boxes) < 2:
        return boxes
    for k in (1, 0):
        row = sorted(boxes, key=lambda b: b[k])
        end = row[0][k + 2]
        # Allow tiny pop-out overlap tolerance (<= 1.8% of span) when splitting clean rows/columns
        for j, b in enumerate(row[1:], 1):
            span = max(1, min(row[j - 1][k + 2] - row[j - 1][k], b[k + 2] - b[k]))
            tol = min(14, round(0.025 * span))
            if b[k] >= end - tol:
                a, c = order(row[:j]), order(row[j:])
                return a + c if k else c + a
            end = max(end, b[k + 2])
    # Fallback when shapes interlock deeply: bucket top y into coarse ~30px row bands, then right-to-left (-x_center)
    return sorted(boxes, key=lambda b: (round(((b[1] + b[3]) * 0.25 + b[1] * 0.75) / 28), -((b[0] + b[2]) * 0.5)))


def _has_bubble_interior(gray: np.ndarray, mask: np.ndarray) -> bool:
    """Detect whether a region contains an enclosed white speech bubble / dialogue box."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return False
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub_g = gray[y0:y1, x0:x1]
    sub_m = mask[y0:y1, x0:x1]
    bright = ((sub_g >= 235) & sub_m).astype(np.uint8)
    if ENGINE == "OpenCV":
        n, _, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
        sh, sw = sub_g.shape
        for i in range(1, n):
            bx, by, bw, bh, area = stats[i]
            if bx == 0 or by == 0 or bx + bw >= sw or by + bh >= sh:
                continue
            if area >= 220 and bw >= 18 and bh >= 16:
                return True
    return False


def group_strips(boxes, w, h, gray=None):
    """Merge decorative vertical side bars and narrow horizontal fade-out strips onto owning panels."""
    boxes = list(boxes)
    # 1) Original vertical side-strip grouping (2+ narrow decorative bars flanking left/right)
    for main in list(boxes):
        l, t, r, b = main[:4]
        if r - l < 0.15 * w or b - t < 0.18 * h or main not in boxes:
            continue
        for side in (-1, 1):
            edge = l if side < 0 else r
            strips = []
            for v in sorted(boxes, key=lambda q: side * q[0]):
                x, y, z, d = v[:4]
                if abs(y - t) > 0.009 * h or abs(b - d) > 0.009 * h:
                    continue
                gap = edge - z if side < 0 else x - edge
                if gap < 0:
                    continue
                if gap > 0.024 * w or z - x > min(0.07 * w, 0.26 * (r - l)) or d - y < 5 * (z - x):
                    break
                strips.append(v)
                edge = x if side < 0 else z
            if len(strips) >= 2:
                for v in strips:
                    boxes.remove(v)
                boxes.remove(main)
                l, t, r, b = bounds([pt for v in strips + [main] for pt in rectangle(*v[:4])])
                main = (l, t, r, b, None)
                boxes.append(main)

    # 2) Horizontal narrow fade-out strip grouping (e.g., broken black/shaded echo strips below a panel)
    changed = True
    while changed:
        changed = False
        ordered = order(boxes)
        for main in ordered:
            if main not in boxes:
                continue
            ml, mt, mr, mb = main[:4]
            mw, mh = mr - ml, mb - mt
            if mw < 0.35 * w or mh < 0.12 * h:
                continue
            edge = mb
            h_strips = []
            for v in sorted(boxes, key=lambda q: q[1]):
                if v not in boxes or v is main:
                    continue
                vl, vt, vr, vb = v[:4]
                vw, vh = vr - vl, vb - vt
                if vt < edge - 4:
                    continue
                gap = vt - edge
                if gap > 0.032 * h:
                    break
                x_ov = min(mr, vr) - max(ml, vl)
                if vh <= 0.095 * h and vw >= 0.35 * mw and x_ov >= 0.65 * vw and vw >= 4.0 * vh:
                    if gray is not None:
                        sub_m = np.ones((vh, vw), dtype=bool)
                        if _has_bubble_interior(gray[vt:vb, vl:vr], sub_m):
                            continue
                    h_strips.append(v)
                    edge = vb
            if h_strips:
                for v in h_strips:
                    boxes.remove(v)
                boxes.remove(main)
                all_pts = [pt for v in h_strips + [main] for pt in (v[4] or rectangle(*v[:4]))]
                nl, nt, nr, nb = bounds(all_pts)
                boxes.append((nl, nt, nr, nb, None))
                changed = True
                break
    return boxes


# ---------------------------------------------------------------------------
# MangaSlicer v2 Detection Internals
# ---------------------------------------------------------------------------

def _morph_open(mask_u8: np.ndarray, kw: int, kh: int) -> np.ndarray:
    if ENGINE == "OpenCV":
        return cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, np.ones((kh, kw), np.uint8))
    return ndi.binary_opening(mask_u8 > 0, structure=np.ones((kh, kw), dtype=bool)).astype(np.uint8)


def _morph_close(mask_u8: np.ndarray, kw: int, kh: int) -> np.ndarray:
    if ENGINE == "OpenCV":
        return cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, np.ones((kh, kw), np.uint8))
    return ndi.binary_closing(mask_u8 > 0, structure=np.ones((kh, kw), dtype=bool)).astype(np.uint8)


def _dilate(mask_u8: np.ndarray, k: int) -> np.ndarray:
    if ENGINE == "OpenCV":
        return cv2.dilate(mask_u8, np.ones((k, k), np.uint8))
    return ndi.maximum_filter(mask_u8, size=k)


def _cc_stats(mask_u8: np.ndarray):
    if ENGINE == "OpenCV":
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        return n, labels, stats
    labels, n_obj = ndi.label(mask_u8 > 0, np.ones((3, 3)))
    stats = np.zeros((n_obj + 1, 5), dtype=np.int32)
    for i, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        sy, sx = sl
        area = int((labels[sl] == i).sum())
        stats[i] = [sx.start, sy.start, sx.stop - sx.start, sy.stop - sy.start, area]
    return n_obj + 1, labels, stats


def _detect_polarity(gray: np.ndarray) -> tuple[str, np.ndarray, np.ndarray]:
    """Classify page gutter polarity ('white' vs 'black') and build gutter & gradient maps."""
    h, w = gray.shape
    bw = max(4, round(0.012 * min(w, h)))
    edges = np.concatenate([
        gray[:bw, :].ravel(),
        gray[-bw:, :].ravel(),
        gray[:, :bw].ravel(),
        gray[:, -bw:].ravel(),
    ])
    white_edge = float((edges >= 235).mean())
    black_edge = float((edges <= 24).mean())

    g16 = gray.astype(np.int16)
    gx = np.abs(np.diff(g16, axis=1, prepend=g16[:, :1]))
    gy = np.abs(np.diff(g16, axis=0, prepend=g16[:1, :]))
    grad = np.maximum(gx, gy)

    is_black_px = (gray <= 24) & (grad <= 16)
    is_white_px = (gray >= 235) & (grad <= 18)

    row_black = is_black_px.mean(axis=1)
    col_black = is_black_px.mean(axis=0)
    row_white = is_white_px.mean(axis=1)
    col_white = is_white_px.mean(axis=0)

    has_black_band = int((row_black[bw:-bw] > 0.92).sum()) >= 5 or int((col_black[bw:-bw] > 0.92).sum()) >= 5
    has_white_band = int((row_white[bw:-bw] > 0.94).sum()) >= 5 or int((col_white[bw:-bw] > 0.94).sum()) >= 5

    if black_edge > 0.55 and white_edge < 0.25 and has_black_band and not has_white_band:
        return "black", is_black_px, grad
    return "white", is_white_px, grad


def _find_active_bounds(gray: np.ndarray, gutter: np.ndarray) -> tuple[int, int, int, int]:
    """Find active page bounding box, trimming outer uniform margins and outer scanlation credit lines."""
    h, w = gray.shape
    non_gutter = ~gutter
    row_cnt = non_gutter.sum(axis=1)
    col_cnt = non_gutter.sum(axis=0)
    valid_rows = np.where(row_cnt >= 4)[0]
    valid_cols = np.where(col_cnt >= 4)[0]
    if valid_rows.size == 0 or valid_cols.size == 0:
        return 0, 0, w, h

    y0, y1 = int(valid_rows[0]), int(valid_rows[-1]) + 1
    x0, x1 = int(valid_cols[0]), int(valid_cols[-1]) + 1

    # Check bottom margin strip (<= 6.5% h) for isolated scanlation credit / page number
    max_scan_y = max(32, round(0.065 * h))
    max_text_h = max(18, round(0.035 * h))
    min_gap = max(4, round(0.003 * h))
    if y1 - y0 > 0.4 * h:
        bot_start = max(y0, y1 - max_scan_y)
        clean_row = (gutter[bot_start:y1, x0:x1].mean(axis=1) >= 0.994)
        # Scan upward from the bottom edge: skip the credit text rows, find the clean gap directly ABOVE it
        seen_text = False
        text_top = y1
        run = 0
        gap_top = None
        for r_idx in range(len(clean_row) - 1, -1, -1):
            if not clean_row[r_idx]:
                if gap_top is not None:
                    break
                seen_text = True
                text_top = bot_start + r_idx
                run = 0
            else:
                if seen_text:
                    run += 1
                    gap_top = bot_start + r_idx
        if seen_text and gap_top is not None and run >= min_gap and (y1 - text_top) <= max_text_h:
            sub_ng = non_gutter[text_top:y1, x0:x1]
            ny, nx = np.where(sub_ng)
            if ny.size > 0:
                strip_w = int(nx.max() - nx.min() + 1)
                if strip_w < 0.72 * (x1 - x0):
                    y1 = gap_top

        # Symmetric check for top margin page numbers / chapter header credits
        top_end = min(y1, y0 + max_scan_y)
        clean_top = (gutter[y0:top_end, x0:x1].mean(axis=1) >= 0.994)
        seen_text = False
        text_bot = y0
        run = 0
        gap_bot = None
        for r_idx in range(len(clean_top)):
            if not clean_top[r_idx]:
                if gap_bot is not None:
                    break
                seen_text = True
                text_bot = y0 + r_idx + 1
                run = 0
            else:
                if seen_text:
                    run += 1
                    gap_bot = y0 + r_idx + 1
        if seen_text and gap_bot is not None and run >= min_gap and (text_bot - y0) <= max_text_h:
            sub_ng = non_gutter[y0:text_bot, x0:x1]
            ny, nx = np.where(sub_ng)
            if ny.size > 0:
                strip_w = int(nx.max() - nx.min() + 1)
                if strip_w < 0.55 * (x1 - x0):
                    y0 = gap_bot

    return max(0, x0 - 1), max(0, y0 - 1), min(w, x1 + 1), min(h, y1 + 1)


def _edge_evidence(gray: np.ndarray, gutter: np.ndarray, polarity: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute directional step+ink edge maps AND strict drawn-ink line maps (h_lines, v_lines, h_ink, v_ink)."""
    h, w = gray.shape
    hl_len = max(24, round(0.065 * w))
    vl_len = max(24, round(0.048 * h))

    non_g = (~gutter).astype(np.uint8)
    h_step = np.zeros((h, w), dtype=np.uint8)
    v_step = np.zeros((h, w), dtype=np.uint8)
    h_step[1:, :] = (non_g[1:, :] != non_g[:-1, :]).astype(np.uint8)
    v_step[:, 1:] = (non_g[:, 1:] != non_g[:, :-1]).astype(np.uint8)
    h_step_lines = _morph_open(_morph_close(h_step, 5, 3), hl_len, 1) > 0
    v_step_lines = _morph_open(_morph_close(v_step, 3, 5), 1, vl_len) > 0

    if polarity == "white":
        dark = (gray < 140).astype(np.uint8)
        h_ink = _morph_open(_morph_close(dark, 3, 3), hl_len, 1) > 0
        v_ink = _morph_open(_morph_close(dark, 3, 3), 1, vl_len) > 0
        return (
            (h_ink | h_step_lines).astype(np.uint8),
            (v_ink | v_step_lines).astype(np.uint8),
            h_ink.astype(np.uint8),
            v_ink.astype(np.uint8),
        )

    return (
        h_step_lines.astype(np.uint8),
        v_step_lines.astype(np.uint8),
        h_step_lines.astype(np.uint8),
        v_step_lines.astype(np.uint8),
    )


class _Ctx:
    """Shared per-page image context."""
    def __init__(
        self,
        gray: np.ndarray,
        gutter: np.ndarray,
        polarity: str,
        h_lines: np.ndarray,
        v_lines: np.ndarray,
        h_ink: np.ndarray,
        v_ink: np.ndarray,
    ):
        self.gray = gray
        self.gutter = gutter
        self.non_gutter = ~gutter
        self.polarity = polarity
        self.h_lines = h_lines
        self.v_lines = v_lines
        self.h_ink = h_ink
        self.v_ink = v_ink
        self.h, self.w = gray.shape
        self.min_w = max(55, round(0.085 * self.w))
        self.min_h = max(55, round(0.055 * self.h))
        self.min_area = round(0.018 * self.w * self.h)
        self.min_ink = round(0.004 * self.w * self.h)
        self.bridged_ops = []


def _region_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _tighten_mask(mask: np.ndarray, ctx: _Ctx) -> np.ndarray:
    """Trim pure empty gutter borders around a region without losing any non-gutter art."""
    ng = mask & ctx.non_gutter
    bb = _region_bbox(ng)
    if bb is None:
        return mask
    x0, y0, x1, y1 = bb
    x0 = max(0, x0 - 1)
    y0 = max(0, y0 - 1)
    x1 = min(ctx.w, x1 + 1)
    y1 = min(ctx.h, y1 + 1)
    out = np.zeros_like(mask, dtype=bool)
    out[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    return out


def _is_atomic_closed_frame(mask: np.ndarray, ctx: _Ctx) -> bool:
    """Return True if region is 1 single enclosed drawn manga frame (no internal broken panel borders)."""
    ng = mask & ctx.non_gutter
    bb = _region_bbox(ng)
    if bb is None:
        return True
    x0, y0, x1, y1 = bb
    rw, rh = x1 - x0, y1 - y0
    sub_hl = ctx.h_ink[y0:y1, x0:x1]
    sub_vl = ctx.v_ink[y0:y1, x0:x1]
    band_y = max(5, min(14, rh // 10))
    band_x = max(5, min(14, rw // 10))
    top_cov = float(sub_hl[:band_y, :].any(axis=0).mean())
    bot_cov = float(sub_hl[-band_y:, :].any(axis=0).mean())
    left_cov = float(sub_vl[:, :band_x].any(axis=1).mean())
    right_cov = float(sub_vl[:, -band_x:].any(axis=1).mean())
    covs = sorted((top_cov, bot_cov, left_cov, right_cov))
    # Case 1: All 4 sides framed (allowing a pop-out head/bubble across up to ~60% of 1 side when other 3 sides >= 78%)
    four_sided = (covs[0] >= 0.38 and covs[1] >= 0.78 and covs[2] >= 0.85) or (
        covs[0] >= 0.50 and covs[1] >= 0.72 and covs[2] >= 0.82
    )
    # Case 2: Open-top landscape/sky panel (e.g. Zashisu 005 Row 1, Aztec 016 Row 1): bottom, left, right >= 80%
    open_top_sky = (bot_cov >= 0.80 and left_cov >= 0.78 and right_cov >= 0.78 and
                    float((ctx.gray[y0:min(y1, y0 + max(24, rh // 6)), x0:x1] >= 220).mean()) > 0.55)
    if not (four_sided or open_top_sky):
        return False

    # Do NOT treat a stacked 2-row or 2-col container as atomic if its outer parallel borders BOTH break
    # simultaneously at an internal white/black gutter gap >= 5px!
    min_gap = max(5, round(0.004 * min(ctx.w, ctx.h)))
    # Check horizontal breaks in left & right borders
    lw_gap = ~(sub_vl[:, :band_x].any(axis=1))
    rw_gap = ~(sub_vl[:, -band_x:].any(axis=1))
    lr_break = lw_gap & rw_gap
    if int(lr_break[ctx.min_h:-ctx.min_h].sum()) >= min_gap:
        p = np.concatenate(([False], lr_break, [False]))
        st = np.where(~p[:-1] & p[1:])[0]
        en = np.where(p[:-1] & ~p[1:])[0]
        for s, e in zip(st, en):
            if e - s >= min_gap and s > ctx.min_h and (rh - e) > ctx.min_h:
                return False

    # Check vertical breaks in top & bottom borders
    tw_gap = ~(sub_hl[:band_y, :].any(axis=0))
    bw_gap = ~(sub_hl[-band_y:, :].any(axis=0))
    tb_break = tw_gap & bw_gap
    if int(tb_break[ctx.min_w:-ctx.min_w].sum()) >= min_gap:
        p = np.concatenate(([False], tb_break, [False]))
        st = np.where(~p[:-1] & p[1:])[0]
        en = np.where(p[:-1] & ~p[1:])[0]
        for s, e in zip(st, en):
            if e - s >= min_gap and s > ctx.min_w and (rw - e) > ctx.min_w:
                return False

    return True


def _is_floating_text_strip(mask: np.ndarray, ctx: _Ctx) -> bool:
    """Return True if region is an unframed thin text strip (e.g. 'MARCH 18, 11:29 AM')."""
    bb = _region_bbox(mask & ctx.non_gutter)
    if bb is None:
        return True
    x0, y0, x1, y1 = bb
    rw, rh = x1 - x0, y1 - y0
    if rh > max(68, round(0.072 * ctx.h)):
        return False
    hl_cov = float(ctx.h_lines[y0:y1, x0:x1].any(axis=0).mean())
    vl_cov = float(ctx.v_lines[y0:y1, x0:x1].any(axis=1).mean())
    if hl_cov > 0.30 or vl_cov > 0.35:
        return False
    if _has_bubble_interior(ctx.gray, mask):
        return False
    return True


def _valid_child(mask: np.ndarray, ctx: _Ctx) -> bool:
    ng = mask & ctx.non_gutter
    ink = int(ng.sum())
    if ink < ctx.min_ink:
        return False
    bb = _region_bbox(ng)
    if bb is None:
        return False
    x0, y0, x1, y1 = bb
    rw, rh = x1 - x0, y1 - y0
    return rw >= ctx.min_w and rh >= ctx.min_h and rw * rh >= ctx.min_area


def _find_clean_cut(mask: np.ndarray, ctx: _Ctx, axis: int):
    """Find best clean full-span orthogonal gutter corridor along axis (0=H split y, 1=V split x)."""
    bb = _region_bbox(mask & ctx.non_gutter)
    if bb is None:
        return None
    x0, y0, x1, y1 = bb
    rw, rh = x1 - x0, y1 - y0
    if axis == 1 and rh < 0.12 * ctx.h:
        # Never slice a narrow horizontal text/timestamp row vertically into word/letter fragments
        return None

    sub_mask = mask[y0:y1, x0:x1]
    sub_ng = ctx.non_gutter[y0:y1, x0:x1] & sub_mask

    min_gutter_thick = max(6, round(0.0045 * min(ctx.w, ctx.h)))
    if axis == 0:
        span_counts = sub_mask.sum(axis=1)
        ink_counts = sub_ng.sum(axis=1)
        # Strict clean gutter row: <= 1 stray px and NO continuous vertical frame line crossing it
        vline_cross = (ctx.v_lines[y0:y1, x0:x1] & sub_mask).sum(axis=1)
        clean = (span_counts > 0) & (ink_counts <= 1) & (vline_cross == 0)
        lo = max(14, round(0.018 * ctx.h))
        hi = rh - lo
        length = rh
        offset = y0
        line_map = ctx.h_lines[y0:y1, x0:x1]
    else:
        span_counts = sub_mask.sum(axis=0)
        ink_counts = sub_ng.sum(axis=0)
        hline_cross = (ctx.h_lines[y0:y1, x0:x1] & sub_mask).sum(axis=0)
        clean = (span_counts > 0) & (ink_counts <= 1) & (hline_cross == 0)
        lo = max(24, round(0.045 * ctx.w))
        hi = rw - lo
        length = rw
        offset = x0
        line_map = ctx.v_lines[y0:y1, x0:x1]

    if hi <= lo:
        return None

    padded = np.concatenate(([False], clean, [False]))
    starts = np.where(~padded[:-1] & padded[1:])[0]
    ends = np.where(padded[:-1] & ~padded[1:])[0]

    best = None
    best_score = -1.0
    edge_win = max(10, round(0.010 * ctx.h))
    for rs, re_ in zip(starts.tolist(), ends.tolist()):
        thick = re_ - rs
        if thick < min_gutter_thick or re_ <= lo or rs >= hi:
            continue

        # Must have real panel border / strong art edge flanking at least one side of the gutter
        # (protects bright sky inside a panel or sparse top margin of borderless splash pages)
        if axis == 0:
            side1_line = float(line_map[max(0, rs - edge_win):rs, :].any(axis=0).mean()) if rs > 0 else 0.0
            side2_line = float(line_map[re_:min(length, re_ + edge_win), :].any(axis=0).mean()) if re_ < length else 0.0
        else:
            side1_line = float(line_map[:, max(0, rs - edge_win):rs].any(axis=1).mean()) if rs > 0 else 0.0
            side2_line = float(line_map[:, re_:min(length, re_ + edge_win)].any(axis=1).mean()) if re_ < length else 0.0

        mid = (rs + re_) // 2
        g0 = offset + rs
        g1 = offset + re_
        m1 = np.zeros_like(mask, dtype=bool)
        m2 = np.zeros_like(mask, dtype=bool)
        if axis == 0:
            m1[:g0, :] = mask[:g0, :]
            m2[g1:, :] = mask[g1:, :]
        else:
            m1[:, :g0] = mask[:, :g0]
            m2[:, g1:] = mask[:, g1:]

        f1 = _is_floating_text_strip(m1, ctx)
        f2 = _is_floating_text_strip(m2, ctx)
        if f1 and f2:
            continue
        if axis == 0 and (f1 or f2):
            # Allow floating inter-panel timestamp strips ("MARCH 18, 11:29 AM") even if Rio's hair sits
            # between the clean gap and the next panel border, preventing border_support from blocking it!
            if f1 and _valid_child(m2, ctx):
                score = 10000.0 + thick
                if score > best_score:
                    best_score = score
                    best = ("attach_to_second", axis, g0, g1, mask)
            elif f2 and _valid_child(m1, ctx):
                score = 10000.0 + thick
                if score > best_score:
                    best_score = score
                    best = ("attach_to_first", axis, g0, g1, mask)
            continue
        elif axis == 1 and (f1 or f2):
            continue

        border_support = max(side1_line, side2_line)
        if border_support < 0.28:
            continue

        # Never detach a small unframed open sky/cloud cap or top hair-popout sliver
        if axis == 0:
            sub1_ng = m1 & ctx.non_gutter
            bb1 = _region_bbox(sub1_ng)
            if bb1 is not None and (bb1[3] - bb1[1]) < max(240, round(0.145 * ctx.h)):
                if float(ctx.h_ink[bb1[1]:bb1[1] + 12, bb1[0]:bb1[2]].any(axis=0).mean()) < 0.22:
                    if float(ctx.v_ink[bb1[1]:bb1[3], bb1[0]:bb1[2]].any(axis=1).mean()) < 0.25:
                        if not _has_bubble_interior(ctx.gray, m1):
                            continue

        if _valid_child(m1, ctx) and _valid_child(m2, ctx):
            score = thick * (1.0 + border_support) * (1.0 + 0.15 * (1.0 - abs(mid / max(1, length) - 0.5)))
            if score > best_score:
                best_score = score
                best = ("split", axis, g0, g1, (m1, m2))

    return best


def _find_slanted_cut(mask: np.ndarray, ctx: _Ctx):
    """Detect slanted clean diagonal gutters (+-2 deg to +-24 deg) with vectorized fast projection."""
    bb = _region_bbox(mask & ctx.non_gutter)
    if bb is None:
        return None
    x0, y0, x1, y1 = bb
    rw, rh = x1 - x0, y1 - y0
    if rw < 0.30 * ctx.w or rh < 0.18 * ctx.h:
        return None

    s = 4
    sw = max(8, rw // s)
    sh = max(8, rh // s)
    sub_m = cv2.resize(mask[y0:y1, x0:x1].astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    sub_ng = cv2.resize((mask & ctx.non_gutter)[y0:y1, x0:x1].astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    sub_hl = cv2.resize(_dilate(ctx.h_lines[y0:y1, x0:x1], 5), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    sub_vl = cv2.resize(_dilate(ctx.v_lines[y0:y1, x0:x1], 5), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0

    xs_grid = (np.arange(sw) - sw / 2.0)[None, :]
    ys_grid = (np.arange(sh) - sh / 2.0)[:, None]

    best_cand = None
    best_score = -1.0
    slopes = [float(k) for k in np.linspace(-0.42, 0.42, 17) if abs(k) >= 0.04]

    for s_dir, grid_a, grid_b, edge_ds, span_sz in (
        ("h", ys_grid, xs_grid, sub_hl, sw),
        ("v", xs_grid, ys_grid, sub_vl, sh),
    ):
        for k in slopes:
            proj = grid_a - k * grid_b
            pmin = int(np.floor(proj.min()))
            idx = np.round(proj).astype(np.int32) - pmin
            nbins = int(idx.max()) + 1
            tot = np.bincount(idx[sub_m].ravel(), minlength=nbins)
            ink = np.bincount(idx[sub_ng].ravel(), minlength=nbins)
            edg = np.bincount(idx[edge_ds].ravel(), minlength=nbins)
            # Clean diagonal gutter bin: >= 45% span wide and <= 1% ink (zero solid crossings)
            clean = (tot >= span_sz * 0.45) & (ink <= 0)
            padded = np.concatenate(([False], clean, [False]))
            starts = np.where(~padded[:-1] & padded[1:])[0]
            ends = np.where(padded[:-1] & ~padded[1:])[0]
            for st, en in zip(starts.tolist(), ends.tolist()):
                run = en - st
                if run < 2 or st < 4 or en > nbins - 4:
                    continue
                flank_lo = max(0, st - 3)
                flank_hi = min(nbins, en + 3)
                edge_support = float(edg[flank_lo:flank_hi].max()) / max(1, span_sz)
                if edge_support < 0.35:
                    continue
                c_lo = pmin + st
                c_hi = pmin + en - 1
                score = run * (1.0 + edge_support)
                if score > best_score:
                    best_score = score
                    best_cand = (s_dir, k, c_lo, c_hi)

    if best_cand is None:
        return None

    # Check full resolution along the winning slant to make sure it's not an unframed interior texture
    s_dir, slope, c_lo, c_hi = best_cand
    fy, fx = np.ogrid[0:ctx.h, 0:ctx.w]
    if s_dir == "h":
        yc_mid = ((c_lo + c_hi) * 0.5) * s + (y0 + y1) * 0.5
        cx_full = (x0 + x1) * 0.5
        dist = (fy - yc_mid) - slope * (fx - cx_full)
    else:
        xc_mid = ((c_lo + c_hi) * 0.5) * s + (x0 + x1) * 0.5
        cy_full = (y0 + y1) * 0.5
        dist = (fx - xc_mid) - slope * (fy - cy_full)
    half_gap = max(2.5, ((c_hi - c_lo + 1) * s) * 0.5)
    corridor = mask & (np.abs(dist) <= half_gap)
    if int(corridor.sum()) == 0 or float((corridor & ctx.non_gutter).sum()) / max(1, int(corridor.sum())) > 0.03:
        return None
    m1 = mask & (dist < -half_gap)
    m2 = mask & (dist > half_gap)
    if _valid_child(m1, ctx) and _valid_child(m2, ctx):
        return (s_dir, m1, m2)
    return None


def _box_filter_1d_rows(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast vectorized sliding-window ANY along axis 0 via integer cumsum."""
    k = 2 * radius + 1
    padded = np.pad(arr.astype(np.int32), ((radius, radius), (0, 0)), mode="constant")
    cs = np.cumsum(padded, axis=0)
    cs = np.vstack([np.zeros((1, arr.shape[1]), dtype=np.int32), cs])
    return (cs[k:] - cs[:-k]) > 0


def _valid_bridged_child(mask: np.ndarray, ctx: _Ctx) -> bool:
    """Stricter child check for bridged cuts: prevents tiny corner slivers & standalone speech bubbles."""
    if not _valid_child(mask, ctx):
        return False
    bb = _region_bbox(mask & ctx.non_gutter)
    if bb is None:
        return False
    x0, y0, x1, y1 = bb
    rw, rh = x1 - x0, y1 - y0
    area = rw * rh
    page_area = ctx.w * ctx.h
    # Reject tiny corner/finger slivers (unless it's a wide horizontal strip reaction panel >= 50% width)
    if area < 0.045 * page_area and rw < 0.50 * ctx.w:
        return False
    # Reject standalone floating speech bubble / narration box detached from surrounding art
    if area < 0.09 * page_area:
        sub_g = ctx.gray[y0:y1, x0:x1]
        sub_m = mask[y0:y1, x0:x1]
        bright_ratio = float(((sub_g >= 232) & sub_m).mean())
        hl_cov = float(ctx.h_ink[y0:y1, x0:x1].any(axis=0).mean())
        vl_cov = float(ctx.v_ink[y0:y1, x0:x1].any(axis=1).mean())
        # A real narrow panel has strong art/shading (bright < 0.58) OR drawn frame borders on top/bottom/left/right
        if bright_ratio > 0.62 and min(hl_cov, vl_cov) < 0.45:
            return False
    return True


def _is_framed_strip(mask: np.ndarray, ctx: _Ctx, axis: int) -> bool:
    """Require a narrow outer strip (<13.5% H or <15% W) to have drawn panel borders rather than unframed bleed art."""
    bb = _region_bbox(mask & ctx.non_gutter)
    if bb is None:
        return False
    x0, y0, x1, y1 = bb
    bw, bh = x1 - x0, y1 - y0
    by_b = max(4, min(10, bh // 8))
    bx_b = max(4, min(10, bw // 8))
    top_b = float(ctx.h_ink[y0:y0 + by_b, x0:x1].any(axis=0).mean())
    bot_b = float(ctx.h_ink[y1 - by_b:y1, x0:x1].any(axis=0).mean())
    lef_b = float(ctx.v_ink[y0:y1, x0:x0 + bx_b].any(axis=1).mean())
    rig_b = float(ctx.v_ink[y0:y1, x1 - bx_b:x1].any(axis=1).mean())
    if axis == 0:
        return (top_b >= 0.55 and bot_b >= 0.55) and (lef_b >= 0.45 or rig_b >= 0.45)
    return (lef_b >= 0.55 and rig_b >= 0.55) and (top_b >= 0.45 or bot_b >= 0.45)


def _find_bridged_cut(mask: np.ndarray, ctx: _Ctx, axis: int):
    """Vectorized bridged divider finder requiring dual-flank drawn borders around a gutter and broken orthogonal walls."""
    bb = _region_bbox(mask & ctx.non_gutter)
    if bb is None:
        return None
    x0, y0, x1, y1 = bb
    rw, rh = x1 - x0, y1 - y0
    if rw < 0.22 * ctx.w or rh < 0.13 * ctx.h:
        return None

    sub_m = mask[y0:y1, x0:x1]
    sub_g = (ctx.gutter[y0:y1, x0:x1] & sub_m)
    # Use STRICT drawn ink borders (h_ink / v_ink) for bridged cuts so curved shoulders/halftone steps never fake borders
    sub_hl = (ctx.h_ink[y0:y1, x0:x1] & sub_m)
    sub_vl = (ctx.v_ink[y0:y1, x0:x1] & sub_m)

    if axis == 0:
        lo = max(round(0.085 * ctx.h), ctx.min_h)
        hi = rh - lo
        if hi <= lo:
            return None
        g_win = _box_filter_1d_rows(sub_g, 2)
        b_win = _box_filter_1d_rows(sub_hl, 8)
        hl_tight = _box_filter_1d_rows(sub_hl, 2).mean(axis=1)
        # Dual-flank check: panel border above gutter (`side_a`) AND panel border below gutter (`side_b`)
        # Separately shifted by +-6px so a SINGLE horizontal line/chrome bar inside a panel doesn't pretend to be a 2-sided gutter!
        side_a = np.zeros_like(sub_hl, dtype=bool)
        side_b = np.zeros_like(sub_hl, dtype=bool)
        side_a[10:, :] = _box_filter_1d_rows(sub_hl, 4)[:-10, :]
        side_b[:-10, :] = _box_filter_1d_rows(sub_hl, 4)[10:, :]
        dual_frac = np.minimum(side_a.mean(axis=1), side_b.mean(axis=1))
        g_frac = g_win.mean(axis=1)
        b_near = b_win.mean(axis=1)
        gb_align = (g_win & b_win).mean(axis=1)
        # Exact row check (radius=0) for outer wall continuity so a >=8px white gutter gap NEVER looks continuous;
        # an unbroken single-side outer vertical border blocks horizontal interior splits unless a full-span divider crosses it.
        w_band = min(14, max(6, rw // 10))
        lw = sub_vl[:, :w_band].any(axis=1)
        rw_wall = sub_vl[:, rw - w_band:].any(axis=1)
        wall_cont = (lw | rw_wall) & (hl_tight < 0.85)
        edge_gutter = np.ones(rh, dtype=bool)
        length = rh
        offset = y0
    else:
        lo = max(round(0.135 * ctx.w), ctx.min_w)
        hi = rw - lo
        if hi <= lo:
            return None
        g_win = _box_filter_1d_rows(sub_g.T, 2).T
        b_win = _box_filter_1d_rows(sub_vl.T, 8).T
        side_a = np.zeros_like(sub_vl, dtype=bool)
        side_b = np.zeros_like(sub_vl, dtype=bool)
        side_a[:, 10:] = _box_filter_1d_rows(sub_vl.T, 4).T[:, :-10]
        side_b[:, :-10] = _box_filter_1d_rows(sub_vl.T, 4).T[:, 10:]
        dual_frac = np.minimum(side_a.mean(axis=0), side_b.mean(axis=0))
        g_frac = g_win.mean(axis=0)
        b_near = b_win.mean(axis=0)
        gb_align = (g_win & b_win).mean(axis=0)
        h_band = min(14, max(6, rh // 10))
        tw = sub_hl[:h_band, :].any(axis=0)
        bw_wall = sub_hl[rh - h_band:, :].any(axis=0)
        wall_cont = _box_filter_1d_rows(tw[:, None], 1)[:, 0] | _box_filter_1d_rows(bw_wall[:, None], 1)[:, 0]
        edge_gutter = (
            sub_g[:max(16, rh // 5), :].any(axis=0) |
            sub_g[rh - max(16, rh // 5):, :].any(axis=0)
        )
        length = rw
        offset = x0

    # Require either strong dual-flank drawn borders (>=0.42 on BOTH sides) OR an unmistakable full-span
    # panel border line (b_near >= 0.78 with g >= 0.24, or b_near >= 0.62 with g >= 0.62) + broken perp walls
    border_ok = ((dual_frac >= 0.39) & (g_frac >= 0.45)) | ((b_near >= 0.78) & (g_frac >= 0.24)) | ((b_near >= 0.58) & (g_frac >= 0.60))
    valid = border_ok & (gb_align >= 0.24) & (~wall_cont) & edge_gutter
    cand = np.where(valid)[0]
    cand = cand[(cand >= lo) & (cand < hi)]
    if cand.size == 0:
        return None

    scores = g_frac[cand] * 0.50 + gb_align[cand] * 0.95 + b_near[cand] * 0.35
    order_idx = np.argsort(-scores)
    tried = []
    best = None
    best_score = -1.0

    for idx in order_idx:
        c = int(cand[idx])
        if any(abs(c - tc) < 18 for tc in tried):
            continue
        tried.append(c)
        if len(tried) > 8:
            break

        c_lo = max(lo, c - 5)
        c_hi = min(hi, c + 6)
        if axis == 0:
            local_g = sub_g[c_lo:c_hi, :].mean(axis=1)
        else:
            local_g = sub_g[:, c_lo:c_hi].mean(axis=0)
        best_local = c_lo + int(np.argmax(local_g))
        cut = offset + best_local

        m1 = mask.copy()
        m2 = mask.copy()
        if axis == 0:
            m1[cut:, :] = False
            m2[:cut, :] = False
        else:
            m1[:, cut:] = False
            m2[:, :cut] = False

        if not (_valid_bridged_child(m1, ctx) and _valid_bridged_child(m2, ctx)):
            continue

        b1 = _region_bbox(m1 & ctx.non_gutter)
        b2 = _region_bbox(m2 & ctx.non_gutter)
        if b1 is None or b2 is None:
            continue
        if axis == 0:
            if (b1[3] - b1[1] < 0.135 * ctx.h and not _is_framed_strip(m1, ctx, 0)):
                continue
            if (b2[3] - b2[1] < 0.135 * ctx.h and not _is_framed_strip(m2, ctx, 0)):
                continue
        else:
            if (b1[2] - b1[0] < 0.15 * ctx.w and not _is_framed_strip(m1, ctx, 1)):
                continue
            if (b2[2] - b2[0] < 0.15 * ctx.w and not _is_framed_strip(m2, ctx, 1)):
                continue

        # Anti-narration-box guard: ensure cut doesn't just carve a tiny isolated box edge on white page
        # (both children must contain dark ink beyond a single narrow text box if borders are sparse)
        sc = float(scores[idx])
        if sc > best_score:
            best_score = sc
            best = (axis, cut, m1, m2)

    return best


def _closed_frame_fallback(mask: np.ndarray, ctx: _Ctx):
    """If region has >=2 disjoint closed framed panels covering >=88% of region non-gutter ink, split them."""
    bb = _region_bbox(mask & ctx.non_gutter)
    if bb is None:
        return None
    x0, y0, x1, y1 = bb
    rw, rh = x1 - x0, y1 - y0
    if rw * rh < 0.16 * ctx.w * ctx.h:
        return None
    sub_ink = (ctx.gray[y0:y1, x0:x1] < 123) & mask[y0:y1, x0:x1]
    padded = np.pad(sub_ink, 1)
    sub_ink &= padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
    min_h = max(5, round(0.030 * ctx.h))
    min_w = max(10, round(0.105 * ctx.w))
    _, labels, stats = _cc_stats(sub_ink.astype(np.uint8))
    keep = (stats[:, 2] >= min_w) | (stats[:, 3] >= min_h)
    keep[0] = False
    fmask = keep[labels].astype(np.uint8)
    k = max(3, round(ctx.w * 0.002) * 2 + 1)
    closed = _morph_close(fmask, k, k)
    cn, _, cstats = _cc_stats(closed)
    panels = []
    total_ink = int((mask & ctx.non_gutter).sum())
    for i in range(1, cn):
        bx, by, bw, bh, area = cstats[i]
        if bw < ctx.min_w or bh < ctx.min_h or bw * bh < ctx.min_area or area < 0.64 * (bw + bh):
            continue
        ax0, ay0, ax1, ay1 = x0 + bx, y0 + by, x0 + bx + bw, y0 + by + bh
        # Verify at least 3 sides have genuine straight drawn borders (rejects curved speech bubbles / faces)
        by_b = max(4, min(10, bh // 10))
        bx_b = max(4, min(10, bw // 10))
        sides = [
            float(ctx.h_ink[ay0:ay0 + by_b, ax0:ax1].any(axis=0).mean()),
            float(ctx.h_ink[ay1 - by_b:ay1, ax0:ax1].any(axis=0).mean()),
            float(ctx.v_ink[ay0:ay1, ax0:ax0 + bx_b].any(axis=1).mean()),
            float(ctx.v_ink[ay0:ay1, ax1 - bx_b:ax1].any(axis=1).mean()),
        ]
        if sum(s >= 0.45 for s in sides) < 3:
            continue
        pm = np.zeros_like(mask, dtype=bool)
        pm[ay0:ay1, ax0:ax1] = True
        pm &= mask
        panels.append((ax0, ay0, ax1, ay1, pm))
    outer = [
        u for u in panels
        if not any(v is not u and v[0] <= u[0] and v[1] <= u[1] and v[2] >= u[2] and v[3] >= u[3] for v in panels)
    ]
    if len(outer) < 2:
        return None
    union = np.zeros_like(mask, dtype=bool)
    for _, _, _, _, pm in outer:
        union |= pm
    cov = float((union & ctx.non_gutter).sum()) / max(1, total_ink)
    if cov < 0.88:
        return None
    return [pm for _, _, _, _, pm in outer]


def _partition(mask: np.ndarray, ctx: _Ctx, depth: int = 0) -> list[dict]:
    """Recursively partition region in strict Japanese RTL order, returning leaf mask dicts."""
    if depth > 12:
        return [{"mask": _tighten_mask(mask, ctx)}]

    # 1) Pass A1: Clean horizontal first (manga top-to-bottom priority), then clean vertical
    for axis in (0, 1):
        res = _find_clean_cut(mask, ctx, axis)
        if res is not None:
            kind = res[0]
            if kind == "split":
                _, _, g0, g1, (m1, m2) = res
                # If m2 begins with an unframed floating timestamp strip ("MARCH 18, 11:29 AM"), absorb it into m1!
                if axis == 0:
                    sub_r = _find_clean_cut(m2, ctx, 0)
                    if sub_r is not None and sub_r[0] == "attach_to_second":
                        _, _, sg0, sg1, _ = sub_r
                        m1[g0:sg0, :] = mask[g0:sg0, :]
                        m2[:sg1, :] = False
                c1 = _partition(m1, ctx, depth + 1)
                c2 = _partition(m2, ctx, depth + 1)
                return (c1 + c2) if axis == 0 else (c2 + c1)
            elif kind in ("attach_to_first", "attach_to_second"):
                _, _, g0, g1, _ = res
                if kind == "attach_to_second":
                    rest = np.zeros_like(mask, dtype=bool)
                    rest[g1:, :] = mask[g1:, :]
                    strip = np.zeros_like(mask, dtype=bool)
                    strip[:g0, :] = mask[:g0, :]
                    leaves = _partition(rest, ctx, depth + 1)
                    if leaves:
                        leaves[0]["mask"] |= strip
                    return leaves
                else:
                    rest = np.zeros_like(mask, dtype=bool)
                    rest[:g0, :] = mask[:g0, :]
                    strip = np.zeros_like(mask, dtype=bool)
                    strip[g1:, :] = mask[g1:, :]
                    leaves = _partition(rest, ctx, depth + 1)
                    if leaves:
                        leaves[-1]["mask"] |= strip
                    return leaves

    # Guard: if already a single closed outer manga frame with NO internal broken borders, stop BEFORE slanted/bridged splits!
    if depth > 0 and _is_atomic_closed_frame(mask, ctx):
        return [{"mask": _tighten_mask(mask, ctx)}]

    # 2) Pass A2: Clean slanted / diagonal gutters
    slanted = _find_slanted_cut(mask, ctx) if depth <= 4 else None
    if slanted is not None:
        s_dir, m1, m2 = slanted
        c1 = _partition(m1, ctx, depth + 1)
        c2 = _partition(m2, ctx, depth + 1)
        return (c1 + c2) if s_dir == "h" else (c2 + c1)

    # 3) Pass B: Bridged horizontal first, then bridged vertical
    for axis in (0, 1):
        bres = _find_bridged_cut(mask, ctx, axis)
        if bres is not None:
            _, cut, m1, m2 = bres
            ctx.bridged_ops.append((axis, cut, mask.copy()))
            c1 = _partition(m1, ctx, depth + 1)
            c2 = _partition(m2, ctx, depth + 1)
            return (c1 + c2) if axis == 0 else (c2 + c1)

    # 4) Pass C: Disjoint closed-frame L/T fallback
    closed_leaves = _closed_frame_fallback(mask, ctx)
    if closed_leaves is not None:
        return [{"mask": _tighten_mask(pm, ctx)} for pm in closed_leaves]

    return [{"mask": _tighten_mask(mask, ctx)}]


def _rescue_straddling_bubbles(leaves: list[dict], ctx: _Ctx) -> None:
    """Detect enclosed speech bubbles straddling bridged cut boundaries and union them whole onto owning panel."""
    if len(leaves) < 2 or not ctx.bridged_ops:
        return

    dark = (ctx.gray < 175).astype(np.uint8)
    closed_dark = _morph_close(dark, 3, 3)
    bright = ((ctx.gray >= 225) & (closed_dark == 0)).astype(np.uint8)
    bn, blabels, bstats = _cc_stats(bright)

    min_b_area = round(0.0012 * ctx.w * ctx.h)
    max_b_area = round(0.085 * ctx.w * ctx.h)

    for bi in range(1, bn):
        bx, by, bw, bh, area = bstats[bi]
        if area < min_b_area or area > max_b_area or bw < 20 or bh < 20:
            continue
        if bx <= 2 or by <= 2 or bx + bw >= ctx.w - 2 or by + bh >= ctx.h - 2:
            continue
        bmask = np.zeros((ctx.h, ctx.w), dtype=bool)
        bmask[by:by + bh, bx:bx + bw] = (blabels[by:by + bh, bx:bx + bw] == bi)
        full_b = np.zeros((ctx.h, ctx.w), dtype=bool)
        y0 = max(0, by - 5)
        y1 = min(ctx.h, by + bh + 5)
        x0 = max(0, bx - 5)
        x1 = min(ctx.w, bx + bw + 5)
        full_b[y0:y1, x0:x1] = _dilate(bmask[y0:y1, x0:x1].astype(np.uint8), 9) > 0

        overlaps = []
        for idx, lf in enumerate(leaves):
            ov = int((lf["mask"] & full_b).sum())
            if ov > 0:
                overlaps.append((ov, idx))
        if len(overlaps) < 2:
            continue
        overlaps.sort(reverse=True)
        _, owner_idx = overlaps[0]
        second_ov, _ = overlaps[1]
        total_b = int(full_b.sum())
        if second_ov < max(40, round(0.06 * total_b)):
            continue
        leaves[owner_idx]["mask"] |= full_b


def _rescue_popout_art(leaves: list[dict], ctx: _Ctx) -> None:
    """Rescue protruding hair/heads/hands that cross a bridged cut surrounded by gutter halo."""
    if len(leaves) < 2 or not ctx.bridged_ops:
        return

    max_depth_y = max(24, round(0.085 * ctx.h))
    max_depth_x = max(24, round(0.085 * ctx.w))
    frame_bars = _dilate((ctx.h_ink | ctx.v_ink).astype(np.uint8), 3) > 0

    def _safe_union(owner: dict, full_comp: np.ndarray) -> None:
        if int((owner["mask"] & full_comp).sum()) <= 80:
            return
        for lf in leaves:
            if lf is owner:
                continue
            l_area = max(1, int(lf["mask"].sum()))
            if int((lf["mask"] & full_comp).sum()) > 0.12 * l_area:
                return
        owner["mask"] |= full_comp

    for axis, cut, _region_mask in ctx.bridged_ops:
        if axis == 0:
            above = [lf for lf in leaves if _region_bbox(lf["mask"]) and abs(_region_bbox(lf["mask"])[3] - cut) <= 8]
            below = [lf for lf in leaves if _region_bbox(lf["mask"]) and abs(_region_bbox(lf["mask"])[1] - cut) <= 8]
            if not above or not below:
                continue
            win_y0 = max(0, cut - max_depth_y)
            win_y1 = min(ctx.h, cut + max_depth_y)
            rel_cut = cut - win_y0
            fb = frame_bars[win_y0:win_y1, :].copy()
            fb[max(0, rel_cut - 3):min(win_y1 - win_y0, rel_cut + 4), :] = False
            win_ng = (ctx.non_gutter[win_y0:win_y1, :] & (~fb)).astype(np.uint8)
            cn, clabels, cstats = _cc_stats(win_ng)
            for ci in range(1, cn):
                cx, cy, cw, ch, area = cstats[ci]
                if cw < 10 or cw > 0.38 * ctx.w or area > 0.03 * ctx.w * ctx.h:
                    continue
                if not (cy < rel_cut - 5 and cy + ch > rel_cut + 5):
                    continue
                cmask = clabels[cy:cy + ch, cx:cx + cw] == ci
                touches_top = (cy == 0)
                touches_bot = (cy + ch >= win_y1 - win_y0 - 1)
                if touches_bot and not touches_top:
                    full_comp = np.zeros((ctx.h, ctx.w), dtype=bool)
                    full_comp[win_y0 + cy:win_y0 + cy + ch, cx:cx + cw] = cmask
                    best_b = max(below, key=lambda lf: int((lf["mask"] & full_comp).sum()))
                    _safe_union(best_b, full_comp)
                elif touches_top and not touches_bot:
                    full_comp = np.zeros((ctx.h, ctx.w), dtype=bool)
                    full_comp[win_y0 + cy:win_y0 + cy + ch, cx:cx + cw] = cmask
                    best_a = max(above, key=lambda lf: int((lf["mask"] & full_comp).sum()))
                    _safe_union(best_a, full_comp)
        else:
            left = [lf for lf in leaves if _region_bbox(lf["mask"]) and abs(_region_bbox(lf["mask"])[2] - cut) <= 8]
            right = [lf for lf in leaves if _region_bbox(lf["mask"]) and abs(_region_bbox(lf["mask"])[0] - cut) <= 8]
            if not left or not right:
                continue
            win_x0 = max(0, cut - max_depth_x)
            win_x1 = min(ctx.w, cut + max_depth_x)
            rel_cut = cut - win_x0
            fb = frame_bars[:, win_x0:win_x1].copy()
            fb[:, max(0, rel_cut - 3):min(win_x1 - win_x0, rel_cut + 4)] = False
            win_ng = (ctx.non_gutter[:, win_x0:win_x1] & (~fb)).astype(np.uint8)
            cn, clabels, cstats = _cc_stats(win_ng)
            for ci in range(1, cn):
                cx, cy, cw, ch, area = cstats[ci]
                if ch < 10 or ch > 0.38 * ctx.h or area > 0.03 * ctx.w * ctx.h:
                    continue
                if not (cx < rel_cut - 5 and cx + cw > rel_cut + 5):
                    continue
                cmask = clabels[cy:cy + ch, cx:cx + cw] == ci
                touches_left = (cx == 0)
                touches_right = (cx + cw >= win_x1 - win_x0 - 1)
                if touches_right and not touches_left:
                    full_comp = np.zeros((ctx.h, ctx.w), dtype=bool)
                    full_comp[cy:cy + ch, win_x0 + cx:win_x0 + cx + cw] = cmask
                    best_r = max(right, key=lambda lf: int((lf["mask"] & full_comp).sum()))
                    _safe_union(best_r, full_comp)
                elif touches_left and not touches_right:
                    full_comp = np.zeros((ctx.h, ctx.w), dtype=bool)
                    full_comp[cy:cy + ch, win_x0 + cx:win_x0 + cx + cw] = cmask
                    best_l = max(left, key=lambda lf: int((lf["mask"] & full_comp).sum()))
                    _safe_union(best_l, full_comp)


def _mask_to_poly(mask: np.ndarray) -> tuple[int, int, int, int, list | None]:
    """Convert a boolean region mask into (l, t, r, b, poly_or_None)."""
    bb = _region_bbox(mask)
    if bb is None:
        return 0, 0, 0, 0, None
    l, t, r, b = bb
    sub = mask[t:b, l:r]
    bbox_area = max(1, (r - l) * (b - t))
    fill = float(sub.sum()) / bbox_area
    if fill >= 0.965:
        return l, t, r, b, None
    if ENGINE != "OpenCV":
        return l, t, r, b, None
    u8 = np.pad(sub.astype(np.uint8), 2)
    closed = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cs, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return l, t, r, b, None
    c = max(cs, key=cv2.contourArea)
    poly = cv2.approxPolyDP(c, 2.5, True).reshape(-1, 2)
    if 3 <= len(poly) <= 48:
        pts = [(max(0, int(x) + l - 2), max(0, int(y) + t - 2)) for x, y in poly]
        pl, pt, pr, pb = bounds(pts)
        return pl, pt, pr, pb, pts
    return l, t, r, b, None


def _is_pure_graphic_divider(mask: np.ndarray, ctx: _Ctx) -> bool:
    """Reject solid black/white decorative graphic bars containing no speech bubble or subject texture."""
    bb = _region_bbox(mask)
    if bb is None:
        return True
    l, t, r, b = bb
    sub_g = ctx.gray[t:b, l:r]
    sub_m = mask[t:b, l:r]
    vals = sub_g[sub_m]
    if vals.size == 0:
        return True
    if _has_bubble_interior(ctx.gray, mask):
        return False
    near_black = float((vals <= 26).mean())
    near_white = float((vals >= 235).mean())
    # Two-tone solid black + white slanted bar slivers (like 071.jpg diagonal bars) have no midtone artwork
    midtone = float(((vals > 26) & (vals < 235)).mean())
    if (near_black > 0.88 or near_white > 0.94 or (near_black > 0.65 and midtone < 0.025)):
        return True
    return False


def detect(im, group=True, preset=""):
    W, H = im.size
    if preset in LAYOUTS and abs(W / H - 1114 / 1600) < 0.004:
        return [[(round(x * W / 1114), round(y * H / 1600)) for x, y in p] for p in LAYOUTS[preset]]

    scaled = im.copy()
    scaled.thumbnail((1100, 1950))
    w, h = scaled.size
    grey_im = Image.new("L", (w, h), 255)
    grey_im.paste(scaled.convert("L"), mask=scaled.getchannel("A"))
    gray = np.asarray(grey_im, dtype=np.uint8)

    polarity, gutter, _grad = _detect_polarity(gray)
    ax0, ay0, ax1, ay1 = _find_active_bounds(gray, gutter)
    h_lines, v_lines, h_ink, v_ink = _edge_evidence(gray, gutter, polarity)
    ctx = _Ctx(gray, gutter, polarity, h_lines, v_lines, h_ink, v_ink)

    root_mask = np.zeros((h, w), dtype=bool)
    root_mask[ay0:ay1, ax0:ax1] = True

    leaves = _partition(root_mask, ctx)

    kept = [lf for lf in leaves if not _is_pure_graphic_divider(lf["mask"], ctx)]
    if kept:
        leaves = kept

    _rescue_straddling_bubbles(leaves, ctx)
    _rescue_popout_art(leaves, ctx)

    boxes = []
    for lf in leaves:
        l, t, r, b, poly = _mask_to_poly(lf["mask"])
        if r - l < w * 0.03 or b - t < h * 0.03:
            continue
        boxes.append((l, t, r, b, poly))

    if not boxes:
        boxes = [(ax0, ay0, ax1, ay1, None)]

    if group:
        boxes = group_strips(boxes, w, h, gray=gray)

    ordered = order(boxes)
    return [
        [
            (round(max(0, min(w, x)) * W / w), round(max(0, min(h, y)) * H / h))
            for x, y in (poly or rectangle(max(0, l), max(0, t), min(w, r), min(h, b)))
        ]
        for l, t, r, b, poly in ordered
    ]


def crop(im, p):
    l, t, r, b = bounds(p)
    if r <= l or b <= t:
        raise ValueError("Empty outline")
    out = im.crop((l, t, r, b))
    mask = Image.new("L", out.size)
    ImageDraw.Draw(mask).polygon([(x - l, y - t) for x, y in p], fill=255)
    out.putalpha(ImageChops.multiply(out.getchannel("A"), mask))
    return out


def export(paths, folder, edits, group, presets):
    dest = Path(folder) / datetime.now().strftime("Panels_%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True)
    errors = []
    total = 0
    for i, path in enumerate(paths, 1):
        try:
            im = read(path)
            panels = edits[path] if path in edits else detect(im, group, path.stem if presets else "")
            if not panels:
                raise ValueError("No panels found. Draw outlines manually.")
            for j, p in enumerate(panels, 1):
                crop(im, p).save(dest / f"{i:04}_{path.stem}_P{j:02}.png")
                total += 1
        except Exception as exc:
            errors.append(f"{path.name} - {exc}")
    if errors:
        (dest / "Review.txt").write_text("\n".join(errors), encoding="utf8")
    return dest, total, errors


def desktop(start=None):
    import tkinter as tk
    from tkinter import ttk, filedialog as fd, messagebox as msg
    from PIL import ImageTk
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(max_workers=1)
    root = tk.Tk()
    root.title("Manga Slicer v2   /   " + ENGINE)
    root.geometry("1100x820")
    side = ttk.Frame(root, padding=12)
    side.pack(side="left", fill="y")
    c = tk.Canvas(root, bg="#17212c", highlightthickness=0)
    c.pack(fill="both", expand=True)

    class Editor:
        def __init__(self):
            self.paths = []
            self.edits = {}
            self.history = {}
            self.i = self.sel = 0
            self.drag = self.draft = self.im = None
            self.group = tk.BooleanVar(value=True)
            self.preset = tk.BooleanVar()
            self.note = tk.StringVar(value="Choose a chapter folder to begin.")
            self.zoom = tk.DoubleVar(value=1)
            ttk.Label(side, text="Manga Slicer v2", font=("Segoe UI", 18, "bold")).pack(anchor="w")

            def button(label, fn):
                w = ttk.Button(side, text=label, command=fn)
                w.pack(fill="x", pady=2)
                return w

            button("Open chapter folder", lambda: self.load(fd.askdirectory()))
            button(
                "Choose image files",
                lambda: self.load(fd.askopenfilenames(filetypes=[("Pages", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.avif")])),
            )
            ttk.Checkbutton(side, text="Group narrow strips", variable=self.group, command=self.settings).pack(anchor="w")
            ttk.Checkbutton(side, text="Use 007-011 and 013 layouts", variable=self.preset, command=self.settings).pack(anchor="w")
            self.pages = ttk.Combobox(side, state="readonly", width=30)
            self.pages.pack(fill="x", pady=4)
            self.pages.bind("<<ComboboxSelected>>", lambda e: self.show(self.pages.current()))
            nav = ttk.Frame(side)
            nav.pack(fill="x")
            for step, name in [(-1, "Previous"), (1, "Next")]:
                ttk.Button(nav, text=name, command=lambda s=step: self.show(self.i + s)).pack(side="left", expand=True, fill="x")
            button("Recalculate this page", self.redetect)
            self.list = tk.Listbox(side, height=6, selectmode="extended", exportselection=False)
            self.list.pack(fill="x", pady=5)
            self.list.bind("<<ListboxSelect>>", self.choose)
            button("Merge selected  -  Shift + click", self.merge)
            bar = ttk.Frame(side)
            bar.pack(fill="x")
            for title, k in [("Earlier", -1), ("Later", 1)]:
                ttk.Button(bar, text=title, command=lambda v=k: self.move(v)).pack(side="left", fill="x", expand=True)
            button("Draw polygon  /  Finish", self.polygon)
            button("Delete selected", self.delete)
            button("Undo", self.undo)
            ttk.Label(side, text="Zoom   -   Right-drag to pan").pack(anchor="w")
            ttk.Scale(side, from_=1, to=4, variable=self.zoom, command=lambda v: self.draw()).pack(fill="x")
            button("Save selected PNG", self.single)
            self.batch = button("Export entire chapter", self.batch_save)
            ttk.Label(side, textvariable=self.note, wraplength=230).pack(anchor="w", pady=5)
            c.bind("<Configure>", lambda e: self.draw())
            c.bind("<Button-1>", self.click)
            c.bind("<B1-Motion>", self.motion)
            c.bind("<ButtonRelease-1>", lambda e: setattr(self, "drag", None))
            c.bind("<Button-3>", lambda e: c.scan_mark(e.x, e.y))
            c.bind("<B3-Motion>", lambda e: c.scan_dragto(e.x, e.y, gain=1))
            root.bind("<Escape>", lambda e: self.cancel())
            root.bind("<Control-z>", lambda e: self.undo())
            root.bind("<Return>", lambda e: self.polygon() if self.draft is not None else None)

        def load(self, source):
            if not source:
                return
            paths = (
                files(source)
                if isinstance(source, (str, Path))
                else sorted(map(Path, source), key=lambda p: [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", p.name)])
            )
            if not paths:
                return msg.showinfo("No pages", "No supported images found.")
            if self.edits and not msg.askyesno("Open chapter", "Discard current session edits?"):
                return
            self.paths = paths
            self.edits = {}
            self.history = {}
            self.im = None
            self.cached = None
            self.pages["values"] = [p.name for p in paths]
            self.show(0)

        def show(self, i):
            if not 0 <= i < len(self.paths):
                return
            self.i = i
            self.pages.current(i)
            self.path = self.paths[i]
            self.draft = self.drag = None
            self.sel = 0
            self.zoom.set(1)
            c.xview_moveto(0)
            c.yview_moveto(0)
            try:
                self.im = read(self.path)
                self.p = self.edits.get(self.path)
                if self.p is None:
                    self.p = self.auto()
                self.refresh()
                self.note.set(f"{i+1} of {len(self.paths)}   -   {len(self.p)} panels. Drag dots to adjust corners. Esc cancels drawing.")
            except Exception as ex:
                self.im = None
                c.delete("all")
                self.list.delete(0, "end")
                self.note.set(str(ex))

        def settings(self):
            if self.im and self.path not in self.edits and self.draft is None:
                self.p = self.auto()
                self.refresh()
                self.note.set(f"{len(self.p)} panels. Updated all unedited pages.")
            else:
                self.note.set("Settings apply to unedited pages. Recalculate to replace manual edits.")

        def auto(self):
            return detect(self.im, self.group.get(), self.path.stem if self.preset.get() else "")

        def remember(self):
            h = self.history.setdefault(self.path, [])
            h.append(deepcopy(self.p))
            del h[:-30]
            self.edits[self.path] = self.p

        def redetect(self):
            if self.im:
                self.remember()
                self.p[:] = self.auto()
                self.sel = 0
                self.cancel()
                self.refresh()

        def undo(self):
            if not self.im:
                return
            if self.draft is not None:
                if self.draft:
                    self.draft.pop()
                else:
                    self.draft = None
                self.draw()
            elif self.history.get(self.path):
                self.p[:] = self.history[self.path].pop()
                self.refresh()

        def refresh(self):
            self.sel = max(0, min(self.sel, len(self.p) - 1))
            self.list.delete(0, "end")
            for i in range(len(self.p)):
                self.list.insert("end", f"Panel {i+1:02}")
            self.list.selection_set(self.sel)
            self.list.see(self.sel)
            self.draw()

        def choose(self, e):
            ids = self.list.curselection()
            if ids:
                self.sel = ids[0]
                self.draw()

        def draw(self):
            if not self.im:
                return
            w, h = self.im.size
            self.s = max(0.01, min((c.winfo_width() - 24) / w, (c.winfo_height() - 24) / h) * self.zoom.get())
            size = (max(1, round(w * self.s)), max(1, round(h * self.s)))
            self.ox = max(12, (c.winfo_width() - size[0]) // 2)
            self.oy = max(12, (c.winfo_height() - size[1]) // 2)
            if getattr(self, "cached", None) != (self.path, size):
                self.photo = ImageTk.PhotoImage(self.im.resize(size, Image.Resampling.BILINEAR))
                self.cached = (self.path, size)
            c.delete("all")
            c.config(scrollregion=(0, 0, size[0] + 2 * self.ox, size[1] + 2 * self.oy))
            c.create_image(self.ox, self.oy, image=self.photo, anchor="nw")
            for i, p in enumerate(self.p + [self.draft]):
                if not p:
                    continue
                pts = [(x * self.s + self.ox, y * self.s + self.oy) for x, y in p]
                active = i in self.list.curselection() or i == len(self.p)
                color = "#1687ff" if active else "#00b681"
                if i < len(self.p):
                    c.create_polygon(pts, outline=color, fill="", width=2, tags=("panel" + str(i),))
                    x, y = pts[0]
                    c.create_rectangle(x, y, x + 24, y + 22, fill=color, outline="")
                    c.create_text(x + 12, y + 11, text=str(i + 1), fill="white")
                elif len(p) > 1:
                    c.create_line(pts, fill=color, width=2)
                if active:
                    for x, y in pts:
                        c.create_oval(x - 5, y - 5, x + 5, y + 5, fill=color, outline="white")

        def point(self, e):
            return (
                max(0, min(self.im.width, round((c.canvasx(e.x) - self.ox) / self.s))),
                max(0, min(self.im.height, round((c.canvasy(e.y) - self.oy) / self.s))),
            )

        def click(self, e):
            if not self.im:
                return
            x, y = self.point(e)
            if self.draft is not None:
                self.draft.append((x, y))
                self.draw()
                return
            if self.p:
                for j, (a, b) in enumerate(self.p[self.sel]):
                    if ((a - x) ** 2 + (b - y) ** 2) * self.s**2 < 100:
                        self.remember()
                        self.drag = j
                        return
            for i, p in enumerate(self.p):
                l, t, r, b = bounds(p)
                if l <= x <= r and t <= y <= b:
                    self.sel = i
                    self.refresh()
                    return

        def motion(self, e):
            if self.drag is not None:
                self.p[self.sel][self.drag] = self.point(e)
                self.draw()

        def polygon(self):
            if not self.im:
                return
            if self.draft is None:
                self.draft = []
                self.note.set("Click around the border. Enter finishes. Esc cancels.")
            elif len(self.draft) >= 3:
                self.remember()
                self.sel = len(self.p)
                self.p.append(self.draft)
                self.cancel()
                self.refresh()

        def cancel(self):
            self.draft = self.drag = None
            self.note.set("Ready")
            self.draw()

        def merge(self):
            ids = self.list.curselection()
            if len(ids) < 2:
                self.note.set("Shift-click a range in the panel list first.")
                return
            self.remember()
            self.sel = ids[0]
            merged = rectangle(*bounds([pt for i in ids for pt in self.p[i]]))
            for i in reversed(ids):
                self.p.pop(i)
            self.p.insert(self.sel, merged)
            self.refresh()

        def delete(self):
            if self.list.curselection():
                self.remember()
                for i in reversed(self.list.curselection()):
                    self.p.pop(i)
                self.refresh()

        def move(self, k):
            if self.im and 0 <= self.sel + k < len(self.p):
                self.remember()
                self.p.insert(self.sel + k, self.p.pop(self.sel))
                self.sel += k
                self.refresh()

        def single(self):
            if self.im and self.p:
                path = fd.asksaveasfilename(defaultextension=".png", initialfile=f"{self.path.stem}_P{self.sel+1:02}.png")
                if path:
                    crop(self.im, self.p[self.sel]).save(path, format="PNG")

        def batch_save(self):
            if not self.paths:
                return
            if self.draft is not None:
                return self.note.set("Finish the polygon or press Esc first.")
            folder = fd.askdirectory(title="Choose destination for a new panels folder")
            if not folder:
                return
            self.batch.config(state="disabled")
            self.note.set("Exporting current chapter...")
            job = pool.submit(export, self.paths, folder, deepcopy(self.edits), self.group.get(), self.preset.get())

            def poll():
                if not job.done():
                    root.after(120, poll)
                    return
                self.batch.config(state="normal")
                try:
                    dest, count, errors = job.result()
                    self.note.set(f"{count} panels saved.")
                    msg.showinfo("Export", f"{count} PNGs saved in {dest}" + (f"\nCheck Review.txt for {len(errors)} pages." if errors else ""))
                except Exception as exc:
                    msg.showerror("Export", str(exc))

            poll()

    app = Editor()
    if start:
        app.load(start)
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open the editor or use --batch FOLDER --out DEST")
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--separate", action="store_true")
    parser.add_argument("--presets", action="store_true")
    args = parser.parse_args()
    if args.batch:
        pages = files(args.batch)
        if not pages:
            parser.error("No pages in folder")
        dest, count, errors = export(pages, args.out or args.batch, {}, not args.separate, args.presets)
        print(count, "panels in", dest)
        if errors:
            print(*errors, sep="\n")
            sys.exit(1)
    else:
        desktop()
