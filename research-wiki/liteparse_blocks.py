"""Column-aware markdown renderer for LiteParse layout blocks.

LiteParse's own markdown renderer orders lines across the full page width,
which interleaves two-column journal layouts mid-sentence. ``extract_blocks``
returns classified blocks with per-column bounding boxes instead, so this
module re-sorts them: detect the vertical whitespace gutter, split the page
into horizontal bands at gutter-spanning blocks (figures, full-width tables),
and emit left column then right column inside each band.
"""
from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

TEXT_KINDS = {"paragraph", "heading", "list_item", "code", "table", "merged_table", "grid_fallback"}
SKIP_KINDS = {"page_header", "page_footer", "figure", "rule"}
# Tables span column widths and would flatten the coverage profile,
# so gutter detection uses only narrow text blocks.
_GUTTER_KINDS = TEXT_KINDS - {"table", "merged_table"}
_CAPTION_RE = re.compile(r"^(?:Fig\.?|Figure|Extended Data|Table|SIT-\d+)\b")
_SENTENCE_END_RE = re.compile(r"[.!?:;\"'\)\]]\s*$")


def _bbox(b):
    return b.bbox


def _find_gutter(blocks, page_w: float) -> Optional[float]:
    """Widest low-coverage vertical band in the middle 50% of the page.

    Ignores wide spanning blocks (> 55% page_w) such as full-width titles or
    two-line figure captions so they do not mask genuine column gutters below them.
    """
    all_text = [b for b in blocks if b.kind in _GUTTER_KINDS and _bbox(b)]
    text_blocks = [b for b in all_text if _bbox(b).width <= page_w * 0.55]
    if len(text_blocks) < 2:
        return None
    if len(text_blocks) < 4:
        # Allow a clean 2-column split with 2-3 blocks only when both sides are true column widths.
        if not all(_bbox(b).width >= page_w * 0.25 for b in text_blocks):
            return None
    lo, hi = int(page_w * 0.22), int(page_w * 0.78)
    if hi <= lo:
        return None
    covs = {}
    for x in range(lo, hi, 2):
        covs[x] = sum(1 for b in text_blocks
                      if _bbox(b).x <= x < _bbox(b).x + _bbox(b).width)
    best_x = min(covs, key=covs.get)
    mean_cov = sum(covs.values()) / len(covs)
    if covs[best_x] > max(1, 0.4 * mean_cov):
        return None
    left_n = sum(1 for b in text_blocks
                 if _bbox(b).x + _bbox(b).width / 2 < best_x)
    right_n = sum(1 for b in text_blocks
                  if _bbox(b).x + _bbox(b).width / 2 >= best_x)
    if left_n < 1 or right_n < 1:
        return None
    if len(text_blocks) >= 4 and (left_n < 2 or right_n < 2):
        return None
    return float(best_x)


def _find_gutters_recursive(blocks, x_lo: float, x_hi: float) -> List[List[Any]]:
    """Find clean non-overlapping vertical column slices (supports 2-col and 3-col bands)."""
    if len(blocks) < 2 or (x_hi - x_lo) < 160.0:
        return [blocks]
    band_w = x_hi - x_lo

    def _side_substantive(side: List[Any]) -> bool:
        if any(_bbox(b).width >= 0.16 * band_w or getattr(b, "kind", "") == "table" for b in side):
            return True
        return sum(len((getattr(b, "text", None) or "").strip()) for b in side) >= 45

    lo = int(x_lo + 0.15 * band_w)
    hi = int(x_hi - 0.15 * band_w)
    best_x = None
    best_span = -1
    cur_start = None

    def _consider_gap(start: int, end: int) -> None:
        nonlocal best_x, best_span
        span = end - start
        if span <= best_span:
            return
        mid = (start + end) / 2.0
        left = [b for b in blocks if _bbox(b).x + _bbox(b).width <= mid + 2.0]
        right = [b for b in blocks if _bbox(b).x >= mid - 2.0]
        if left and right and len(left) + len(right) == len(blocks) and _side_substantive(left) and _side_substantive(right):
            best_span = span
            best_x = mid

    for x in range(lo, hi + 1, 2):
        hit = any(_bbox(b).x + 1.0 < x < _bbox(b).x + _bbox(b).width - 1.0 for b in blocks)
        if not hit:
            if cur_start is None:
                cur_start = x
        else:
            if cur_start is not None:
                _consider_gap(cur_start, x - 2)
                cur_start = None
    if cur_start is not None:
        _consider_gap(cur_start, hi)
    if best_x is not None and best_span >= 8:
        left = [b for b in blocks if _bbox(b).x + _bbox(b).width <= best_x + 2.0]
        right = [b for b in blocks if _bbox(b).x >= best_x - 2.0]
        if left and right and len(left) + len(right) == len(blocks):
            return (
                _find_gutters_recursive(left, x_lo, best_x)
                + _find_gutters_recursive(right, best_x, x_hi)
            )
    return [blocks]


def _sort_same_baseline_rows(blocks: List[Any]) -> List[Any]:
    """Sort blocks top-to-bottom while keeping same-baseline fragments left-to-right."""
    if len(blocks) <= 1:
        return list(blocks)
    by_y = sorted(blocks, key=lambda b: (_bbox(b).y, _bbox(b).x))
    rows: List[List[Any]] = []
    for b in by_y:
        bb = _bbox(b)
        by0, by1 = bb.y, bb.y + max(1.0, bb.height)
        placed = False
        for row in reversed(rows[-5:]):
            ry0 = min(_bbox(x).y for x in row)
            ry1 = max(_bbox(x).y + max(1.0, _bbox(x).height) for x in row)
            ov = min(ry1, by1) - max(ry0, by0)
            mh = min(ry1 - ry0, by1 - by0)
            if mh > 0 and ov >= 0.45 * mh:
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])
    out = []
    for row in rows:
        row.sort(key=lambda b: _bbox(b).x)
        out.extend(row)
    return out


def _defer_floats_across_columns(cols: List[List[Any]]) -> List[Any]:
    """Defer single-column bottom/top floats when a sentence clearly continues across columns."""
    if len(cols) < 2:
        return [b for c in cols for b in c]

    def _is_tbl(b) -> bool:
        return b.kind in ("table", "merged_table")

    def _is_cap(b) -> bool:
        return bool(_CAPTION_RE.match((getattr(b, "text", "") or "").strip()))

    def _is_float_item(b, after_table: bool) -> bool:
        t = (getattr(b, "text", "") or "").strip()
        if _is_tbl(b) or _is_cap(b):
            return True
        if after_table and (re.match(r"^[a-c*†‡1]\s*[A-Z]", t) or len(t) < 420):
            return True
        return False

    ordered = [list(c) for c in cols]
    for ci in range(len(ordered) - 1):
        left = ordered[ci]
        right = ordered[ci + 1]
        if not left or not right:
            continue

        # Left column trailing float bundle (table + caption + footnote) below incomplete prose
        last_tbl_idx = max((k for k, bk in enumerate(left) if _is_tbl(bk)), default=None)
        if last_tbl_idx is not None:
            after_blocks = left[last_tbl_idx + 1 :]
            if all(_is_float_item(bk, after_table=True) for bk in after_blocks):
                start_float_idx = last_tbl_idx
                while start_float_idx > 0 and _is_float_item(left[start_float_idx - 1], after_table=False):
                    start_float_idx -= 1
                if start_float_idx > 0:
                    trailing = left[start_float_idx:]
                    prose_idx = start_float_idx - 1
                    l_txt = (getattr(left[prose_idx], "text", "") or "").strip()
                    r_prose = next((rb for rb in right if not _is_tbl(rb) and not _is_cap(rb)), None)
                    if l_txt and not _SENTENCE_END_RE.search(l_txt) and r_prose:
                        r_txt = (getattr(r_prose, "text", "") or "").strip()
                        if r_txt and r_txt[0].islower():
                            ordered[ci] = left[:start_float_idx]
                            ins = right.index(r_prose) + 1
                            ordered[ci + 1] = right[:ins] + trailing + right[ins:]
                            continue

        # Right column top float caption/table right after incomplete left-column sentence
        l_last = left[-1]
        l_txt = (getattr(l_last, "text", "") or "").strip()
        if not _is_tbl(l_last) and not _is_cap(l_last) and l_txt and not _SENTENCE_END_RE.search(l_txt):
            top_float = []
            first_prose = None
            for k, rk in enumerate(right):
                if _is_tbl(rk) or _is_cap(rk):
                    top_float.append(rk)
                else:
                    first_prose = k
                    break
            if top_float and first_prose is not None:
                r_txt = (getattr(right[first_prose], "text", "") or "").strip()
                if r_txt and r_txt[0].islower():
                    ordered[ci + 1] = [right[first_prose]] + top_float + right[first_prose + 1 :]

    return [b for c in ordered for b in c]


def _spans_gutter(b, gx: float) -> bool:
    bb = _bbox(b)
    return bb.x < gx < bb.x + bb.width


def _column_sort(blocks, gx: float, page_w: float = 612.0):
    if not blocks:
        return []
    slices = _find_gutters_recursive(blocks, 0.0, page_w)
    if len(slices) >= 2:
        sorted_slices = [_sort_same_baseline_rows(sl) for sl in slices]
        return _defer_floats_across_columns(sorted_slices)
    left = _sort_same_baseline_rows([b for b in blocks if _bbox(b).x + _bbox(b).width / 2 < gx])
    right = _sort_same_baseline_rows([b for b in blocks if _bbox(b).x + _bbox(b).width / 2 >= gx])
    return _defer_floats_across_columns([left, right])


def _inside_region(bb, regions) -> bool:
    cx = bb.x + bb.width / 2
    cy = bb.y + bb.height / 2
    return any(r.x <= cx <= r.x + r.width and r.y <= cy <= r.y + r.height
               for r in regions)


def _dilate(r, d: float):
    return SimpleNamespace(x=r.x - d, y=r.y - d,
                           width=r.width + 2 * d, height=r.height + 2 * d)


def _merge_regions(rects, gap: float):
    """Merge bbox-like rects whose edges come within `gap` pts — figure
    panels arrive as many tiny blocks; labels sit in the gaps between them."""
    rects = [SimpleNamespace(x=r.x, y=r.y, width=r.width, height=r.height)
             for r in rects]
    merged = True
    while merged:
        merged = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                a, b = rects[i], rects[j]
                if (a.x - gap <= b.x + b.width and b.x - gap <= a.x + a.width
                        and a.y - gap <= b.y + b.height
                        and b.y - gap <= a.y + a.height):
                    x0, y0 = min(a.x, b.x), min(a.y, b.y)
                    x1 = max(a.x + a.width, b.x + b.width)
                    y1 = max(a.y + a.height, b.y + b.height)
                    rects[i] = SimpleNamespace(x=x0, y=y0,
                                               width=x1 - x0, height=y1 - y0)
                    del rects[j]
                    merged = True
                    break
            if merged:
                break
    return rects


def _resort_page(blocks, page_w: float):
    """XY-cut-lite: horizontal bands split by gutter-spanning blocks;
    inside each band, left column then right column."""
    fig_rects = [_bbox(b) for b in blocks if b.kind == "figure" and _bbox(b)]
    fig_regions = _merge_regions(fig_rects, 20.0)
    # Union bbox of all figure blocks covers the whole figure assembly,
    # including label gutters that panel-level merge misses. Small blocks
    # (h<=18pt) inside it are figure-internal labels/axis text; captions
    # and body text are taller or sit outside the zone.
    fig_zone = None
    if fig_rects:
        x0 = min(r.x for r in fig_rects)
        y0 = min(r.y for r in fig_rects)
        x1 = max(r.x + r.width for r in fig_rects)
        y1 = max(r.y + r.height for r in fig_rects)
        fig_zone = _dilate(SimpleNamespace(x=x0, y=y0,
                                           width=x1 - x0, height=y1 - y0), 15.0)
    caption_re = re.compile(r"^(Fig\.?|Figure|Extended Data|Table)\s")

    # Figure labels also arrive as clusters of tiny standalone blocks
    # (axis numbers, panel titles, genotype strings) scattered around the
    # figure zone — including areas with no raster figure block. They are
    # short, small, and densely packed; body paragraphs and reference
    # entries are larger or longer, so they don't match all three tests.
    small_pts = []
    for b in blocks:
        if b.kind in SKIP_KINDS or not _bbox(b):
            continue
        bb = _bbox(b)
        t = (getattr(b, "text", "") or "").strip()
        if bb.height <= 18.0 and len(t) <= 60:
            small_pts.append((bb.x + bb.width / 2, bb.y + bb.height / 2))

    def _cluster_junk(b) -> bool:
        if fig_zone is None or len(small_pts) < 4:
            return False
        bb = _bbox(b)
        cx, cy = bb.x + bb.width / 2, bb.y + bb.height / 2
        zx0 = fig_zone.x - 70.0
        zx1 = fig_zone.x + fig_zone.width + 70.0
        zy0 = fig_zone.y - 15.0
        zy1 = fig_zone.y + fig_zone.height + 15.0
        if not (zx0 <= cx <= zx1 and zy0 <= cy <= zy1):
            return False
        neighbors = sum(1 for x, y in small_pts
                        if (x - cx) ** 2 + (y - cy) ** 2 < 55.0 ** 2) - 1
        return neighbors >= 3

    def _fig_junk(b) -> bool:
        bb = _bbox(b)
        text = (getattr(b, "text", "") or "").strip()
        if caption_re.match(text):
            return False
        if fig_regions and _inside_region(bb, fig_regions):
            return True
        if (bb.height <= 18.0 and fig_zone is not None
                and _inside_region(bb, [fig_zone])):
            return True
        return _cluster_junk(b)

    usable = [b for b in blocks
              if b.kind not in SKIP_KINDS and _bbox(b)
              and not _fig_junk(b)]
    gx = _find_gutter(usable, page_w)
    if gx is None:
        return _sort_same_baseline_rows(usable)

    spans = sorted([b for b in usable if _spans_gutter(b, gx)],
                   key=lambda b: _bbox(b).y)
    bands = [[] for _ in range(len(spans) + 1)]
    for b in usable:
        if _spans_gutter(b, gx):
            continue
        ymid = _bbox(b).y + _bbox(b).height / 2
        idx = sum(1 for s in spans
                  if _bbox(s).y + _bbox(s).height <= ymid)
        bands[min(idx, len(spans))].append(b)

    out = []
    for i, band in enumerate(bands):
        out.extend(_column_sort(band, gx, page_w))
        if i < len(spans):
            out.append(spans[i])
    return out


def _cell_text(c) -> str:
    t = getattr(c, "text", None)
    if t is None and isinstance(c, dict):
        t = c.get("text", "")
    return re.sub(r"\s+", " ", str(t or "")).strip().replace("|", "\\|")


def _render_block(b) -> str:
    k = b.kind
    if k == "heading":
        lvl = max(1, min(6, getattr(b, "level", 2) or 2))
        return "#" * lvl + " " + (getattr(b, "text", "") or "").strip()
    if k in ("paragraph", "grid_fallback"):
        text = (getattr(b, "text", "") or "").strip()
        if getattr(b, "bold", False):
            text = f"**{text}**"
        elif getattr(b, "italic", False):
            text = f"*{text}*"
        return text
    if k == "list_item":
        marker = getattr(b, "marker", None) or (
            "1." if getattr(b, "ordered", False) else "-")
        return f"{marker} {(getattr(b, 'text', '') or '').strip()}"
    if k == "code":
        lines = getattr(b, "lines", None) or [getattr(b, "text", "") or ""]
        lang = getattr(b, "lang", "") or ""
        return f"```{lang}\n" + "\n".join(lines) + "\n```"
    if k in ("table", "merged_table"):
        header = getattr(b, "header", None) or []
        rows = getattr(b, "rows", None) or []
        ncol = max([len(header)] + [len(r) for r in rows] or [0])
        if ncol == 0:
            return ""
        lines = []
        if header:
            hdr = list(header) + [""] * (ncol - len(header))
            lines.append("| " + " | ".join(_cell_text(c) for c in hdr) + " |")
            lines.append("|" + "---|" * ncol)
        elif rows:
            lines.append("| " + " | ".join([""] * ncol) + " |")
            lines.append("|" + "---|" * ncol)
        for row in rows:
            row = list(row) + [""] * (ncol - len(row))
            lines.append("| " + " | ".join(_cell_text(c) for c in row) + " |")
        return "\n".join(lines)
    # Unknown/new block kinds: emit text rather than silently dropping content.
    # shortcut: link annotations are page-level, not per-block, so [text](url)
    # syntax is not reconstructed here.
    return (getattr(b, "text", "") or "").strip()


def render_page(pg, use_blocks: bool = True) -> str:
    blocks = getattr(pg, "blocks", None) if use_blocks else None
    if not blocks:
        # No block decomposition for this page — keep LiteParse's own render.
        return (getattr(pg, "markdown", "") or "").strip()
    ordered = _resort_page(blocks, getattr(pg, "width", 612.0) or 612.0)
    parts = [_render_block(b) for b in ordered]
    md = "\n\n".join(p for p in parts if p)
    if not md:
        # Every block was skipped (e.g. figure-only page) — keep native render.
        return (getattr(pg, "markdown", "") or "").strip()
    return md


def pages_to_markdown(pages: List, use_blocks: bool = True) -> str:
    rendered = []
    for pg in pages:
        md = render_page(pg, use_blocks=use_blocks)
        if md:
            rendered.append(md)
    return "\n\n-----\n\n".join(rendered)


def pages_to_markdown_with_diagnostics(
    pages: List, use_blocks: bool = True
) -> Tuple[str, List[Dict[str, Any]]]:
    """Render LiteParse pages with pdf_page markers and flag empty/OCR-heavy pages."""
    chunks: List[str] = []
    flagged: List[Dict[str, Any]] = []
    for idx, pg in enumerate(pages, 1):
        md = render_page(pg, use_blocks=use_blocks).strip()
        comp = getattr(pg, "complexity", None)
        comp_reasons = list(getattr(comp, "reasons", []) or []) if comp else []
        is_garbled = bool(getattr(comp, "is_garbled", False)) if comp else False
        full_img = bool(getattr(comp, "full_page_image", False)) if comp else False
        items = getattr(pg, "text_items", None) or []
        ocr_n = sum(1 for it in items if getattr(it, "confidence", None) is not None)
        ocr_ratio = (ocr_n / len(items)) if items else 0.0

        if not md:
            reason = "empty_or_image_only"
            chunks.append(f"<!-- pdf_page: {idx} status=unresolved reason={reason} -->")
            flagged.append({"page": idx, "status": "unresolved", "reason": reason, "detail": ""})
        elif is_garbled or full_img or "invisible-text-layer" in comp_reasons or ocr_ratio >= 0.45:
            reason = "ocr_or_low_fidelity_source"
            detail = f"reasons={comp_reasons},ocr_ratio={ocr_ratio:.2f}"
            chunks.append(f"<!-- pdf_page: {idx} status=low_fidelity reason={reason} -->\n\n{md}")
            flagged.append({"page": idx, "status": "low_fidelity", "reason": reason, "detail": detail})
        else:
            chunks.append(f"<!-- pdf_page: {idx} status=clean -->\n\n{md}")
    return "\n\n-----\n\n".join(chunks), flagged
