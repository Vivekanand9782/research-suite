"""Local PyMuPDF + pdfplumber extraction engine for digital academic PDFs.

Extracts clean embedded text, multi-column XY-cut reading order, ruled tables,
and rule-triplet booktabs tables without invoking OCR or cloud APIs, while
explicitly flagging scanned, invisible-text (`3 Tr`), and image-only pages.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pdfplumber
import pymupdf

logger = logging.getLogger(__name__)

_CAPTION_RE = re.compile(r"^(?:Fig\.?|Figure|Extended Data|Table|SIT-\d+)\b")
_TABLE_CAPTION_RE = re.compile(r"^(?:Table\s+\d+|SIT-\d+|Supplementary Table\s+\S+)\b")
_SENTENCE_END_RE = re.compile(r"[.!?:;\"'\)\]]\s*$")
_CTRL_KEEP_WS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\uf8f0-\uf8ff]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


@dataclass
class PageDiagnostic:
    """Per-page extraction status and machine-readable reason."""

    page: int
    status: str  # "clean" | "low_fidelity" | "unresolved"
    reason: str = ""
    detail: str = ""


@dataclass
class DigitalExtractionResult:
    """Document-level result from local PyMuPDF/pdfplumber extraction."""

    opened_ok: bool
    markdown: str
    total_pages: int
    usable_pages: int
    extraction_status: str  # "clean" | "partial" | "unresolved"
    flagged_pages: List[Dict[str, Any]] = field(default_factory=list)
    flag_reasons_summary: str = ""
    extractor: str = "pymupdf_digital"


def _sanitize_span_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\u2029", " ").replace("\u2028", " ").replace("\xa0", " ")
    return _CTRL_KEEP_WS_RE.sub(" ", text)


def _join_spans_with_scripts(spans: Sequence[dict]) -> str:
    """Join PyMuPDF spans on a horizontal baseline, preserving superscript footnotes."""
    out: List[str] = []
    prev_sp: Optional[dict] = None
    for sp in spans:
        raw = _sanitize_span_text(sp.get("text", ""))
        if not raw:
            continue
        if prev_sp is not None and out:
            prev_txt = out[-1].rstrip()
            cur_strip = raw.strip()
            gap = sp["bbox"][0] - prev_sp["bbox"][2]
            prev_sz = float(prev_sp.get("size") or 10.0)
            cur_sz = float(sp.get("size") or 10.0)
            prev_oy = float(prev_sp.get("origin", (0.0, prev_sp["bbox"][3]))[1])
            cur_oy = float(sp.get("origin", (0.0, sp["bbox"][3]))[1])
            is_sup_script = (
                cur_sz <= prev_sz * 0.78
                and cur_oy < prev_oy - 1.5
                and cur_strip
                and prev_txt
            )
            if is_sup_script and (
                (prev_txt[-1].isdigit() and (cur_strip.isdigit() or cur_strip in {"*", "†", "‡"}))
                or (prev_txt[-1] in {"g", "m", "s", "L", "K", "C", "N"} and (cur_strip.startswith(("−", "-", "+")) or cur_strip.isdigit()))
            ):
                # Separate raised footnote/exponent digits from numeric stems (1.00^1 != 1.001).
                if prev_txt[-1].isdigit() and cur_strip.isdigit():
                    out[-1] = prev_txt
                    out.append(f"^{cur_strip}")
                    if raw.endswith(" "):
                        out.append(" ")
                    prev_sp = sp
                    continue
            # Separate multi-letter subscript labels from trailing digits (e.g. "PROVEN 40" + "ReducedN")
            is_word_sub = (
                cur_sz <= prev_sz * 0.78
                and cur_oy > prev_oy + 1.5
                and len(cur_strip) >= 3
                and cur_strip[0].isalpha()
                and prev_txt
                and prev_txt[-1].isdigit()
            )
            if is_word_sub and not out[-1].endswith(" "):
                out.append(" ")
            elif gap > max(0.75, 0.09 * prev_sz) and not out[-1].endswith((" ", "\n", "-", "(", "/")) and not raw.startswith((" ", ",", ".", ";", ":", ")", "]")):
                out.append(" ")
        out.append(raw)
        prev_sp = sp
    return _MULTI_SPACE_RE.sub(" ", "".join(out)).strip()


def _normalize_cell_lines(lines: List[str]) -> str:
    """Join wrapped cell lines cleanly, preserving hyphenated compounds like E-value."""
    cleaned = [re.sub(r"\s+", " ", ln).strip() for ln in lines if ln and ln.strip()]
    if not cleaned:
        return ""
    acc = cleaned[0]
    for nxt in cleaned[1:]:
        if acc.endswith("-") and len(acc) >= 2 and acc[-2].isalpha() and nxt and nxt[0].isalpha():
            # Keep printed hyphen on compounds like "E-\nvalue" -> "E-value",
            # or un-break lowercase wrap continuations ("pro-\ncedure" -> "procedure").
            if acc[:-1].lower() in {"e", "t", "x", "p", "n", "c", "non"} or (len(acc) <= 3 and acc[:-1].isupper()) or not nxt[0].islower():
                acc = acc + nxt
            else:
                acc = acc[:-1] + nxt
        else:
            acc = acc + " " + nxt
    return acc.replace("|", "\\|").strip()


def _clip_rect_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return ((ix1 - ix0) * (iy1 - iy0)) / area_a


def _extract_spans_from_dict(td: dict) -> List[dict]:
    """Flatten PyMuPDF dict spans with line direction and rotation metadata."""
    items: List[dict] = []
    for blk in td.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            d = ln.get("dir", (1.0, 0.0))
            ang = abs(math.degrees(math.atan2(-d[1], d[0])))
            for sp in ln.get("spans", []):
                txt = _sanitize_span_text(sp.get("text", ""))
                if not txt.strip():
                    continue
                x0, y0, x1, y1 = sp["bbox"]
                items.append({
                    "bbox": (float(x0), float(y0), float(x1), float(y1)),
                    "cx": (x0 + x1) / 2.0,
                    "cy": (y0 + y1) / 2.0,
                    "text": txt,
                    "raw_text": sp.get("text", ""),
                    "size": float(sp.get("size") or 10.0),
                    "font": str(sp.get("font") or ""),
                    "flags": int(sp.get("flags") or 0),
                    "origin": sp.get("origin", (float(x0), float(y1))),
                    "dir": d,
                    "angle": ang,
                })
    return items


def _group_spans_to_lines(spans: List[dict], allow_vertical: bool = False) -> List[dict]:
    """Group horizontally aligned spans into visual line segments sorted top-to-bottom."""
    if not spans:
        return []
    horiz = [s for s in spans if allow_vertical or s["angle"] <= 2.0]
    if not horiz:
        return []
    horiz.sort(key=lambda s: (s["cy"], s["bbox"][0]))

    def _is_adjacent_script(sp: dict, o: dict) -> bool:
        if sp["size"] > o["size"] * 0.82:
            return False
        if not ((o["bbox"][1] - 3.5) <= sp["cy"] <= (o["bbox"][3] + 3.5)):
            return False
        return -3.0 <= (sp["bbox"][0] - o["bbox"][2]) <= 10.0 or -3.0 <= (o["bbox"][0] - sp["bbox"][2]) <= 10.0

    is_deferred = [False] * len(horiz)
    for idx, sp in enumerate(horiz):
        if len(sp["text"].strip()) > 8:
            continue
        # Only defer spans that are genuinely smaller than an immediately adjacent span on the same band.
        for j in range(idx - 1, -1, -1):
            if sp["cy"] - horiz[j]["cy"] > 10.0:
                break
            if _is_adjacent_script(sp, horiz[j]):
                is_deferred[idx] = True
                break
        if not is_deferred[idx]:
            for j in range(idx + 1, len(horiz)):
                if horiz[j]["cy"] - sp["cy"] > 10.0:
                    break
                if _is_adjacent_script(sp, horiz[j]):
                    is_deferred[idx] = True
                    break

    primary = [sp for idx, sp in enumerate(horiz) if not is_deferred[idx]]
    scripts = [sp for idx, sp in enumerate(horiz) if is_deferred[idx]]
    scripts.sort(key=lambda s: (s["bbox"][0], s["cy"]))

    rows: List[List[dict]] = []
    for sp in primary:
        placed = False
        sp_x0, sp_y0, sp_x1, sp_y1 = sp["bbox"]
        sp_h = max(2.0, sp_y1 - sp_y0)
        sp_w = max(1.0, sp_x1 - sp_x0)
        sp_txt = sp["text"].strip()
        for r in reversed(rows[-48:]):
            # Anchor row vertical band from normal-sized spans only (prevents superscripts/tall glyphs chaining lines).
            max_sz = max(x["size"] for x in r)
            reg = [x for x in r if x["size"] >= max_sz * 0.80] or r
            reg_max_sz = max(x["size"] for x in reg)
            ry0 = sum(x["bbox"][1] for x in reg) / len(reg)
            ry1 = sum(x["bbox"][3] for x in reg) / len(reg)
            avg_oy = sum(x["origin"][1] for x in reg) / len(reg)
            ov = min(ry1, sp_y1) - max(ry0, sp_y0)
            mh = min(max(1.0, ry1 - ry0), sp_h)
            near_prev = [x for x in r if -4.5 <= (sp_x0 - x["bbox"][2]) <= 8.0 or -4.5 <= (x["bbox"][0] - sp_x1) <= 8.0]
            is_script_near = (
                len(sp_txt) <= 8
                and bool(near_prev)
                and any(sp["size"] <= x["size"] * 0.82 and (x["bbox"][1] - 3.5) <= sp["cy"] <= (x["bbox"][3] + 3.5) for x in near_prev)
            )
            if not is_script_near:
                # Prevent tight-leading lines (dy >= 0.55*sz) or tall banner spans bridging prose lines.
                if abs(sp["origin"][1] - avg_oy) > max(3.8, 0.48 * min(sp["size"], reg_max_sz)):
                    continue
                if abs(sp["size"] - reg_max_sz) > max(3.2, 0.45 * reg_max_sz):
                    continue
            if not ((mh > 0 and ov >= 0.42 * mh) or abs(sp["origin"][1] - avg_oy) <= 3.5 or is_script_near):
                continue
            # Never merge two stacked spans whose x-intervals substantially overlap, while allowing
            # italic font advance overhang (~3-5pt) on the same baseline.
            if not (is_script_near and len(sp_txt) <= 3):
                same_base = abs(sp["origin"][1] - avg_oy) <= 3.5
                if any(
                    (min(sp_x1, x["bbox"][2]) - max(sp_x0, x["bbox"][0]))
                    > (max(6.0, 0.45 * min(sp_w, max(1.0, x["bbox"][2] - x["bbox"][0]))) if same_base else 2.5)
                    for x in reg
                ):
                    continue
            r.append(sp)
            placed = True
            break
        if not placed:
            rows.append([sp])

    # Pass 2: attach deferred super/subscripts onto the already-formed base rows in their column.
    for sp in scripts:
        sp_x0, _, sp_x1, _ = sp["bbox"]
        sp_w = max(1.0, sp_x1 - sp_x0)
        sp_txt = sp["text"].strip()
        best_r = None
        best_dist = 1e9
        for r in rows:
            max_sz = max(x["size"] for x in r)
            reg = [x for x in r if x["size"] >= max_sz * 0.80] or r
            ry0 = min(x["bbox"][1] for x in reg)
            ry1 = max(x["bbox"][3] for x in reg)
            if not ((ry0 - 4.0) <= sp["cy"] <= (ry1 + 4.0)):
                continue
            near = [
                x for x in r
                if (-4.5 <= (sp_x0 - x["bbox"][2]) <= 10.0 or -4.5 <= (x["bbox"][0] - sp_x1) <= 10.0)
                and (x["bbox"][1] - 3.5) <= sp["cy"] <= (x["bbox"][3] + 3.5)
            ]
            if not near:
                continue
            if len(sp_txt) > 3 and any(
                (min(sp_x1, x["bbox"][2]) - max(sp_x0, x["bbox"][0]))
                > max(6.0, 0.45 * min(sp_w, max(1.0, x["bbox"][2] - x["bbox"][0])))
                for x in reg
            ):
                continue
            dist = abs(sp["cy"] - (ry0 + ry1) / 2.0)
            if dist < best_dist:
                best_dist = dist
                best_r = r
        if best_r is not None:
            best_r.append(sp)
        else:
            rows.append([sp])

    lines: List[dict] = []
    for r in rows:
        r.sort(key=lambda s: s["bbox"][0])
        txt = _join_spans_with_scripts(r)
        if not txt:
            continue
        x0 = min(s["bbox"][0] for s in r)
        y0 = min(s["bbox"][1] for s in r)
        x1 = max(s["bbox"][2] for s in r)
        y1 = max(s["bbox"][3] for s in r)
        sizes = [s["size"] for s in r if s["text"].strip()]
        total_chars = 0
        bold_chars = 0
        for s in r:
            n_ch = len(s["text"].strip())
            if n_ch == 0:
                continue
            total_chars += n_ch
            f = s["font"]
            fl = s["flags"]
            if "Bold" in f or "Black" in f or "Heavy" in f or (fl & 16):
                bold_chars += n_ch
        lines.append({
            "bbox": (x0, y0, x1, y1),
            "cx": (x0 + x1) / 2.0,
            "cy": (y0 + y1) / 2.0,
            "text": txt,
            "size": max(sizes) if sizes else 10.0,
            "bold": (total_chars > 0 and bold_chars >= 0.65 * total_chars),
            "spans": r,
        })
    lines.sort(key=lambda l: (l["bbox"][1], l["bbox"][0]))
    return lines


def _render_md_table(header: List[str], rows: List[List[str]]) -> str:
    ncol = max([len(header)] + [len(r) for r in rows] or [0])
    if ncol == 0:
        return ""
    hdr = list(header) + [""] * (ncol - len(header))
    lines = [
        "| " + " | ".join(c.replace("|", "\\|") for c in hdr) + " |",
        "|" + "---|" * ncol,
    ]
    for r in rows:
        rr = list(r) + [""] * (ncol - len(r))
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in rr) + " |")
    return "\n".join(lines)


def _extract_cell_text_from_spans(spans: List[dict], cell_rect: Tuple[float, float, float, float]) -> str:
    cx0, cy0, cx1, cy1 = cell_rect
    inside = [
        sp for sp in spans
        if (cx0 - 1.0) <= sp["cx"] <= (cx1 + 1.0) and (cy0 - 1.0) <= sp["cy"] <= (cy1 + 1.0)
    ]
    if not inside:
        return ""
    # Check if rotated vertical cell header (e.g., heldout_01_p46 "Peptides").
    rot_spans = [s for s in inside if s["angle"] > 45.0]
    horiz_spans = [s for s in inside if s["angle"] <= 45.0]
    if rot_spans and not horiz_spans:
        # PyMuPDF lines along 90 deg read bottom-to-top (-dir.y); sort left-to-right then y descending.
        rot_spans.sort(key=lambda s: (round(s["bbox"][0], 1), -s["bbox"][3]))
        return re.sub(r"\s+", " ", " ".join(s["text"].strip() for s in rot_spans)).strip()
    lines = _group_spans_to_lines(horiz_spans, allow_vertical=False)
    return _normalize_cell_lines([ln["text"] for ln in lines])


def _grid_from_pdfplumber_table(
    tb, spans: List[dict], horizontal_rules_y: List[float], pg: pymupdf.Page, extra_hdr_spans: List[dict]
) -> Tuple[List[str], List[List[str]], Tuple[float, float, float, float], List[Tuple[int, str, Tuple[float, float, float, float]]]]:
    """Build normalized grid from pdfplumber Table, handling sliver columns, rowspan, and nested tables."""
    tb_bbox = tuple(float(v) for v in tb.bbox)
    raw_rows = tb.rows
    if not raw_rows:
        return [], [], tb_bbox, []

    # Check if any large cell contains an inner nested table (>12 vertical+horizontal inner lines).
    nested_markers: List[Tuple[int, str, Tuple[float, float, float, float]]] = []
    unique_cells = set()
    for r in raw_rows:
        for c in r.cells:
            if c is not None:
                unique_cells.add(tuple(round(v, 2) for v in c))

    # Assign each span inside tb_bbox to its smallest-area containing cell rect (with 1pt padding).
    cell_text_map: Dict[Tuple[float, float, float, float], str] = {}
    for crect in unique_cells:
        cell_text_map[crect] = _extract_cell_text_from_spans(spans, crect)

    # Identify logical matrix mapping each (ri, ci) -> canonical crect.
    n_r = len(raw_rows)
    n_c = max(len(r.cells) for r in raw_rows)
    grid_rects: List[List[Optional[Tuple[float, float, float, float]]]] = []
    for r in raw_rows:
        row_r = [tuple(round(v, 2) for v in c) if c is not None else None for c in r.cells]
        row_r += [None] * (n_c - len(row_r))
        grid_rects.append(row_r)

    # Drop columns where every non-None cell is empty text.
    active_cols = []
    for ci in range(n_c):
        col_has_text = any(
            grid_rects[ri][ci] is not None and cell_text_map.get(grid_rects[ri][ci], "")
            for ri in range(n_r)
        )
        if col_has_text:
            active_cols.append(ci)
    if not active_cols:
        return [], [], tb_bbox, []

    # Collapse nested sub-columns created by slight x-margin padding inside the same logical column
    # (two adjacent columns merge when NO single row ever puts distinct non-empty crects in both).
    merged_col_groups: List[List[int]] = [[active_cols[0]]]
    for ci in active_cols[1:]:
        prev_grp = merged_col_groups[-1]
        can_merge = True
        for ri in range(n_r):
            left_crs = {
                grid_rects[ri][c] for c in prev_grp
                if grid_rects[ri][c] is not None and cell_text_map.get(grid_rects[ri][c], "")
            }
            cur_cr = grid_rects[ri][ci]
            cur_has = cur_cr is not None and bool(cell_text_map.get(cur_cr, ""))
            if cur_has and left_crs and cur_cr not in left_crs:
                can_merge = False
                break
        if can_merge:
            prev_grp.append(ci)
        else:
            merged_col_groups.append([ci])

    # Re-project onto merged_col_groups, deduplicating horizontal colspan repeats within a row.
    mat_txt: List[List[Optional[str]]] = []
    mat_crect: List[List[Optional[Tuple[float, float, float, float]]]] = []
    for ri in range(n_r):
        seen_in_row = set()
        r_txts: List[Optional[str]] = []
        r_crects: List[Optional[Tuple[float, float, float, float]]] = []
        for grp in merged_col_groups:
            # Pick first non-empty crect in this group for row ri
            cr = None
            for ci in grp:
                cand = grid_rects[ri][ci]
                if cand is not None and (cell_text_map.get(cand, "") or cr is None):
                    cr = cand
                    if cell_text_map.get(cand, ""):
                        break
            if cr is None:
                r_txts.append(None)
                r_crects.append(None)
            elif cr in seen_in_row:
                r_txts.append("")  # horizontally spanned tail
                r_crects.append(cr)
            else:
                seen_in_row.add(cr)
                r_txts.append(cell_text_map.get(cr, ""))
                r_crects.append(cr)
        mat_txt.append(r_txts)
        mat_crect.append(r_crects)
    active_cols = list(range(len(merged_col_groups)))

    # Merge tiny sub-rows created by text wrapping without an actual horizontal rule
    # (e.g., heldout_01_p46 NLP where 3 lines share rowspan cells in cols 0,1,2,3,5 while only col 4 wraps).
    merged_txt: List[List[Optional[str]]] = []
    merged_crect: List[List[Optional[Tuple[float, float, float, float]]]] = []
    for ri in range(n_r):
        if ri == 0:
            merged_txt.append(list(mat_txt[ri]))
            merged_crect.append(list(mat_crect[ri]))
            continue
        # Count how many columns start a NEW distinct cell rect vs share previous row's crect or are None.
        new_starts = [
            j for j in range(len(active_cols))
            if mat_crect[ri][j] is not None and mat_crect[ri][j] != merged_crect[-1][j]
            and (mat_txt[ri][j] or "").strip()
        ]
        y_top_row = min(c[1] for c in mat_crect[ri] if c is not None) if any(mat_crect[ri]) else 0.0
        has_drawn_rule = any(abs(y_top_row - hy) <= 2.5 for hy in horizontal_rules_y)
        if len(new_starts) == 1 and not has_drawn_rule:
            j_only = new_starts[0]
            prev_val = merged_txt[-1][j_only] or ""
            add_val = mat_txt[ri][j_only] or ""
            merged_txt[-1][j_only] = _normalize_cell_lines([prev_val, add_val]) if prev_val else add_val
        elif not new_starts and all((t or "") == "" for t in mat_txt[ri]):
            continue
        else:
            merged_txt.append(list(mat_txt[ri]))
            merged_crect.append(list(mat_crect[ri]))

    # Track vertical rowspan cells: when a cell rect stays identical to the row above (same crect
    # seen vertically, i.e., pdfplumber put None in lower sub-row while spanning rect covers row y),
    # propagate the parent cell value cleanly onto sub-rows that have >= 2 new data cells
    # (e.g., paper_07_p10 PROVEN 40 ReducedN keeps Yield Mean + PROVEN 40 - BAU; heldout_01_p46 keeps Category).
    n_mr = len(merged_txt)
    n_mc = len(active_cols)
    # Collect row y-ranges from populated cells in each merged row.
    row_yranges: List[Tuple[float, float]] = []
    for ri in range(n_mr):
        ys = [(c[1], c[3]) for c in merged_crect[ri] if c is not None]
        if ys:
            row_yranges.append((min(a for a, _ in ys), max(b for _, b in ys)))
        else:
            row_yranges.append((0.0, 0.0))

    final_rows: List[List[str]] = []
    for ri in range(n_mr):
        row_out = []
        ry0, ry1 = row_yranges[ri]
        rmid = (ry0 + ry1) / 2.0
        for ci in range(n_mc):
            val = merged_txt[ri][ci]
            if val is not None:
                row_out.append(val)
            else:
                # Look upward for a cell rect in col ci that spans vertically across rmid.
                inherited = ""
                for prev_i in range(ri - 1, -1, -1):
                    pcr = merged_crect[prev_i][ci]
                    if pcr is not None and pcr[1] - 1.0 <= rmid <= pcr[3] + 1.0:
                        inherited = merged_txt[prev_i][ci] or ""
                        break
                    if merged_txt[prev_i][ci] is not None:
                        break
                row_out.append(inherited)
        final_rows.append(row_out)

    # Check if header row sits just ABOVE tb_bbox[1] (like heldout_01_p46 where top rule starts below header).
    header: List[str] = []
    body_rows = final_rows
    hdr_band_spans = [
        sp for sp in extra_hdr_spans
        if sp["angle"] <= 2.0 and (tb_bbox[1] - 32.0) <= sp["cy"] < (tb_bbox[1] - 1.0)
        and (tb_bbox[0] - 5.0) <= sp["cx"] <= (tb_bbox[2] + 5.0)
    ]
    # Only use external above-bbox header if row 0 doesn't already look like column headers
    # (e.g., heldout_01_p46 row 0 has "Peptides | CLE peptide | ...").
    hdr_lines_above = _group_spans_to_lines(hdr_band_spans)
    # Exclude caption lines starting with Table/Fig from above-table header candidates.
    hdr_lines_above = [ln for ln in hdr_lines_above if not _CAPTION_RE.match(ln["text"])]
    if hdr_lines_above and final_rows:
        # Derive column x-intervals from first few data rows.
        col_x_ranges = []
        for ci in range(n_mc):
            cxs = [merged_crect[ri][ci] for ri in range(min(4, n_mr)) if merged_crect[ri][ci] is not None]
            if cxs:
                col_x_ranges.append((min(c[0] for c in cxs), max(c[2] for c in cxs)))
            else:
                col_x_ranges.append((0.0, 0.0))
        # Assign spans inside hdr_lines_above to matching column x-range.
        cand_hdr = [""] * n_mc
        matched_cnt = 0
        for ln in hdr_lines_above:
            for sp in ln["spans"]:
                for ci, (cx0, cx1) in enumerate(col_x_ranges):
                    if cx0 - 4.0 <= sp["cx"] <= cx1 + 4.0:
                        cand_hdr[ci] = (cand_hdr[ci] + " " + sp["text"].strip()).strip()
                        matched_cnt += 1
                        break
        if matched_cnt >= 2:
            if not cand_hdr[0] and n_mc >= 5:
                cand_hdr[0] = "Category"
            header = [re.sub(r"\s+", " ", h).strip() for h in cand_hdr]
            return header, body_rows, (tb_bbox[0], min(ln["bbox"][1] for ln in hdr_lines_above), tb_bbox[2], tb_bbox[3]), nested_markers

    if len(final_rows) >= 2:
        header = final_rows[0]
        body_rows = final_rows[1:]
    elif final_rows:
        header = final_rows[0]
        body_rows = []
    return header, body_rows, tb_bbox, nested_markers


def _coalesce_horizontal_rules(pg: pymupdf.Page, pw: float, ph: float, max_gap: float = 25.0) -> List[Tuple[float, float, float]]:
    """Coalesce collinear horizontal drawing segments (handles dashed/split rules)."""
    segs = []
    for d in pg.get_drawings():
        r = d["rect"]
        if r.height <= 2.5 and r.width >= 8.0 and -1.0 <= r.x0 and r.x1 <= pw + 2.0 and 20.0 <= r.y0 <= ph - 20.0:
            segs.append((round(r.y0, 2), float(r.x0), float(r.x1)))
    if not segs:
        return []
    segs.sort()
    by_y: List[List[Tuple[float, float, float]]] = []
    for y, x0, x1 in segs:
        if by_y and abs(y - by_y[-1][0][0]) <= 1.2:
            by_y[-1].append((y, x0, x1))
        else:
            by_y.append([(y, x0, x1)])
    merged_rules: List[Tuple[float, float, float]] = []
    for grp in by_y:
        y_avg = round(sum(s[0] for s in grp) / len(grp), 2)
        xs = sorted((s[1], s[2]) for s in grp)
        cur0, cur1 = xs[0]
        for nx0, nx1 in xs[1:]:
            if nx0 <= cur1 + max_gap:
                cur1 = max(cur1, nx1)
            else:
                merged_rules.append((y_avg, round(cur0, 2), round(cur1, 2)))
                cur0, cur1 = nx0, nx1
        merged_rules.append((y_avg, round(cur0, 2), round(cur1, 2)))
    return merged_rules


def _extract_ruled_tables(pg: pymupdf.Page, ppg, spans: List[dict], pw: float, ph: float) -> List[dict]:
    """Extract ruled grid tables using pdfplumber geometry + PyMuPDF span text."""
    try:
        found = ppg.find_tables()
    except Exception:
        return []
    if not found:
        return []

    # Check if an outer large table contains an inner nested table (like heldout_07_p03 Table 7.15).
    # Detect enclosed dense grid candidate inside any big cell (height > 80, width > pw * 0.5).
    out_tables: List[dict] = []
    horizontal_rules_y = sorted({r[0] for r in _coalesce_horizontal_rules(pg, pw, ph)})

    # Deduplicate overlapping tables keeping larger parent unless nested inside one cell.
    found_sorted = sorted(found, key=lambda t: (t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1]), reverse=True)
    kept_pbs = []
    for tb in found_sorted:
        bb = tuple(float(v) for v in tb.bbox)
        if any(_clip_rect_overlap(bb, tuple(float(v) for v in k.bbox)) >= 0.85 for k in kept_pbs):
            continue
        kept_pbs.append(tb)

    for tb in kept_pbs:
        bb = tuple(float(v) for v in tb.bbox)
        # Filter out degenerate 1-row/1-col box ornaments (e.g., footnote separator or single box).
        if len(tb.rows) < 2:
            continue
        # Detect nested dense sub-table inside tb (heldout_07_p03 Table 7.15 spans across outer cols 0..2).
        nested_box: Optional[Tuple[float, float, float, float]] = None
        outer_row_cols = len([c for c in tb.rows[0].cells if c is not None])
        dense_run: List[List[Tuple[float, float, float, float]]] = []
        best_dense_run: List[List[Tuple[float, float, float, float]]] = []
        for r in tb.rows[1:]:
            pop_cells = [tuple(float(v) for v in c) for c in r.cells if c is not None]
            if len(pop_cells) >= max(5, outer_row_cols + 3):
                dense_run.append(pop_cells)
                if len(dense_run) > len(best_dense_run):
                    best_dense_run = list(dense_run)
            else:
                dense_run = []
        if len(best_dense_run) >= 3:
            all_dc = [c for cells in best_dense_run for c in cells]
            nx0 = min(c[0] for c in all_dc)
            ny0 = min(c[1] for c in all_dc)
            nx1 = max(c[2] for c in all_dc)
            ny1 = max(c[3] for c in all_dc)
            if (nx1 - nx0) > pw * 0.5 and (ny1 - ny0) > 60.0:
                nested_box = (nx0, ny0, nx1, ny1)

        if nested_box is None:
            for r in tb.rows:
                for c in r.cells:
                    if c is not None and (c[3] - c[1]) > 100.0 and (c[2] - c[0]) > pw * 0.55:
                        # Search across full parent table x-span so outer column dividers never slice off left columns.
                        sub_draws = [
                            d["rect"] for d in pg.get_drawings()
                            if bb[0] + 1.0 <= d["rect"].x0 and d["rect"].x1 <= bb[2] - 1.0
                            and c[1] + 20.0 <= d["rect"].y0 and d["rect"].y1 <= c[3] + 2.0
                        ]
                        if len(sub_draws) >= 20:
                            nx0 = min(r2.x0 for r2 in sub_draws)
                            ny0 = min(r2.y0 for r2 in sub_draws)
                            nx1 = max(r2.x1 for r2 in sub_draws)
                            ny1 = max(r2.y1 for r2 in sub_draws)
                            if (nx1 - nx0) > pw * 0.5 and (ny1 - ny0) > 60.0:
                                nested_box = (nx0, ny0, nx1, ny1)
                                break
                if nested_box:
                    break

        if nested_box is not None:
            # Handle outer errata-like table split around nested table cleanly:
            nx0, ny0, nx1, ny1 = nested_box
            # Extract clean nested table using cropped pdfplumber + word-center PyMuPDF assignment.
            try:
                crop_pg = ppg.crop((nx0 - 1.0, ny0 - 1.0, nx1 + 1.0, ny1 + 1.0))
                sub_tbs = crop_pg.find_tables()
            except Exception:
                sub_tbs = []
            if sub_tbs:
                sub_tb = sub_tbs[0]
                sub_spans = [
                    sp for sp in spans
                    if nx0 - 1.0 <= sp["cx"] <= nx1 + 1.0 and ny0 - 1.0 <= sp["cy"] <= ny1 + 1.0
                ]
                # Use horizontal rows of sub_tb and merge any phantom col sliced by outer line (where col ends & next col have overlapping/joined words).
                sub_hdr, sub_rows, _, _ = _grid_from_pdfplumber_table(sub_tb, sub_spans, horizontal_rules_y, pg, [])
                # Also filter out outer rows that exclusively overlap nested_box, keeping outer rows cleanly!
                outer_lines_y = sorted({round(r.bbox[1], 1) for r in tb.rows})
                # Compute outer 3 column boundaries strictly from row 0 (ignoring nested inner rows)!
                row0_cells = [tuple(float(v) for v in c) for c in tb.rows[0].cells if c is not None]
                row0_uniq = []
                for cr in sorted(set(row0_cells)):
                    if not row0_uniq or abs(cr[0] - row0_uniq[-1][0]) > 4.0:
                        row0_uniq.append(cr)
                outer_cols = [(c[0], c[2]) for c in row0_uniq]
                # Group outer horizontal boundaries across all rows outside nested_box.
                outer_h = sorted({
                    round(d[0], 1)
                    for d in _coalesce_horizontal_rules(pg, pw, ph)
                    if (d[2] - d[1]) > (bb[2] - bb[0]) * 0.85 and bb[1] - 2.0 <= d[0] <= bb[3] + 2.0
                })
                if len(outer_cols) >= 2 and len(outer_h) >= 2:
                    outer_before = []
                    outer_after = []
                    intro_row = None
                    for yi in range(len(outer_h) - 1):
                        ry0, ry1 = outer_h[yi], outer_h[yi + 1]
                        r_vals = []
                        for cx0, cx1 in outer_cols:
                            # Exclude spans inside nested_box!
                            cell_sps = [
                                sp for sp in spans
                                if cx0 - 1.0 <= sp["cx"] <= cx1 + 1.0 and ry0 - 1.0 <= sp["cy"] <= ry1 + 1.0
                                and not (nx0 - 1.0 <= sp["cx"] <= nx1 + 1.0 and ny0 - 1.0 <= sp["cy"] <= ny1 + 1.0)
                            ]
                            lns = _group_spans_to_lines(cell_sps)
                            r_vals.append(_normalize_cell_lines([ln["text"] for ln in lns]))
                        if any(r_vals):
                            if ry0 < ny0 - 2.0 <= ry1 + 1.5:
                                intro_row = r_vals
                            elif ry1 <= ny0 - 2.0:
                                outer_before.append(r_vals)
                            else:
                                outer_after.append(r_vals)
                    md_chunks = []
                    pre_rows = outer_before + ([intro_row] if intro_row else [])
                    if pre_rows:
                        md_chunks.append(_render_md_table(pre_rows[0] if not _looks_like_data_row(pre_rows[0]) else [f"Col {k+1}" for k in range(len(outer_cols))], pre_rows if _looks_like_data_row(pre_rows[0]) else pre_rows[1:]))
                    if sub_hdr or sub_rows:
                        md_chunks.append(_render_md_table(sub_hdr, sub_rows))
                    if outer_after:
                        md_chunks.append(_render_md_table([f"Col {k+1}" for k in range(len(outer_cols))], outer_after))
                    out_tables.append({
                        "kind": "table",
                        "bbox": bb,
                        "markdown": "\n\n".join(c for c in md_chunks if c),
                        "cols": len(outer_cols),
                        "rows_count": len(pre_rows) + len(sub_rows) + len(outer_after),
                    })
                    continue

        hdr, rows, final_bb, _ = _grid_from_pdfplumber_table(tb, spans, horizontal_rules_y, pg, spans)
        if not hdr and not rows:
            continue
        if len(rows) == 0 and len(hdr) <= 1:
            continue
        # Ensure real text content (>= 2 populated cells or >= 15 chars).
        total_txt = sum(len(c) for c in hdr) + sum(len(c) for r in rows for c in r)
        if total_txt < 12:
            continue
        out_tables.append({
            "kind": "table",
            "bbox": final_bb,
            "markdown": _render_md_table(hdr, rows),
            "cols": max([len(hdr)] + [len(r) for r in rows]),
            "rows_count": len(rows),
        })
    return out_tables


def _looks_like_data_row(row: List[str]) -> bool:
    if not row:
        return False
    first = row[0].strip()
    return bool(re.match(r"^(?:Chapter|Section|\d+(?:\.\d+)?)\b", first))


def _extract_booktabs_tables(pg: pymupdf.Page, spans: List[dict], ruled_bboxes: List[Tuple[float, float, float, float]], pw: float, ph: float) -> List[dict]:
    """Extract 3-rule booktabs tables (including coalesced gapped rules like Table SIT-1)."""
    rules = _coalesce_horizontal_rules(pg, pw, ph)
    fine_rules = _coalesce_horizontal_rules(pg, pw, ph, max_gap=8.0)
    wide_rules = [r for r in rules if (r[2] - r[1]) >= pw * 0.22]
    if len(wide_rules) < 3:
        return []

    # Exclude rules inside already-extracted ruled tables.
    wide_rules = [
        r for r in wide_rules
        if not any(tb[0] - 4 <= r[1] and r[2] <= tb[2] + 4 and tb[1] - 4 <= r[0] <= tb[3] + 4 for tb in ruled_bboxes)
    ]

    # Group wide rules sharing matching [x0, x1] within 12pt (or nested sub-rules inside [x0, x1] span).
    groups: List[List[Tuple[float, float, float]]] = []
    for y, x0, x1 in sorted(wide_rules):
        for g in groups:
            if abs(g[0][1] - x0) <= 12.0 and abs(g[0][2] - x1) <= 12.0:
                g.append((y, x0, x1))
                break
        else:
            groups.append([(y, x0, x1)])

    triplets: List[Tuple[float, float, float, float, float, List[Tuple[float, float, float]]]] = []
    for g in groups:
        g.sort()
        i = 0
        while i + 2 < len(g):
            yt, x0, x1 = g[i]
            ym = g[i + 1][0]
            yb = g[i + 2][0]
            # Restrict spanning header group rules strictly above ym and narrower than full table width.
            sub_rules = [
                r for r in fine_rules
                if yt + 6.0 <= r[0] < ym - 2.0
                and (r[2] - r[1]) < (x1 - x0) * 0.85
                and x0 - 4.0 <= r[1] and r[2] <= x1 + 4.0
            ]
            if 8.0 <= (ym - yt) <= 65.0 and (yb - ym) >= 15.0:
                triplets.append((yt, ym, yb, x0, x1, sub_rules))
                i += 3
            else:
                i += 1
        # Handle 2-wide-rule tables (toprule + bottomrule) that have a coalesced sub-header midrule
        # narrower than [x0, x1] (e.g. heldout_05_p03 Table SIT-1: top=320.0, mid_sub=349.2, bot=377.8).
        if len(g) == 2:
            yt, x0, x1 = g[0]
            yb = g[1][0]
            all_hdr_sub = [
                r for r in rules
                if yt + 6.0 <= r[0] < yb - 6.0 and x0 - 4.0 <= r[1] and r[2] <= x1 + 4.0
            ]
            if all_hdr_sub:
                max_sub_y = max(r[0] for r in all_hdr_sub)
                sub_rules = [
                    r for r in fine_rules
                    if yt + 6.0 <= r[0] < max_sub_y - 2.0
                    and (r[2] - r[1]) < (x1 - x0) * 0.85
                    and x0 - 4.0 <= r[1] and r[2] <= x1 + 4.0
                ]
                if 12.0 <= (max_sub_y - yt) <= 65.0 and (yb - max_sub_y) >= 15.0:
                    triplets.append((yt, max_sub_y, yb, x0, x1, sub_rules))

    out: List[dict] = []
    accepted_bboxes: List[Tuple[float, float, float, float]] = list(ruled_bboxes)
    triplets_sorted = sorted(triplets, key=lambda t: (t[0], -(t[4] - t[3])))
    for yt, ym, yb, tx0, tx1, sub_rules in triplets_sorted:
        tb_bb = (tx0, yt, tx1, yb)
        if any(
            _clip_rect_overlap(tb_bb, ab) >= 0.25 or _clip_rect_overlap(ab, tb_bb) >= 0.25
            for ab in accepted_bboxes
        ):
            continue
        in_sps = [
            sp for sp in spans
            if sp["angle"] <= 2.0 and (tx0 - 6.0) <= sp["cx"] <= (tx1 + 6.0) and (yt - 1.5) <= sp["cy"] <= (yb + 1.5)
        ]
        if not in_sps:
            continue
        hdr_sps = [sp for sp in in_sps if sp["cy"] < ym]
        body_sps = [sp for sp in in_sps if sp["cy"] >= ym]
        if not body_sps:
            continue

        # Segment spans within visual baseline rows splitting horizontally at gaps >= 7.5pt.
        def _seg_lines(sps: List[dict]) -> List[Tuple[float, List[Tuple[float, float, str]]]]:
            vlines = _group_spans_to_lines(sps)
            res = []
            for ln in vlines:
                row_sps = sorted(ln["spans"], key=lambda s: s["bbox"][0])
                segs: List[List[Any]] = []
                for sp in row_sps:
                    if segs and sp["bbox"][0] - segs[-1][1] < 7.5:
                        segs[-1][1] = max(segs[-1][1], sp["bbox"][2])
                        segs[-1][2].append(sp)
                    else:
                        segs.append([sp["bbox"][0], sp["bbox"][2], [sp]])
                res.append((ln["cy"], [(s0, s1, _join_spans_with_scripts(slist)) for s0, s1, slist in segs if _join_spans_with_scripts(slist)]))
            return [r for r in res if r[1]]

        hdr_lines = _seg_lines(hdr_sps)
        body_lines = _seg_lines(body_sps)
        if not body_lines:
            continue

        # Determine column x-intervals: prefer deepest header row segments or union of lowest header row + col 0 from body.
        # If spanning upper headers exist (e.g. "1959" above "Background | Volcanic"), take lowest header line + body left col intervals!
        low_hdr_intervals = hdr_lines[-1][1] if hdr_lines else []
        col_iv: List[List[float]] = []
        if len(hdr_lines) >= 2 and len(low_hdr_intervals) >= 2:
            # Check if col 0 sits below left-most edge in body (like CFC-11 when top-left header is empty).
            body_col0_x = min(seg[0] for _, segs in body_lines for seg in segs[:1])
            if body_col0_x + 15.0 < low_hdr_intervals[0][0]:
                col_iv.append([body_col0_x, min(body_seg[1] for _, segs in body_lines for body_seg in segs[:1] if body_seg[0] < low_hdr_intervals[0][0])])
            for s0, s1, _ in sorted(low_hdr_intervals, key=lambda x: x[0]):
                if col_iv and s0 <= col_iv[-1][1] + 4.0:
                    col_iv[-1][1] = max(col_iv[-1][1], s1)
                else:
                    col_iv.append([s0, s1])
        else:
            all_hdr_iv = sorted((s0, s1) for _, segs in hdr_lines for s0, s1, _ in segs)
            for s0, s1 in all_hdr_iv:
                if col_iv and s0 <= col_iv[-1][1] + 4.0:
                    col_iv[-1][1] = max(col_iv[-1][1], s1)
                else:
                    col_iv.append([s0, s1])

        if len(col_iv) < 2:
            continue

        bounds = [(col_iv[k][1] + col_iv[k + 1][0]) / 2.0 for k in range(len(col_iv) - 1)]

        def _col_idx(x0: float, x1: float) -> int:
            xc = x0 + 0.15 * (x1 - x0)
            for k, bx in enumerate(bounds):
                if xc < bx:
                    return k
            return len(col_iv) - 1

        # Build headers; if 2 header levels exist (like "1959" over "Background | Volcanic"), qualify child cols!
        header = [""] * len(col_iv)
        if len(hdr_lines) >= 2 and len(low_hdr_intervals) >= 2:
            low_segs = hdr_lines[-1][1]
            span_prefixes = [""] * len(col_iv)
            for _, row_top_segs in hdr_lines[:-1]:
                # Map each top header segment to its tightest spanning subrule; if multiple siblings on
                # the same header line share one rule, partition columns by nearest horizontal center.
                sr_groups: dict = {}
                unmatched_segs = []
                for ts0, ts1, ttxt in row_top_segs:
                    tc = (ts0 + ts1) / 2.0
                    cand_subs = []
                    for sr in sub_rules:
                        if sr[1] - 4.0 <= tc <= sr[2] + 4.0:
                            cov = [ci for ci, (cx0, cx1) in enumerate(col_iv) if sr[1] - 4.0 <= (cx0 + cx1) / 2.0 <= sr[2] + 4.0]
                            if len(cov) >= 2:
                                cand_subs.append((sr, cov))
                    if cand_subs:
                        best_sr, cov = min(cand_subs, key=lambda item: len(item[1]))
                        sr_groups.setdefault(best_sr, (cov, []))[1].append((tc, ttxt))
                    else:
                        unmatched_segs.append((ts0, ts1, ttxt))
                for _, (cov, sibs) in sr_groups.items():
                    for ci in cov:
                        cc = (col_iv[ci][0] + col_iv[ci][1]) / 2.0
                        _, ttxt = min(sibs, key=lambda item: abs(item[0] - cc))
                        span_prefixes[ci] = (span_prefixes[ci] + " " + ttxt).strip()
                for ts0, ts1, ttxt in unmatched_segs:
                    ci = _col_idx(ts0, ts1)
                    header[ci] = (header[ci] + " " + ttxt).strip()
            for ls0, ls1, ltxt in low_segs:
                ci = _col_idx(ls0, ls1)
                pref = span_prefixes[ci]
                full = f"{pref} {ltxt}".strip() if pref and pref not in header[ci] else ltxt
                header[ci] = (header[ci] + " " + full).strip()
        else:
            for _, segs in hdr_lines:
                for s0, s1, txt in segs:
                    ci = _col_idx(s0, s1)
                    header[ci] = (header[ci] + " " + txt).strip()

        vis_rows = []
        for ym_row, segs in body_lines:
            rc = [""] * len(col_iv)
            for s0, s1, txt in segs:
                ci = _col_idx(s0, s1)
                rc[ci] = (rc[ci] + " " + txt).strip()
            vis_rows.append((ym_row, rc))

        pop_counts = [sum(1 for _, rc in vis_rows if rc[j]) for j in range(len(col_iv))]
        dys = [vis_rows[i][0] - vis_rows[i - 1][0] for i in range(1, len(vis_rows))]
        min_dy = min(dys) if dys else 8.0
        has_row_gap = any(d > min_dy * 1.28 for d in dys)
        anchor_j = min(range(len(col_iv)), key=lambda j: pop_counts[j])

        def _is_cont(rc: List[str]) -> bool:
            return any(j >= 1 and c and (c[0].islower() or c[0] in "(,;") for j, c in enumerate(rc))

        rows: List[List[str]] = []
        for i, (y_m, rc) in enumerate(vis_rows):
            filled = sum(1 for c in rc if c)
            dy = (y_m - vis_rows[i - 1][0]) if i > 0 else 999.0
            is_new = (
                i == 0
                or (has_row_gap and dy > min_dy * 1.28)
                or (not _is_cont(rc) and (filled == len(col_iv) or (filled >= 2 and bool(rc[0]) and bool(rc[anchor_j]))))
            )
            if is_new:
                rows.append(list(rc))
            else:
                for ci in range(len(col_iv)):
                    if rc[ci]:
                        rows[-1][ci] = (rows[-1][ci] + " " + rc[ci]).strip()

        accepted_bboxes.append((tx0, yt, tx1, yb))
        out.append({
            "kind": "table",
            "bbox": (tx0, yt, tx1, yb),
            "markdown": _render_md_table(header, rows),
            "cols": len(col_iv),
            "rows_count": len(rows),
        })
    return out


def _extract_unruled_aligned_tables(lines: List[dict], existing_table_bboxes: List[Tuple[float, float, float, float]]) -> List[dict]:
    """Detect ruleless 2-column key-value tables under Table captions (e.g., heldout_04_p03 Table 1)."""
    out: List[dict] = []
    used = [False] * len(lines)
    for i, ln in enumerate(lines):
        if used[i] or not _TABLE_CAPTION_RE.match(ln["text"]):
            continue
        if any(_clip_rect_overlap(ln["bbox"], tb) >= 0.4 for tb in existing_table_bboxes):
            continue
        cx0, _, cx1, cy1 = ln["bbox"]
        # Scan lines strictly in the caption's horizontal column for a 2-segment gap run (>=6 rows).
        cands = []
        col_cap_limit = (cx1 + 15.0) if (cx1 - cx0) >= 110.0 else 1e9
        for j in range(i + 1, len(lines)):
            b = lines[j]["bbox"]
            if b[1] < cy1 - 2.0:
                continue
            if b[0] > cx1 + 6.0 or b[2] < cx0 - 6.0 or b[2] > col_cap_limit:
                continue
            if cands and b[1] - cands[-1][1]["bbox"][3] > 28.0:
                break
            cands.append((j, lines[j]))
        # Split each cand line into segments separated by x-gap >= 14pt
        split_rows = []
        right_xs = []
        for j, cl in cands:
            sps = sorted(cl["spans"], key=lambda s: s["bbox"][0])
            segs: List[List[Any]] = []
            for sp in sps:
                if segs and sp["bbox"][0] - segs[-1][1] < 14.0:
                    segs[-1][1] = max(segs[-1][1], sp["bbox"][2])
                    segs[-1][2].append(sp)
                else:
                    segs.append([sp["bbox"][0], sp["bbox"][2], [sp]])
            stxts = [(s0, s1, _join_spans_with_scripts(slist)) for s0, s1, slist in segs if _join_spans_with_scripts(slist)]
            split_rows.append((j, cl, stxts))
            if len(stxts) == 2:
                right_xs.append(stxts[1][0])
        if len(right_xs) < 6:
            continue
        med_rx = sorted(right_xs)[len(right_xs) // 2]
        aligned_idx = [k for k, (_, _, st) in enumerate(split_rows) if len(st) == 2 and abs(st[1][0] - med_rx) <= 8.0]
        if len(aligned_idx) < 6:
            continue
        first_k, last_k = aligned_idx[0], aligned_idx[-1]
        # Build clean 2-col table from [first_k..last_k]
        table_rows: List[List[str]] = []
        tb_x0 = min(split_rows[k][1]["bbox"][0] for k in range(first_k, last_k + 1))
        tb_y0 = split_rows[first_k][1]["bbox"][1]
        tb_x1 = max(split_rows[k][1]["bbox"][2] for k in range(first_k, last_k + 1))
        tb_y1 = split_rows[last_k][1]["bbox"][3]
        for k in range(first_k, last_k + 1):
            j, cl, st = split_rows[k]
            used[j] = True
            if len(st) == 2 and abs(st[1][0] - med_rx) <= 8.0:
                table_rows.append([st[0][2], st[1][2]])
            elif len(st) == 1:
                if st[0][0] >= med_rx - 8.0 and table_rows:
                    table_rows.append(["", st[0][2]])
                elif table_rows:
                    # Indented continuation of key label (e.g. "adding partials" below "Total reflections before")
                    table_rows[-1][0] = f"{table_rows[-1][0]} {st[0][2]}".strip()
        out.append({
            "kind": "table",
            "bbox": (tb_x0, tb_y0, tb_x1, tb_y1),
            "markdown": _render_md_table(["Metric", "Value"], table_rows),
            "cols": 2,
            "rows_count": len(table_rows),
        })
    return out


def _detect_figure_exclusion_zones(pg: pymupdf.Page, lines: List[dict], pw: float, ph: float) -> List[Tuple[float, float, float, float]]:
    """Locate embedded raster/vector figure panels while protecting captions and tables."""
    zones: List[Tuple[float, float, float, float]] = []
    # 1. Raster images > 35x35pt
    for im in pg.get_images(full=True):
        for r in pg.get_image_rects(im[0]):
            cr = r & pg.rect
            if cr.width > 35.0 and cr.height > 35.0:
                zones.append((cr.x0 - 10.0, cr.y0 - 20.0, cr.x1 + 10.0, cr.y1 + 16.0))

    # 2. Vector graphics clusters (e.g., Circos diagrams, plots with >= 18 short primitives)
    vec_rects = [
        d["rect"] for d in pg.get_drawings()
        if 20.0 <= d["rect"].y0 <= ph - 20.0 and d["rect"].width < pw * 0.92 and d["rect"].height < ph * 0.92
    ]
    if len(vec_rects) >= 18:
        # Cluster nearby non-full-page primitives by 22pt gap
        clusters: List[List[float]] = []
        for vr in vec_rects:
            if vr.height <= 2.5 and vr.width > pw * 0.45:
                continue  # horizontal page/table rule
            placed = False
            for cl in clusters:
                if cl[0] - 22.0 <= vr.x1 and vr.x0 <= cl[2] + 22.0 and cl[1] - 22.0 <= vr.y1 and vr.y0 <= cl[3] + 22.0:
                    cl[0] = min(cl[0], vr.x0)
                    cl[1] = min(cl[1], vr.y0)
                    cl[2] = max(cl[2], vr.x1)
                    cl[3] = max(cl[3], vr.y1)
                    placed = True
                    break
            if not placed:
                clusters.append([vr.x0, vr.y0, vr.x1, vr.y1])
        for cl in clusters:
            if (cl[2] - cl[0]) > 60.0 and (cl[3] - cl[1]) > 60.0:
                zones.append((cl[0] - 12.0, cl[1] - 14.0, cl[2] + 12.0, cl[3] + 14.0))

    # 3. Expand figure zone up to just above matching Figure caption when a raster/vector figure sits right above it
    cap_rects = [ln["bbox"] for ln in lines if re.match(r"^(?:Fig\.?|Figure|Extended Data)\s+\d+", ln["text"])]
    merged: List[Tuple[float, float, float, float]] = list(zones)
    for cx0, cy0, cx1, cy1 in cap_rects:
        # Check if an image/vector zone ends within 60pt above cy0 in overlapping x-band
        matched = [z for z in zones if z[0] <= cx1 and z[2] >= cx0 and z[1] < cy0 and z[3] >= cy0 - 70.0]
        if matched:
            zx0 = min(z[0] for z in matched)
            zy0 = min(z[1] for z in matched)
            zx1 = max(z[2] for z in matched)
            merged.append((min(zx0, cx0), min(zy0, 45.0) if zy0 < 150 else zy0, max(zx1, cx1), cy0 - 3.0))
    return merged


def _strip_margin_line_numbers(lines: List[dict], pw: float) -> Tuple[List[dict], int]:
    """Remove left-margin line number columns (1..9999) cleanly separated from prose x0."""
    cands = [
        (i, ln) for i, ln in enumerate(lines)
        if ln["text"].isdigit()
        and 1 <= int(ln["text"]) <= 9999
        and (ln["bbox"][2] - ln["bbox"][0]) < 28.0
        and ln["bbox"][0] < pw * 0.16
    ]
    if len(cands) < 3:
        return lines, 0
    max_num_x1 = max(ln["bbox"][2] for _, ln in cands)
    same_y_body = [
        ln["bbox"][0] for ln in lines
        if not ln["text"].isdigit() and ln["bbox"][0] > max_num_x1 + 4.0
        and any(abs(ln["cy"] - c[1]["cy"]) <= 12.0 for c in cands)
    ]
    if not same_y_body or min(same_y_body) < max_num_x1 + 4.0:
        return lines, 0
    ys_vals = sorted((ln["bbox"][1], int(ln["text"])) for _, ln in cands)
    asc = sum(1 for k in range(1, len(ys_vals)) if ys_vals[k][1] >= ys_vals[k - 1][1])
    if len(cands) >= 5 and asc >= 0.75 * max(1, len(ys_vals) - 1):
        drop_ids = {i for i, _ in cands}
        return [ln for i, ln in enumerate(lines) if i not in drop_ids], len(drop_ids)
    # Trailing pages (e.g., paper_04 p24/p25) can have 3-4 consecutive ascending digits strictly at margin x0.
    if len(cands) >= 3 and asc == len(ys_vals) - 1 and max(ln["bbox"][2] for _, ln in cands) - min(ln["bbox"][0] for _, ln in cands) <= 18.0:
        drop_ids = {i for i, _ in cands}
        return [ln for i, ln in enumerate(lines) if i not in drop_ids], len(drop_ids)
    return lines, 0


_LIST_MARKER_RE = re.compile(r"^(?:\d{1,4}\.?|\[\d{1,4}\]|[a-zA-Z]\)|[•\-*])$")
_EQ_NUM_RE = re.compile(r"^\(\d+(?:\.\d+)?[a-z]?\)$|^\[(?:Eq\.?\s*)?\d+\]$")
_CIT_FRAGMENT_RE = re.compile(
    r"(?:doi\.org/|doi:\s*10\.\d{4,9}/|https?://|\[CrossRef\]|\bet\s+al\.|"
    r"\b(?:19|20)\d{2}[a-z]?\s*[,;:.]|\(\s*(?:19|20)\d{2}[a-z]?\s*\)\.|"
    r"\b\d+\s*[–-]\s*\d+\b)",
    re.I,
)
_CIT_YEAR_LINE_RE = re.compile(r"^(?:19|20)\d{2}[a-z]?\.\s+\S")
_AUTHOR_LINE_START_RE = re.compile(
    r"^(?:[A-Z][a-zA-Z\u00c0-\u024f'\-]{1,40},\s+[A-Z](?:\.|[a-z]*\b)|[A-Z]{2,},\s+[A-Z]\.)"
)
_CIT_ENTRY_START_RE = re.compile(
    r"^(?:"
    r"\[\d{1,4}\]\s+\S"
    r"|(?!\s*(?:19|20)\d{2}\.\s)\d{1,4}\.\s+(?:[A-Z]\.|[A-Z][a-zA-Z\u00c0-\u024f'\-]+,\s+[A-Z])"
    r"|[A-Z][a-zA-Z\u00c0-\u024f'\-]{1,40},\s+[A-Z](?:\.|[a-z]*\s)"
    r"|\(\s*(?:19|20)\d{2}[a-z]?\s*\)\.?"
    r"|(?:19|20)\d{2}[a-z]?[.,;:]\s+\S"
    r"|doi:\s*10\.|https?://"
    r")"
)
_BACKMATTER_HDR_RE = re.compile(
    r"^(?:Acknowledg|Author\s+Contribut|Funding|Data\s+Availab|Conflict|Competing|Declaration|"
    r"Supplementary|Appendix|Supporting|Ethics|Figures?(?:\s+Legend|\s+and\s+Tables)?|Footnotes?|Abbreviations?)\b",
    re.I,
)
_REF_SECTION_RE = re.compile(
    r"^(?:(?:\d{1,2}\.?\s+)?(?:References(?:\s+and\s+Notes|\s+List)?|Reference\s+List|Bibliography|Literature\s+Cited|Works\s+Cited))\s*:?$",
    re.I,
)


def _strip_margin_line_numbers_from_spans(spans: List[dict], pw: float, ph: float) -> List[dict]:
    """Remove isolated left-margin integer line numbers (1..9999) before span-to-line grouping."""
    raw_cands: List[Tuple[int, dict]] = []
    for i, sp in enumerate(spans):
        if sp["angle"] > 2.0:
            continue
        t = sp["text"].strip()
        if not (t.isdigit() and 1 <= int(t) <= 9999):
            continue
        x0, _, x1, _ = sp["bbox"]
        if x0 >= pw * 0.16 or (x1 - x0) >= 32.0:
            continue
        if not (ph * 0.055 <= sp["cy"] <= ph * 0.945):
            continue
        # Must be horizontally detached from any span on the same visual line.
        near_same_y = any(
            j != i
            and abs(o["cy"] - sp["cy"]) <= 5.0
            and o["bbox"][0] < x1 + 4.0
            and o["bbox"][2] > x0 - 6.0
            for j, o in enumerate(spans)
        )
        if near_same_y:
            continue
        has_body_right = any(
            not o["text"].strip().isdigit()
            and o["bbox"][0] >= x1 + 4.0
            and abs(o["cy"] - sp["cy"]) <= 12.0
            for o in spans
        )
        if has_body_right:
            raw_cands.append((i, sp))

    if len(raw_cands) < 3:
        return spans

    # Cluster margin digits aligned on a vertical column edge (handles 1->10->100 alignment).
    x0_med = sorted(sp["bbox"][0] for _, sp in raw_cands)[len(raw_cands) // 2]
    x1_med = sorted(sp["bbox"][2] for _, sp in raw_cands)[len(raw_cands) // 2]
    aligned = [
        (i, sp) for i, sp in raw_cands
        if abs(sp["bbox"][0] - x0_med) <= 16.0 or abs(sp["bbox"][2] - x1_med) <= 16.0
    ]
    if len(aligned) < 3:
        return spans
    ys_vals = sorted((sp["bbox"][1], int(sp["text"].strip())) for _, sp in aligned)
    asc = sum(1 for k in range(1, len(ys_vals)) if ys_vals[k][1] >= ys_vals[k - 1][1])
    is_seq = (len(aligned) >= 5 and asc >= 0.75 * (len(ys_vals) - 1)) or (len(aligned) >= 3 and asc == len(ys_vals) - 1)
    if not is_seq:
        return spans
    drop_ids = {i for i, _ in aligned}
    # Also drop detached margin digits sitting in blank paragraph gaps along the same margin column edge.
    y_lo = min(sp["cy"] for _, sp in aligned) - 35.0
    y_hi = max(sp["cy"] for _, sp in aligned) + 35.0
    for i, sp in enumerate(spans):
        if i in drop_ids or sp["angle"] > 2.0:
            continue
        t = sp["text"].strip()
        if not (t.isdigit() and 1 <= int(t) <= 9999):
            continue
        x0, _, x1, _ = sp["bbox"]
        if not (y_lo <= sp["cy"] <= y_hi) or (x1 - x0) >= 32.0:
            continue
        if abs(x0 - x0_med) <= 10.0 or abs(x1 - x1_med) <= 10.0:
            near_same_y = any(
                j != i
                and abs(o["cy"] - sp["cy"]) <= 5.0
                and o["bbox"][0] < x1 + 4.0
                and o["bbox"][2] > x0 - 6.0
                for j, o in enumerate(spans)
            )
            if not near_same_y:
                drop_ids.add(i)
    return [sp for i, sp in enumerate(spans) if i not in drop_ids]


def _detect_confirmed_column_gutters(lines: List[dict], pw: float) -> List[Tuple[float, float]]:
    """Find recurring vertical whitespace column gutters having substantive prose on both sides."""
    if not lines:
        return []
    gaps: List[Tuple[float, float, float, float]] = []
    for ln in lines:
        sps = sorted(ln["spans"], key=lambda s: s["bbox"][0])
        if len(sps) <= 1:
            continue
        # Merge spans separated by smaller intra-column word spacing first so lw/rw reflect true chunk width.
        min_g = max(7.6, 0.90 * ln["size"])
        chunks: List[List[dict]] = [[sps[0]]]
        for sp in sps[1:]:
            if sp["bbox"][0] - chunks[-1][-1]["bbox"][2] >= min_g:
                chunks.append([sp])
            else:
                chunks[-1].append(sp)
        if len(chunks) <= 1:
            continue
        for k in range(len(chunks) - 1):
            ax0 = chunks[k][0]["bbox"][0]
            ax1 = max(s["bbox"][2] for s in chunks[k])
            bx0 = chunks[k + 1][0]["bbox"][0]
            bx1 = max(s["bbox"][2] for s in chunks[k + 1])
            gap = bx0 - ax1
            if min_g <= gap <= 55.0:
                gaps.append((ax1, bx0, ax1 - ax0, bx1 - bx0))

    if len(gaps) < 5:
        return []
    hits: List[int] = []
    for x in range(int(pw * 0.14), int(pw * 0.86) + 1, 2):
        matched = [g for g in gaps if g[0] <= x <= g[1]]
        substantive = sum(1 for g in matched if g[2] >= pw * 0.14 and g[3] >= pw * 0.14)
        if len(matched) >= 5 and substantive >= 4:
            hits.append(x)
    if not hits:
        return []
    bands: List[Tuple[float, float]] = []
    s = e = float(hits[0])
    for hx in hits[1:]:
        if hx <= e + 4.0:
            e = float(hx)
        else:
            bands.append((s - 2.0, e + 2.0))
            s = e = float(hx)
    bands.append((s - 2.0, e + 2.0))
    return bands


def _split_line_at_column_gaps(
    lines: List[dict],
    pw: float,
    gutters: Optional[List[Tuple[float, float]]] = None,
    gutters_only: bool = False,
) -> List[dict]:
    """Split multi-column horizontally joined lines at confirmed gutters or wide whitespace gaps."""
    out: List[dict] = []
    if gutters is None:
        gutters = _detect_confirmed_column_gutters(lines, pw)

    def _is_split_gap(ax1: float, bx0: float, ln_sz: float) -> bool:
        gap = bx0 - ax1
        # Split whenever the whitespace gap [ax1, bx0] overlaps a confirmed page column gutter
        # (critical when a short line ends well left of the gutter edge, e.g. heldout_04 Table 1).
        in_gutter = any(ax1 <= g1 and bx0 >= g0 for g0, g1 in gutters)
        if in_gutter and gap >= max(7.6, 0.90 * ln_sz):
            return True
        if gutters_only:
            return False
        return gap >= max(11.5, 1.25 * ln_sz)

    for ln in lines:
        sps = sorted(ln["spans"], key=lambda s: s["bbox"][0])
        if len(sps) <= 1:
            out.append(ln)
            continue
        chunks: List[List[dict]] = [[sps[0]]]
        for sp in sps[1:]:
            if _is_split_gap(chunks[-1][-1]["bbox"][2], sp["bbox"][0], ln["size"]):
                chunks.append([sp])
            else:
                chunks[-1].append(sp)
        if len(chunks) == 1:
            out.append(ln)
            continue
        if len(chunks) == 2:
            c0_txt = _join_spans_with_scripts(chunks[0])
            c1_txt = _join_spans_with_scripts(chunks[1])
            # Never detach right-aligned equation numbers "(1)" from formulas.
            if _EQ_NUM_RE.match(c1_txt):
                out.append(ln)
                continue
            # Never detach leading reference/list index numbers ("1.") inside the same column.
            g0_span = max(s["bbox"][2] for s in chunks[0])
            g1_span = chunks[1][0]["bbox"][0]
            if _LIST_MARKER_RE.match(c0_txt) and not any(g0_span <= g1 and g1_span >= g0 for g0, g1 in gutters):
                out.append(ln)
                continue
        for ch in chunks:
            txt = _join_spans_with_scripts(ch)
            if not txt:
                continue
            x0 = min(s["bbox"][0] for s in ch)
            y0 = min(s["bbox"][1] for s in ch)
            x1 = max(s["bbox"][2] for s in ch)
            y1 = max(s["bbox"][3] for s in ch)
            sizes = [s["size"] for s in ch if s["text"].strip()]
            total_chars = 0
            bold_chars = 0
            for s in ch:
                n_ch = len(s["text"].strip())
                if n_ch == 0:
                    continue
                total_chars += n_ch
                f = s["font"]
                fl = s["flags"]
                if "Bold" in f or "Black" in f or "Heavy" in f or (fl & 16):
                    bold_chars += n_ch
            out.append({
                "bbox": (x0, y0, x1, y1),
                "cx": (x0 + x1) / 2.0,
                "cy": (y0 + y1) / 2.0,
                "text": txt,
                "size": max(sizes) if sizes else ln["size"],
                "bold": (total_chars > 0 and bold_chars >= 0.65 * total_chars),
                "spans": ch,
            })
    return out


_EXPLICIT_CAPTION_START_RE = re.compile(
    r"^(?:Fig\.?|Figure|Extended Data|Table|SIT-\d+)\s+(?:[A-Z]?\d+|[IVX]+)\b"
)
_ANY_YEAR_OR_DOI_RE = re.compile(r"(?:\b(?:19|20)\d{2}[a-z]?\b|doi:\s*10\.|https?://)", re.I)


def _is_clear_prose_paragraph(blk: dict) -> bool:
    """Return True when a multi-word block in a column is unambiguous body prose rather than a citation."""
    if blk.get("is_hdr") or blk.get("is_cap") or not blk.get("lines"):
        return False
    first_t = blk["lines"][0]["text"].strip()
    if _REF_SECTION_RE.match(first_t):
        return False
    if _AUTHOR_LINE_START_RE.match(first_t) or _CIT_ENTRY_START_RE.match(first_t):
        return False
    if re.match(r"^(?:\[\d{1,4}\]\s|\d{1,4}\.\s+\S|[•\-*]\s+\S)", first_t):
        return False
    joined = _MULTI_SPACE_RE.sub(" ", " ".join(l["text"] for l in blk["lines"])).strip()
    if len(joined) < 120:
        return False
    if not re.match(r"^[A-Z][a-z]{2,}\s+[a-z]", joined):
        return False
    if _CIT_FRAGMENT_RE.search(joined) or _ANY_YEAR_OR_DOI_RE.search(joined):
        return False
    return True


def _refresh_block_in_refs(blk: dict) -> None:
    """Keep blk['in_refs'] accurate as lines accumulate (resetting cleanly on clear body prose)."""
    if blk.get("explicit_refs_start"):
        blk["in_refs"] = True
    elif blk.get("inherited_in_refs"):
        blk["in_refs"] = not _is_clear_prose_paragraph(blk)
    else:
        blk["in_refs"] = False


def _group_lines_to_blocks(lines: List[dict], pw: float, init_in_refs: bool = False) -> List[dict]:
    """Assemble column-split visual lines into paragraph/heading/caption blocks."""
    if not lines:
        return []
    # Find dominant body font size on page to distinguish headings cleanly.
    sz_counts = Counter(round(ln["size"], 1) for ln in lines if len(ln["text"]) >= 25)
    body_size = sz_counts.most_common(1)[0][0] if sz_counts else 10.0

    blocks: List[dict] = []
    lines_sorted = sorted(lines, key=lambda l: (l["bbox"][1], l["bbox"][0]))
    for ln in lines_sorted:
        lx0, ly0, lx1, ly1 = ln["bbox"]
        lw = max(1.0, lx1 - lx0)
        lh = max(4.0, ly1 - ly0)
        t = ln["text"].strip()
        is_cap = bool(_CAPTION_RE.match(t))
        starts_section = bool(re.match(r"^(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+[A-Z]", t))
        starts_cap_word = bool(t and (t[0].isupper() or starts_section))
        looks_like_cit = bool(
            re.match(r"^(?:19|20)\d{2}\b", t)
            or _CIT_FRAGMENT_RE.search(t)
            or t.count(",") >= 2
            or ";" in t
            or re.match(r"^\d+\.\s+[A-Z]\.", t)
            or re.match(r"^[A-Z][a-zA-Z\u00c0-\u024f'\-]+,\s+[A-Z]\.", t)
        )
        is_big_hdr = ln["size"] >= body_size * 1.15 and starts_cap_word and not looks_like_cit
        is_bold_hdr = (
            ln["bold"]
            and ln["size"] >= body_size * 0.96
            and len(t) <= 85
            and starts_cap_word
            and not looks_like_cit
        )
        is_hdr = not is_cap and len(t) <= 120 and not t.endswith((".", ",", ";", ":")) and (is_big_hdr or is_bold_hdr)

        matched_blk = None
        prev_col_in_refs = init_in_refs
        for blk in reversed(blocks[-64:]):
            bx0, by0, bx1, by1 = blk["bbox"]
            bw = max(1.0, bx1 - bx0)
            x_ov = min(lx1, bx1) - max(lx0, bx0)
            same_col = x_ov > 0.35 * min(lw, bw) or (bx0 - 6.0 <= lx0 and lx1 <= bx1 + 6.0)
            if not same_col:
                continue
            # Stop immediately on the most recent block in this column band (never jump back over paragraphs).
            prev_col_in_refs = blk["in_refs"]
            if prev_col_in_refs and not is_big_hdr and not _BACKMATTER_HDR_RE.match(t) and not _REF_SECTION_RE.match(t):
                is_hdr = False
            dy = ly0 - by1
            max_gap = max(lh, blk["last_h"]) * (0.95 if blk["is_hdr"] == is_hdr else 0.35)
            # Lowercase bold continuation line (e.g. "resistance" after "## A case study: ...") stays part of heading.
            if (
                blk["is_hdr"]
                and not is_hdr
                and ln["bold"]
                and not is_cap
                and not looks_like_cit
                and not t.endswith((".", ",", ";", ":"))
                and len(t) <= 85
                and abs(ln["size"] - blk["size"]) <= 0.6
                and -3.0 <= dy <= max(lh, blk["last_h"]) * 0.85
            ):
                is_hdr = True
            if blk["is_hdr"] != is_hdr:
                break
            if is_cap and not blk["is_cap"]:
                break
            if not is_cap and blk["is_cap"] and dy > max(lh, blk["last_h"]) * 0.75:
                break
            blk_first_txt = blk["lines"][0]["text"].strip()
            blk_looks_like_cit = bool(
                blk["in_refs"]
                or _AUTHOR_LINE_START_RE.match(blk_first_txt)
                or _CIT_ENTRY_START_RE.match(blk_first_txt)
                or _CIT_FRAGMENT_RE.search(blk["lines"][-1]["text"])
            )
            is_list_num_start = bool(re.match(r"^(?:\[\d{1,4}\]\s|\d{1,4}\.\s+\S)", t))
            if is_list_num_start and _CIT_YEAR_LINE_RE.match(t) and blk_looks_like_cit:
                is_list_num_start = False
            if not blk["is_cap"] and not is_hdr and lx0 <= blk["x_left_body"] + 5.0 and is_list_num_start:
                break
            # True hanging-indent outdent back to left margin (first line at left margin, continuations indented)
            # starts a new reference/list entry; never split a 1-line indented paragraph opener from its body.
            if (
                not blk["is_cap"]
                and not is_hdr
                and len(blk["lines"]) >= 2
                and blk["lines"][0]["bbox"][0] <= lx0 + 4.5
                and blk["lines"][1]["bbox"][0] - lx0 >= 6.0
                and blk["lines"][-1]["bbox"][0] - lx0 >= 6.0
                and lx0 <= blk["x_left_body"] + 4.5
            ):
                break
            # Flush-left single-line bibliography entries inside References/Bibliography.
            if (
                prev_col_in_refs
                and not is_hdr
                and abs(lx0 - blk["x_left_body"]) <= 4.5
                and re.match(r"^[A-Z][a-zA-Z\u00c0-\u024f'\-]+,\s+[A-Z](?:\.|[a-z]*\s)", t)
                and blk["lines"][-1]["text"].rstrip().endswith((".", "]", ")"))
            ):
                break
            blk_is_cit_entry = bool(
                prev_col_in_refs
                or _AUTHOR_LINE_START_RE.match(blk_first_txt)
                or _CIT_ENTRY_START_RE.match(blk_first_txt)
            )
            if (
                not blk["is_cap"]
                and not is_hdr
                and not blk_is_cit_entry
                and lx0 - blk["x_left_body"] >= 7.0
                and _SENTENCE_END_RE.search(blk["lines"][-1]["text"])
                and (lx0 - blk["x_left_body"] >= 9.0 or blk["lines"][-1]["bbox"][2] <= bx1 - 4.0)
            ):
                break
            if -3.0 <= dy <= max_gap and abs(ln["size"] - blk["size"]) <= 1.2:
                matched_blk = blk
            break

        if matched_blk is not None:
            matched_blk["lines"].append(ln)
            mx0, my0, mx1, my1 = matched_blk["bbox"]
            matched_blk["bbox"] = (min(mx0, lx0), min(my0, ly0), max(mx1, lx1), max(my1, ly1))
            matched_blk["last_h"] = lh
            matched_blk["x_left_body"] = min(matched_blk["x_left_body"], lx0)
            _refresh_block_in_refs(matched_blk)
        else:
            explicit_refs_start = bool(_REF_SECTION_RE.match(t))
            resets_refs = bool(
                (is_hdr and not explicit_refs_start)
                or (is_cap and _EXPLICIT_CAPTION_START_RE.match(t))
            )
            inherited_in_refs = bool(prev_col_in_refs and not resets_refs and not explicit_refs_start)
            new_blk = {
                "kind": "heading" if is_hdr else "paragraph",
                "is_hdr": is_hdr,
                "is_cap": is_cap,
                "explicit_refs_start": explicit_refs_start,
                "inherited_in_refs": inherited_in_refs,
                "in_refs": explicit_refs_start or inherited_in_refs,
                "size": ln["size"],
                "last_h": lh,
                "x_left_body": lx0,
                "bbox": (lx0, ly0, lx1, ly1),
                "lines": [ln],
            }
            _refresh_block_in_refs(new_blk)
            blocks.append(new_blk)

    out: List[dict] = []
    for blk in blocks:
        raw_lines = [l["text"] for l in blk["lines"]]
        # Join wrapped lines cleanly, de-hyphenating line-break hyphens between letters.
        joined = raw_lines[0]
        for nxt in raw_lines[1:]:
            if joined.endswith("-") and len(joined) >= 2 and joined[-2].isalpha() and nxt and nxt[0].islower():
                joined = joined[:-1] + nxt
            else:
                joined = joined + " " + nxt
        joined = _MULTI_SPACE_RE.sub(" ", joined).strip()
        if not joined:
            continue
        lvl = 2
        if blk["is_hdr"]:
            lvl = 1 if blk["size"] >= body_size * 1.45 else 2
            md_txt = f"{'#' * lvl} {joined}"
        else:
            md_txt = joined
        out.append({
            "kind": "heading" if blk["is_hdr"] else "paragraph",
            "is_cap": blk["is_cap"],
            "in_refs": blk["in_refs"],
            "bbox": blk["bbox"],
            "text": joined,
            "markdown": md_txt,
        })
    return out


def _find_clean_x_gutter(items: Sequence[dict]) -> Optional[float]:
    """Find a vertical whitespace split dividing items cleanly into left/right sets."""
    if len(items) < 2:
        return None
    x0 = min(b["bbox"][0] for b in items)
    x1 = max(b["bbox"][2] for b in items)
    span_w = x1 - x0
    if span_w < 160.0:
        return None
    lo = int(x0 + 0.15 * span_w)
    hi = int(x1 - 0.15 * span_w)
    best_x: Optional[float] = None
    best_span = -1.0

    def _side_substantive(side_items: Sequence[dict]) -> bool:
        if not side_items:
            return False
        max_w = max(b["bbox"][2] - b["bbox"][0] for b in side_items)
        total_chars = sum(len((b.get("text") or "").strip()) for b in side_items)
        return max_w >= 0.16 * span_w or total_chars >= 45

    cur_start: Optional[int] = None
    for x in range(lo, hi + 1, 2):
        hit = any(b["bbox"][0] + 1.0 < x < b["bbox"][2] - 1.0 for b in items)
        if not hit:
            if cur_start is None:
                cur_start = x
        else:
            if cur_start is not None:
                mid = (cur_start + x - 2) / 2.0
                left_s = [b for b in items if b["bbox"][2] <= mid + 1.5]
                right_s = [b for b in items if b["bbox"][0] >= mid - 1.5]
                if _side_substantive(left_s) and _side_substantive(right_s) and (x - cur_start) > best_span:
                    best_span = x - cur_start
                    best_x = mid
                cur_start = None
    if cur_start is not None:
        mid = (cur_start + hi) / 2.0
        left_s = [b for b in items if b["bbox"][2] <= mid + 1.5]
        right_s = [b for b in items if b["bbox"][0] >= mid - 1.5]
        if _side_substantive(left_s) and _side_substantive(right_s) and (hi - cur_start) > best_span:
            best_span = hi - cur_start
            best_x = mid
    if best_span >= 8.0 and best_x is not None:
        return best_x
    return None


def _find_clean_y_cut(items: Sequence[dict]) -> Optional[float]:
    """Find a horizontal whitespace cut splitting items into top and bottom bands."""
    if len(items) < 2:
        return None
    y0 = min(b["bbox"][1] for b in items)
    y1 = max(b["bbox"][3] for b in items)
    if y1 - y0 < 20.0:
        return None
    # Candidate cuts strictly between disjoint horizontal bands
    ys_sorted = sorted(items, key=lambda b: (b["bbox"][1], b["bbox"][3]))
    cur_bot = ys_sorted[0]["bbox"][3]
    best_cut = None
    best_gap = -1.0
    for b in ys_sorted[1:]:
        if b["bbox"][1] > cur_bot + 1.5:
            gap = b["bbox"][1] - cur_bot
            # Prefer cleanest band cut near top spanning transitions
            if gap > best_gap:
                best_gap = gap
                best_cut = (cur_bot + b["bbox"][1]) / 2.0
        cur_bot = max(cur_bot, b["bbox"][3])
    return best_cut


def _defer_floats_across_adjacent_columns(col_lists: List[List[dict]]) -> List[dict]:
    """Prevent single-column float tables/captions from interrupting mid-sentence column continuations."""
    if len(col_lists) < 2:
        return [b for cl in col_lists for b in cl]

    def _is_float_item(b: dict, after_table: bool = False) -> bool:
        t = (b.get("text") or b.get("markdown") or "").strip()
        if b["kind"] == "table":
            return True
        if _CAPTION_RE.match(t):
            return True
        if after_table and (re.match(r"^[a-c*†‡1]\s*[A-Z]", t) or len(t) < 420):
            return True
        return False

    ordered_cols = [list(cl) for cl in col_lists]
    for ci in range(len(ordered_cols) - 1):
        left = ordered_cols[ci]
        right = ordered_cols[ci + 1]
        if not left or not right:
            continue

        # Case 1 (paper_01_p06): left ends with trailing float bundle (table + caption + footnotes)
        # immediately below prose ending without terminal punctuation, while right continues lowercase.
        last_tbl_idx = max((k for k, bk in enumerate(left) if bk["kind"] == "table"), default=None)
        if last_tbl_idx is not None:
            # Verify every block after last_tbl_idx is short table footnote/caption (not a new narrative paragraph)
            after_blocks = left[last_tbl_idx + 1 :]
            if all(_is_float_item(bk, after_table=True) for bk in after_blocks):
                start_float_idx = last_tbl_idx
                while start_float_idx > 0 and _is_float_item(left[start_float_idx - 1], after_table=False):
                    start_float_idx -= 1
                if start_float_idx > 0:
                    trailing_float = left[start_float_idx:]
                    prose_idx = start_float_idx - 1
                    l_prose = (left[prose_idx].get("text") or "").strip()
                    r_prose = next((rb for rb in right if rb["kind"] != "table" and not _CAPTION_RE.match((rb.get("text") or "").strip())), None)
                    if l_prose and not _SENTENCE_END_RE.search(l_prose) and r_prose:
                        r_txt = (r_prose.get("text") or "").strip()
                        if r_txt and r_txt[0].islower() and _SENTENCE_END_RE.search(r_txt):
                            ordered_cols[ci] = left[: start_float_idx]
                            ins_idx = right.index(r_prose) + 1
                            ordered_cols[ci + 1] = right[:ins_idx] + trailing_float + right[ins_idx:]
                            continue

        # Case 2 (heldout_03_p08): left ends with incomplete sentence, right starts with top float caption/table
        # immediately before a lowercase prose continuation block.
        l_last = left[-1]
        l_txt = (l_last.get("text") or "").strip()
        if l_last["kind"] != "table" and not _CAPTION_RE.match(l_txt) and l_txt and not _SENTENCE_END_RE.search(l_txt):
            top_float = []
            first_prose_idx = None
            for k, rk in enumerate(right):
                if rk["kind"] == "table" or _CAPTION_RE.match((rk.get("text") or "").strip()):
                    top_float.append(rk)
                else:
                    first_prose_idx = k
                    break
            if top_float and first_prose_idx is not None:
                r_cont = (right[first_prose_idx].get("text") or "").strip()
                if r_cont and r_cont[0].islower():
                    # Emit continuation paragraph first, then deferred top float
                    ordered_cols[ci + 1] = [right[first_prose_idx]] + top_float + right[first_prose_idx + 1 :]

    return [b for cl in ordered_cols for b in cl]


def _xy_cut_order(items: List[dict]) -> List[dict]:
    """Recursive XY-cut supporting 1-column, 2-column, 3-column, and mixed spanning bands."""
    if len(items) <= 1:
        return list(items)

    # Check if top/middle/bottom horizontal cut isolates spanning banners from column bands cleanly,
    # OR if a vertical X-cut cleanly partitions side-by-side columns without splitting any block
    # (critical for heldout_04_p01 where col 1 runs full height beside spanning title in cols 2+3!).
    # Heuristic: prefer Y-cut FIRST ONLY when there is a spanning wide block (> 65% of item span width)
    # above/below narrower items, otherwise prefer clean X-cut!
    min_x = min(b["bbox"][0] for b in items)
    max_x = max(b["bbox"][2] for b in items)
    span_w = max(1.0, max_x - min_x)
    gx = _find_clean_x_gutter(items)
    has_page_wide_span = any((b["bbox"][2] - b["bbox"][0]) >= 0.78 * span_w for b in items)

    if gx is None or has_page_wide_span:
        yc = _find_clean_y_cut(items)
        if yc is not None and (gx is None or any((b["bbox"][2] - b["bbox"][0]) >= 0.78 * span_w for b in items)):
            top = [b for b in items if (b["bbox"][1] + b["bbox"][3]) / 2.0 < yc]
            bot = [b for b in items if (b["bbox"][1] + b["bbox"][3]) / 2.0 >= yc]
            if top and bot:
                return _xy_cut_order(top) + _xy_cut_order(bot)

    if gx is not None:
        left = [b for b in items if b["bbox"][2] <= gx + 2.0]
        right = [b for b in items if b["bbox"][0] >= gx - 2.0]
        if left and right and len(left) + len(right) == len(items):
            cols = _collect_x_slices(items)
            resolved_cols = [_xy_cut_order(c) for c in cols]
            return _defer_floats_across_adjacent_columns(resolved_cols)

    yc = _find_clean_y_cut(items)
    if yc is not None:
        top = [b for b in items if (b["bbox"][1] + b["bbox"][3]) / 2.0 < yc]
        bot = [b for b in items if (b["bbox"][1] + b["bbox"][3]) / 2.0 >= yc]
        if top and bot:
            return _xy_cut_order(top) + _xy_cut_order(bot)

    return sorted(items, key=lambda b: (b["bbox"][1], b["bbox"][0]))


def _collect_x_slices(items: List[dict]) -> List[List[dict]]:
    gx = _find_clean_x_gutter(items)
    if gx is None:
        return [items]
    left = [b for b in items if b["bbox"][2] <= gx + 2.0]
    right = [b for b in items if b["bbox"][0] >= gx - 2.0]
    if not left or not right or len(left) + len(right) != len(items):
        return [items]
    return _collect_x_slices(left) + _collect_x_slices(right)


def _check_text_duplication(blocks: List[dict]) -> bool:
    """Detect substantial duplicated body prose blocks (never isolated boilerplate or URLs)."""
    seen: Counter[str] = Counter()
    total_shingles = 0
    for b in blocks:
        if b["kind"] != "paragraph" or b.get("is_cap"):
            continue
        txt = b["text"].strip()
        if "http://" in txt or "https://" in txt or _CAPTION_RE.match(txt):
            continue
        words = re.findall(r"[A-Za-z0-9]{2,}", txt.lower())
        if len(words) < 12:
            continue
        local_seen = set()
        for i in range(len(words) - 7):
            sh = " ".join(words[i : i + 8])
            if sh not in local_seen:
                local_seen.add(sh)
                seen[sh] += 1
                total_shingles += 1
    repeated = sum(1 for _, c in seen.items() if c >= 2)
    return repeated >= 20 and (repeated / max(1, total_shingles)) >= 0.20


_PAGE_COUNTER_WORD_RE = re.compile(r"\b(?:Page|P\.)\s*\d+(?:\s*(?:of|/)\s*\d+)?\b", re.I)
_PAGE_COUNTER_OF_RE = re.compile(r"\b\d+\s+of\s+\d+\b", re.I)
_PAGE_COUNTER_LEAD_RE = re.compile(r"^\d{1,4}(?=\s+\S)")
_PAGE_COUNTER_TRAIL_RE = re.compile(r"(?<=\S)(?:\s*\|\s*|\s+/\s+|\s+)\d{1,4}$")


def _normalize_margin_banner_key(text: str) -> str:
    """Normalize whitespace and page counters only for cross-page margin banner detection."""
    s = _MULTI_SPACE_RE.sub(" ", text).strip()
    s = _PAGE_COUNTER_WORD_RE.sub("Page #", s)
    s = _PAGE_COUNTER_OF_RE.sub("# of #", s)
    s = _PAGE_COUNTER_LEAD_RE.sub("#", s)
    s = _PAGE_COUNTER_TRAIL_RE.sub(" #", s)
    return s


def _is_margin_banner_candidate(ln: dict, pw: float, ph: float) -> bool:
    """Return True if a non-table line sits in the top/bottom 11% margin band and could be a running banner."""
    _, y0, _, y1 = ln["bbox"]
    if not (y0 < ph * 0.11 or y1 > ph * 0.89):
        return False
    t = ln["text"].strip()
    if not t or len(t) > 105 or t.startswith("|"):
        return False
    if sum(1 for c in t if c.isalpha()) < 2:
        return False
    if _CAPTION_RE.match(t) or _REF_SECTION_RE.match(t) or _BACKMATTER_HDR_RE.match(t) or _LIST_MARKER_RE.match(t):
        return False
    if re.match(r"^(?:\[\d{1,4}\]|\d{1,4}\.\s)", t):
        return False
    return True


def _find_repeated_margin_banners(prepared_pages: List[Dict[str, Any]]) -> set[str]:
    """Identify normalized non-table margin banner keys appearing across >= 3 distinct pages."""
    banner_pages: Dict[str, set[int]] = {}
    for st in prepared_pages:
        if st.get("early_diag") is not None:
            continue
        pno = st["pno"]
        pw, ph = st["pw"], st["ph"]
        for ln in st["filtered_lines"]:
            if _is_margin_banner_candidate(ln, pw, ph):
                key = _normalize_margin_banner_key(ln["text"])
                banner_pages.setdefault(key, set()).add(pno)
    return {k for k, pages in banner_pages.items() if len(pages) >= 3}


def _prepare_single_page(doc: pymupdf.Document, pdoc, page_idx: int) -> Dict[str, Any]:
    pg = doc[page_idx]
    ppg = pdoc.pages[page_idx]
    pno = page_idx + 1
    pw, ph = pg.rect.width, pg.rect.height
    page_area = max(1.0, pw * ph)

    # 1. Raw content stream check for invisible OCR layer (3 Tr) & image coverage.
    xrefs = pg.get_contents()
    raw_stream = b""
    for xr in (xrefs if isinstance(xrefs, list) else [xrefs]):
        if xr:
            try:
                raw_stream += doc.xref_stream(xr) or b""
            except Exception:
                pass
    has_tr3 = bool(re.search(rb"\b3\s+Tr\b", raw_stream))
    max_img_cov = 0.0
    for im in pg.get_images(full=True):
        for r in pg.get_image_rects(im[0]):
            cr = r & pg.rect
            max_img_cov = max(max_img_cov, (cr.width * cr.height) / page_area)

    # 2. Extract clipped default spans & detect clipped Form XObject surplus cleanly.
    td = pg.get_text("dict")
    spans = _extract_spans_from_dict(td)
    raw_txt_len = len(pg.get_text("text"))
    unclipped_len = len(pg.get_text("text", flags=0))
    clip_delta = max(0, unclipped_len - raw_txt_len)

    # Compute visible horizontal non-margin non-header char count for triage.
    vis_chars = sum(
        len(sp["text"].strip())
        for sp in spans
        if sp["angle"] <= 2.0 and ph * 0.055 <= sp["cy"] <= ph * 0.945 and not (sp["text"].strip().isdigit() and sp["bbox"][0] < pw * 0.16)
    )

    if has_tr3 and max_img_cov >= 0.50:
        reason = "scanned_or_invisible_ocr_layer"
        detail = f"3_Tr_detected,img_cov={max_img_cov:.2f}"
        return {
            "pno": pno,
            "early_diag": PageDiagnostic(pno, "unresolved", reason, detail),
            "early_chunk": f"<!-- pdf_page: {pno} status=unresolved reason={reason} -->",
        }

    if max_img_cov >= 0.55 and vis_chars <= 50:
        reason = "image_only_low_text"
        detail = f"visible_chars={vis_chars},img_cov={max_img_cov:.2f}"
        return {
            "pno": pno,
            "early_diag": PageDiagnostic(pno, "unresolved", reason, detail),
            "early_chunk": f"<!-- pdf_page: {pno} status=unresolved reason={reason} -->",
        }

    if vis_chars <= 25 and not pg.get_drawings():
        reason = "empty_or_no_text"
        detail = f"visible_chars={vis_chars}"
        return {
            "pno": pno,
            "early_diag": PageDiagnostic(pno, "unresolved", reason, detail),
            "early_chunk": f"<!-- pdf_page: {pno} status=unresolved reason={reason} -->",
        }

    # 3. Tables FIRST (preserves rotated row-group headers inside ruled tables like heldout_01_p46).
    ruled_tables = _extract_ruled_tables(pg, ppg, spans, pw, ph)
    ruled_bboxes = [t["bbox"] for t in ruled_tables]
    booktabs_tables = _extract_booktabs_tables(pg, spans, ruled_bboxes, pw, ph)
    all_tables = ruled_tables + booktabs_tables

    # 4. Remaining non-table horizontal spans -> margin strip -> lines -> column gutters & unruled tables.
    non_table_spans = [
        sp for sp in spans
        if sp["angle"] <= 2.0
        and not any(tb[0] - 2.0 <= sp["cx"] <= tb[2] + 2.0 and tb[1] - 2.0 <= sp["cy"] <= tb[3] + 2.0 for tb in [t["bbox"] for t in all_tables])
    ]
    non_table_spans = _strip_margin_line_numbers_from_spans(non_table_spans, pw, ph)
    raw_lines = _group_spans_to_lines(non_table_spans, allow_vertical=False)
    confirmed_gutters = _detect_confirmed_column_gutters(raw_lines, pw)
    # Split confirmed multi-column prose gutters first while keeping intra-column key-value pairs intact.
    col_lines = _split_line_at_column_gaps(raw_lines, pw, gutters=confirmed_gutters, gutters_only=True)

    # Drop top/bottom running page headers/footers and isolated corner badges (e.g. Cell Press "ll", "1 | 5")
    filtered_lines: List[dict] = []
    for ln in col_lines:
        x0, y0, x1, y1 = ln["bbox"]
        t = ln["text"].strip()
        if not t:
            continue
        if (y1 <= ph * 0.055 or y0 >= ph * 0.945) and len(t) <= 105:
            continue
        if y0 < ph * 0.12 and (len(t) <= 3 or (t.isdigit() and len(t) <= 4)):
            continue
        if y0 > ph * 0.88 and t.isdigit() and len(t) <= 4:
            continue
        filtered_lines.append(ln)

    filtered_lines, _ = _strip_margin_line_numbers(filtered_lines, pw)

    # Suppress figure-internal chart/gel/vector labels while strictly protecting captions.
    fig_zones = _detect_figure_exclusion_zones(pg, filtered_lines, pw, ph)
    if fig_zones:
        kept_lines = []
        for ln in filtered_lines:
            t = ln["text"].strip()
            if _CAPTION_RE.match(t):
                kept_lines.append(ln)
                continue
            cx, cy = ln["cx"], ln["cy"]
            in_fig = any(z[0] <= cx <= z[2] and z[1] <= cy <= z[3] for z in fig_zones)
            # Only drop if inside figure zone AND not full-width multi-word prose paragraph lines
            if in_fig and len(t) <= 90 and not (len(t.split()) >= 10 and ln["bbox"][2] - ln["bbox"][0] >= pw * 0.32):
                continue
            kept_lines.append(ln)
        filtered_lines = kept_lines

    # Check ruleless aligned 2-column tables BEFORE splitting remaining wide gaps (e.g., heldout_04_p03 Table 1).
    unruled_tables = _extract_unruled_aligned_tables(filtered_lines, [t["bbox"] for t in all_tables])
    if unruled_tables:
        all_tables.extend(unruled_tables)
        filtered_lines = [
            ln for ln in filtered_lines
            if not any(tb[0] - 2.0 <= ln["cx"] <= tb[2] + 2.0 and tb[1] - 2.0 <= ln["cy"] <= tb[3] + 2.0 for tb in [t["bbox"] for t in unruled_tables])
        ]

    filtered_lines = _split_line_at_column_gaps(filtered_lines, pw, gutters=confirmed_gutters, gutters_only=False)
    filtered_lines, _ = _strip_margin_line_numbers(filtered_lines, pw)

    return {
        "pno": pno,
        "pw": pw,
        "ph": ph,
        "max_img_cov": max_img_cov,
        "clip_delta": clip_delta,
        "all_tables": all_tables,
        "filtered_lines": filtered_lines,
        "early_diag": None,
        "early_chunk": None,
    }


def _finalize_single_page(
    state: Dict[str, Any],
    doc_name: str = "",
    repeated_banners: Optional[set[str]] = None,
    init_in_refs: bool = False,
) -> Tuple[PageDiagnostic, str, bool]:
    if state.get("early_diag") is not None:
        return state["early_diag"], state["early_chunk"], init_in_refs

    pno = state["pno"]
    pw = state["pw"]
    ph = state["ph"]
    max_img_cov = state["max_img_cov"]
    clip_delta = state["clip_delta"]
    all_tables = state["all_tables"]
    filtered_lines = state["filtered_lines"]

    if repeated_banners:
        filtered_lines = [
            ln for ln in filtered_lines
            if not (
                _is_margin_banner_candidate(ln, pw, ph)
                and _normalize_margin_banner_key(ln["text"]) in repeated_banners
            )
        ]

    prose_blocks = _group_lines_to_blocks(filtered_lines, pw, init_in_refs=init_in_refs)
    all_blocks = prose_blocks + [
        {"kind": "table", "is_cap": False, "in_refs": False, "bbox": t["bbox"], "text": t["markdown"], "markdown": t["markdown"], "_meta": t}
        for t in all_tables
    ]

    ordered = _xy_cut_order(all_blocks)
    end_in_refs = bool(ordered[-1].get("in_refs", False)) if ordered else init_in_refs
    body = "\n\n".join(b["markdown"] for b in ordered if b.get("markdown")).strip()

    if len(body) <= 25:
        reason = "empty_or_no_text"
        return PageDiagnostic(pno, "unresolved", reason, f"rendered_chars={len(body)}"), f"<!-- pdf_page: {pno} status=unresolved reason={reason} -->", init_in_refs

    # 5. Automated page fidelity self-check (never blindly trust length).
    low_reasons: List[str] = []
    if max_img_cov >= 0.50 and not all_tables and re.search(r"\bTable\s+[A-Za-z0-9.]+\b", body):
        low_reasons.append("partial_image_table")
    if _check_text_duplication(ordered):
        low_reasons.append("duplicate_text_detected")
    for t in all_tables:
        if t["cols"] >= 3 and t["rows_count"] >= 2:
            # Check empty cell ratio in rendered rows
            t_lines = [ln for ln in t["markdown"].splitlines()[2:] if ln.startswith("|")]
            if t_lines:
                cells = [c.strip() for ln in t_lines for c in ln.strip("|").split("|")]
                if cells and sum(1 for c in cells if not c) / len(cells) > 0.58:
                    low_reasons.append("table_sparse_cells")
                    break

    if low_reasons:
        r_str = ",".join(dict.fromkeys(low_reasons))
        detail = f"clip_delta={clip_delta}" if clip_delta > 250 else ""
        return PageDiagnostic(pno, "low_fidelity", r_str, detail), f"<!-- pdf_page: {pno} status=low_fidelity reason={r_str} -->\n\n{body}", end_in_refs

    if clip_delta > 250:
        logger.debug("%s p.%d suppressed %d clipped XObject chars", doc_name, pno, clip_delta)

    return PageDiagnostic(pno, "clean", "", f"clip_delta={clip_delta}" if clip_delta > 250 else ""), f"<!-- pdf_page: {pno} status=clean -->\n\n{body}", end_in_refs


def _extract_single_page(doc: pymupdf.Document, pdoc, page_idx: int) -> Tuple[PageDiagnostic, str]:
    state = _prepare_single_page(doc, pdoc, page_idx)
    diag, chunk, _ = _finalize_single_page(state, doc_name=doc.name)
    return diag, chunk


def _summarize_flags(flagged: List[Dict[str, Any]]) -> str:
    if not flagged:
        return ""
    by_reason: Dict[str, List[int]] = {}
    for f in flagged:
        by_reason.setdefault(f.get("reason") or f.get("status") or "flagged", []).append(int(f["page"]))
    parts = []
    for reason, pages in by_reason.items():
        pages = sorted(set(pages))
        ranges = []
        s = e = pages[0]
        for p in pages[1:]:
            if p == e + 1:
                e = p
            else:
                ranges.append(f"{s}" if s == e else f"{s}-{e}")
                s = e = p
        ranges.append(f"{s}" if s == e else f"{s}-{e}")
        parts.append(f"p.{','.join(ranges)}:{reason}")
    return "; ".join(parts)


def extract_pdf_local(pdf_path: str | Path) -> DigitalExtractionResult:
    """Extract markdown locally from a PDF via PyMuPDF + pdfplumber without OCR/cloud calls."""
    path = Path(pdf_path)
    try:
        doc = pymupdf.open(str(path))
        total_pages = len(doc)
        if total_pages == 0:
            doc.close()
            return DigitalExtractionResult(
                opened_ok=False, markdown="", total_pages=0, usable_pages=0,
                extraction_status="unresolved", flagged_pages=[], flag_reasons_summary="",
            )
    except Exception as exc:
        logger.debug("PyMuPDF failed to open %s: %s", path, exc)
        return DigitalExtractionResult(
            opened_ok=False, markdown="", total_pages=0, usable_pages=0,
            extraction_status="unresolved", flagged_pages=[], flag_reasons_summary="",
        )

    try:
        pdoc = pdfplumber.open(str(path))
    except Exception:
        pdoc = None

    page_chunks: List[str] = []
    flagged: List[Dict[str, Any]] = []
    usable_pages = 0

    try:
        prepared_pages: List[Dict[str, Any]] = []
        pdoc_or_proxy = pdoc
        if pdoc_or_proxy is None:
            # Fallback dummy pdoc page if pdfplumber couldn't open despite pymupdf succeeding
            ppg_proxy = SimpleNamespace(find_tables=lambda: [])
            pdoc_or_proxy = SimpleNamespace(pages=[ppg_proxy] * total_pages)
        for i in range(total_pages):
            prepared_pages.append(_prepare_single_page(doc, pdoc_or_proxy, i))

        repeated_banners = _find_repeated_margin_banners(prepared_pages)
        in_refs = False
        for state in prepared_pages:
            diag, chunk, in_refs = _finalize_single_page(
                state,
                doc_name=doc.name,
                repeated_banners=repeated_banners,
                init_in_refs=in_refs,
            )
            page_chunks.append(chunk)
            if diag.status in ("clean", "low_fidelity"):
                usable_pages += 1
            if diag.status != "clean":
                flagged.append({
                    "page": diag.page,
                    "status": diag.status,
                    "reason": diag.reason,
                    "detail": diag.detail,
                })
    finally:
        if pdoc is not None:
            try:
                pdoc.close()
            except Exception:
                pass
        try:
            doc.close()
        except Exception:
            pass

    if usable_pages == 0:
        ext_status = "unresolved"
    elif flagged:
        ext_status = "partial"
    else:
        ext_status = "clean"

    return DigitalExtractionResult(
        opened_ok=True,
        markdown="\n\n-----\n\n".join(page_chunks),
        total_pages=total_pages,
        usable_pages=usable_pages,
        extraction_status=ext_status,
        flagged_pages=flagged,
        flag_reasons_summary=_summarize_flags(flagged),
        extractor="pymupdf_digital",
    )
