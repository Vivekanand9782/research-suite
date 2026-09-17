"""Generate positive_seeds.bib and negative_seeds.bib from pipeline output.

Usage:
    python generate_seeds.py <enriched_md_or_final_list> [--output-dir DIR]

Logic:
  - Positive seeds: all papers from the original enriched MD (section 1 of
    the final download list, or the full file if it's a plain enriched MD).
  - Negative seeds: papers rejected by the AI filter. Full metadata is pulled
    from the enriched recommendations file (_3_enriched_recs.md) by matching
    titles against the _decisions.json reject list.

Output placement (auto-detected):
  - Path B (bib input): next to the original .bib file (same directory).
  - Path A (scrape): in the pipeline output directory alongside the enriched file.
  - Or specify --output-dir explicitly.
"""

import json
import re
import sys
from pathlib import Path

from enricher import parse_md_entries


def _sanitize_key(title: str, idx: int) -> str:
    words = re.findall(r"[A-Za-z0-9]+", title or "")
    return "_".join(words[:4]).lower() if words else f"paper_{idx}"


def _entry_to_bib(entry: dict, idx: int, prefix: str = "") -> str:
    key = prefix + _sanitize_key(entry.get("title", ""), idx)
    lines = [f"@article{{{key},"]
    fields = [
        ("title", entry.get("title", "")),
        ("author", (entry.get("authors") or "").replace(";", " and ")),
        ("year", entry.get("year", "")),
        ("journal", entry.get("journal", "")),
        ("doi", entry.get("doi", "")),
        ("abstract", entry.get("abstract", "")),
    ]
    for name, val in fields:
        if val and val.strip():
            val = " ".join(val.split())
            lines.append(f"  {name} = {{{val}}},")
    lines.append("}\n")
    return "\n".join(lines)


def _normalize_title(t: str) -> str:
    """Lowercase, strip braces/punctuation for fuzzy matching."""
    return re.sub(r"[^a-z0-9 ]", "", (t or "").lower()).strip()


def _find_sibling(enriched_path: Path, pattern: str) -> Path | None:
    """Find a sibling file matching a glob pattern."""
    for f in enriched_path.parent.glob(pattern):
        return f
    return None


def _find_original_bib(enriched_path: Path) -> Path | None:
    """Try to find the original .bib that produced this enriched output."""
    try:
        header = enriched_path.read_text(encoding="utf-8")[:500]
        m = re.search(r"Generated from `([^`]+\.bib)`", header)
        if m:
            bib_name = m.group(1)
            for candidate in [
                enriched_path.parent / bib_name,
                enriched_path.parent.parent / bib_name,
                enriched_path.parent.parent.parent / bib_name,
            ]:
                if candidate.exists():
                    return candidate
    except Exception:
        pass
    return None


def generate_seeds(enriched_file: str, output_dir: str | None = None) -> dict:
    """Generate positive and negative seed .bib files from pipeline output."""
    enriched_path = Path(enriched_file)
    if not enriched_path.exists():
        raise FileNotFoundError(f"File not found: {enriched_file}")

    text = enriched_path.read_text(encoding="utf-8")

    # --- Positive seeds: original bibliography papers ---
    if "# 1. Original Bibliography" in text:
        parts = re.split(r"^# 2\.", text, maxsplit=1, flags=re.MULTILINE)
        positive_entries = parse_md_entries(parts[0])
    else:
        positive_entries = parse_md_entries(text)

    # Drop entries without a title
    positive_entries = [e for e in positive_entries if (e.get("title") or "").strip()]

    # --- Negative seeds: rejected papers with full metadata ---
    negative_entries = []

    # Find decisions JSON
    decisions_path = _find_sibling(enriched_path, "*_decisions.json")
    if not decisions_path:
        # Try deriving from filename
        stem = enriched_path.stem
        for suffix in ("_1_original_enriched", "_4_final_download_list"):
            base = stem.replace(suffix, "")
            candidate = enriched_path.parent / f"{base}_4_final_download_list_decisions.json"
            if candidate.exists():
                decisions_path = candidate
                break

    # Find enriched recs file (has full metadata for rejected papers)
    recs_path = _find_sibling(enriched_path, "*_3_enriched_recs.md")

    if decisions_path and decisions_path.exists():
        raw = json.loads(decisions_path.read_text(encoding="utf-8"))
        decisions = raw.get("decisions", raw) if isinstance(raw, dict) else raw
        rejected_titles = [
            _normalize_title(d.get("title", ""))
            for d in decisions
            if (d.get("decision") or "").lower() == "reject"
        ]

        # Cross-reference with enriched recs for full metadata
        if recs_path and recs_path.exists():
            recs_text = recs_path.read_text(encoding="utf-8")
            all_recs = parse_md_entries(recs_text)
            for entry in all_recs:
                norm = _normalize_title(entry.get("title", ""))
                if not norm:
                    continue
                for rt in rejected_titles:
                    if not rt:
                        continue
                    # Match if either title starts with the other's first 80 chars
                    if norm == rt or norm.startswith(rt[:80]) or rt.startswith(norm[:80]):
                        negative_entries.append(entry)
                        break
            print(f"  [seeds] Matched {len(negative_entries)}/{len(rejected_titles)} rejected papers with full metadata")
        else:
            # Fallback: use just title + reason from decisions
            for d in decisions:
                if (d.get("decision") or "").lower() == "reject":
                    negative_entries.append({
                        "title": d.get("title", ""),
                        "abstract": d.get("reason", ""),
                    })
            print(f"  [seeds] No enriched recs file found; using decision reasons as abstracts")
    else:
        print("  [!] No _decisions.json found; negative_seeds.bib will be empty.")

    # --- Determine output directory ---
    if output_dir:
        out_dir = Path(output_dir)
    else:
        orig_bib = _find_original_bib(enriched_path)
        if orig_bib:
            out_dir = orig_bib.parent
        else:
            out_dir = enriched_path.parent

    out_dir.mkdir(parents=True, exist_ok=True)
    pos_path = out_dir / "positive_seeds.bib"
    neg_path = out_dir / "negative_seeds.bib"

    # Write positive seeds
    with open(pos_path, "w", encoding="utf-8") as f:
        f.write(f"% Positive seeds: {len(positive_entries)} papers confirmed relevant.\n")
        f.write(f"% Source: {enriched_path.name}\n\n")
        for i, entry in enumerate(positive_entries, 1):
            f.write(_entry_to_bib(entry, i, prefix="pos_"))

    # Write negative seeds
    with open(neg_path, "w", encoding="utf-8") as f:
        f.write(f"% Negative seeds: {len(negative_entries)} papers rejected by AI filter.\n")
        if decisions_path:
            f.write(f"% Source: {decisions_path.name}\n\n")
        else:
            f.write("\n")
        for i, entry in enumerate(negative_entries, 1):
            f.write(_entry_to_bib(entry, i, prefix="neg_"))

    print(f"\n[+] Seed files generated:")
    print(f"    Positive: {pos_path} ({len(positive_entries)} papers)")
    print(f"    Negative: {neg_path} ({len(negative_entries)} papers)")
    return {
        "positive_seeds": str(pos_path),
        "negative_seeds": str(neg_path),
        "positive_count": len(positive_entries),
        "negative_count": len(negative_entries),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python generate_seeds.py <enriched_md> [--output-dir DIR]")
        sys.exit(1)
    out = None
    if "--output-dir" in sys.argv:
        idx = sys.argv.index("--output-dir")
        out = sys.argv[idx + 1]
    generate_seeds(sys.argv[1], output_dir=out)
