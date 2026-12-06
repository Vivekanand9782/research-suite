#!/usr/bin/env python3
"""
check_plagiarism.py — Rule #8 8-contiguous-word n-gram detector.

GEMINI.md v2.3 Rule #8 forbids ≥8 contiguous words copied verbatim from
a source paper unless they are quoted with citation OR are
non-substitutable technical noun phrases (gene names, cultivar names,
method names, etc.). This script implements the structural half: it
finds 8-grams in the target document that also appear in any file under
the source corpus.

Source corpus (default search roots):

    - data/                (raw research papers)
    - research-wiki/       (ingested research notes)
    - generated_content/   (only sibling .citations.json title strings)

`.md`, `.txt`, and `.json` files are scanned. `.pdf` files are extracted
with `pdftotext` into a `.txt` sibling next to the PDF (created once, then
reused); PDFs without `pdftotext` on PATH are counted as skipped.

After collecting candidate n-grams, the script applies a technical-noun
exemption layer:

    - 8-grams that are >= 60% gene-symbol-shaped tokens are exempted.
    - 8-grams whose words are all in a small "method-name" allow-list
      (e.g. "agrobacterium tumefaciens mediated transformation of
      arabidopsis thaliana floral dip method") are exempted.
    - Quoted spans (within "..." or “...”) immediately followed by an
      in-text citation `(Author, Year)` are exempted (Rule #8 allows
      direct quotation if cited).

Usage:

    python3 scripts/check_plagiarism.py generated_content/<doc>.md
    python3 scripts/check_plagiarism.py <doc>.md --corpus data/ research-wiki/
    python3 scripts/check_plagiarism.py <doc>.md --n 8 --report report.json
    python3 scripts/check_plagiarism.py <doc>.md --strict   # any hit fails

Exit codes:

    0  no actionable plagiarism hits
    1  one or more hits remain after exemptions (in --strict mode)
       OR raw hits printed (default mode) — exits 0 to surface for review
       only when --strict is omitted.
    2  prerequisite missing (e.g. document or corpus unreadable)
    3  invocation error
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research-wiki"))
from citation_document import ensure_markdown_doc  # noqa: E402

DEFAULT_CORPUS = [
    WORKSPACE_ROOT / "data",
    WORKSPACE_ROOT / "research-wiki" / "raw" / "papers",
    WORKSPACE_ROOT / "research-wiki" / "wiki" / "sources",
    WORKSPACE_ROOT / "generated_content",
]
DEFAULT_EXTENSIONS = {".md", ".txt", ".json"}

# Files we always skip in the corpus — they are sibling artifacts of the target
# (manifests, seeds) and would create circular self-matches against the
# document's own reference list.
SIBLING_SUFFIXES = (".citations.json", ".seeds.json")

# Markdown headings that mark the start of a reference / bibliography list.
# Everything from the first such heading to the next sibling heading (or EOF)
# is excluded from the *target* scan because rendered references duplicate
# manifest titles by design.
REFERENCE_HEADING_RE = re.compile(
    r"^(#{1,6})\s+(?:references|bibliography|works\s+cited|literature\s+cited)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

DEFAULT_N = 8

# Technical-noun word allow-list. These are the sorts of words for which a
# verbatim n-gram is more likely a method recipe than a paraphrase failure.
METHOD_NOUN_TOKENS = {
    "agrobacterium", "tumefaciens", "rhizogenes", "mediated", "transformation",
    "floral", "dip", "biolistic", "particle", "bombardment", "crispr", "cas9",
    "cas12a", "cas13", "guide", "rna", "sgrna", "knock", "in", "out", "knockout",
    "knockin", "rt", "qpcr", "rtqpcr", "rt-pcr", "rtpcr", "western", "blot",
    "elisa", "chip", "seq", "rnaseq", "rnaseq", "scrna", "10x", "genomics",
    "phenotyping", "field", "trial", "greenhouse", "growth", "chamber",
    "cultivar", "accession", "haplotype", "allele", "isogenic", "introgression",
    "near-isogenic", "wild", "type", "wildtype", "null", "segregant", "t0",
    "t1", "t2", "t3", "bc1", "bc2", "f1", "f2", "f3", "ril", "dh", "doubled",
    "haploid", "ms", "media", "hoagland", "solution", "hydroponic",
}

# A word is gene-symbol-shaped if it has a digit and a capital letter (heuristic)
GENE_SHAPE_RE = re.compile(r"^[A-Za-z]+\d|^\w*[A-Z]{2,}\w*\d|^Ta[A-Z]")

# Citation marker right after a quoted block: (Author, Year) or [[key]]
INTEXT_CITATION_RE = re.compile(
    r"\(([A-Z][A-Za-z\-']+(?:\s+(?:et\s+al\.|and\s+[A-Z][A-Za-z\-']+))?),\s*\d{4}[a-z]?\)"
    r"|\[\[[a-z0-9_]+\]\]"
)

QUOTED_SPAN_RE = re.compile(r'"([^"]{20,})"|“([^”]{20,})”')


def normalize_token(tok: str) -> str:
    """Lowercase, strip diacritics and surrounding punctuation. Keep digits."""
    tok = unicodedata.normalize("NFKD", tok)
    tok = "".join(c for c in tok if not unicodedata.combining(c))
    tok = tok.lower().strip("‘’'\"().,;:?!]–—-")
    return tok


def tokenize(text: str) -> list[tuple[str, int]]:
    """Return list of (normalized_token, char_offset)."""
    out: list[tuple[str, int]] = []
    for m in re.finditer(r"\S+", text):
        norm = normalize_token(m.group(0))
        if norm:
            out.append((norm, m.start()))
    return out


def ngrams(tokens: list[tuple[str, int]], n: int) -> Iterable[tuple[str, int, int]]:
    """Yield (joined_ngram_text, start_token_index, start_char_offset)."""
    for i in range(len(tokens) - n + 1):
        words = [t for t, _ in tokens[i : i + n]]
        joined = " ".join(words)
        yield joined, i, tokens[i][1]


def is_low_info(words: list[str]) -> bool:
    """Heuristic: skip n-grams that are mostly punctuation, structural, or
    repeated stop-tokens (e.g. markdown table separators '| | | | | | | |',
    code fences, repeated whitespace). True when:

      - fewer than 3 distinct alphabetical tokens, OR
      - any token contains no letters at all (pure symbols).
    """
    alpha_tokens = [w for w in words if any(c.isalpha() for c in w)]
    if len(set(alpha_tokens)) < 3:
        return True
    if not all(any(c.isalpha() for c in w) for w in words):
        return True
    return False


def is_method_recipe(words: list[str]) -> bool:
    """Heuristic: ≥75% of tokens are in the method-noun allow-list."""
    if not words:
        return False
    matches = sum(1 for w in words if w in METHOD_NOUN_TOKENS)
    return (matches / len(words)) >= 0.75


def is_gene_heavy(original_words: list[str]) -> bool:
    """≥60% of words look like gene/protein/cultivar identifiers."""
    if not original_words:
        return False
    matches = sum(1 for w in original_words if GENE_SHAPE_RE.match(w))
    return (matches / len(original_words)) >= 0.60


def find_quoted_with_citation(text: str) -> set[tuple[int, int]]:
    """Return char ranges of quoted spans that have a citation within 60 chars after."""
    ok: set[tuple[int, int]] = set()
    for m in QUOTED_SPAN_RE.finditer(text):
        end = m.end()
        window = text[end : end + 60]
        if INTEXT_CITATION_RE.search(window):
            ok.add((m.start(), m.end()))
    return ok


@dataclass
class Hit:
    ngram: str
    target_line: int
    target_offset: int
    source_path: str
    source_line: int
    exempt_reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "ngram": self.ngram,
            "target_line": self.target_line,
            "target_offset": self.target_offset,
            "source_path": self.source_path,
            "source_line": self.source_line,
            "exempt": bool(self.exempt_reason),
            "exempt_reason": self.exempt_reason,
        }


@dataclass
class CorpusIndex:
    """ngram → list of (source_path, line_number)."""
    by_ngram: dict[str, list[tuple[str, int]]] = field(default_factory=lambda: defaultdict(list))
    files_indexed: int = 0
    skipped_files: int = 0
    pdf_extracted: int = 0

    def add_file(self, path: Path, n: int, target_ngrams: set[str] | None = None) -> None:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except (OSError, UnicodeDecodeError):
            self.skipped_files += 1
            return
        tokens = tokenize(text)
        
        # Precompute line break offsets for efficient linear line lookup
        line_breaks = [m.start() for m in re.finditer(r"\n", text)]
        num_breaks = len(line_breaks)
        current_line = 1
        current_idx = 0
        path_str = str(path)
        
        for joined, _idx, char_off in ngrams(tokens, n):
            if target_ngrams is not None and joined not in target_ngrams:
                continue
            while current_idx < num_breaks and line_breaks[current_idx] < char_off:
                current_line += 1
                current_idx += 1
            self.by_ngram[joined].append((path_str, current_line))
        self.files_indexed += 1


def build_corpus(roots: list[Path], n: int, exclude: Path,
                 extra_excludes: set[Path] | None = None,
                 target_ngrams: set[str] | None = None) -> CorpusIndex:
    import os
    index = CorpusIndex()
    extra_excludes = extra_excludes or set()
    pdftotext = shutil.which("pdftotext")
    for root in roots:
        if not root.exists():
            continue
        for root_dir, dirs, files in os.walk(root):
            # Prune hidden, heavy, and entity/concept directories in-place to optimize traversal
            dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ('venv', 'mlx_env', '.venv', '.backup', '.git', '__pycache__', 'node_modules', 'entities', 'concepts')]

            for file in files:
                if file.startswith('.'):
                    continue
                path = Path(root_dir) / file
                if path.suffix.lower() == ".pdf":
                    # Extract the PDF's text into a sibling .txt once so the
                    # corpus covers the paper store, not just extracted notes.
                    txt_sibling = path.with_suffix(".txt")
                    if txt_sibling.exists():
                        continue  # indexed when the walk reaches the .txt
                    if not pdftotext:
                        index.skipped_files += 1
                        continue
                    try:
                        subprocess.run(
                            ["pdftotext", str(path), str(txt_sibling)],
                            check=True, capture_output=True, timeout=120,
                        )
                        index.pdf_extracted += 1
                        index.add_file(txt_sibling, n, target_ngrams=target_ngrams)
                    except Exception:
                        index.skipped_files += 1
                    continue
                if path.suffix.lower() not in DEFAULT_EXTENSIONS:
                    continue
                # Skip non-citations json files and files larger than 1MB to prevent performance issues
                if path.suffix.lower() == ".json" and not path.name.lower().endswith(".citations.json"):
                    continue
                try:
                    if path.stat().st_size > 1024 * 1024:
                        continue
                except OSError:
                    continue
                # Skip sibling artifacts of the target (manifests, seeds).
                name = path.name.lower()
                if any(name.endswith(suf) for suf in SIBLING_SUFFIXES):
                    continue
                try:
                    resolved = path.resolve()
                    if resolved == exclude.resolve():
                        continue
                    if resolved in extra_excludes:
                        continue
                    if exclude.stem in path.name or path.parent.name.startswith(f"audit_{exclude.stem}"):
                        continue
                except OSError:
                    pass
                index.add_file(path, n, target_ngrams=target_ngrams)
    return index


def strip_reference_section(text: str) -> tuple[str, int]:
    """If the document has a `# References` (or similar) heading, replace
    everything from there to the end with whitespace of the same length.
    Returns (stripped_text, char_offset_where_strip_started_or_len_text).
    Whitespace replacement keeps line numbers and offsets stable so reports
    still point at the right line in the original file.
    """
    m = REFERENCE_HEADING_RE.search(text)
    if not m:
        return text, len(text)
    start = m.start()
    # Replace with whitespace of equal length
    stripped = text[:start] + re.sub(r"[^\n]", " ", text[start:])
    return stripped, start



def detect(target: Path, corpus: CorpusIndex, *, n: int) -> list[Hit]:
    target = ensure_markdown_doc(target)
    raw_text = target.read_text(encoding="utf-8")
    text, _ref_start = strip_reference_section(raw_text)
    quoted_spans = find_quoted_with_citation(text)

    # Build target tokens *and* track raw words for exemption analysis.
    raw_tokens: list[tuple[str, str, int]] = []  # (normalized, raw, char_offset)
    for m in re.finditer(r"\S+", text):
        norm = normalize_token(m.group(0))
        if norm:
            raw_tokens.append((norm, m.group(0).strip("‘’'\"().,;:?!]–—-"), m.start()))

    hits: list[Hit] = []
    for i in range(len(raw_tokens) - n + 1):
        window = raw_tokens[i : i + n]
        joined = " ".join(t[0] for t in window)
        if is_low_info([t[0] for t in window]):
            continue
        if joined not in corpus.by_ngram:
            continue
        char_off = window[0][2]
        # Exemptions.
        if any(start <= char_off < end for start, end in quoted_spans):
            reason = "inside cited quotation"
        elif is_method_recipe([t[0] for t in window]):
            reason = "method-recipe phrase"
        elif is_gene_heavy([t[1] for t in window]):
            reason = "gene/cultivar-heavy phrase"
        else:
            reason = None
        # Pick first source location for compactness; the JSON report keeps all.
        src_path, src_line = corpus.by_ngram[joined][0]
        line = text.count("\n", 0, char_off) + 1
        hits.append(Hit(
            ngram=joined,
            target_line=line,
            target_offset=char_off,
            source_path=src_path,
            source_line=src_line,
            exempt_reason=reason,
        ))
    return hits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("markdown", type=Path, help="Document to scan")
    parser.add_argument("--n", type=int, default=DEFAULT_N,
                        help=f"N-gram length (default {DEFAULT_N})")
    parser.add_argument("--corpus", nargs="*", type=Path, default=None,
                        help="Source corpus roots (default: data/, research-wiki/, "
                             "generated_content/)")
    parser.add_argument("--strict", action="store_true",
                        help="Exit 1 on any actionable hit (default: surface only, exit 0)")
    parser.add_argument("--report", type=Path, default=None,
                        help="Write a JSON report to this path")
    args = parser.parse_args()

    if args.n < 1:
        parser.error("--n must be at least 1")

    if not args.markdown.exists():
        print(f"error: markdown not found: {args.markdown}", file=sys.stderr)
        return 2

    try:
        doc_path = ensure_markdown_doc(args.markdown)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    raw_text = doc_path.read_text(encoding="utf-8")
    stripped_text, _ = strip_reference_section(raw_text)
    target_tokens = tokenize(stripped_text)
    target_ngrams = {joined for joined, _, _ in ngrams(target_tokens, args.n)}

    roots = args.corpus if args.corpus else DEFAULT_CORPUS
    corpus = build_corpus(roots, n=args.n, exclude=doc_path, target_ngrams=target_ngrams)
    if corpus.files_indexed == 0:
        if args.report:
            args.report.write_text(json.dumps({
                "status": "NOT_CHECKED", "reason": "No eligible corpus files were indexed",
                "files_indexed": 0, "files_skipped": corpus.skipped_files,
                "corpus_roots": [str(root) for root in roots],
            }, indent=2), encoding="utf-8")
        print("NOT_CHECKED: no eligible corpus files were indexed; overlap coverage is unavailable.", file=sys.stderr)
        return 2
    hits = detect(doc_path, corpus, n=args.n)
    actionable = [h for h in hits if not h.exempt_reason]
    exempt = [h for h in hits if h.exempt_reason]

    if args.report:
        args.report.write_text(json.dumps({
            "document": str(args.markdown),
            "n": args.n,
            "corpus_roots": [str(p) for p in roots],
            "files_indexed": corpus.files_indexed,
            "files_skipped": corpus.skipped_files,
            "actionable_hits": [h.to_dict() for h in actionable],
            "exempt_hits": [h.to_dict() for h in exempt],
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print()
    print(f"Document      : {args.markdown}")
    print(f"Corpus roots  : {', '.join(str(p) for p in roots)}")
    print(f"Files indexed : {corpus.files_indexed} (skipped {corpus.skipped_files})")
    print(f"N-gram length : {args.n}")
    print()
    if actionable:
        print(f"✗ {len(actionable)} actionable hit(s) — must paraphrase, quote+cite, or remove:")
        for h in actionable[:30]:
            print(f"   line {h.target_line}: \"{h.ngram}\"")
            print(f"      ↳ also in {h.source_path}:{h.source_line}")
        if len(actionable) > 30:
            print(f"   ... ({len(actionable) - 30} more, see --report for the full list)")
        print()
    if exempt:
        print(f"⚠ {len(exempt)} exempt hit(s) (auto-allowed by Rule #8 exemptions):")
        for h in exempt[:10]:
            print(f"   line {h.target_line}: \"{h.ngram[:80]}…\" [{h.exempt_reason}]")
        if len(exempt) > 10:
            print(f"   ... ({len(exempt) - 10} more)")
        print()
    if not actionable and not exempt:
        print("✓ No ≥{}-word verbatim overlaps with the corpus.\n".format(args.n))

    if args.strict and actionable:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
