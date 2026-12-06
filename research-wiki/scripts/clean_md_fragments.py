#!/usr/bin/env python3
"""Strip figure-internal OCR fragment lines from extracted paper markdown.

Targets unambiguous garbage only: panel letters (a–e + primes), spaced
letter sequences, bare axis/page numbers, repeated 1–2-char token lines,
and stray prime/dagger symbols. Preserves fenced code blocks, YAML
frontmatter, tables, headings, and all prose. Collapses the blank runs
left behind (max 2 consecutive).

Usage:
    python3 scripts/clean_md_fragments.py [--dry-run] [dir ...]
"""
import re
import sys
from pathlib import Path

PANEL_LETTER = re.compile(r"^\s*[a-eA-E][′'\"`]?\s*$")
LETTER_SEQ = re.compile(r"^\s*(?:[a-eA-E]\s+){1,}[a-eA-E][′'\"`]?\s*$")
BARE_NUMBER = re.compile(r"^\s*\d{1,4}(?:\.\d+)?\s*$")
REPEATED_TINY = re.compile(r"^\s*(?:\S{1,2}\s+){3,}\S{1,2}\s*$")
STRAY_MARKS = re.compile(r"^\s*[′'\"`*†‡§¶•·]+\s*$")

FRAGMENT_RES = [PANEL_LETTER, LETTER_SEQ, BARE_NUMBER, REPEATED_TINY, STRAY_MARKS]
FENCE_RE = re.compile(r"^\s*(?:[-*+>]\s*)?```")


def is_fragment(line: str) -> bool:
    if line.lstrip().startswith("#"):
        return False  # spaced-letter headings like "## a b s t r a c t"
    return any(rx.match(line) for rx in FRAGMENT_RES)


def clean_text(text: str):
    lines = text.split("\n")
    out = []
    i = 0
    # pass YAML frontmatter through untouched
    if lines and lines[0].strip() == "---":
        out.append(lines[0])
        i = 1
        while i < len(lines):
            out.append(lines[i])
            done = lines[i].strip() == "---"
            i += 1
            if done:
                break
    in_code = False
    removed = 0
    blanks = 0
    for line in lines[i:]:
        s = line.strip()
        if FENCE_RE.match(line):
            # fence lines are structure — toggle state, never fragment-check
            in_code = not in_code
            out.append(line)
            blanks = 0
            continue
        if not in_code and is_fragment(line):
            removed += 1
            continue
        if s == "":
            blanks += 1
            if blanks > 2:
                continue
        else:
            blanks = 0
        out.append(line)
    return "\n".join(out), removed


def main():
    dry = "--dry-run" in sys.argv
    dirs = [Path(a) for a in sys.argv[1:] if not a.startswith("--")] or [
        Path("raw/papers"), Path("../data")
    ]
    files = []
    for d in dirs:
        if d.is_dir():
            files.extend(sorted(d.glob("*.md")))
    total_files = total_removed = 0
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        new, removed = clean_text(text)
        if removed:
            total_files += 1
            total_removed += removed
            if not dry:
                f.write_text(new, encoding="utf-8")
            print(f"{'WOULD ' if dry else ''}clean {f.name}: -{removed} lines")
    print(f"\n{'[dry-run] ' if dry else ''}{total_files} files, "
          f"{total_removed} fragment lines {'would be ' if dry else ''}removed")


if __name__ == "__main__":
    main()
