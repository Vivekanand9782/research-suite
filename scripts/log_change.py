#!/usr/bin/env python3
"""
log_change.py — Rule #9 helper: append a Keep-a-Changelog-style bullet
under the [Unreleased] section of CHANGELOG.md.

GEMINI.md v2.3 Rule #9 requires every user-visible workspace change to
be logged before the task is reported complete. This helper performs
that append idempotently:

    - Locates `## [Unreleased]` in CHANGELOG.md (creates it if absent).
    - Locates the requested subsection (`Added`, `Changed`, `Deprecated`,
      `Removed`, `Fixed`, `Security`, `Verified`, `Tooling`) under it
      (creates it if absent).
    - Appends a single bullet `- <message>` at the end of that section.
    - Does NOT promote [Unreleased] to a dated section. That is a
      separate user action (per Rule #9, agents log under [Unreleased]
      and the user dates it).
    - Refuses to add a duplicate bullet if the exact same message
      already exists in any subsection of [Unreleased].

Usage:

    python3 scripts/log_change.py "GEMINI.md - Bumped to v2.3."
    python3 scripts/log_change.py --section Added "scripts/build_manifest.py - Created."
    python3 scripts/log_change.py --section Verified "validate_manifest.py exits 0."
    python3 scripts/log_change.py --check "Some prior bullet text"   # exit 0 if present
    python3 scripts/log_change.py --print-unreleased                 # dump current section

Exit codes:

    0  bullet appended (or already present, in --check mode and found)
    1  duplicate detected, nothing written
    2  CHANGELOG.md not found / unreadable
    3  invocation error
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
CHANGELOG_PATH = WORKSPACE_ROOT / "CHANGELOG.md"

VALID_SECTIONS = (
    "Added", "Changed", "Deprecated", "Removed", "Fixed", "Security",
    "Verified", "Tooling",
)

UNRELEASED_HEADER = "## [Unreleased]"


def find_unreleased_block(text: str) -> tuple[int, int] | None:
    """Return (start_line_index, end_line_index_exclusive) for the Unreleased block."""
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip() == UNRELEASED_HEADER:
            start = i
            break
    if start is None:
        return None
    # block ends at next "## [" header or end of file
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if re.match(r"^##\s+\[", lines[j]):
            end = j
            break
    return start, end


def ensure_unreleased(text: str) -> str:
    """Insert a fresh `## [Unreleased]` block after the top intro, if missing."""
    if find_unreleased_block(text) is not None:
        return text
    lines = text.splitlines()
    # find the first place after a `---` or top-of-file intro to insert
    insert_at = 0
    for i, line in enumerate(lines):
        if line.strip() == "---":
            insert_at = i + 1
            break
    block = ["", UNRELEASED_HEADER, ""]
    return "\n".join(lines[:insert_at] + block + lines[insert_at:])


def find_subsection(lines: list[str], block_start: int, block_end: int,
                    section: str) -> tuple[int, int] | None:
    header = f"### {section}"
    for i in range(block_start, block_end):
        if lines[i].strip() == header:
            # subsection ends at next ### heading inside the same block, or block_end
            end = block_end
            for j in range(i + 1, block_end):
                if lines[j].startswith("### ") or lines[j].startswith("## "):
                    end = j
                    break
            return i, end
    return None


def insert_subsection(lines: list[str], block_start: int, block_end: int,
                      section: str) -> tuple[list[str], int, int]:
    """Insert a `### Section\n` at the end of the Unreleased block.
    Return (new_lines, sub_start, sub_end_exclusive)."""
    insert_at = block_end
    while insert_at > block_start + 1 and not lines[insert_at - 1].strip():
        insert_at -= 1
    new_block = ["", f"### {section}", ""]
    new_lines = lines[:insert_at] + new_block + lines[insert_at:]
    sub_start = insert_at + 1
    sub_end = sub_start + 2  # blank line after header
    return new_lines, sub_start, sub_end


def already_logged(text: str, message: str) -> bool:
    block = find_unreleased_block(text)
    if block is None:
        return False
    start, end = block
    snippet = "\n".join(text.splitlines()[start:end])
    needle = message.strip().lower()
    for line in snippet.splitlines():
        if not line.lstrip().startswith("- "):
            continue
        if needle in line.lower():
            return True
    return False


def append_bullet(message: str, section: str) -> int:
    if not CHANGELOG_PATH.exists():
        print(f"error: CHANGELOG.md not found at {CHANGELOG_PATH}", file=sys.stderr)
        return 2

    text = CHANGELOG_PATH.read_text(encoding="utf-8")

    if already_logged(text, message):
        print("note: this exact bullet already exists in [Unreleased]; "
              "not duplicating.", file=sys.stderr)
        return 1

    text = ensure_unreleased(text)
    lines = text.splitlines()

    block = find_unreleased_block(text)
    assert block is not None
    block_start, block_end = block

    sub = find_subsection(lines, block_start, block_end, section)
    if sub is None:
        lines, sub_start, sub_end = insert_subsection(lines, block_start, block_end, section)
        # recompute block_end since we inserted lines
        block_end = sub_end
        # subsection now spans header + blank
        sub = (sub_start - 1, sub_end)

    sub_start, sub_end = sub
    insert_at = sub_end
    while insert_at > sub_start + 1 and not lines[insert_at - 1].strip():
        insert_at -= 1
    bullet = f"- {message.strip()}"
    lines.insert(insert_at, bullet)
    if insert_at + 1 < len(lines) and lines[insert_at + 1].strip().startswith("- "):
        # already followed by another bullet; fine
        pass
    elif insert_at + 1 == len(lines) or lines[insert_at + 1].strip():
        # ensure a blank line follows the new bullet if the subsection ends
        # immediately
        pass

    CHANGELOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"✓ logged under [Unreleased] → {section}: {message.strip()}")
    return 0


def print_unreleased() -> int:
    if not CHANGELOG_PATH.exists():
        print(f"error: CHANGELOG.md not found at {CHANGELOG_PATH}", file=sys.stderr)
        return 2
    text = CHANGELOG_PATH.read_text(encoding="utf-8")
    block = find_unreleased_block(text)
    if not block:
        print("(no [Unreleased] section)")
        return 0
    start, end = block
    print("\n".join(text.splitlines()[start:end]))
    return 0


def check_present(message: str) -> int:
    if not CHANGELOG_PATH.exists():
        return 2
    text = CHANGELOG_PATH.read_text(encoding="utf-8")
    return 0 if already_logged(text, message) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("message", nargs="?", default=None,
                        help="The bullet text. Required unless --print-unreleased "
                             "or --check.")
    parser.add_argument("--section", choices=VALID_SECTIONS, default="Changed",
                        help="Subsection under [Unreleased] (default: Changed)")
    parser.add_argument("--check", action="store_true",
                        help="Only check whether the bullet text is already present; "
                             "exit 0 if found, 1 if not.")
    parser.add_argument("--print-unreleased", action="store_true",
                        help="Print the current [Unreleased] section and exit.")
    args = parser.parse_args()

    if args.print_unreleased:
        return print_unreleased()
    if not args.message:
        parser.error("message is required (unless --print-unreleased)")
    if args.check:
        return check_present(args.message)
    return append_bullet(args.message, args.section)


if __name__ == "__main__":
    sys.exit(main())
