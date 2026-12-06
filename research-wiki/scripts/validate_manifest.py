#!/usr/bin/env python3
import json
import sys
import re
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from citation_document import ensure_markdown_doc, find_manifest
from paper_metadata import extract_doi_from_text


YEAR = r"(?:19|20)\d{2}[a-z]?"
LINK = r"\[\[([^][\n]+)\]\]"
HEADING = re.compile(r"(?im)^#{1,6}[ \t]+(?:\*{1,2})?(?:\d+[. \t]+)?References\b[^\n]*$")


def _words(name):
    return re.findall(r"[^\W_]+", "".join(ch for ch in unicodedata.normalize("NFKD", name.casefold())
                                          if not unicodedata.combining(ch)))


def _family(name):
    name = re.split(r"\s+(?:et\s+al\b|and\b|&)", name, maxsplit=1, flags=re.I)[0].strip()
    if "," in name:
        return _words(name.partition(",")[0])
    parts = name.rstrip(".").split()
    while len(parts) > 1 and re.fullmatch(r"(?:[A-Z]\.?){1,4}", parts[-1]):
        parts.pop()
    return _words(" ".join(parts))


def _matches_label(record, author, year, key):
    declared = str(record.get("year", "")).casefold()
    if declared.isdigit():
        suffix = re.search(r"(?:^|_)" + re.escape(declared) + r"([a-z])(?:_|$)", key, re.I)
        if suffix:
            declared += suffix[1].lower()
    if year.casefold() != declared:
        return False
    authors = record.get("authors") or []
    first = record.get("first_author") or (authors if isinstance(authors, str) else next(iter(authors), ""))
    if isinstance(first, dict):
        first = first.get("family") or first.get("literal") or ""
    if not first:
        return False
    raw = str(first)
    actual = _family(raw)
    displayed = _family(author)
    # Full names are common in OpenAlex; "family, given" is explicit elsewhere.
    return bool(displayed and actual and (displayed == actual or
                ("," not in raw and actual[-len(displayed):] == displayed) or
                displayed[-len(actual):] == actual))


def validation_errors(content, citations):
    errors = []
    records = {}
    for cit in citations:
        key = cit.get("key") or f"{cit.get('first_author', '').lower()}_{cit.get('year', '')}"
        if key in records:
            errors.append(f"Duplicate manifest key: {key}")
        records[key] = cit
    if "[CITATION NEEDED]" in content.upper():
        errors.append("Document contains [CITATION NEEDED] markers.")
    heading = HEADING.search(content)
    if not heading:
        return errors + ["Document missing 'References' section."]
    body = content[:heading.start()]
    references = re.split(r"(?m)^#{1,6}[ \t]", content[heading.end():], maxsplit=1)[0]
    cited = set()
    for key in re.findall(LINK, body):
        if key in records:
            cited.add(key)
        elif re.search(rf"(?:^|_){YEAR}(?:_|$)", key, re.I):
            errors.append(f"Unknown citation [[{key}]].")
    for m in re.finditer(r"\(([^()\n]+)\)\s*((?:\[\[[^][\n]+\]\][ \t]*)+)", body):
        keys = re.findall(LINK, m[2])
        labels = m[1].split(";")
        if not any(key in records for key in keys) and not re.search(YEAR, m[1]):
            continue
        if len(keys) != len(labels):
            errors.append(f"Author/year labels do not match {m[2].strip()}.")
            continue
        for label, key in zip(labels, keys):
            match = re.fullmatch(rf"\s*(.+?),?\s+({YEAR})\s*", label)
            if key not in records or not match or not _matches_label(records[key], match[1], match[2], key):
                errors.append(f"Author or year in ({label.strip()}) does not match [[{key}]].")

    listed = set()
    # Entry continuations (including a DOI on its own line) belong to the same reference.
    entries = []
    for line in references.splitlines():
        line = line.strip()
        if not line:
            continue
        if not entries or re.match(r"^(?:\d+[.)]|[-*])\s", line) or re.search(rf"\({YEAR}\)", line):
            entries.append(line)
        else:
            entries[-1] += " " + line
    for entry in entries:
        line = re.sub(r"^(?:\d+[.)]|[-*])\s+", "", entry)
        visible = re.sub(LINK, "", line)
        year = re.search(rf"\b({YEAR})\b", visible)
        if not year or not _words(visible[year.end():]):
            errors.append(f"Incomplete reference: {entry[:80]}")
            continue
        author = visible[:year.start()].strip(" \t([*.")
        keys = re.findall(LINK, line)
        matched = {key for key, cit in records.items() if _matches_label(cit, author, year[1], key)}
        doi = extract_doi_from_text(visible)
        if doi:
            matched = {key for key in matched
                       if doi.casefold() == str(extract_doi_from_text(records[key].get("doi") or "")).casefold()}
        if keys:
            matched &= set(keys)
            if matched != set(keys):
                errors.append(f"Reference label does not match {', '.join(keys)}.")
        elif len(matched) > 1:
            matched = {key for key in matched if records[key].get("title")
                       and " ".join(_words(records[key]["title"])) in " ".join(_words(line))}
        if len(matched) != 1:
            errors.append(f"Reference does not identify one manifest entry: {entry[:80]}")
        else:
            listed.update(matched)
    errors.extend(f"No bibliography entry for [[{key}]]." for key in sorted(cited - listed))
    return errors

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 validate_manifest.py <doc.md>", file=sys.stderr)
        sys.exit(1)

    md_path = Path(sys.argv[1])
    if not md_path.exists():
        print(f"Error: {md_path} not found.", file=sys.stderr)
        sys.exit(1)

    citations_path = find_manifest(md_path)
    if not citations_path:
        print(f"Error: Manifest for {md_path} not found. Run build_manifest.py first.", file=sys.stderr)
        return 2
    try:
        data = json.loads(citations_path.read_text(encoding="utf-8"))
        citations = data if isinstance(data, list) else data["citations"]
        if not isinstance(citations, list) or any(not isinstance(c, dict) for c in citations):
            raise ValueError("expected a list of citation records")
        text = ensure_markdown_doc(md_path).read_text(encoding="utf-8")
        errors = validation_errors(text, citations)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"Cannot validate {md_path}: {exc}", file=sys.stderr)
        return 2
    for error in errors:
        print(f"Validation Error: {error}", file=sys.stderr)
    if errors:
        return 1
    print("Validation passed.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
