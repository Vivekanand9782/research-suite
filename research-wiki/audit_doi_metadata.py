#!/usr/bin/env python3
"""Audit paper_metadata DOIs against Crossref and fix wrong metadata.

For every row in paper_metadata, resolve its DOI via the Crossref REST API
(falling back to doi.org CSL content negotiation for non-Crossref registrars),
compare authoritative title/authors/year/journal against the local record, and
optionally apply corrections to the database plus sibling .summary.json
frontmatter.

Usage:
    # Dry-run audit of 50 papers (no writes; checkpoint to JSONL)
    python3 audit_doi_metadata.py --limit 50
    # Full audit, resume-safe
    python3 audit_doi_metadata.py
    # Apply corrections recorded in the checkpoint
    python3 audit_doi_metadata.py --apply
    # Rebuild the summary report from the checkpoint
    python3 audit_doi_metadata.py --report-only

Conventions: BE04 audit family. Checkpoint JSONL doubles as the change log
(before/after per field), so every applied correction is reversible.
"""

import argparse
import collections
import concurrent.futures
import difflib
import html
import json
import os
import re
import sqlite3
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

DOI_RE = re.compile(r"10\.\d{4,}/[^\s<>\"'\]\)]+", re.IGNORECASE)
MAILTO = "scholar@antigravity.internal"
USER_AGENT = f"AntigravityMetadataAudit/1.0 (mailto:{MAILTO})"
REQUEST_INTERVAL = 0.15
MAX_RETRIES = 3
MAX_WORKERS = 8


class RateLimiter:
    """Global minimum interval between outbound API calls (all threads)."""

    def __init__(self, interval):
        self.interval = interval
        self.lock = threading.Lock()
        self.last = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            delay = self.last + self.interval - now
            if delay > 0:
                time.sleep(delay)
            self.last = time.monotonic()


_FETCH_LIMITER = RateLimiter(REQUEST_INTERVAL)
TITLE_SIM_THRESHOLD = 0.95
TITLE_JACCARD_MIN = 0.5
SLUG_JACCARD_MIN = 0.4


def normalize_doi(value):
    if not value:
        return ""
    doi = str(value).strip()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
    doi = re.sub(r"^doi:\s*", "", doi, flags=re.IGNORECASE)
    return doi.strip().lower().rstrip(".;")


def normalize_text(value):
    if not value:
        return ""
    text = unicodedata.normalize("NFKD", re.sub(r"<[^>]+>", "", str(value)))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^\w]+", " ", text.lower(), flags=re.UNICODE).strip()


def title_similarity(a, b):
    return difflib.SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


def token_jaccard(a, b):
    ta, tb = set(normalize_text(a).split()), set(normalize_text(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def surname_of(value):
    parts = normalize_text(value).split()
    return parts[-1] if parts else ""


def surnames_match(a, b):
    """Surname equality tolerant to accent-strip artifacts (Diges/Digesu)."""
    sa, sb = surname_of(a), surname_of(b)
    if sa == sb:
        return True
    short, long = sorted((sa, sb), key=len)
    return (len(short) >= 4 and long.startswith(short)
            and len(long) - len(short) <= 2)


def clean_registrar_text(value):
    """Unescape (twice: &amp;lt;) and strip tags from registrar strings."""
    if not value:
        return ""
    text = html.unescape(html.unescape(str(value)))
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", text)).strip()


def slug_title_hint(slug):
    """Best-effort title from a paper slug: strip author/year/hash affixes."""
    if not slug:
        return ""
    match = re.match(r"^(.+?)_(\d{4})_(.+)_[0-9a-f]{10}$", slug)
    core = match.group(3) if match else slug
    core = re.sub(r"\(.*", "", core)  # drop "(Author, ...)" trailers
    return core.replace("_", " ").replace(".", " ")


def slug_author_hint(slug):
    """Best-effort author segment: slug prefix before the _YYYY_ infix."""
    if not slug:
        return ""
    match = re.match(r"^(.+?)_\d{4}_", slug)
    core = match.group(1) if match else slug.split("_")[0]
    return core.replace("_", " ")


def doi_in_text(doi, text):
    return bool(doi) and doi.lower() in (text or "").lower()


def slug_token_recall(slug, remote_title):
    """(recall, matched): fraction of slug tokens found in the remote title.

    Robust to compound slug tokens (crisprcas9) and short-slug/long-title
    pairs where Jaccard underflows. Tokens shorter than 3 chars are ignored.
    """
    hint_tokens = [t for t in normalize_text(slug_title_hint(slug)).split() if len(t) >= 3]
    if not hint_tokens:
        return 0.0, 0
    remote_norm = normalize_text(remote_title)
    remote_tokens = set(remote_norm.split())
    spaceless = remote_norm.replace(" ", "")
    matched = sum(1 for t in hint_tokens
                  if t in remote_tokens or (len(t) >= 6 and t in spaceless))
    return matched / len(hint_tokens), matched


def title_match_score(local_title, slug, remote_title):
    """Max title agreement across local title and slug-derived hint."""
    return max(token_jaccard(local_title, remote_title),
               token_jaccard(slug_title_hint(slug), remote_title))


def titles_agree(local_title, slug, remote_title):
    """Whether the registrar title verifiably describes this record."""
    if not remote_title:
        return True
    if title_similarity(local_title, remote_title) >= TITLE_SIM_THRESHOLD:
        return True
    if title_match_score(local_title, slug, remote_title) >= TITLE_JACCARD_MIN:
        return True
    recall, matched = slug_token_recall(slug, remote_title)
    return recall >= 0.6 and matched >= 2


def extract_dois_from_text(text):
    """Return DOI candidates ordered by frequency then first position."""
    counts = collections.Counter()
    first_pos = {}
    for match in DOI_RE.finditer(text or ""):
        doi = normalize_doi(match.group(0))
        if len(doi) < 9:
            continue
        counts[doi] += 1
        first_pos.setdefault(doi, match.start())
    return sorted(counts, key=lambda d: (-counts[d], first_pos[d]))


def http_get_json(url, accept=None):
    headers = {"User-Agent": USER_AGENT}
    if accept:
        headers["Accept"] = accept
    last_error = "unknown"
    for attempt in range(MAX_RETRIES):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8")), None
        except urllib.error.HTTPError as exc:
            last_error = f"HTTP {exc.code}"
            if exc.code == 404:
                return None, "not_found"
            if exc.code == 429 and attempt < MAX_RETRIES - 1:
                time.sleep(2.0 * (attempt + 1))
                continue
            return None, last_error
        except Exception as exc:  # noqa: BLE001 - network flakiness
            last_error = str(exc)[:120]
            if attempt < MAX_RETRIES - 1:
                time.sleep(1.0 * (attempt + 1))
    return None, last_error


def fetch_remote(doi):
    """Return (remote_dict, status). Status: ok | not_found | error:<msg>."""
    _FETCH_LIMITER.wait()
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}?mailto={MAILTO}"
    data, err = http_get_json(url)
    if data and data.get("message"):
        return crossref_to_remote(data["message"]), "ok"
    if err != "not_found":
        return None, f"error:{err}"
    # Non-Crossref registrar (DataCite/mEDRA/...): resolve via DOI handle.
    _FETCH_LIMITER.wait()
    csl_url = f"https://doi.org/{urllib.parse.quote(doi)}"
    data, err = http_get_json(csl_url, accept="application/vnd.citationstyles.csl+json")
    if data and (data.get("title") or data.get("author")):
        return csl_to_remote(data), "ok"
    if err == "not_found":
        return None, "not_found"
    return None, f"error:{err}"


def _year_from_dates(meta, keys):
    for key in keys:
        parts = (meta.get(key) or {}).get("date-parts", [])
        if parts and parts[0] and parts[0][0]:
            try:
                return int(parts[0][0])
            except (TypeError, ValueError):
                continue
    return None


def crossref_to_remote(msg):
    authors = []
    for entry in msg.get("author", []) or []:
        fam = (entry.get("family") or entry.get("literal") or entry.get("name") or "").strip()
        if fam:
            authors.append(fam)
    titles = msg.get("title") or []
    containers = msg.get("container-title") or []
    return {
        "title": clean_registrar_text(titles[0]) if titles else "",
        "authors": [clean_registrar_text(a) for a in authors],
        "year": _year_from_dates(msg, ("published-print", "published-online", "issued", "created")),
        "journal": clean_registrar_text(containers[0]) if containers else "",
        "registrar": "crossref",
    }


def csl_to_remote(data):
    authors = []
    for entry in data.get("author", []) or []:
        fam = (entry.get("family") or entry.get("literal") or "").strip()
        if fam:
            authors.append(fam)
    return {
        "title": clean_registrar_text(data.get("title", "")),
        "authors": [clean_registrar_text(a) for a in authors],
        "year": _year_from_dates(data, ("issued", "published-print", "published-online", "created")),
        "journal": clean_registrar_text(data.get("container-title", "")),
        "registrar": "doi-csl",
    }


def audit_row(row, wiki_root, cache, cache_lock):
    """Audit one paper_metadata row. Returns a checkpoint record dict."""
    slug, rel_path, title, first_author, authors, year, journal, doi, verified = row
    record = {
        "slug": slug, "path": rel_path,
        "local": {"title": title, "first_author": first_author or "", "authors": authors or "",
                  "year": year, "journal": journal or "", "doi": doi or "",
                  "doi_verified": verified},
        "actions": [], "flags": [],
    }
    full_path = os.path.join(wiki_root, rel_path) if rel_path else ""
    has_file = bool(full_path and os.path.isfile(full_path))
    if not has_file:
        record["flags"].append("missing_file")
    text_state = {"loaded": False, "text": ""}

    def get_text():
        if not text_state["loaded"]:
            text_state["loaded"] = True
            if has_file:
                try:
                    with open(full_path, encoding="utf-8", errors="replace") as fp:
                        text_state["text"] = fp.read()
                except OSError as exc:
                    record["flags"].append(f"unreadable:{exc.strerror}")
        return text_state["text"]

    def cached_fetch(key):
        with cache_lock:
            if key in cache:
                return cache[key]
        result = fetch_remote(key)
        with cache_lock:
            cache.setdefault(key, result)
        return result

    local_doi = normalize_doi(doi)
    remote, status = None, "missing"
    if local_doi:
        remote, status = cached_fetch(local_doi)
    record["doi_status"] = status

    def try_candidate(candidate):
        return cached_fetch(candidate)

    if status in ("missing", "not_found"):
        # Candidate 1: strip trailing junk (e.g. "10.x/abc_" or pasted suffixes).
        variants = []
        cleaned = re.sub(r"[^0-9a-z]+$", "", local_doi)
        if cleaned and cleaned != local_doi:
            variants.append((cleaned, "doi_cleaned"))
        for candidate in extract_dois_from_text(get_text())[:5]:
            variants.append((candidate, "doi_recovered_from_text"))
        for candidate, rule in variants:
            cand_remote, cand_status = try_candidate(candidate)
            if cand_status == "ok" and titles_agree(title, slug, cand_remote["title"]):
                remote, status = cand_remote, "ok"
                record["recovered_doi"] = candidate
                record["recovery_rule"] = rule
                break
        if remote is None:
            record["flags"].append("doi_unresolvable" if local_doi else "doi_unrecoverable")
            record["actions"].append({"field": "doi_verified", "before": verified, "after": 0,
                                     "target": "db", "rule": "doi_does_not_resolve"})
            return record
    elif status != "ok":
        record["flags"].append(f"fetch_failed:{status}")
        return record

    record["remote"] = remote
    if record.get("recovered_doi"):
        record["actions"].append({"field": "doi", "before": doi or "", "after": record["recovered_doi"],
                                 "target": "db", "rule": record.get("recovery_rule", "doi_recovered_from_text")})

    # Trust gate: the DOI must verifiably belong to this record before any
    # field is corrected. Two-against-one wins; ties go to human review.
    sim = title_similarity(title, remote["title"]) if remote["title"] else 1.0
    jac_local = token_jaccard(title, remote["title"])
    record["title_similarity"] = round(sim, 3)
    if not titles_agree(title, slug, remote["title"]):
        record["flags"].append("title_review:low_overlap")
        record["flags"].append("doi_record_mismatch")
        record["actions"].append({"field": "doi_verified", "before": verified, "after": 0,
                                 "target": "db", "rule": "doi_record_mismatch"})
        return record

    author_conflict = (first_author and remote["authors"]
                       and not surnames_match(first_author, remote["authors"][0]))
    if author_conflict and remote["title"]:
        # Strong title evidence (near-exact local match) is decisive on its
        # own: exact titles do not collide across papers, so a stale local or
        # filename author loses. The veto below only applies in the weak-title
        # regime (slug-inferred agreement), where author evidence is material.
        strong_title = sim >= TITLE_SIM_THRESHOLD or jac_local >= TITLE_JACCARD_MIN
        confirming_doi = record.get("recovered_doi") or local_doi
        if doi_in_text(confirming_doi, get_text()):
            record["flags"].append("author_conflict_resolved:doi_in_text")
        elif strong_title:
            record["flags"].append("author_conflict_unresolved:stale_local_author")
        elif surnames_match(first_author, slug_author_hint(slug)):
            record["flags"].append("doi_record_mismatch")
            record["actions"].append({"field": "doi_verified", "before": verified, "after": 0,
                                     "target": "db", "rule": "doi_record_mismatch"})
            return record
        # Else the local author string is unreliable: trust the registrar.

    # Year: exact authoritative comparison.
    if remote["year"] and year != remote["year"]:
        record["actions"].append({"field": "year", "before": year, "after": remote["year"],
                                 "target": "db", "rule": "year_mismatch"})

    # Title: correct non-canonical forms (filename-confirmed when local is garbage).
    if remote["title"] and sim < TITLE_SIM_THRESHOLD:
        rule = "title_non_canonical" if jac_local >= TITLE_JACCARD_MIN else "title_confirmed_by_filename"
        record["actions"].append({"field": "title", "before": title, "after": remote["title"],
                                 "target": "db", "rule": rule})

    # Journal: fill empties and fix mismatches against the registrar record.
    if remote["journal"] and normalize_text(journal) != normalize_text(remote["journal"]):
        record["actions"].append({"field": "journal", "before": journal or "",
                                 "after": remote["journal"], "target": "db",
                                 "rule": "journal_empty" if not journal else "journal_mismatch"})

    # Authors: fix wrong or fill empty first authors; skip registrar garbage.
    if remote["authors"]:
        remote_first = remote["authors"][0]
        if not re.search(r"[^\W_]{2,}", remote_first, flags=re.UNICODE):
            record["flags"].append("author_remote_unparseable")
        else:
            if not surnames_match(first_author, remote_first):
                record["actions"].append({"field": "first_author", "before": first_author or "",
                                         "after": remote_first, "target": "db",
                                         "rule": "first_author_empty" if not first_author else "first_author_mismatch"})
            if not authors:
                filled = remote_first if len(remote["authors"]) == 1 else f"{remote_first} et al."
                record["actions"].append({"field": "authors", "before": "", "after": filled,
                                         "target": "db", "rule": "authors_empty"})

    record["actions"].append({"field": "doi_verified", "before": verified, "after": 1,
                             "target": "db", "rule": "doi_confirmed"})
    return record


def build_stem_index(wiki_root):
    """Map summary-json basename stems to full paths (cross-tree pairing)."""
    import glob as _glob
    index = {}
    for path in _glob.glob(os.path.join(wiki_root, "raw", "papers", "**", "*.summary.json"),
                           recursive=True):
        index.setdefault(os.path.basename(path)[:-len(".summary.json")], path)
    return index


def sibling_summary_json(wiki_root, rel_path, stem_index=None):
    if not rel_path or not rel_path.endswith(".md"):
        return None
    candidate = os.path.join(wiki_root, rel_path[:-3] + ".summary.json")
    if os.path.isfile(candidate):
        return candidate
    if stem_index:
        stem = os.path.basename(rel_path)[:-len(".md")]
        return stem_index.get(stem)
    return None


def apply_record(record, con, wiki_root, backup_dir, stats, stem_index=None):
    slug = record["slug"]
    real = [a for a in record.get("actions", []) if a.get("before") != a.get("after")]
    if not real:
        return
    db_fields = {a["field"]: a["after"] for a in real if a["target"] == "db"}
    if db_fields:
        cols = ", ".join(f"{k} = ?" for k in db_fields)
        con.execute(f"UPDATE paper_metadata SET {cols} WHERE slug = ?", (*db_fields.values(), slug))
        stats["db_rows"] += 1
        stats["db_fields"] += len(db_fields)
    json_map = {a["field"]: a["after"] for a in real
                if a["field"] in ("doi", "authors", "year", "journal")}
    if json_map:
        sibling = sibling_summary_json(wiki_root, record.get("path", ""), stem_index)
        if sibling:
            with open(sibling, encoding="utf-8") as fp:
                data = json.load(fp)
            front = data.setdefault("frontmatter", {})
            changed = {k: v for k, v in json_map.items() if front.get(k) != v}
            if changed:
                if backup_dir:
                    rel = os.path.relpath(sibling, wiki_root)
                    dest = os.path.join(backup_dir, rel)
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    with open(dest, "w", encoding="utf-8") as fp:
                        json.dump(data, fp, indent=2, ensure_ascii=False)
                front.update(changed)
                with open(sibling, "w", encoding="utf-8") as fp:
                    json.dump(data, fp, indent=2, ensure_ascii=False)
                    fp.write("\n")
                stats["json_files"] += 1
                stats["json_fields"] += len(changed)


def backup_table(con, backup_dir):
    os.makedirs(backup_dir, exist_ok=True)
    dest = os.path.join(backup_dir, "paper_metadata.sql")
    with open(dest, "w", encoding="utf-8") as fp:
        for line in con.iterdump():
            if "paper_metadata" in line:
                fp.write(line + "\n")
    return dest


def search_crossref_bibliographic(title, author="", rows=5):
    """Bibliographic title search; returns [(doi, remote), ...] ranked."""
    if not title:
        return []
    params = {"query.bibliographic": title, "rows": rows, "mailto": MAILTO}
    if author:
        params["query.author"] = author
    url = f"https://api.crossref.org/works?{urllib.parse.urlencode(params)}"
    _FETCH_LIMITER.wait()
    data, err = http_get_json(url)
    if not data:
        return []
    results = []
    for item in data.get("message", {}).get("items", []) or []:
        doi = normalize_doi(item.get("DOI", ""))
        if doi:
            results.append((doi, crossref_to_remote(item)))
    return results


def recover_record(old_record, db_path, wiki_root, cache, cache_lock):
    """Try to find the correct DOI via title search; returns new record.

    Accepts a candidate only when the registrar title strongly agrees with
    the local title or slug hint (jaccard >= 0.7) AND known year/author
    agree. Otherwise the old record is kept with a no-match flag.
    """
    slug = old_record["slug"]
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = con.execute("SELECT slug, path, title, first_author, authors, year, journal, doi, doi_verified"
                          " FROM paper_metadata WHERE slug = ?", (slug,)).fetchone()
    finally:
        con.close()
    if not row:
        old_record["flags"].append("recover:row_vanished")
        return old_record
    _, _, title, first_author, _, year, _, doi, _ = row
    local_doi = normalize_doi(doi)
    queries = [(title, first_author or "")]
    slug_hint = slug_title_hint(slug)
    if slug_hint and normalize_text(slug_hint) != normalize_text(title):
        queries.append((slug_hint, ""))
    for query_title, query_author in queries:
        for candidate, remote in search_crossref_bibliographic(query_title, query_author):
            if candidate == local_doi:
                continue
            score_hit = False
            for candidate_title in (title, slug_title_hint(slug)):
                tokens = [t for t in normalize_text(candidate_title).split() if len(t) >= 3]
                if not tokens:
                    continue
                # Short/generic titles need near-exact agreement; long titles
                # tolerate subtitle and tokenization differences.
                thresh = 0.9 if len(tokens) <= 4 else 0.7
                if token_jaccard(candidate_title, remote["title"]) >= thresh:
                    score_hit = True
                    break
            if not score_hit:
                continue
            if year and remote["year"] and year != remote["year"]:
                continue
            if not remote["authors"]:
                # No author evidence on the candidate (usually an
                # author-less book component): needs human review.
                continue
            if first_author:
                if not surnames_match(first_author, remote["authors"][0]):
                    continue
            # No local author: the filename must corroborate the candidate
            # (catches topic-slugs and misattributed files).
            elif not surnames_match(slug_author_hint(slug), remote["authors"][0]):
                continue
            # Accepted: re-audit with the candidate DOI, then fix the doi action.
            new_row = (row[0], row[1], row[2], row[3], row[4], row[5], row[6], candidate, row[8])
            record = audit_row(new_row, wiki_root, cache, cache_lock)
            record["actions"] = [a for a in record["actions"] if a["field"] != "doi"]
            record["actions"].insert(0, {"field": "doi", "before": doi or "", "after": candidate,
                                        "target": "db", "rule": "doi_reassigned_by_title_search"})
            record["recovered_doi"] = candidate
            record["flags"].append("doi_reassigned_by_title_search")
            return record
    old_record["flags"].append("title_search_no_match")
    return old_record


def build_report(records):
    report = {"total": len(records), "rules": collections.Counter(),
              "flags": collections.Counter(), "review": []}
    for record in records:
        for action in record.get("actions", []):
            if action.get("before") != action.get("after"):
                report["rules"][action["rule"]] += 1
        for flag in record.get("flags", []):
            key = flag.split(":")[0]
            report["flags"][key] += 1
        if any(f.startswith(("title_review", "doi_unresolvable", "doi_unrecoverable",
                             "doi_record_mismatch", "missing_file", "fetch_failed"))
                for f in record.get("flags", [])):
            report["review"].append({"slug": record["slug"], "path": record.get("path"),
                                   "flags": record["flags"],
                                   "doi": record.get("local", {}).get("doi", "")})
    report["rules"] = dict(report["rules"])
    report["flags"] = dict(report["flags"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Audit paper_metadata DOIs against Crossref.")
    parser.add_argument("--db", help="paper_metadata sqlite path")
    parser.add_argument("--limit", type=int, help="audit at most N rows (dry-run sample)")
    parser.add_argument("--apply", action="store_true", help="apply checkpointed corrections")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--recover", action="store_true",
                        help="title-search DOI recovery for unrecoverable/mismatched/unresolvable rows")
    args = parser.parse_args(argv)

    root = os.path.dirname(os.path.realpath(__file__))
    db_path = args.db or os.path.join(root, "raw", "raw_passage_index.sqlite3")
    ckpt_path = os.path.join(root, "audit_doi_metadata_checkpoint.jsonl")
    report_path = os.path.join(root, "audit_doi_metadata_report.json")

    records = []
    if os.path.isfile(ckpt_path):
        with open(ckpt_path, encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    done = {r["slug"] for r in records}

    if args.report_only:
        report = build_report(records)
        with open(report_path, "w", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2)
        print(json.dumps(report, indent=2)[:3000])
        return 0

    if args.recover:
        targets = [r for r in records if any(
            f.startswith(("doi_unrecoverable", "doi_unresolvable", "doi_record_mismatch"))
            for f in r.get("flags", []))]
        print(f"recovering {len(targets)} rows", flush=True)
        cache, cache_lock = {}, threading.Lock()
        fresh = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(recover_record, r, db_path, root, cache, cache_lock): r["slug"]
                       for r in targets}
            for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                try:
                    record = future.result()
                except Exception as exc:  # noqa: BLE001 - keep the batch alive
                    record = {"slug": futures[future], "actions": [],
                              "flags": ["recover_crashed:" + str(exc)[:100]]}
                fresh[record["slug"]] = record
                if i % 50 == 0:
                    print(f"  {i}/{len(targets)}", flush=True)
        merged = [fresh.get(r["slug"], r) for r in records]
        tmp_path = ckpt_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as fp:
            for record in merged:
                fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(tmp_path, ckpt_path)
        accepted = sum(1 for r in merged if "doi_reassigned_by_title_search" in r.get("flags", []))
        print(f"reassigned {accepted}/{len(targets)} rows")
        report = build_report(merged)
        with open(report_path, "w", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2)
        print(f"total={report['total']} review_items={len(report['review'])}")
        return 0

    con = sqlite3.connect(db_path)
    rows = con.execute("SELECT slug, path, title, first_author, authors, year, journal, doi, doi_verified"
                       " FROM paper_metadata ORDER BY slug").fetchall()
    todo = [r for r in rows if r[0] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"auditing {len(todo)} rows ({len(done)} already checkpointed)", flush=True)

    cache = {}
    cache_lock = threading.Lock()
    write_lock = threading.Lock()
    progress = {"done": 0}

    def run_one(row):
        try:
            return audit_row(row, root, cache, cache_lock)
        except Exception as exc:  # noqa: BLE001 - keep the batch alive
            return {"slug": row[0], "path": row[1], "actions": [],
                    "flags": [f"audit_crashed:{str(exc)[:100]}"]}

    with open(ckpt_path, "a", encoding="utf-8") as fp:
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(run_one, row): row for row in todo}
            for future in concurrent.futures.as_completed(futures):
                record = future.result()
                with write_lock:
                    records.append(record)
                    fp.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fp.flush()
                    progress["done"] += 1
                    if progress["done"] % 100 == 0:
                        print(f"  {progress['done']}/{len(todo)}", flush=True)

    if args.apply:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        backup_dir = os.path.join(root, ".audit_backups", stamp)
        backup_dest = backup_table(con, backup_dir)
        print(f"paper_metadata backup: {backup_dest}")
        stats = {"db_rows": 0, "db_fields": 0, "json_files": 0, "json_fields": 0}
        stem_index = build_stem_index(root)
        for record in records:
            apply_record(record, con, root, backup_dir, stats, stem_index)
        con.commit()
        print(f"applied: {stats}")

    con.close()
    report = build_report(records)
    with open(report_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)
    print(f"total={report['total']} rules={report['rules']} flags={report['flags']} "
          f"review_items={len(report['review'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
