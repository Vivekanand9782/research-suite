#!/usr/bin/env python3
"""Command line entry point for the corpus-identity pipeline.

    python3 -m corpus_identity measure    # stages 0-2 offline only: measure the cache
    python3 -m corpus_identity probe      # stage 0/1
    python3 -m corpus_identity resolve    # stage 3 (network, deduplicated)
    python3 -m corpus_identity build      # stage 4 (manifest)
    python3 -m corpus_identity run        # probe + resolve + build
    python3 -m corpus_identity gate <path>...   # ask whether retrieval may serve a file
    python3 -m corpus_identity report     # human-readable manifest summary
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .paths import CROSSREF_CACHE, LABEL_CACHE, MANIFEST_PATH, PAPERS_DIR, PROBE_PATH
from .probe import load_probe, probe_corpus
from .resolve import ResolutionCache, run_stage3, write_resolution_artefact


def _cache() -> ResolutionCache:
    return ResolutionCache(inputs=(LABEL_CACHE, CROSSREF_CACHE), output=CROSSREF_CACHE)


def cmd_measure(args: argparse.Namespace) -> int:
    """Stages 0-2 with no network: the cache hit rate and the shape of the job."""
    from .manifest import adjudicate, build_rows, candidates_of
    from collections import Counter

    probe_corpus(root=Path(args.path), out_path=PROBE_PATH, workers=args.workers)
    records = load_probe(PROBE_PATH)
    cache = _cache()

    with_doi = [r for r in records if r.asserted_doi]
    usable = [r for r in with_doi if ResolutionCache.is_usable(cache.get(r.asserted_doi))]
    notfound = [r for r in with_doi if (cache.get(r.asserted_doi) or {}).get("notfound")]
    pending = [r for r in with_doi if not ResolutionCache.is_usable(cache.get(r.asserted_doi))
               and not (cache.get(r.asserted_doi) or {}).get("notfound")]
    no_doi = [r for r in records if not r.asserted_doi]

    identity = Counter()
    for record in records:
        verdict, _ = adjudicate(record, cache)
        identity[verdict.identity] += 1

    from .manifest import plan_doi_lookups, plan_queries

    doi_lookups = plan_doi_lookups(records, cache)
    queries = plan_queries(records)

    print("=" * 78)
    print("STAGES 0-2 (offline) - cache hit rate and job shape")
    print("=" * 78)
    print(f"corpus files probed            : {len(records)}")
    print(f"files asserting a DOI          : {len(with_doi)}")
    print(f"files with no DOI in the head  : {len(no_doi)}")
    print()
    print(f"asserted DOI found in cache    : {len(usable)}  "
          f"({len(usable)/max(1,len(with_doi))*100:.1f}% of DOI files, "
          f"{len(usable)/max(1,len(records))*100:.1f}% of corpus)")
    print(f"cached as NOT REGISTERED       : {len(notfound)}")
    print(f"not in cache (network needed)  : {len(pending)}")
    print()
    print(f"distinct DOI lookups required  : {len(doi_lookups)}")
    print(f"distinct title queries required: {len(queries)}")
    print(f"total distinct network calls   : {len(doi_lookups) + len(queries)}")
    print()
    print("identity verdicts from stages 0-2 only:")
    for key in ("verified", "conflict", "ambiguous", "unverified"):
        print(f"  {key:12s}: {identity[key]}")
    print()
    print(f"servable now                   : {identity['verified']}")
    print(f"needs stage 3 to adjudicate    : {len(pending) + len(no_doi)}")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    probe_corpus(root=Path(args.path), out_path=PROBE_PATH, workers=args.workers)
    return 0


def cmd_resolve(args: argparse.Namespace) -> int:
    from .manifest import plan_doi_lookups, plan_queries

    records = load_probe(PROBE_PATH)
    cache = _cache()
    dois = plan_doi_lookups(records, cache)
    queries = plan_queries(records)
    print(f"stage 3    {len(dois)} distinct DOI lookups, {len(queries)} distinct title queries")
    if args.dry_run:
        for doi in dois[:10]:
            print(f"  DOI   {doi}")
        for key, title in list(queries.items())[:10]:
            print(f"  QUERY {title[:90]}")
        print(f"  ... {max(0, len(dois) - 10)} more DOIs, {max(0, len(queries) - 10)} more queries")
        return 0
    if args.limit:
        dois = dois[: args.limit]
        queries = dict(list(queries.items())[: args.limit])
        print(f"stage 3    limited to {len(dois)} DOIs and {len(queries)} queries")
    doi_results, query_results = run_stage3(
        cache, dois, queries, concurrency=args.concurrency, min_interval=args.min_interval
    )
    from .resolve import vor_pass

    vor = vor_pass(records, cache)
    print(
        f"stage 3b   vor links: {vor['linked']} of {vor['preprints']} asserted preprints "
        f"(published DOI resolved for {vor['resolved']})"
    )
    rows = []
    for doi, record in doi_results.items():
        if record.get("__error__"):
            continue
        rows.append({"kind": "doi", "key": doi, **record})
    for key, record in query_results.items():
        if record.get("__error__"):
            continue
        rows.append({"kind": "query", "key": key, **record})
    write_resolution_artefact(rows)
    print(f"stage 3    wrote {len(rows)} resolution rows")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    from .manifest import build_manifest

    records = load_probe(PROBE_PATH)
    cache = _cache()
    out_path = Path(getattr(args, "out", MANIFEST_PATH))
    manifest = build_manifest(records, cache, out_path=out_path, corpus_root=Path(args.path))
    summary = manifest["summary"]
    print(f"stage 4    manifest -> {out_path}")
    print(f"  files            : {summary['files']}")
    print(f"  works            : {summary['works_after_grouping']}")
    print(f"  duplicate copies : {summary['non_canonical_copies']}")
    print(f"  servable         : {summary['servable']}")
    print(f"  not servable     : {summary['not_servable']}")
    for key, value in summary["identity"].items():
        print(f"    {key:12s}: {value}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    for step in (cmd_probe, cmd_resolve, cmd_build):
        code = step(args)
        if code:
            return code
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    from .manifest import load_gate

    gate = load_gate(Path(args.manifest), strict=not args.permissive)
    blocked = 0
    for path in args.paths:
        ok = gate.is_servable(path)
        if not ok:
            blocked += 1
        print(f"{'SERVE ' if ok else 'REFUSE'}  {path}")
        print(f"        {gate.reason(path)}")
    return 1 if blocked else 0


def cmd_pdf(args: argparse.Namespace) -> int:
    """Stage 5: apply the PDF fallback ladder to the residue only."""
    from .manifest import load_gate
    from .pdf_tier import TIER_AVAILABILITY, run_pdf_tier

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"manifest not found: {manifest_path} (run: python3 -m corpus_identity build)", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    residue = [
        name
        for name, entry in manifest["files"].items()
        if entry["identity"] != "verified" and entry["identity"] != "conflict"
    ]
    print(f"stage 5    residue eligible for the PDF tier: {len(residue)} files")
    findings = run_pdf_tier(residue, Path(args.path))

    by_tier: dict[str, int] = {}
    with_pdf = 0
    for finding in findings.values():
        by_tier[finding.tier] = by_tier.get(finding.tier, 0) + 1
        if finding.pdf:
            with_pdf += 1
    print(f"           with a retained source PDF: {with_pdf}")
    for tier, count in sorted(by_tier.items()):
        print(f"           tier {tier:4s}: {count}")
    print(f"           tier availability: {TIER_AVAILABILITY}")

    from .pdf_tier import apply_findings_to_manifest

    if with_pdf:
        manifest = apply_findings_to_manifest(manifest, findings, _cache())
        tmp = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        tmp.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(manifest_path)
        summary = manifest["summary"]
        print(f"           manifest updated from PDF evidence: {summary['pdf_tier_applied']} files")
        print(f"           servable now: {summary['servable']} (was {args.servable_before})")
    return 0


def cmd_lookup(args: argparse.Namespace) -> int:
    """Resolve source PDFs to the works they are (the pdf_title.py consumer)."""
    from .lookup import _iter_pdf_inputs, resolve_paths

    pdfs = _iter_pdf_inputs(args.pdfs)
    if not pdfs:
        print("no PDFs found at the given paths", file=sys.stderr)
        return 2
    results = resolve_paths(pdfs)
    for row in results:
        line = (
            f"{row['file'][:72]:72s}  doi={row['doi'] or '-':38s} "
            f"{row['identity']:10s} {row['tier']}"
        )
        print(line)
    if args.out:
        out_path = Path(args.out)
        out_path.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"lookup     wrote {len(results)} results -> {out_path}")
    unresolved = sum(1 for row in results if not row["doi"])
    return 1 if unresolved else 0


def cmd_report(args: argparse.Namespace) -> int:
    if not Path(args.manifest).exists():
        print(f"manifest not found: {args.manifest}", file=sys.stderr)
        return 2
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    print(json.dumps(manifest["summary"], indent=2))
    files = manifest["files"]
    interesting = [
        (name, entry)
        for name, entry in files.items()
        if entry["identity"] in ("conflict", "ambiguous") and entry.get("needs_review")
    ]
    interesting.sort(key=lambda item: (item[1]["identity"], item[0]))
    print(f"\n=== {len(interesting)} files needing review (showing {min(len(interesting), args.limit)}) ===")
    for name, entry in interesting[: args.limit]:
        print(f"\n{name}")
        print(f"  identity  : {entry['identity']} ({entry['conflict_kind']})")
        print(f"  file says : {entry['file_title_text'][:96]!r}")
        print(f"  registry  : {entry['crossref_title'][:96]!r}")
        print(f"  similarity: {entry['title_similarity']}  doi: {entry['asserted_doi']}")
        print(f"  detail    : {entry['detail']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="corpus_identity", description=__doc__.splitlines()[0])
    parser.add_argument("--path", default=str(PAPERS_DIR), help="corpus root (default raw/papers)")
    parser.add_argument("--workers", type=int, default=16, help="probe concurrency (I/O bound)")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Crossref requests in flight (measured sustainable rate is ~1.5/s, so a small pool suffices)",
    )
    parser.add_argument("--min-interval", type=float, default=0.7, help="initial seconds between Crossref requests")
    parser.add_argument("--limit", type=int, default=0, help="cap network work per stage (0 = all)")
    parser.add_argument("--dry-run", action="store_true", help="plan only, issue no requests")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("measure", help="offline cache-hit measurement (stages 0-2)").set_defaults(func=cmd_measure)
    sub.add_parser("probe", help="stage 0/1 offline header probe").set_defaults(func=cmd_probe)
    sub.add_parser("resolve", help="stage 3 deduplicated Crossref resolution").set_defaults(func=cmd_resolve)

    build = sub.add_parser("build", help="stage 4 manifest")
    build.add_argument("--out", default=str(MANIFEST_PATH))
    build.set_defaults(func=cmd_build)

    sub.add_parser("run", help="probe + resolve + build").set_defaults(func=cmd_run)

    gate = sub.add_parser("gate", help="check whether retrieval may serve a file")
    gate.add_argument("paths", nargs="+")
    gate.add_argument("--manifest", default=str(MANIFEST_PATH))
    gate.add_argument("--permissive", action="store_true", help="allow files absent from the manifest")
    gate.set_defaults(func=cmd_gate)

    pdf = sub.add_parser("pdf", help="stage 5 PDF fallback on the residue")
    pdf.add_argument("--manifest", default=str(MANIFEST_PATH))
    pdf.add_argument("--servable-before", type=int, default=0, help="servable count before the PDF pass")
    pdf.set_defaults(func=cmd_pdf)

    lookup = sub.add_parser("lookup", help="resolve source PDFs to their works (files or directories)")
    lookup.add_argument("pdfs", nargs="+", help="PDF files or directories of PDFs")
    lookup.add_argument("--out", default="", help="write results as a JSON array to this path")
    lookup.set_defaults(func=cmd_lookup)

    report = sub.add_parser("report", help="summarise the manifest")
    report.add_argument("--manifest", default=str(MANIFEST_PATH))
    report.add_argument("--limit", type=int, default=25)
    report.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
