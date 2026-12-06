"""Download PDFs for the remaining CRISPR themes with a free-only cascade.

Safe to re-run: manifest state skips downloaded papers and current-policy
unavailable records honor the normal TTL. Set RETRY_UNAVAILABLE=1 explicitly
to bypass that TTL for one maintenance pass. Set DOWNLOAD_ONLY=1 to save PDFs
without sending them to Research Wiki.
"""

import os
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CRISPR_QUERY_RUNNER = ROOT / "scripts" / "run_crispr_wheat_searches.sh"
THEMES = [
    "01_landscape",
    "04_mucilage_benzoic_acid",
    "08_minimal_nif_and_cofactors",
    "09_mitochondrial_import_expression",
    "10_nitrogenase_oxygen_energy_electrons",
    "11_nod_factor_common_symbiosis",
    "12_rhizobial_nod_activation",
    "13_nodule_organogenesis",
    "14_infection_symbiosome",
    "15_nodule_oxygen_metabolic_exchange",
    "16_hexaploid_wheat_engineering",
    "17_bnf_validation_methods",
    "18_field_robustness",
    "19_biosafety_regulation",
    "20_nitrogen_impact_assessment",
]

_FREE_ONLY_FLAGS = (
    "PAPER_AGENT_FIRECRAWL_ENABLED",
    "PAPER_AGENT_SERPAPI_ENABLED",
    "PAPER_AGENT_SCRAPERAPI_ENABLED",
    "PAPER_AGENT_BRIGHTDATA_ENABLED",
    "PAPER_AGENT_OPENALEX_CONTENT_ENABLED",
    "PAPER_AGENT_TINYFISH_STEALTH_ENABLED",
    "PAPER_AGENT_MCP_DOWNLOAD_ENABLED",
)



def _load_curated_queries(path=CRISPR_QUERY_RUNNER):
    """Load the canonical slug→query contract used to produce these lists."""
    try:
        source = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"cannot load curated CRISPR queries: {exc}") from exc
    queries = {}
    for slug, query in re.findall(
        r'^\s*"([^"|]+)\|([^"\n]+)"\s*$', source, flags=re.MULTILINE
    ):
        queries[slug] = query
    missing = [theme for theme in THEMES if theme not in queries]
    if missing:
        raise RuntimeError(
            "curated CRISPR query contract is incomplete: " + ", ".join(missing)
        )
    return queries

def _configure_free_only():
    for name in _FREE_ONLY_FLAGS:
        os.environ[name] = "0"
    retry_unavailable = os.environ.get("RETRY_UNAVAILABLE", "0") == "1"
    if retry_unavailable:
        os.environ["PAPER_AGENT_UNAVAILABLE_RETRY_DAYS"] = "0"
    else:
        os.environ.setdefault("PAPER_AGENT_UNAVAILABLE_RETRY_DAYS", "30")
    return retry_unavailable


def _worker_count():
    try:
        return max(1, int(os.environ.get("DOWNLOAD_WORKERS", "4")))
    except ValueError:
        return 4


def _start_heartbeat(theme, pdf_dir, safe_print, interval_seconds=30):
    """Start a synchronized heartbeat and return its stop event and thread."""
    stop = threading.Event()

    def beat():
        started = time.monotonic()
        baseline = len(list(pdf_dir.glob("*.pdf")))
        while not stop.wait(interval_seconds):
            elapsed = int(time.monotonic() - started)
            current = len(list(pdf_dir.glob("*.pdf")))
            safe_print(
                f"      ...working [{theme}] {elapsed // 60}m{elapsed % 60:02d}s "
                f"| new PDFs this theme: {current - baseline}"
            )

    thread = threading.Thread(
        target=beat, name=f"paper-heartbeat-{theme}", daemon=True
    )
    thread.start()
    return stop, thread


def _result_summary(result):
    """Return validated summary fields, or ``None`` for an invalid result."""
    if not isinstance(result, dict):
        return None
    status = result.get("status")
    if not isinstance(status, str) or not status:
        return None
    values = {"status": status}
    try:
        for key in ("downloaded", "unavailable", "errors"):
            values[key] = int(result[key])
            if values[key] < 0:
                return None
        for key in ("pending", "cancelled"):
            values[key] = int(result.get(key, 0) or 0)
            if values[key] < 0:
                return None
    except (KeyError, TypeError, ValueError):
        return None
    return values


def main():
    retry_unavailable = _configure_free_only()
    sys.path.insert(0, str(ROOT / "src"))
    import config  # noqa: WPS433
    import parser as paper_parser  # noqa: WPS433
    import wiki_bridge  # noqa: WPS433
    from hybrid_precision import load_approved_hybrid_decisions  # noqa: WPS433

    pdf_dir = Path(
        os.environ.get("SHARED_PDF_DIR") or config.SHARED_PDF_DIR
    ).expanduser().resolve()
    pdf_dir.mkdir(parents=True, exist_ok=True)
    workers = _worker_count()
    totals = {"downloaded": 0, "unavailable": 0, "errors": 0}
    completed = []
    ingest_entries = []
    manifest_paths = [pdf_dir / "download_manifest.json"]
    download_only = os.environ.get("DOWNLOAD_ONLY", "0") == "1"
    interrupted = False
    failed = False
    eligible_lists = 0
    try:
        curated_queries = _load_curated_queries()
        minimum_threshold = int(os.environ.get("FINAL_THRESHOLD", "70"))
        if not 60 <= minimum_threshold <= 100:
            raise ValueError("FINAL_THRESHOLD must be between 60 and 100")
    except (RuntimeError, ValueError) as exc:
        paper_parser._safe_print(f"[abort] precision context unavailable: {exc}")
        return 1

    paper_parser._safe_print(
        f"[*] Free/open-only cascade; workers={workers}; "
        f"retry_unavailable={int(retry_unavailable)}; "
        f"ttl={os.environ['PAPER_AGENT_UNAVAILABLE_RETRY_DAYS']}d"
    )

    for index, theme in enumerate(THEMES, 1):
        list_path = (
            ROOT / "pipeline_output" / "crispr_wheat" / theme
            / "hybrid_final_to_download.md"
        )
        paper_parser._safe_print(
            f"\n{'=' * 70}\n[{index}/{len(THEMES)}] {theme}\n{'=' * 70}"
        )
        if not list_path.is_file() or list_path.stat().st_size == 0:
            paper_parser._safe_print(f"  [skip] no ranked list at {list_path}")
            continue
        try:
            approved, _scope, _threshold = load_approved_hybrid_decisions(
                list_path.parent,
                expected_initial_keywords=curated_queries[theme],
                minimum_threshold=minimum_threshold,
                expected_ranking_model=config.FILTERING_MODEL,
            )
            paper_parser.write_papers_to_markdown(approved, str(list_path))
        except Exception as exc:
            failed = True
            paper_parser._safe_print(
                f"  [skip] precision validation failed: {type(exc).__name__}: {exc}"
            )
            continue
        eligible_lists += 1

        stop, heartbeat = _start_heartbeat(
            theme, pdf_dir, paper_parser._safe_print
        )
        result = None
        try:
            result = paper_parser.run_download(
                str(list_path), str(pdf_dir), max_workers=workers, auto_ingest=False
            )
        except KeyboardInterrupt as exc:
            interrupted = True
            result = getattr(exc, "report", None)
            values = _result_summary(result)
            if values:
                for key in totals:
                    totals[key] += values[key]
                completed.append((theme, values))
                paper_parser._safe_print(
                    f"  -> status=interrupted downloaded={values['downloaded']} "
                    f"unavailable={values['unavailable']} "
                    f"pending={values['pending']} "
                    f"cancelled={values['cancelled']}"
                )
            paper_parser._safe_print(
                "[stopped] Interrupted by user; completed work and report are saved."
            )
        except Exception as exc:
            failed = True
            paper_parser._safe_print(
                f"  [!] {theme} raised {type(exc).__name__}: {exc}"
            )
        finally:
            stop.set()
            heartbeat.join(timeout=2)

        if isinstance(result, dict):
            ingest_entries.extend(approved)
            if result.get("manifest"):
                manifest_paths.append(result["manifest"])
        if interrupted:
            break
        values = _result_summary(result)
        if values is None:
            failed = True
            paper_parser._safe_print(
                "  [!] downloader returned no valid acquisition result"
            )
            continue

        for key in totals:
            totals[key] += values[key]
        completed.append((theme, values))
        paper_parser._safe_print(
            f"  -> status={values['status']} downloaded={values['downloaded']} "
            f"unavailable={values['unavailable']} errors={values['errors']}"
        )
        if values["status"] not in {"complete", "partial"} or values["errors"] > 0:
            failed = True

    if ingest_entries and not download_only:
        try:
            pdf_paths = wiki_bridge.downloaded_pdf_paths(
                ingest_entries, manifest_paths
            )
            if pdf_paths:
                paper_parser._safe_print(
                    f"[*] Ingesting {len(pdf_paths)} downloaded PDF(s) into Research Wiki..."
                )
                if wiki_bridge.ingest_pdfs(pdf_paths, pdf_folder=pdf_dir):
                    failed = True
                    paper_parser._safe_print(
                        "[!] Research Wiki ingestion failed; downloaded PDFs remain saved."
                    )
            else:
                paper_parser._safe_print(
                    "[*] No accessible local PDFs to ingest into Research Wiki."
                )
        except Exception as exc:
            failed = True
            paper_parser._safe_print(
                f"[!] Research Wiki ingestion failed: {type(exc).__name__}: {exc}"
            )
    elif download_only:
        paper_parser._safe_print(
            "[*] Download-only selected; Research Wiki ingestion skipped."
        )

    if not interrupted and eligible_lists == 0:
        failed = True
        paper_parser._safe_print("[!] No eligible ranked lists were found.")

    paper_parser._safe_print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    for theme, values in completed:
        paper_parser._safe_print(
            f"  {theme:<42} {values['status']:<11} "
            f"+{values['downloaded']:<4} "
            f"unavailable={values['unavailable']}"
        )
    paper_parser._safe_print(
        f"\nTotal newly downloaded: {totals['downloaded']}  "
        f"unavailable: {totals['unavailable']}  "
        f"software errors: {totals['errors']}"
    )
    paper_parser._safe_print(
        f"PDFs now in {pdf_dir}: {len(list(pdf_dir.glob('*.pdf')))}"
    )
    if interrupted:
        return 130
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
