import sys
import os
import argparse

# Add src to path so we can import modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import enricher
import parser as paper_parser
import summarizer

def main():
    cli_parser = argparse.ArgumentParser(description="Paper Agent: Automate Bibliography Parsing, Downloading, and Summarization")
    subparsers = cli_parser.add_subparsers(dest="command", help="Available commands")

    # Enrich Command
    enrich_parser = subparsers.add_parser("enrich", help="Parse bibliography and enrich metadata into Markdown")
    enrich_parser.add_argument("file", help="Path to bibliography file (.bib, .md)")
    enrich_parser.add_argument("--output", help="Output Markdown path", default="")
    enrich_parser.add_argument("--email", help="Email for API politeness", default="")

    # Download Command
    download_parser = subparsers.add_parser("download", help="Download PDFs from an enriched Markdown file")
    download_parser.add_argument("file", help="Path to the enriched Markdown file (.md)")
    download_parser.add_argument("--output-dir", help="Output directory for downloaded PDFs", default="pdfs")
    download_parser.add_argument("--workers", type=int, help="Number of parallel download workers", default=5)

    # Summarize Command
    sum_parser = subparsers.add_parser("summarize", help="Extract text and summarize PDFs")
    sum_parser.add_argument("--limit", type=int, default=1, help="Number of papers to summarize")

    args = cli_parser.parse_args()

    if args.command == "enrich":
        enricher.run_enrichment(args.file, args.output, args.email)

    elif args.command == "download":
        paper_parser.run_download(args.file, args.output_dir, max_workers=args.workers)

    elif args.command == "summarize":
        summarizer.main()

    else:
        cli_parser.print_help()

if __name__ == "__main__":
    main()
