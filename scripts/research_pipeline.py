"""Run paper discovery and ingestion, then query the Research Wiki."""

import argparse
import subprocess
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topic", help="Topic to search for and ingest")
    parser.add_argument("question", nargs="?", help="Wiki query (defaults to topic)")
    args = parser.parse_args(argv)

    topic = args.topic.strip()
    if not topic:
        parser.error("topic must not be blank")
    question = (args.question or "").strip() or topic

    for stage, command in (
        ("Paper discovery and ingestion", ["paper-agent", "scrape-hybrid", "--yes", "--", topic]),
        ("Research Wiki query", ["rag-query", "--", question]),
    ):
        try:
            result = subprocess.run(command, check=False)
        except FileNotFoundError:
            print(
                f"Could not find {command[0]}. Activate the environment from the README Quickstart.",
                file=sys.stderr,
            )
            return 127
        if result.returncode:
            print(
                f"{stage} failed (exit status {result.returncode}).",
                file=sys.stderr,
            )
            return result.returncode if result.returncode > 0 else 128 - result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
