#!/usr/bin/env python3
"""Unified root-level RAG Query CLI for Antigravity Knowledge Base.

Usage:
    python scripts/rag_query.py "What is the function of TaMFT in wheat?"
    python scripts/rag_query.py --build-embeddings
    python scripts/rag_query.py "your research question" --gemma --top-k 10 --json
    python scripts/rag_query.py --interactive
    python scripts/rag_query.py "CRISPR delivery methods in potato" --mode evidence --show-evidence
"""

import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
RESEARCH_WIKI_DIR = WORKSPACE_ROOT / "research-wiki"

if str(RESEARCH_WIKI_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_WIKI_DIR))

from query import main

if __name__ == "__main__":
    sys.exit(main())
