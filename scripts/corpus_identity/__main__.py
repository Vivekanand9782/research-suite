"""Allow ``python3 -m corpus_identity``."""
import sys

from .cli import main

sys.exit(main())
