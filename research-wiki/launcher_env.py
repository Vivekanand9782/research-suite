import os
import re
from pathlib import Path

from dotenv import load_dotenv


def build_driver_env(wiki_root: Path) -> dict[str, str]:
    load_dotenv(wiki_root / ".env", override=False)
    load_dotenv(wiki_root.parent / ".env", override=False)
    load_dotenv(override=False)

    env = os.environ.copy()
    for name in ("GENERAL_COMPUTE_API_KEYS", "HCNSEC_KEYS"):
        keys = [key for key in re.split(r"[,;\s]+", env.get(name, "")) if key]
        if keys:
            env["HCNSEC_KEYS"] = ",".join(keys)
            return env

    raise SystemExit("Set GENERAL_COMPUTE_API_KEYS or HCNSEC_KEYS with comma-separated keys")
