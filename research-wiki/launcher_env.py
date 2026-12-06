import os
import re
from pathlib import Path

from dotenv import find_dotenv, load_dotenv


def build_driver_env(wiki_root: Path) -> dict[str, str]:
    exported_env = os.environ.copy()
    load_dotenv(wiki_root / ".env", override=False)
    load_dotenv(wiki_root.parent / ".env", override=False)
    load_dotenv(find_dotenv(usecwd=True), override=False)

    env = os.environ.copy()
    for source in (exported_env, env):
        for name in ("GENERAL_COMPUTE_API_KEYS", "HCNSEC_KEYS"):
            keys = [key for key in re.split(r"[,;\s]+", source.get(name, "")) if key]
            if keys:
                env["HCNSEC_KEYS"] = ",".join(keys)
                return env

    raise SystemExit("Set GENERAL_COMPUTE_API_KEYS or HCNSEC_KEYS with comma-separated keys")
