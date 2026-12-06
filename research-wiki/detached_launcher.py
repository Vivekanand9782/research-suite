#!/usr/bin/env python3
"""Start driver.sh in a new session and report whether startup succeeded.

After startup, the driver keeps running independently and logs to
driver.detached.log.
"""
import subprocess
import sys
from pathlib import Path

from launcher_env import build_driver_env

HERE = Path(__file__).resolve().parent


def main():
    env = build_driver_env(HERE)
    env["DETACHED_DRIVER_STARTUP"] = "1"
    try:
        with (HERE / "driver.detached.log").open("ab") as log:
            driver = subprocess.Popen(
                ["bash", str(HERE / "driver.sh")],
                cwd=HERE,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            with driver.stderr as stderr:
                startup = stderr.read()
            ready = startup.endswith(b"\0")
            diagnostics = startup[:-1] if ready else startup
            log.write(diagnostics)
    except OSError as exc:
        print(f"Could not launch driver: {exc}", file=sys.stderr)
        return 1

    if not ready:
        status = driver.wait()
        if status:
            if diagnostics:
                sys.stderr.buffer.write(diagnostics)
            else:
                print(f"Driver exited during startup (status {status})", file=sys.stderr)
            return status if status > 0 else 128 - status

    print(f"DETACHED_DRIVER_PID={driver.pid}", flush=True)
    return 0


sys.exit(main())