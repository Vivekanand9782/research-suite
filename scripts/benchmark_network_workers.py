#!/usr/bin/env python3
"""Empirically find the optimal HYBRID_NETWORK_WORKERS value.

The hybrid pipeline uses one ``network_workers`` knob for three I/O-bound
stages: Stage-1 search (across queries), Inciteful expansion (across seeds),
and Stage-2 enrichment (across papers). Enrichment is the dominant cost and
fans out across *diverse* keyless providers, so this benchmark models exactly
that: N independent lookups, round-robined across the real public scholarly
APIs, pushed through the same ``ThreadPoolExecutor`` pattern the code uses,
swept across worker counts.

It reports wall-clock, throughput, speedup, and parallel efficiency per worker
count and picks the "knee" — the largest worker count that still buys
meaningful speedup without an error spike. Providers are rotated so no single
host absorbs the whole sweep (politeness + realism).

Run:  python3 scripts/benchmark_network_workers.py
"""
from __future__ import annotations

import sys
import time
import ssl
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

EMAIL = "benchmark@example.com"
_CTX = ssl.create_default_context()

# 24 distinct academic topics so no server-side query cache flatters a run.
QUERIES = [
    "wheat preharvest sprouting", "seed dormancy ABA signaling",
    "CRISPR crop improvement", "drought tolerance transcription factors",
    "rice grain yield QTL", "maize root architecture", "plant immunity NLR",
    "photosynthesis carbon fixation", "nitrogen use efficiency cereals",
    "gibberellin DELLA signaling", "flowering time regulation",
    "salt stress tolerance", "mycorrhizal symbiosis nutrient",
    "C4 photosynthesis engineering", "grain protein content",
    "stomatal development patterning", "auxin transport polarity",
    "epigenetic regulation vernalization", "starch biosynthesis endosperm",
    "cold acclimation freezing tolerance", "brassinosteroid growth",
    "pathogen effector recognition", "root microbiome assembly",
    "heat stress reproductive development",
]

PROVIDERS = ("openalex", "crossref", "europepmc")


def _fetch(provider: str, query: str) -> tuple[bool, float, int]:
    """One realistic metadata lookup with bounded retry (mirrors the real
    providers' 429/backoff handling so a transient blip is not counted as a
    hard failure or allowed to become a 30s-timeout tail). Returns
    (ok, latency_s, n_results)."""
    q = urllib.parse.quote(query)
    if provider == "openalex":
        url = (f"https://api.openalex.org/works?search={q}"
               f"&per_page=5&mailto={EMAIL}")
    elif provider == "crossref":
        url = f"https://api.crossref.org/works?query={q}&rows=5"
    else:  # europepmc
        url = ("https://www.ebi.ac.uk/europepmc/webservices/rest/search"
               f"?query={q}&format=json&pageSize=5")
    req = urllib.request.Request(
        url, headers={"User-Agent": f"paper-agent-bench/1.0 (mailto:{EMAIL})",
                      "Accept": "application/json"})
    t = time.time()
    for attempt in range(3):  # bounded retry like the production providers
        try:
            with urllib.request.urlopen(req, context=_CTX, timeout=12) as r:
                data = json.loads(r.read().decode("utf-8", "replace"))
            dt = time.time() - t
            if provider == "openalex":
                n = len(data.get("results", []) or [])
            elif provider == "crossref":
                n = len((data.get("message", {}) or {}).get("items", []) or [])
            else:
                n = len(((data.get("resultList", {}) or {}).get("result", []))
                        or [])
            return True, dt, n
        except Exception:
            if attempt < 2:
                time.sleep(0.8 * (attempt + 1))
    return False, time.time() - t, 0


def run_sweep(worker_counts, tasks, repeats=3):
    print(f"\nWorkload: {len(tasks)} lookups round-robined across "
          f"{', '.join(PROVIDERS)}  |  {repeats} repeats/point (median used)")
    print(f"Sweep: {worker_counts}\n")
    print(f"{'workers':>7} | {'med_wall':>8} | {'min_wall':>8} | "
          f"{'thru/s':>7} | {'speedup':>7} | {'effic.':>6} | {'ok/fail':>8}")
    print("-" * 78)

    rows = []
    base_wall = None
    for w in worker_counts:
        walls, ok_total, fail_total = [], 0, 0
        for _ in range(repeats):
            ok, fail = 0, 0
            t0 = time.time()
            with ThreadPoolExecutor(max_workers=w) as ex:
                futs = [ex.submit(_fetch, prov, q) for prov, q in tasks]
                for f in as_completed(futs):
                    good, _dt, _ = f.result()
                    ok += good
                    fail += (not good)
            walls.append(time.time() - t0)
            ok_total += ok
            fail_total += fail
            time.sleep(1.5)  # politeness between repeats
        walls.sort()
        med_wall = walls[len(walls) // 2]
        min_wall = walls[0]
        if base_wall is None:
            base_wall = med_wall
        thru = len(tasks) / med_wall if med_wall else 0.0
        speedup = base_wall / med_wall if med_wall else 0.0
        effic = speedup / w if w else 0.0
        rows.append({"w": w, "wall": med_wall, "min_wall": min_wall,
                     "thru": thru, "speedup": speedup, "effic": effic,
                     "ok": ok_total, "fail": fail_total})
        print(f"{w:>7} | {med_wall:>7.2f}s | {min_wall:>7.2f}s | {thru:>7.2f} | "
              f"{speedup:>6.2f}x | {effic:>6.2f} | {ok_total:>3}/{fail_total:<4}")
    return rows


def pick_knee(rows, min_marginal_gain=0.12, max_fail_rate=0.15):
    """Largest worker count whose step still gained >=12% median throughput
    without exceeding a 15% failure rate. Uses median walls, so single tail
    requests no longer distort the decision."""
    knee = rows[0]["w"]
    for prev, cur in zip(rows, rows[1:]):
        total = cur["ok"] + cur["fail"]
        fail_rate = cur["fail"] / max(1, total)
        gain = (cur["thru"] - prev["thru"]) / prev["thru"] if prev["thru"] else 0
        if fail_rate > max_fail_rate:
            break
        if gain >= min_marginal_gain:
            knee = cur["w"]
        else:
            break
    return knee


def main():
    worker_counts = [1, 2, 4, 6, 8, 12, 16]
    workload = QUERIES[:18]
    tasks = [(PROVIDERS[i % len(PROVIDERS)], q) for i, q in enumerate(workload)]
    rows = run_sweep(worker_counts, tasks, repeats=3)
    knee = pick_knee(rows)
    best_thru = max(rows, key=lambda r: r["thru"])
    print("\n" + "=" * 78)
    print(f"Peak throughput : {best_thru['thru']:.2f} req/s at "
          f"{best_thru['w']} workers")
    print(f"Recommended knee: {knee} workers "
          f"(largest count with >=12% marginal median-throughput gain)")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
