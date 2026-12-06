import os
import json
import time
import urllib.request
import urllib.parse
import ssl
import threading
from threading import Lock
import config
from network_failures import SearchReachability, is_connection_failure

try:
    import requests
    from requests.adapters import HTTPAdapter
except ImportError:
    requests = None
    HTTPAdapter = None

_s2_session_local = threading.local()


def _get_s2_session():
    if requests is None:
        return None
    session = getattr(_s2_session_local, "session", None)
    if session is None:
        session = requests.Session()
        if HTTPAdapter is not None:
            adapter = HTTPAdapter(
                pool_connections=15,
                pool_maxsize=15,
                max_retries=1,
            )
            session.mount("https://", adapter)
            session.mount("http://", adapter)
        _s2_session_local.session = session
    return session

# Attempt to load .env file manually in case python-dotenv is not installed
env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env')
if os.path.exists(env_path):
    with open(env_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, val = line.split('=', 1)
                os.environ[key.strip()] = val.strip().strip("'\"")

class SemanticScholarKeyManager:
    """
    Manages Semantic Scholar API requests with centralized rate limiting.

    - With API key(s): 1.1 s between calls per key (S2 guaranteed 1 RPS/key).
    - Without a key:   3.5 s between calls (conservative; unauthenticated pool
                       is shared and throttles harder than 1 RPS in practice).
    - Circuit-breaker: when every key (or the anonymous pool) is
                       429/403-saturated, S2 is skipped for
                       ``S2_CIRCUIT_COOLDOWN_SECONDS`` (default 120 s) so
                       callers fall through to keyless providers instead of
                       paying a per-lookup backoff. Keys revive after cooldown.
    """
    def __init__(self):
        # Load keys from config.py first, then environment fallback
        keys_env = config.SEMANTIC_SCHOLAR_API_KEYS or os.environ.get('SEMANTIC_SCHOLAR_API_KEYS', '')
        self.keys = [k.strip() for k in keys_env.split(',') if k.strip()]
        self.has_key = bool(self.keys)

        if not self.keys:
            self.keys = [None]

        self.last_used = {key: 0.0 for key in self.keys}
        self._no_key_last_call = 0.0   # separate throttle clock for no-key mode
        self.lock = Lock()
        self.key_rate_limit    = 1.1   # seconds between calls per API key (S2: 60 RPM/key)
        self.no_key_rate_limit = 3.5   # seconds between calls without a key
        self._dead_keys        = set()  # keys that consistently return 429
        # Circuit-breaker: once every key (or the anonymous pool) is
        # 429/403-saturated, skip Semantic Scholar entirely for this cooldown
        # so callers fall straight through to keyless providers
        # (Crossref/OpenAlex) instead of serializing on a 10-50s backoff per
        # lookup. Dead keys are revived when the cooldown elapses.
        self._circuit_until = 0.0
        try:
            self._circuit_cooldown = max(
                0.0, float(os.environ.get("S2_CIRCUIT_COOLDOWN_SECONDS", "60"))
            )
        except ValueError:
            self._circuit_cooldown = 60.0

    def get_safe_key(self):
        """Return the next available API key (or None), after honouring the
        per-key rate limit.

        The wait is *computed* and each key's next slot *reserved* while the
        lock is held, but the ``time.sleep`` runs after the lock is released.
        Previously the sleep happened inside the lock, which serialized every
        S2 call process-wide at one request per ``key_rate_limit`` seconds — so
        additional keys and network workers bought no extra throughput. With
        reservation-based pacing, two calls that land on *different* keys now
        wait concurrently (true per-key throughput), while two calls on the
        *same* key still serialize correctly.
        """
        with self.lock:
            now = time.time()

            use_key = self.has_key
            live_keys = None
            if use_key:
                # Filter out dead keys. If every configured key is throttled,
                # continue anonymously rather than immediately recycling 429s.
                live_keys = {
                    k: v for k, v in self.last_used.items()
                    if k not in self._dead_keys
                }
                if not live_keys:
                    use_key = False

            if not use_key:
                # Anonymous mode shares one pacing clock; reserve the next slot.
                scheduled = max(
                    now, self._no_key_last_call + self.no_key_rate_limit
                )
                self._no_key_last_call = scheduled
                chosen = None
            else:
                # Least-recently-used key = soonest available; reserve its slot
                # so a concurrent caller is routed to a different key.
                best_key = min(live_keys, key=lambda k: live_keys[k])
                scheduled = max(
                    now, self.last_used[best_key] + self.key_rate_limit
                )
                self.last_used[best_key] = scheduled
                chosen = best_key

            sleep_for = scheduled - now

        # Sleep outside the lock: different keys pace in parallel.
        if sleep_for > 0:
            time.sleep(sleep_for)
        return chosen

    def mark_key_dead(self, key):
        """Mark a key as dead so it's excluded from rotation."""
        with self.lock:
            self._dead_keys.add(key)

    def _live_key_count(self) -> int:
        """Number of configured keys not currently marked dead."""
        with self.lock:
            if not self.has_key:
                return 0
            return sum(
                1 for k in self.keys if k is not None and k not in self._dead_keys
            )

    def _circuit_open(self) -> bool:
        """Whether Semantic Scholar is in its post-saturation cooldown.

        While open, ``make_request`` returns ``None`` immediately so enrichment
        falls through to keyless providers. When the cooldown elapses the
        circuit closes and previously-dead keys are revived for a fresh try.
        """
        with self.lock:
            if self._circuit_until <= 0.0:
                return False
            if time.monotonic() >= self._circuit_until:
                self._circuit_until = 0.0
                self._dead_keys.clear()
                return False
            return True

    def _open_circuit(self) -> None:
        """Trip the breaker: skip S2 for the configured cooldown window."""
        if self._circuit_cooldown <= 0:
            return
        with self.lock:
            self._circuit_until = max(
                self._circuit_until, time.monotonic() + self._circuit_cooldown
            )

    def make_request(self, url, max_retries=5, *, reachability: SearchReachability | None = None):
        """
        Robust request wrapper with dead-key detection and connection pooling.

        429/403 on a specific key → mark key dead, immediately retry with next key.
        429/403 when all keys dead → open the circuit and skip S2 for a cooldown.
        Other HTTP errors → short backoff: 1 s, 2 s, 4 s, 8 s, 16 s
        """
        # Skip S2 entirely while the breaker is open (recently saturated).
        if self._circuit_open():
            return None
        key_was_used = None
        session = _get_s2_session()

        for attempt in range(max_retries):
            jitter = (time.time() % 1.0) * 0.5
            try:
                key = self.get_safe_key()
                key_was_used = key
                headers = {'User-Agent': 'PaperSearchTool/1.0'}
                if key:
                    headers['x-api-key'] = key

                if session is not None:
                    response = session.get(url, headers=headers, timeout=20)
                    if reachability is not None:
                        reachability.responded = True
                    if response.status_code == 200:
                        data = response.json()
                        if reachability is not None and isinstance(data, dict):
                            reachability.search_succeeded = True
                        return data
                    elif response.status_code == 404:
                        return None
                    elif response.status_code in [429, 403]:
                        if key_was_used:
                            self.mark_key_dead(key_was_used)
                            if self._live_key_count() == 0:
                                self._open_circuit()
                                print("  [!] All Semantic Scholar keys rate-limited; skipping S2 (keyless providers take over) for a cooldown.")
                                return None
                            print(f"  [!] A Semantic Scholar key returned {response.status_code}; trying another key.")
                            continue
                        # No usable key (all dead or none configured): trip the
                        # breaker and fall through immediately instead of
                        # sleeping 10-50s per lookup.
                        self._open_circuit()
                        print("  [!] Semantic Scholar rate-limited with no usable key; skipping S2 for a cooldown.")
                        return None
                    else:
                        wait_time = (2 ** attempt) + jitter
                        print(f"  [!] HTTP {response.status_code}. Retrying in {wait_time:.1f}s...")
                        time.sleep(wait_time)
                else:
                    ctx = ssl.create_default_context()
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(req, context=ctx, timeout=20) as response:
                        if reachability is not None:
                            reachability.responded = True
                        data = json.loads(response.read().decode())
                        if reachability is not None and isinstance(data, dict):
                            reachability.search_succeeded = True
                        return data

            except urllib.error.HTTPError as e:
                if reachability is not None:
                    reachability.responded = True
                if e.code == 404:
                    return None
                if e.code in [429, 403]:
                    if key_was_used:
                        self.mark_key_dead(key_was_used)
                        if self._live_key_count() == 0:
                            self._open_circuit()
                            print("  [!] All Semantic Scholar keys rate-limited; skipping S2 (keyless providers take over) for a cooldown.")
                            return None
                        print(f"  [!] A Semantic Scholar key returned {e.code}; trying another key.")
                        continue  # immediate retry with next live key

                    # No usable key — trip the breaker and skip S2 for a cooldown
                    # rather than sleeping 10-50s per lookup.
                    self._open_circuit()
                    print("  [!] Semantic Scholar rate-limited with no usable key; skipping S2 for a cooldown.")
                    return None
                else:
                    wait_time = (2 ** attempt) + jitter
                    print(f"  [!] HTTP {e.code}. Retrying in {wait_time:.1f}s...")
                    time.sleep(wait_time)

            except Exception as e:
                if is_connection_failure(e):
                    if reachability is not None:
                        reachability.unreachable_provider = "Semantic Scholar"
                    return None
                wait_time = (2 ** attempt) + jitter
                print(f"  [!] Network error ({type(e).__name__}). Retrying in {wait_time:.1f}s...")
                time.sleep(wait_time)

        return None

# Global instance
s2_manager = SemanticScholarKeyManager()


def semantic_scholar_enabled() -> bool:
    """Return whether direct Semantic Scholar network calls are permitted."""
    return os.environ.get("SEMANTIC_SCHOLAR_ENABLED", "true").lower() in {
        "1", "true", "yes", "on"
    }


def get_recommendations(doi, limit=5):
    """Fetch recommended papers using Semantic Scholar when enabled."""
    if not semantic_scholar_enabled():
        return []
    if not doi or doi == "N/A": return []
    encoded_doi = urllib.parse.quote(doi)
    fields = "title,authors,externalIds,year,abstract,venue,publicationDate"
    url = f"https://api.semanticscholar.org/recommendations/v1/papers/forpaper/DOI:{encoded_doi}?limit={limit}&fields={fields}"
    
    data = s2_manager.make_request(url)
    if not data or 'recommendedPapers' not in data: return []
        
    results = []
    for paper in data['recommendedPapers']:
        paper_doi = paper.get('externalIds', {}).get('DOI', '')
        if not paper_doi: continue
        authors = [a.get('name', '') for a in paper.get('authors', []) if a.get('name')]
        results.append({
            'title': paper.get('title', 'Unknown Title'),
            'authors': "; ".join(authors) if authors else "Unknown",
            'doi': paper_doi,
            'year': str(paper.get('year', '')),
            'journal': paper.get('venue', ''),
            'abstract': paper.get('abstract', '')
        })
    return results

def fetch_details_by_doi(doi):
    """Enrichment: Fetch paper details by DOI when S2 is enabled."""
    if not semantic_scholar_enabled():
        return None
    if not doi or doi == "N/A": return None
    encoded_doi = urllib.parse.quote(doi)
    fields = "title,authors,externalIds,year,abstract,venue,publicationDate"
    url = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{encoded_doi}?fields={fields}"
    return s2_manager.make_request(url)

def search_paper_by_title(title, authors=""):
    """Enrichment: Search by title when Semantic Scholar is enabled."""
    if not semantic_scholar_enabled():
        return None
    if not title or title == "N/A": return None
    t_stripped = title.strip()
    # If title is a DOI URL or raw DOI, resolve directly by DOI endpoint
    if t_stripped.startswith("https://doi.org/") or t_stripped.startswith("http://doi.org/") or t_stripped.startswith("10."):
        clean_doi = t_stripped.replace("https://doi.org/", "").replace("http://doi.org/", "").strip()
        data = fetch_details_by_doi(clean_doi)
        if data:
            return data
        return None

    import re
    clean_title = re.sub(r'<[^>]+>', '', t_stripped).strip()
    query = clean_title
    if authors and authors != 'N/A':
        clean_author = re.sub(r'<[^>]+>', '', str(authors)).split(';')[0].split(',')[0].strip()
        if clean_author:
            query += f" {clean_author}"
    encoded_query = urllib.parse.quote(query)
    fields = "title,authors,externalIds,year,abstract,venue,publicationDate"
    url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={encoded_query}&limit=3&fields={fields}"

    data = s2_manager.make_request(url)
    if data and data.get('data'):
        import difflib
        t_low = clean_title.lower().strip()
        for item in data['data']:
            m_low = item.get('title', '').lower().strip()
            if t_low in m_low or m_low in t_low or difflib.SequenceMatcher(None, t_low, m_low).ratio() > 0.85:
                return item
    return None


def search_papers(query: str, max_results: int = 20, *, require_connection=False) -> list:
    """
    Keyword search on research papers. Queries both TinyFish Free Search API
    (fast, 0 credits) and Semantic Scholar, then merges results.

    S2 metadata is preferred for duplicates because it provides structured DOIs
    needed for downstream Inciteful expansion.

    Returns a list of dicts with keys: title, authors, doi, year, abstract, venue.
    """
    import difflib

    tf_papers = []
    s2_papers = []
    reachability = SearchReachability() if require_connection else None
    connection_options = {"reachability": reachability} if reachability is not None else {}

    # 1. Try TinyFish Research Paper Search (0 credits, fast 1-2s response)
    try:
        from tinyfish_adapter import search_research_papers
        tf_results = search_research_papers(query, page=0, **connection_options)
        if tf_results:
            for item in tf_results[:max_results]:
                doi = item.get('externalIds', {}).get('DOI', '')
                authors_raw = item.get('authors', [])
                authors_str = '; '.join([a.get('name', '') for a in authors_raw]) if authors_raw else 'Unknown'
                tf_papers.append({
                    'title':    item.get('title', 'Unknown Title'),
                    'authors':  authors_str,
                    'doi':      doi if doi else f"NO_DOI_{item.get('paperId', 'unknown')}",
                    'year':     str(item.get('year', '') or ''),
                    'abstract': item.get('abstract', ''),
                    'venue':    item.get('venue', ''),
                    '_source':  'tinyfish',
                })
            if tf_papers:
                print(f"  [+] [TinyFish Search] Retrieved {len(tf_papers)} papers in ~1.5s for query: '{query}'")
    except Exception as e:
        print(f"  [!] TinyFish search error: {e}")

    # 2. Query Semantic Scholar when enabled (provides structured DOIs).
    #    Long-running batches can disable an exhausted key pool with
    #    SEMANTIC_SCHOLAR_ENABLED=false; TinyFish plus OpenAlex remain active.
    s2_enabled = semantic_scholar_enabled()
    data = None
    if s2_enabled:
        encoded_query = urllib.parse.quote(query)
        fields = "title,authors,externalIds,year,abstract,venue"
        url = (
            f"https://api.semanticscholar.org/graph/v1/paper/search"
            f"?query={encoded_query}&limit={max_results}&fields={fields}"
        )

        # If TinyFish already returned results, avoid long S2 backoff loops.
        s2_retries = 1 if tf_papers else 5
        data = s2_manager.make_request(url, max_retries=s2_retries, **connection_options)
    if data and 'data' in data:
        for item in data.get('data', []):
            doi = item.get('externalIds', {}).get('DOI', '')
            authors = [a.get('name', '') for a in item.get('authors', []) if a.get('name')]
            s2_papers.append({
                'title':    item.get('title', 'Unknown Title'),
                'authors':  '; '.join(authors) if authors else 'Unknown',
                'doi':      doi if doi else f"NO_DOI_{item.get('paperId', 'unknown')}",
                'year':     str(item.get('year', '')),
                'abstract': item.get('abstract', ''),
                'venue':    item.get('venue', ''),
                '_source':  's2',
            })

    # 3. Merge: S2 papers first (better metadata), then unique TF papers
    if not s2_papers and not tf_papers:
        if reachability is not None:
            reachability.require_success()
        return []
    if not tf_papers:
        return s2_papers
    if not s2_papers:
        return tf_papers

    # Build merged list: start with S2, add non-duplicate TF papers
    merged = list(s2_papers)
    s2_dois = {p['doi'].lower() for p in s2_papers if p.get('doi') and not p['doi'].startswith('NO_DOI')}
    s2_titles = {p['title'].lower().strip() for p in s2_papers if p.get('title')}

    for tf_p in tf_papers:
        tf_doi = tf_p.get('doi', '')
        # Skip if DOI already in S2 results
        if tf_doi and not tf_doi.startswith('NO_DOI') and tf_doi.lower() in s2_dois:
            continue
        # Skip if title is a close match to an S2 paper
        tf_title = tf_p.get('title', '').lower().strip()
        is_dup = False
        for s2_t in s2_titles:
            if tf_title and s2_t and difflib.SequenceMatcher(None, tf_title, s2_t).ratio() > 0.85:
                is_dup = True
                break
        if not is_dup:
            merged.append(tf_p)

    # Upgrade TF-only papers that have NO_DOI: try to match against S2 by title
    # to inherit a real DOI
    for i, p in enumerate(merged):
        if p.get('_source') == 'tinyfish' and p.get('doi', '').startswith('NO_DOI'):
            p_title = p.get('title', '').lower().strip()
            for s2_p in s2_papers:
                s2_doi = s2_p.get('doi', '')
                if s2_doi and not s2_doi.startswith('NO_DOI'):
                    s2_t = s2_p.get('title', '').lower().strip()
                    if p_title and s2_t and difflib.SequenceMatcher(None, p_title, s2_t).ratio() > 0.85:
                        merged[i]['doi'] = s2_doi
                        break

    # Clean up internal _source key
    for p in merged:
        p.pop('_source', None)

    return merged[:max_results]
