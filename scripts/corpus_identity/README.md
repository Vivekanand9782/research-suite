# Corpus identity pipeline

Resolves which work each extracted markdown paper in `research-wiki/raw/papers`
actually holds, and publishes a **fail-closed manifest** that retrieval consults
before serving a document.

The problem it fixes: a corpus file can carry a valid DOI that belongs to a
different paper, or a filename that names a paper the body is not. Citing such a
file asserts something the source does not support.

## Quick start

```bash
cd /Users/vivekanandsirohi/Desktop/antigravity/scripts

python3 -m corpus_identity measure    # stages 0-2, no network: cache hit rate and job shape
python3 -m corpus_identity resolve    # stage 3, network: deduplicated Crossref + OpenAlex vor links
python3 -m corpus_identity build      # stage 4: group into works, write the manifest
python3 -m corpus_identity report     # read the manifest back
python3 -m corpus_identity gate raw/papers/<file>.md    # may retrieval serve this?
python3 -m corpus_identity pdf        # stage 5: PDF fallback on what is left
python3 -m corpus_identity lookup <pdf-or-dir> --out results.json   # resolve one PDF's identity
```

`python3 -m corpus_identity run` chains probe → resolve → build.

Options: `--path` corpus root, `--workers` probe threads (I/O bound, default 16),
`--concurrency` Crossref requests in flight (default 4), `--min-interval` initial
request spacing (default 0.7 s), `--limit` cap work per stage, `--dry-run` plan
only.

## Stages

| Stage | Cost | What it does |
|---|---|---|
| 0/1 `probe` | ~8 s for 5 770 files | Reads the title-page region of each file: the DOI it asserts (stamped, frontmatter, masthead, or inherited from `paper_metadata`) and ranked title candidates. No network. |
| 2 `confirm` | dictionary lookups | Confirms asserted DOIs against the local Crossref resolution cache and compares the cached canonical title with the file's own title. |
| 3 `resolve` | network, deduplicated | Crossref for what stage 2 could not settle: `GET /works/{doi}` for asserted DOIs, `query.bibliographic` for files with no DOI. Then a version-of-record pass links asserted preprint DOIs to their published DOI via OpenAlex. |
| 4 `build` | ~10 s | Groups files into works, picks the canonical copy, marks conflicts and quarantines, writes the manifest. |
| 5 `pdf` | residue only | For files still unresolved that have a retained source PDF: text layer → largest-font title → (layout model / OCR if installed). |
| `lookup` | network, per PDF | Single-PDF resolver: title candidates and printed DOIs from the first pages → cache → Crossref → OpenAlex upgrade → `judge()`. |

Stage 2 is the whole point: a DOI already in `.corpus_label_doi_cache.json`
costs one dictionary lookup, and its canonical title immediately tests the file's
own title page.

## Verdicts

| Verdict | Meaning | Servable |
|---|---|---|
| `verified` | The file's title page matches the record behind its DOI. | yes |
| `conflict` | Two independent statements of the file's identity agree against the third. `doi_mismatch`: the title page and filename agree, the DOI does not belong. `body_title_differs_from_doi`: the filename and DOI agree, the title page is another paper. | no |
| `ambiguous` | Cannot be settled from the text: no usable title extracted, a script mismatch, a partial match, or a "suspected body mismatch" where extraction failure and a wrong body are indistinguishable. | no |
| `unverified` | No DOI, no registry match, or a DOI Crossref does not know. | no |

`verified` carries a `confidence`: `high` when the character ratio is ≥ 0.92 and
token containment is high, `provisional` otherwise. A provisional confirmation is
still served, but it is a flagged match and `report` lists it for audit.

## Fail-closed retrieval

`research-wiki/corpus_identity_gate.py` is the adapter the RAG engine uses.
`RAGEngine.retrieve` calls it once, after ranking, so hits whose corpus file was
not verified are dropped before they can be cited.

Policy is `CORPUS_IDENTITY_POLICY`:

| Policy | Serves |
|---|---|
| `strict` (default) | only `verified`; also refuses documents absent from the manifest |
| `citation_safe` | `verified` and `unverified`, the latter tagged `identity_unverified` |
| `annotate` | everything, every hit tagged with its verdict |
| `off` | no load, no filtering |

If the manifest is missing, the gate cannot honour `strict`; it passes hits
through and stamps them `identity_policy: manifest_missing` rather than taking
retrieval offline.

## Artefacts

| Path | Contents |
|---|---|
| `research-wiki/raw/corpus_identity_probe.jsonl` | one row per corpus file: asserted DOI, provenance, title candidates |
| `research-wiki/raw/corpus_identity_resolution.jsonl` | stage-3 network results, for audit |
| `research-wiki/.corpus_crossref_cache.json` | stage-3 cache, same schema as the curated label cache |
| `research-wiki/raw/corpus_identity_manifest.json` | the manifest: `files` map plus `summary` |
| `research-wiki/raw/corpus_identity_pdf_tier.jsonl` | stage-5 findings |

## Design notes

**Candidates, not a single guess.** PDF-to-markdown conversion promotes running
headers, journal names and repository furniture to headings, and often leaves the
real title as plain prose underneath. Extraction therefore returns ranked
candidates and scoring keeps the best, which makes those layouts harmless.

**Asymmetric evidence.** Confirmation accepts any candidate that matches.
Condemnation needs two independent sources to agree against a third, and is
restricted to title-zone text. Measured on this corpus, condemning on body text
alone fired on 18 correct files and 2 wrong ones, so it is reported as
`suspected_body_mismatch` for review instead.

**Registry titles are cleaned before comparison.** About 435 cached titles carry
JATS/HTML markup and hard line breaks; left alone they depress similarity enough
to make correct files look wrong.

**Pacing is measured, not assumed.** Crossref tolerates roughly 1.5 requests per
second from this IP whether one request is in flight or twenty. A 20-per-second
run was rejected with HTTP 429 for 97% of requests, so the client paces globally
and adapts from observed responses.

**Bibliographic search returns the *work*, not the record about it.** Crossref
ranks secondary records — ChemInform abstract entries, Faculty Opinions
recommendations — above the paper itself because they carry its title verbatim.
Both `_search_title` and `lookup` demote records flagged `is-review-of` /
`is-component-of`-family and venue-prefixed wrapper titles ("X Abstract: ...",
"X recommendation of ..."), and only try the secondary pool when no primary
record exists.

**A preprint DOI upgrades to its version of record.** Crossref does not link a
bioRxiv DOI to the published DOI; OpenAlex merges them into one work whose
`locations` still carry the preprint. `vor_pass` stores that link as `vor_doi`
on the preprint's cache record and resolves the published DOI; `adjudicate`
tries it when a file's page does not verify against the preprint record
(`verified_via=vor_upgrade`), and work grouping keys on the published DOI so the
two versions are one work. The merge's own `locations` membership is the proof —
no title threshold applies at link time — while `lookup` additionally refuses an
upgrade whose merged title shares under 0.30 token containment with the page, a
guard against a miskeyed OpenAlex record. `judge()` re-confirms the page before
any link can change a verdict.

## Tests

```bash
cd /Users/vivekanandsirohi/Desktop/antigravity
.venv/bin/python -m pytest scripts/corpus_identity/tests -q
.venv/bin/python -m pytest research-wiki/tests/test_corpus_identity_gate.py -q
```

The single-PDF resolver has a scored test kit at
`/Users/vivekanandsirohi/Desktop/review papers/lookup_testkit`:

```bash
cd scripts
python3 -m corpus_identity lookup "/Users/vivekanandsirohi/Desktop/review papers/lookup_testkit/pdfs" --out /tmp/lookup_results.json
python3 "/Users/vivekanandsirohi/Desktop/review papers/lookup_testkit/score.py" /tmp/lookup_results.json   # exit 0 = 10/10
```

It covers: a printed published DOI (cache/Crossref), printed preprint DOIs that
upgrade to the version of record, a preprint with no published version, papers
with no printed DOI resolved by bibliographic title, and a misleading filename
that must resolve to the work the PDF actually contains.
