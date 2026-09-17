# Paper Agent Rules & Constraints

## Pipeline Execution
- **Background Tasks:** NEVER run long processes (like pipelines or filtering scripts) in the background via `execute_command` unless explicitly asked by the user. Run them in the foreground so the user can see live updates. If a command times out naturally in the CLI tool after 30 seconds, use `tail -f` to help the user stream it.

## API Limits & Embeddings (Vertex AI)
- **Quota Exceeded (429 Errors):** Google Cloud Vertex AI imposes strict rate limits on embedding models like `textembedding-gecko` and `text-embedding-004`. 
- **Local Fallback:** Always maintain and use the `_local_fallback_embedding` method (MD5 hashing algorithm) in `vertex_client.py` if quota issues arise, to guarantee the script does not hang or return all `0.000` scores for `cosine_similarity`.
- **Batching:** When fetching embeddings, always use batched arrays (`get_embeddings(texts: list)`) to minimize API requests.

## Filtering & Deduplication Logic (`ai_filter.py`)
- **Exclusive Lists:** The filtering logic must ALWAYS be mutually exclusive. A candidate paper should be evaluated and placed in *EITHER* the `kept_recs` list (AI-Verified output) *OR* the `uncertain_papers` list (Manual review output), but NEVER both.
- **Ensemble Checks:** Ensure that failed embeddings (empty vectors) do not artificially trigger uncertainty discrepancies (like `abs(llm_score - sim) > 0.35`). Always check `is_valid_sim = len(avg_orig_emb) > 0` before doing delta-based routing.

# Karpathy-Inspired Coding Guidelines (from https://github.com/forrestchang/andrej-karpathy-skills)

## 1. Think Before Coding
**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First
**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes
**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution
**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.
