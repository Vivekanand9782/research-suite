"""Retrieval-side gate for corpus identity.

Retrieval must not present a document as an authoritative copy of a paper when
the pipeline could not establish that it is one. This module is the thin adapter
that lets the RAG engine consult the identity manifest without depending on the
pipeline package (``scripts/corpus_identity``).

Policies (``CORPUS_IDENTITY_POLICY``):

``strict``        serve only files whose identity was verified. Refuses
                  ``conflict``, ``ambiguous`` and ``unverified``. This is the
                  default because an unverified document is precisely the case the
                  migration exists to stop.
``citation_safe`` refuse ``conflict`` and ``ambiguous``; serve ``unverified`` but
                  tag the hit with ``identity_unverified=True`` so callers can
                  caveat it. Useful while a corpus is being migrated.
``annotate``      serve everything, tag every hit with its identity verdict.
``off``           no load, no filtering.

If the manifest is missing the gate cannot honour ``strict``. Rather than take
retrieval offline, it passes hits through and stamps them ``manifest_missing`` so
the degradation is visible in the output instead of silent.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

WIKI_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = WIKI_ROOT / "raw" / "corpus_identity_manifest.json"
ENV_MANIFEST = "CORPUS_IDENTITY_MANIFEST"
ENV_POLICY = "CORPUS_IDENTITY_POLICY"

_RANK = {"verified": 0, "ambiguous": 1, "conflict": 2, "unverified": 3}


class CorpusIdentityGate:
    """Basename-indexed view of the identity manifest, memoised per process."""

    _instance: "CorpusIdentityGate | None" = None

    def __init__(self, manifest_path: Path | None = None, policy: str | None = None):
        self.policy = (policy or os.environ.get(ENV_POLICY) or "strict").strip().lower()
        if self.policy not in {"strict", "citation_safe", "annotate", "off"}:
            logger.warning("unknown %s=%r, falling back to strict", ENV_POLICY, self.policy)
            self.policy = "strict"
        self.manifest_path = Path(
            manifest_path or os.environ.get(ENV_MANIFEST) or DEFAULT_MANIFEST
        )
        self._files: dict[str, dict[str, Any]] = {}
        self._by_basename: dict[str, str] = {}
        self._corpus_root: Path | None = None
        self._loaded = False
        self._warned = False

    @classmethod
    def get(cls, manifest_path: Path | None = None, policy: str | None = None) -> "CorpusIdentityGate":
        """Process-wide instance so the manifest is parsed once per run."""
        if cls._instance is None or manifest_path is not None or policy is not None:
            cls._instance = cls(manifest_path=manifest_path, policy=policy)
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Drop the memoised instance (tests, or after a manifest rebuild)."""
        cls._instance = None

    # -- loading ---------------------------------------------------------- #
    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self.policy == "off":
            return
        if not self.manifest_path.exists():
            if not self._warned:
                logger.warning(
                    "corpus identity manifest missing at %s; retrieval will pass documents "
                    "through unverified. Build it with: python3 -m corpus_identity build",
                    self.manifest_path,
                )
                self._warned = True
            return
        try:
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            if not self._warned:
                logger.warning("corpus identity manifest unreadable at %s", self.manifest_path)
                self._warned = True
            return
        self._files = payload.get("files") or {}
        self._by_basename = {Path(name).name: name for name in self._files}
        root = payload.get("corpus_root")
        if root:
            try:
                self._corpus_root = Path(root).resolve()
            except OSError:
                self._corpus_root = Path(root)

    @property
    def available(self) -> bool:
        self._load()
        return bool(self._files)

    # -- lookup ----------------------------------------------------------- #
    def _candidate_absolute(self, path: str, root: Path | None = None) -> Path | None:
        candidate = Path(path)
        try:
            if candidate.is_absolute():
                return candidate.resolve()
            if root is not None:
                return (Path(root) / candidate).resolve()
        except OSError:
            return None
        return None

    def _unique_basename_key(self, name: str) -> str | None:
        matches = [key for key in self._files if Path(key).name == name]
        return matches[0] if len(matches) == 1 else None

    def in_scope(self, path: str, root: Path | None = None) -> bool:
        """Whether this document belongs to the corpus the manifest audited."""
        self._load()
        if self._corpus_root is None:
            return True
        candidate = Path(path)
        absolute = self._candidate_absolute(path, root)
        if absolute is not None:
            try:
                relative = absolute.relative_to(self._corpus_root)
            except ValueError:
                return False
            # Membership must be real for direct manifest entries. A bare or
            # unmaterialised fixture path can still be judged by exact manifest
            # membership so legacy callers retain their old behavior.
            return (
                absolute.exists()
                or relative.as_posix() in self._files
                or str(absolute) in self._files
            )
        if candidate.parent == Path("."):
            return candidate.name in self._by_basename or any(
                Path(key).name == candidate.name for key in self._files
            )
        attempts = [WIKI_ROOT.parent / candidate, WIKI_ROOT / candidate]
        for attempt in attempts:
            try:
                resolved = attempt.resolve()
            except OSError:
                continue
            if resolved != self._corpus_root and not resolved.is_relative_to(self._corpus_root):
                continue
            if resolved.exists():
                return True
        return False

    def entry(self, path: str, root: Path | None = None) -> dict[str, Any] | None:
        self._load()
        if not path:
            return None

        if self._corpus_root is not None:
            absolute = self._candidate_absolute(path, root)
            if absolute is not None:
                try:
                    relative = absolute.relative_to(self._corpus_root).as_posix()
                except ValueError:
                    return None
                # Exact scoped relative keys win before any canonical or basename
                # fallback. This prevents same-basename papers in different
                # directories from inheriting each other's verdict.
                entry = self._files.get(relative)
                if entry is not None:
                    return entry
                # Some migration-era manifests retained retrieval-relative keys
                # such as raw/papers/file.md even though corpus_root is the
                # papers directory. Accept only an exact listed key after the
                # canonical scoped lookup; never use it as a basename fallback.
                entry = self._files.get(path)
                if entry is not None and self.in_scope(path, root=root):
                    return entry
                entry = self._files.get(str(absolute))
                if entry is not None:
                    return entry
                key = self._unique_basename_key(absolute.name)
                if key and Path(path).parent == Path(".") and self.in_scope(path, root=root):
                    return self._files.get(key)
                return None

        # Legacy manifests without a corpus root use exact keys first, then the
        # historical basename lookup used by direct callers and existing fixtures.
        entry = self._files.get(path)
        if entry is not None:
            return entry
        if not self.in_scope(path, root=root):
            return None
        key = self._by_basename.get(Path(path).name)
        return self._files.get(key) if key else None

    def is_servable(self, path: str, root: Path | None = None) -> bool:
        """Whether this document may be presented as the work it appears to be."""
        if self.policy == "off":
            return True
        entry = self.entry(path, root=root)
        if entry is None:
            if not self.in_scope(path, root=root):
                # Not this corpus: the manifest says nothing about it.
                return True
            # Unknown document inside the audited corpus: strict refuses.
            return self.policy != "strict"
        identity = entry.get("identity") or "unverified"
        if self.policy == "strict":
            return bool(entry.get("servable"))
        if self.policy == "citation_safe":
            return identity in {"verified", "unverified"}
        return True

    def reason(self, path: str, root: Path | None = None) -> str:
        entry = self.entry(path, root=root)
        if entry is None:
            if not self.in_scope(path, root=root):
                return "outside the audited corpus; the identity manifest makes no claim about it"
            return "document is in the audited corpus but not covered by the identity manifest"
        if entry.get("servable"):
            return f"verified via {entry.get('verified_via', 'unknown')}"
        return f"{entry.get('identity')} ({entry.get('conflict_kind') or 'no detail'}): {entry.get('detail', '')}"

    # -- result filtering -------------------------------------------------- #
    def filter_hits(self, hits: Iterable[dict[str, Any]], root: Path | None = None) -> list[dict[str, Any]]:
        """Drop unusable hits and annotate the rest with their identity verdict.

        The filter is applied after ranking, never inside it: rewriting the ranker
        would change retrieval behaviour in ways this gate has no business
        changing. Dropping hits only ever *shortens* a result list.
        """
        materialised = list(hits)
        if self.policy == "off":
            return materialised
        if not self.available:
            for hit in materialised:
                hit["identity_policy"] = "manifest_missing"
            return materialised

        kept: list[dict[str, Any]] = []
        for hit in materialised:
            path = hit.get("path") or hit.get("paper") or ""
            entry = self.entry(str(path), root=root)
            if entry is None and not self.in_scope(str(path), root=root):
                hit["identity_policy"] = "out_of_scope"
                kept.append(hit)
                continue
            identity = (entry or {}).get("identity") or "unverified"
            hit["identity"] = identity
            hit["identity_policy"] = self.policy
            if entry and not entry.get("servable"):
                hit["identity_blocked_because"] = self.reason(str(path), root=root)
            if identity != "verified":
                hit["identity_unverified"] = True
            if self.is_servable(str(path), root=root):
                kept.append(hit)
        return kept


def filter_hits(hits: Iterable[dict[str, Any]], policy: str | None = None, root: Path | None = None) -> list[dict[str, Any]]:
    """Convenience wrapper using the process-wide gate."""
    return CorpusIdentityGate.get(policy=policy).filter_hits(hits, root=root)


def is_servable(path: str, policy: str | None = None) -> bool:
    """Convenience wrapper: may retrieval serve this document?"""
    return CorpusIdentityGate.get(policy=policy).is_servable(path)
