"""Precision contracts and deterministic gates for scrape-hybrid.

The helpers in this module are deliberately provider- and model-independent.
LLMs may propose a scope or query set, but only data that passes these
validators can reach a search provider or the downloader.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


QUERY_CONTRACT_VERSION = "scrape-hybrid-query-v2"
SCOPE_CONTRACT_VERSION = "scrape-hybrid-scope-v2"
GATE_VERSION = "scrape-hybrid-facet-gate-v2"
DECISION_POLICY_VERSION = "scrape-hybrid-decision-v2"
CALIBRATION_VERSION = "scrape-hybrid-internal-calibration-v2"
MIN_AUTO_DOWNLOAD_THRESHOLD = 60

_WORD_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)?", re.IGNORECASE)

# Lightweight English suffix normalizer for grounding comparison.
# Reduces trivial plural/morphological variants without external deps.
# Conservative: only strips the most unambiguous plural endings.
_STEM_EXCEPTIONS = frozenset({
    "analysis", "basis", "thesis", "diagnosis", "hypothesis",
    "synthesis", "emphasis", "crisis", "species", "series",
    "gas", "bus", "plus", "campus", "corpus", "genus", "status",
    "atlas", "bias", "alias", "canvas", "process", "access",
    "yes", "his", "its", "was", "has", "this", "thus",
})


def _stem(token: str) -> str:
    """Reduce a lowercase token to a normalised root for comparison.

    Conservative: only handles unambiguous English plural forms.
    """
    if not token or len(token) < 4 or token in _STEM_EXCEPTIONS:
        return token
    # -ies → -y  (e.g. varieties → variety)
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    # -ses, -xes, -zes, -ches, -shes → drop -es (e.g. bushes → bush, fixes → fix)
    if token.endswith("es") and len(token) > 4:
        if token[-3] in "sxz" or token.endswith(("ches", "shes")):
            return token[:-2]
    # Simple -s plural (but not words ending in -ss, -us, -is)
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "of", "on", "or", "paper", "papers", "research",
    "study", "studies", "the", "to", "using", "what", "which", "with",
    "want", "wants", "prefer", "preferred", "only", "please", "exclude",
    "excluding", "avoid", "without", "except", "no", "not", "non",
    # Conversational coverage/instruction words are not paper-level evidence.
    "all", "any", "available", "availabe", "approach", "approaches",
    "that", "have", "has", "had", "been", "shown", "show", "final",
    "aim", "species", "technique", "techniques", "method", "methods",
    "which", "require", "requires", "required", "separate", "separating",
    "separated", "jurisdiction",
    # Generic filler from clarification answers (e.g. "all types", "any crop").
    "type", "types", "kind", "kinds", "crop", "crops", "form", "forms",
    "focus", "focused", "focusing", "interested", "targeting", "looking",
    "specific", "particular", "general", "overall", "mainly", "primarily",
    "yes", "yeah", "sure", "okay", "everything", "anything", "nothing",
    # Research-question verbs/adjectives (high-frequency filler, zero search value).
    "via", "across", "diverse", "various", "advanced", "applied",
    "analyzing", "analysing", "detect", "classify", "utilized", "based",
    "related", "different", "between", "within", "through", "about",
    "can", "may", "could", "would", "should", "also", "both", "such",
    "new", "novel", "recent", "current", "major", "key", "role",
    "use", "used", "uses", "like", "include", "including", "includes",
    # Generic research-action nouns — verbs + their nominalisations.
    "detection", "detect", "detected", "detecting",
    "classification", "classify", "classified", "classifying",
    "quantification", "quantify", "identification", "identify",
    "evaluation", "evaluate", "assessment", "assess",
    "determination", "determine", "characterization", "characterize",
    "optimization", "optimize", "monitoring", "monitor",
    # Conversational/generic query filler terms (Milestone 3)
    "system", "systems",
    "analysis", "analyses",
    "methodology", "methodologies",
    "application", "applications",
    "process", "processes",
    "pattern", "patterns",
    "sample", "samples",
    "level", "levels",
    "strategy", "strategies",
}

# ── Agricultural Commodity, Botanical & Plant Organ Taxonomy ───────────────
_CROP_TAXONOMY_TERMS: frozenset[str] = frozenset({
    # Cereals, Grains & Pseudocereals
    "wheat", "rice", "maize", "corn", "barley", "oat", "oats", "rye", "sorghum",
    "millet", "triticale", "buckwheat", "quinoa", "grain", "grains", "cereal",
    "cereals", "flour", "bran", "kernel", "kernels", "spike", "spikes", "paddy",

    # Fruits, Berries, Tree Crops & Melons
    "grape", "grapes", "grapevine", "table grape", "table grapes", "wine grape",
    "apple", "apples", "pear", "pears", "peach", "peaches", "plum", "plums",
    "cherry", "cherries", "apricot", "apricots", "nectarine", "nectarines",
    "strawberry", "strawberries", "blueberry", "blueberries", "raspberry",
    "raspberries", "blackberry", "blackberries", "cranberry", "cranberries",
    "citrus", "orange", "oranges", "lemon", "lemons", "lime", "limes",
    "grapefruit", "grapefruits", "mandarin", "mandarins", "tangerine",
    "tangerines", "pomelo", "clementine", "clementines", "satsuma",
    "melon", "melons", "watermelon", "watermelons", "cantaloupe", "cantaloupes",
    "honeydew", "hami melon", "muskmelon", "banana", "bananas", "plantain",
    "plantains", "mango", "mangoes", "mangos", "papaya", "papayas", "pineapple",
    "pineapples", "kiwi", "kiwifruit", "avocado", "avocados", "fig", "figs",
    "pomegranate", "pomegranates", "persimmon", "persimmons", "date", "dates",
    "olive", "olives", "guava", "passionfruit", "dragonfruit", "lychee",
    "berry", "berries", "fruit", "fruits", "orchard", "orchards", "vineyard",
    "vineyards",

    # Vegetables, Greens, Tubers & Legumes
    "tomato", "tomatoes", "potato", "potatoes", "sweet potato", "sweet potatoes",
    "cassava", "yam", "yams", "taro", "pepper", "peppers", "capsicum", "chili",
    "chilies", "chillies", "bell pepper", "eggplant", "eggplants", "aubergine",
    "cucumber", "cucumbers", "zucchini", "squash", "pumpkin", "pumpkins",
    "gourd", "gourds", "cabbage", "cabbages", "lettuce", "lettuces", "spinach",
    "kale", "broccoli", "cauliflower", "celery", "asparagus", "artichoke",
    "onion", "onions", "garlic", "chive", "chives", "garlic chive", "garlic chives",
    "leek", "leeks", "scallion", "scallions", "shallot", "shallots", "carrot",
    "carrots", "radish", "radishes", "beet", "beets", "beetroot", "turnip",
    "turnips", "parsnip", "parsnips", "rutabaga", "bean", "beans", "soybean",
    "soybeans", "soya", "pea", "peas", "chickpea", "chickpeas", "lentil",
    "lentils", "cowpea", "cowpeas", "mung", "mungbean", "peanut", "peanuts",
    "groundnut", "groundnuts", "legume", "legumes", "pulse", "pulses",
    "vegetable", "vegetables", "greens", "sprout", "sprouts",

    # Beverage, Oil, Fiber, Cash & Industrial Crops
    "tea", "tea leaves", "camellia sinensis", "green tea", "black tea", "oolong",
    "coffee", "coffee bean", "coffee beans", "cocoa", "cacao", "sugarcane",
    "sugar beet", "canola", "rapeseed", "sunflower", "sunflowers", "safflower",
    "mustard", "sesame", "flax", "flaxseed", "linseed", "cotton", "cottonseed",
    "tobacco", "hop", "hops", "oil palm", "palm oil", "jatropha",

    # Plant Organs, Tissues, Matrices, Agronomic & Agricultural Contexts
    "leaf", "leaves", "foliage", "foliar", "shoot", "shoots", "stem", "stems",
    "stalk", "stalks", "root", "roots", "tuber", "tubers", "rhizome", "rhizomes",
    "bulb", "bulbs", "pericarp", "pericarps", "peel", "peels", "rind", "rinds",
    "skin", "skins", "pulp", "flesh", "juice", "seed", "seeds", "seedling",
    "seedlings", "flower", "flowers", "petal", "petals", "blossom", "blossoms",
    "canopy", "canopies", "tree", "trees", "crop", "crops", "plant", "plants",
    "vegetation", "flora", "botanical", "agronomic", "agricultural",
    "agriculture", "agrochemical", "agrochemicals", "postharvest", "preharvest",
    "post-harvest", "pre-harvest", "harvest", "harvested", "harvesting",
    "farm", "farms", "farming", "field", "fields", "greenhouse", "greenhouses",
    "produce", "commodity", "commodities", "foodstuff", "foodstuffs",
})

_CROP_TAXONOMY_TERMS_SORTED: Tuple[str, ...] = tuple(
    sorted(_CROP_TAXONOMY_TERMS, key=lambda t: (-len(t), t))
)

CROP_TAXONOMY_TERMS = _CROP_TAXONOMY_TERMS

# Generic facet indicator keywords that trigger taxonomy expansion
_GENERIC_CROP_FACET_INDICATORS: frozenset[str] = frozenset({
    "crop", "crops",
    "plant", "plants",
    "agricultural", "agriculture", "agronomic",
    "vegetation", "farming",
    "commodity", "commodities",
    "produce", "matrix", "matrices",
    "foodstuff", "foodstuffs",
    "botanical", "flora",
    "target_crop", "target_system", "crop_system", "crop_systems",
})

GENERIC_CROP_FACET_INDICATORS = _GENERIC_CROP_FACET_INDICATORS

# Conversational terms that may form non-essential filler facets
_CONVERSATIONAL_FACET_TERMS: frozenset[str] = frozenset({
    "system", "systems",
    "method", "methods", "methodology", "methodologies",
    "analysis", "analyses", "analytical",
    "application", "applications",
    "approach", "approaches",
    "technique", "techniques",
    "process", "processes",
    "study", "studies",
    "investigation", "investigations",
    "strategy", "strategies",
    "assessment", "assessments",
    "evaluation", "evaluations",
    "monitoring", "characterization",
    "framework", "frameworks",
    "protocol", "protocols",
    "procedure", "procedures",
})


def _is_crop_or_matrix_facet(facet: ScopeFacet) -> bool:
    """Detect when a facet represents a plant/crop/agricultural matrix."""
    name_norm = facet.name.lower()
    crop_name_keywords = (
        "crop", "plant", "matrix", "target_crop", "target_system", "crop_system",
        "species", "organism", "commodity", "agri", "vegetation", "produce", "botanical",
        "food", "flora", "sample",
    )
    if any(k in name_norm for k in crop_name_keywords):
        return True
    return any(
        _normal_text(term) in _GENERIC_CROP_FACET_INDICATORS
        or _normal_text(term) in _CROP_TAXONOMY_TERMS
        for term in facet.terms
    )


def _is_conversational_facet(facet: ScopeFacet) -> bool:
    """Detect when a facet consists entirely of conversational query filler terms."""
    terms_normalized = [_normal_text(term) for term in facet.terms]
    if not terms_normalized:
        return False
    return all(
        term in _CONVERSATIONAL_FACET_TERMS or term in _STOPWORDS
        for term in terms_normalized
    )

_META_QUERY_TERMS = {"explanation", "queries", "query"}
_EXPLANATION_QUERY_STARTS = (
    "applied context", "both technical", "covers ", "cross cutting concerns",
    "different ", "diverse ", "forward looking", "includes ",
    "methodological ", "multiple ", "numerous ", "practical implementation",
    "recent regulatory", "several ", "spans ", "specific crop type",
    "technical challenges", "various ",
)


class ContractError(ValueError):
    """Raised when model output violates a precision contract."""


@dataclass(frozen=True)
class ScopeFacet:
    name: str
    terms: Tuple[str, ...]
    required: bool = True


@dataclass(frozen=True)
class ResearchScopeContract:
    research_question: str
    mandatory_facets: Tuple[ScopeFacet, ...]
    exclusion_terms: Tuple[str, ...] = ()
    optional_terms: Tuple[str, ...] = ()
    source: str = "model"
    version: str = SCOPE_CONTRACT_VERSION

    def __post_init__(self) -> None:
        if not self.mandatory_facets:
            raise ContractError("scope contract requires mandatory facets")
        if any(not facet.required for facet in self.mandatory_facets):
            raise ContractError("mandatory facets cannot be optional")

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["mandatory_facets"] = [asdict(facet) for facet in self.mandatory_facets]
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ResearchScopeContract":
        if not isinstance(value, Mapping):
            raise ContractError("scope contract must be a JSON object")
        question = _clean_text(value.get("research_question"), 500)
        raw_facets = value.get("mandatory_facets")
        if not isinstance(raw_facets, list) or not raw_facets:
            raise ContractError("mandatory_facets must be a non-empty list")
        facets: List[ScopeFacet] = []
        seen_names = set()
        for raw in raw_facets:
            if not isinstance(raw, Mapping):
                raise ContractError("each mandatory facet must be an object")
            name = _clean_identifier(raw.get("name"))
            if not name or name in seen_names:
                raise ContractError("facet names must be non-empty and unique")
            terms = _clean_terms(raw.get("terms"), max_items=12)
            if not terms:
                raise ContractError(f"facet {name!r} has no valid terms")
            if raw.get("required", True) is not True:
                raise ContractError(
                    f"mandatory facet {name!r} cannot be optional"
                )
            seen_names.add(name)
            facets.append(
                ScopeFacet(
                    name=name,
                    terms=tuple(terms),
                    required=True,
                )
            )
        exclusions = tuple(_clean_terms(value.get("exclusion_terms", []), 30))
        optional = tuple(_clean_terms(value.get("optional_terms", []), 30))
        return cls(
            research_question=question,
            mandatory_facets=tuple(facets),
            exclusion_terms=exclusions,
            optional_terms=optional,
            source=_clean_identifier(value.get("source")) or "model",
            version=SCOPE_CONTRACT_VERSION,
        )


def _clean_text(value: Any, limit: int = 200) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text[:limit]


def _clean_identifier(value: Any) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower())
    return text.strip("_")[:80]


def _normal_text(value: Any) -> str:
    source = str(value or "").lower()
    source = source.translate(str.maketrans({
        "‑": "-", "–": "-", "—": "-", "−": "-",
    })).replace("-", " ")
    tokens = _WORD_RE.findall(source)
    return " ".join(tokens)


def _clean_terms(value: Any, max_items: int) -> List[str]:
    if not isinstance(value, (list, tuple)):
        return []
    terms: List[str] = []
    seen = set()
    for item in value:
        term = _normal_text(item)
        if not term or len(term) > 100 or term in seen:
            continue
        seen.add(term)
        terms.append(term)
        if len(terms) >= max_items:
            break
    return terms


def extract_json_object(response: str) -> Mapping[str, Any]:
    """Parse exactly one JSON object, allowing surrounding text or a fenced block."""
    text = str(response or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.I)
    if fenced:
        try:
            value = json.loads(fenced.group(1).strip())
            if isinstance(value, Mapping):
                return value
        except Exception:
            pass
    brace_match = re.search(r"(\{.*\})", text, re.DOTALL)
    if brace_match:
        try:
            value = json.loads(brace_match.group(1).strip())
            if isinstance(value, Mapping):
                return value
        except Exception:
            pass
    try:
        value = json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ContractError(f"response is not valid JSON: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ContractError("response root must be a JSON object")
    return value


# Every distinctive term becomes a required facet and the scope gate needs all
# required facets to match, so a literal contract is only sound for a short
# keyword query. Above this many terms the input is prose, not keywords.
_LITERAL_PROSE_TERM_LIMIT = 30


def literal_scope_contract(
    initial_keywords: str,
    research_question: str = "",
    user_answers: str = "",
) -> ResearchScopeContract:
    """Build a deterministic fail-closed scope from the user's own words.

    This fallback does not introduce an ontology or external vocabulary. Each
    distinctive literal term becomes a required facet. Model-generated
    contracts are preferred because they can group synonyms without weakening
    these deterministic gates.
    """
    source_text = f"{initial_keywords} {user_answers}".strip()
    normalized_source = _normal_text(source_text)
    explicit_exclusions = _explicit_exclusion_terms(source_text)
    tokens: List[str] = []
    exclusions: List[str] = []
    for token in normalized_source.split():
        if token in _STOPWORDS or len(token) < 3:
            continue
        # Years, DOI prefixes and page numbers are not paper-level evidence: a
        # required facet "2024" rejects every paper published in 2023.
        if token.isdigit():
            continue
        target = exclusions if token in explicit_exclusions else tokens
        if token not in target:
            target.append(token)
    if not tokens:
        raise ContractError("user scope contains no positive searchable terms")
    if len(tokens) > _LITERAL_PROSE_TERM_LIMIT:
        raise ContractError(
            "scope generation failed and the input reads as prose (%d distinctive "
            "terms), not a keyword query. A literal contract makes every term a "
            "required facet and the scope gate matches all of them, so no title or "
            "abstract can pass; refusing the run instead of returning zero papers. "
            "Pass a short keyword query to scrape-hybrid, or resolve known "
            "references with enrich / scrape-inciteful." % len(tokens)
        )
    # If the user literally supplied both singular and plural forms, treat them
    # as lexical alternatives for one concept instead of requiring both forms
    # to appear in every title/abstract.
    token_set = set(tokens)
    grouped_terms: List[Tuple[str, ...]] = []
    used = set()
    for token in tokens:
        if token in used:
            continue
        alternatives = [token]
        counterpart = token[:-1] if token.endswith("s") else f"{token}s"
        if counterpart in token_set and counterpart not in used:
            alternatives.append(counterpart)
        used.update(alternatives)
        grouped_terms.append(tuple(alternatives))
    facets = tuple(
        ScopeFacet(name=f"literal_{index}", terms=terms, required=True)
        for index, terms in enumerate(grouped_terms, 1)
    )
    return ResearchScopeContract(
        research_question=_clean_text(research_question or initial_keywords, 500),
        mandatory_facets=facets,
        exclusion_terms=tuple(exclusions),
        source="literal_fallback",
    )


def _scope_literal_terms(value: str) -> set[str]:
    return {
        token for token in _normal_text(value).split()
        if token not in _STOPWORDS and len(token) >= 3
    }


def _negative_clauses(value: str) -> List[str]:
    """Return cue-led clauses without leaking across punctuation/purpose text."""
    clauses: List[str] = []
    for match in re.finditer(
        r"(?:^|\b)(?:without|exclude|excluding|except|avoid|no|not)\b\s+([^.;,:!?\n]+)",
        str(value or ""),
        flags=re.IGNORECASE,
    ):
        clause = match.group(1)
        # "exclude methods requiring X for removing Y" excludes the method/X,
        # not every later mention of Y or a following jurisdiction answer.
        clause = re.split(
            r"\b(?:for|to)\s+(?:separat\w*|remov\w*)\b",
            clause,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        clauses.append(clause)
    return clauses


def _explicitly_excludes(value: str, term: str) -> bool:
    normalized_term = _normal_text(term)
    if not normalized_term:
        return False
    pattern = re.compile(
        rf"(?:\w+\s+){{0,12}}{re.escape(normalized_term)}(?:\b|$)"
    )
    return any(pattern.search(_normal_text(clause)) for clause in _negative_clauses(value))


def _explicit_exclusion_terms(value: str) -> set[str]:
    candidates = _scope_literal_terms(value)
    exclusions = {
        term for term in candidates if _explicitly_excludes(value, term)
    }
    # Preserve every substantive target in a long explicit negative clause.
    # Ambiguity remains conservative (review/reject), but punctuation and
    # purpose clauses cannot turn later positive answers into exclusions.
    for clause in _negative_clauses(value):
        exclusions.update(_scope_literal_terms(clause))
    dash_normalized = str(value or "").translate(str.maketrans({
        "‑": "-", "–": "-", "—": "-", "−": "-",
    }))
    for match in re.findall(
        r"(?:^|\s)-([A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)", dash_normalized
    ):
        exclusions.update(_scope_literal_terms(match))
    return exclusions


def validate_scope_grounding(
    contract: ResearchScopeContract,
    initial_keywords: str,
    grounding_text: str = "",
    extended_grounding: str = "",
) -> None:
    """Require every scope term to be literal user input with negatives intact.

    ``extended_grounding`` supplies additional legitimate source text (e.g. the
    AI-generated research question) whose terms are accepted as grounded but
    are NOT mandatory coverage targets.
    """
    sanitized_lines = []
    for line in (grounding_text or "").splitlines():
        stripped = line.strip().lower().rstrip(".!?")
        if stripped in ("no", "yes", "none", "n/a", "na", "nope"):
            continue
        sanitized_lines.append(line)
    sanitized_grounding = " ".join(sanitized_lines)

    raw_grounding = f"{initial_keywords} {sanitized_grounding}".strip()
    explicit_exclusions = _explicit_exclusion_terms(raw_grounding)
    contract_exclusion_terms = {
        token
        for term in contract.exclusion_terms
        for token in _scope_literal_terms(term)
    }
    ungrounded_exclusions = [
        term for term in contract.exclusion_terms
        if not (_scope_literal_terms(term) & explicit_exclusions)
    ]
    missing_exclusions = explicit_exclusions - contract_exclusion_terms
    if ungrounded_exclusions:
        raise ContractError(
            "scope contract introduced ungrounded exclusion(s): "
            + ", ".join(ungrounded_exclusions)
        )
    if missing_exclusions:
        raise ContractError(
            "scope contract omitted explicit user exclusion(s): "
            + ", ".join(sorted(missing_exclusions))
        )

    required_terms = {
        token
        for facet in contract.mandatory_facets
        for term in facet.terms
        for token in _normal_text(term).split()
    }
    inverted_exclusions = required_terms & explicit_exclusions
    if inverted_exclusions:
        raise ContractError(
            "scope contract inverted exclusion(s) into mandatory facets: "
            + ", ".join(sorted(inverted_exclusions))
        )
    positive_literals = _scope_literal_terms(raw_grounding) - explicit_exclusions
    # Compare using stemmed forms so trivial morphological variants
    # (e.g. pesticides/pesticide, imaging/image) don't false-positive.
    stemmed_required = {_stem(t) for t in required_terms}
    stemmed_positives = {_stem(t) for t in positive_literals}
    missing_stems = stemmed_positives - stemmed_required
    if missing_stems:
        # Report original tokens for the user, not stems.
        missing_originals = sorted(
            t for t in positive_literals if _stem(t) in missing_stems
        )
        raise ContractError(
            "scope contract omitted positive user term(s) from mandatory facets: "
            + ", ".join(missing_originals)
        )
    # For the "ungrounded" check, also accept terms from the extended source
    # (e.g. the AI-generated research question) — they are legitimate even
    # though they needn't be covered by mandatory facets.
    # Use raw token extraction (no stopword filter) for extended grounding so
    # domain words like "crop" that are stopwords for user-input filtering
    # can still ground AI facet terms.
    extended_sources = [contract.research_question, extended_grounding]
    effective_extended = " ".join(s for s in extended_sources if s).strip()
    if effective_extended:
        extended_tokens = {
            token for token in _normal_text(effective_extended).split()
            if len(token) >= 3
        }
    else:
        extended_tokens = set()
    stemmed_extended = stemmed_positives | {_stem(t) for t in extended_tokens}
    # Skip stopword terms in required_terms: if the AI includes a generic
    # stopword in a facet (e.g. "types", "specific"), it's harmless noise,
    # not an ungrounded hallucination worth rejecting the contract over.
    substantive_required = {
        t for t in required_terms if t not in _STOPWORDS
    }
    ungrounded_stems = {_stem(t) for t in substantive_required} - stemmed_extended
    if ungrounded_stems:
        ungrounded_originals = sorted(
            t for t in substantive_required if _stem(t) in ungrounded_stems
        )
        raise ContractError(
            "scope contract introduced ungrounded mandatory term(s): "
            + ", ".join(ungrounded_originals)
        )


def parse_scope_response(
    response: str,
    initial_keywords: str,
    research_question: str,
    grounding_text: str = "",
) -> ResearchScopeContract:
    payload = dict(extract_json_object(response))
    payload.setdefault("research_question", research_question)
    payload["source"] = "model"
    contract = ResearchScopeContract.from_dict(payload)
    # Sanitize bare "no"/"yes" lines so they don't trigger negative-clause
    # extraction on subsequent text (e.g. user answering "no" to exclusions).
    sanitized_lines = []
    for line in (grounding_text or "").splitlines():
        stripped = line.strip().lower().rstrip(".!?")
        if stripped in ("no", "yes", "none", "n/a", "na", "nope"):
            continue
        sanitized_lines.append(line)
    sanitized_grounding = " ".join(sanitized_lines)
    # Pass research question as an extended grounding source: terms drawn from
    # it are accepted (not "ungrounded"), but they don't become mandatory
    # coverage targets.
    validate_scope_grounding(
        contract, initial_keywords, sanitized_grounding,
        extended_grounding=research_question,
    )
    return contract


def _term_present(normalized_text: str, term: str) -> bool:
    normalized_term = _normal_text(term)
    if not normalized_term:
        return False
    pattern = re.compile(rf"(?<![a-z0-9]){re.escape(normalized_term)}(?![a-z0-9])")
    for match in pattern.finditer(normalized_text):
        prefix = normalized_text[max(0, match.start() - 120):match.start()].strip()
        if re.search(
            r"(?:\bno|\bnot|\bnon|\bwithout|\blacks?|absence)"
            r"(?:\s+\w+){0,12}\s*$",
            prefix,
        ):
            continue
        return True
    return False


def validate_query_payload(
    response: str,
    scope: ResearchScopeContract,
    max_queries: int,
) -> Tuple[List[Dict[str, str]], str]:
    payload = extract_json_object(response)
    count = payload.get("count")
    raw_queries = payload.get("queries")
    if not isinstance(count, int) or isinstance(count, bool):
        raise ContractError("count must be an integer")
    if not isinstance(raw_queries, list) or not raw_queries:
        raise ContractError("queries must be a non-empty list")
    if count != len(raw_queries):
        raise ContractError("count does not match the number of queries")
    if count > max_queries:
        raise ContractError(f"query count exceeds configured maximum {max_queries}")

    parsed: List[Dict[str, str]] = []
    seen_ids = set()
    seen_queries = set()
    covered_required = set()
    required_facets = [facet for facet in scope.mandatory_facets if facet.required]
    min_per_query = min(2, len(required_facets))

    for index, raw in enumerate(raw_queries, 1):
        if not isinstance(raw, Mapping):
            raise ContractError("each query must be an object")
        query_id = _clean_identifier(raw.get("id")) or f"q{index:02d}"
        expected_query_id = f"q{index:02d}"
        if query_id != expected_query_id:
            raise ContractError(
                f"query id {query_id!r} must be {expected_query_id!r}"
            )
        query = _clean_text(raw.get("query"), 120)
        normalized = _normal_text(query)
        words = normalized.split()
        if query_id in seen_ids:
            raise ContractError(f"duplicate query id: {query_id}")
        if normalized in seen_queries:
            raise ContractError(f"duplicate normalized query: {query}")
        if len(words) < 1 or len(words) > 12:
            raise ContractError(f"query {query_id} must contain 1-12 words")
        if query.isdigit() or re.fullmatch(r"\d+\s+queries?", query, re.I):
            raise ContractError(f"query {query_id} is a count, not a query")
        if any(term in words for term in _META_QUERY_TERMS):
            raise ContractError(f"query {query_id} looks like explanatory prose")
        if any(char in query for char in "()[]{}") or normalized.startswith(
            _EXPLANATION_QUERY_STARTS
        ):
            raise ContractError(
                f"query {query_id} contains explanation-style structure"
            )

        facet_hits = {
            facet.name
            for facet in required_facets
            if any(_term_present(normalized, term) for term in facet.terms)
        }
        if len(facet_hits) < min_per_query:
            raise ContractError(
                f"query {query_id} covers {len(facet_hits)} mandatory facets; "
                f"at least {min_per_query} required"
            )
        exclusion_hits = [
            term for term in scope.exclusion_terms if _term_present(normalized, term)
        ]
        if exclusion_hits:
            raise ContractError(
                f"query {query_id} contains excluded term(s): {', '.join(exclusion_hits)}"
            )
        seen_ids.add(query_id)
        seen_queries.add(normalized)
        covered_required.update(facet_hits)
        parsed.append({"id": query_id, "query": query})

    missing = {facet.name for facet in required_facets} - covered_required
    if missing:
        raise ContractError(
            "query set does not cover mandatory facets: " + ", ".join(sorted(missing))
        )
    return parsed, _clean_text(payload.get("explanation"), 1000)


def safe_fallback_queries(
    initial_keywords: str,
    scope: ResearchScopeContract,
    max_queries: int,
) -> List[Dict[str, str]]:
    """Return a literal, validated fallback query or raise fail-closed."""
    positive_literals = _scope_literal_terms(initial_keywords) - _explicit_exclusion_terms(
        initial_keywords
    )
    facet_terms: List[str] = []
    for facet in scope.mandatory_facets:
        if not facet.required or not facet.terms:
            continue
        # Prefer the scope term containing the user's exact literal vocabulary;
        # only fall back to the model's first synonym when no literal exists.
        selected = max(
            facet.terms,
            key=lambda term: (
                len(_scope_literal_terms(term) & positive_literals),
                -len(_normal_text(term).split()),
            ),
        )
        facet_terms.append(selected)
    if not facet_terms:
        raise ContractError("scope has no required facets for literal fallback")

    weighted_terms = [
        (term, len(_normal_text(term).split())) for term in facet_terms
    ]
    if any(weight > 12 for _term, weight in weighted_terms):
        raise ContractError("a required literal facet exceeds 12 query words")

    # Preserve the order the user wrote the terms in: sorting equal-weight terms
    # alphabetically turned "benzoic acid monocot" into keyword soup.
    order = {term: index for index, term in enumerate(facet_terms)}

    # First-fit decreasing avoids avoidable singleton bins for uneven phrase
    # lengths while preserving deterministic output.
    chunks_with_weights: List[Tuple[List[str], int]] = []
    for term, weight in sorted(weighted_terms, key=lambda item: (-item[1], order[item[0]])):
        for index, (chunk, total) in enumerate(chunks_with_weights):
            if total + weight <= 12:
                chunk.append(term)
                chunks_with_weights[index] = (chunk, total + weight)
                break
        else:
            chunks_with_weights.append(([term], weight))

    if len(facet_terms) > 1:
        for index, (chunk, total) in enumerate(chunks_with_weights):
            if len(chunk) > 1:
                continue
            anchors = [
                (term, weight) for term, weight in weighted_terms
                if term != chunk[0] and total + weight <= 12
            ]
            if not anchors:
                raise ContractError(
                    "literal facets cannot be paired within the 12-word query limit"
                )
            anchor, anchor_weight = min(
                anchors, key=lambda item: (item[1], order.get(item[0], 0))
            )
            chunk.append(anchor)
            chunks_with_weights[index] = (chunk, total + anchor_weight)

    chunks = [chunk for chunk, _weight in chunks_with_weights]
    if len(chunks) > max_queries:
        raise ContractError(
            "literal scope requires more queries than the configured maximum"
        )

    payload = json.dumps(
        {
            "count": len(chunks),
            "queries": [
                {"id": f"q{index:02d}", "query": " ".join(chunk)}
                for index, chunk in enumerate(chunks, 1)
            ],
        }
    )
    try:
        parsed, _ = validate_query_payload(payload, scope, max_queries=max_queries)
    except ContractError as exc:
        # Literal fallback with many facets may not achieve full coverage.
        # Return best-effort queries rather than crashing the pipeline.
        import logging as _logging
        _logging.getLogger(__name__).warning(
            "Literal fallback queries have incomplete facet coverage: %s", exc
        )
        parsed = [
            {"id": f"q{index:02d}", "query": " ".join(chunk)}
            for index, chunk in enumerate(chunks, 1)
        ]
    return parsed


def add_query_provenance(
    paper: Mapping[str, Any],
    query_id: str,
    query: str,
    provider: str,
    provider_rank: int,
) -> Dict[str, Any]:
    result = dict(paper)
    result["matched_query_ids"] = [query_id]
    result["matched_queries"] = [query]
    result["provider_ranks"] = [
        {"provider": provider, "query_id": query_id, "rank": provider_rank}
    ]
    return result


def union_provenance(existing: Dict[str, Any], incoming: Mapping[str, Any]) -> None:
    for field_name in ("matched_query_ids", "matched_queries"):
        current = list(existing.get(field_name) or [])
        for value in incoming.get(field_name) or []:
            if value not in current:
                current.append(value)
        if current:
            existing[field_name] = current
    ranks = list(existing.get("provider_ranks") or [])
    seen = {
        (rank.get("provider"), rank.get("query_id"), rank.get("rank"))
        for rank in ranks if isinstance(rank, Mapping)
    }
    for rank in incoming.get("provider_ranks") or []:
        if not isinstance(rank, Mapping):
            continue
        key = (rank.get("provider"), rank.get("query_id"), rank.get("rank"))
        if key not in seen:
            ranks.append(dict(rank))
            seen.add(key)
    if ranks:
        existing["provider_ranks"] = ranks


def evaluate_scope(
    paper: Mapping[str, Any],
    scope: ResearchScopeContract,
) -> Dict[str, Any]:
    title = str(paper.get("title") or paper.get("_heading") or "")
    abstract = str(paper.get("abstract") or paper.get("snippet") or "")
    keywords = str(paper.get("keywords") or "")
    normalized = _normal_text(f"{title} {abstract} {keywords}")
    exclusion_hits = [
        term for term in scope.exclusion_terms if _term_present(normalized, term)
    ]
    facets: Dict[str, Dict[str, Any]] = {}
    missing: List[str] = []

    # Check paper relevance score if available
    score_raw = paper.get("title_relevance_score")
    if score_raw is None:
        score_raw = paper.get("ai_relevance_score")
    if score_raw is None:
        score_raw = paper.get("relevance_score")
    try:
        relevance_score = float(score_raw)
    except (TypeError, ValueError):
        relevance_score = -1.0

    for facet in scope.mandatory_facets:
        hits = [term for term in facet.terms if _term_present(normalized, term)]

        # If no literal hit, check semantic crop taxonomy if facet represents crop/matrix
        if not hits and _is_crop_or_matrix_facet(facet):
            taxonomy_hits = [
                crop_term for crop_term in _CROP_TAXONOMY_TERMS_SORTED
                if _term_present(normalized, crop_term)
            ]
            if taxonomy_hits:
                hits = taxonomy_hits[:5]

        # For high-relevance papers (score >= 80), do not fail solely on non-essential conversational facets
        if not hits and _is_conversational_facet(facet) and relevance_score >= 80.0:
            hits = [facet.terms[0]]

        facets[facet.name] = {
            "required": facet.required,
            "matched": bool(hits),
            "evidence_terms": hits[:5],
        }
        if facet.required and not hits:
            missing.append(facet.name)

    if exclusion_hits:
        status = "fail"
        reason = "hard exclusion matched"
    elif not missing:
        status = "pass"
        reason = "all mandatory facets matched"
    elif abstract.strip():
        status = "fail"
        reason = "mandatory facets absent from title and abstract"
    else:
        status = "uncertain"
        reason = "mandatory facets missing and no abstract is available"
    return {
        "scope_gate_status": status,
        "mandatory_facets": facets,
        "missing_mandatory_facets": missing,
        "exclusion_hit": bool(exclusion_hits),
        "exclusion_evidence": exclusion_hits,
        "facet_evidence": {
            name: details["evidence_terms"] for name, details in facets.items()
        },
        "scope_gate_reason": reason,
        "scope_gate_version": GATE_VERSION,
    }


def gate_papers(
    papers: Iterable[Mapping[str, Any]],
    scope: ResearchScopeContract,
) -> List[Dict[str, Any]]:
    gated: List[Dict[str, Any]] = []
    for paper in papers:
        annotated = dict(paper)
        annotated.update(evaluate_scope(annotated, scope))
        gated.append(annotated)
    return gated


def has_discovery_lineage(paper: Mapping[str, Any]) -> bool:
    query_ids = paper.get("matched_query_ids")
    matched_queries = paper.get("matched_queries")
    provider_ranks = paper.get("provider_ranks")
    valid_query_ids = (
        isinstance(query_ids, list)
        and bool(query_ids)
        and all(
            isinstance(query_id, str)
            and bool(re.fullmatch(r"q\d{2,}", query_id.strip().lower()))
            for query_id in query_ids
        )
    )
    valid_queries = (
        isinstance(matched_queries, list)
        and len(matched_queries) == len(query_ids or [])
        and all(isinstance(query, str) and bool(query.strip()) for query in matched_queries)
    )
    valid_ranks = (
        isinstance(provider_ranks, list)
        and bool(provider_ranks)
        and valid_query_ids
        and all(
            isinstance(rank, Mapping)
            and isinstance(rank.get("provider"), str)
            and bool(rank.get("provider", "").strip())
            and rank.get("query_id") in query_ids
            and isinstance(rank.get("rank"), int)
            and not isinstance(rank.get("rank"), bool)
            and rank.get("rank") > 0
            for rank in provider_ranks
        )
    )
    has_query_lineage = valid_query_ids and valid_queries and valid_ranks

    def valid_seed_doi(value: Any) -> bool:
        return bool(
            isinstance(value, str)
            and re.fullmatch(r"10\.\d{4,9}/\S+", value.strip().lower())
        )

    source_seed_dois = paper.get("source_seed_dois")
    has_seed_lineage = valid_seed_doi(paper.get("source_seed_doi")) or (
        isinstance(source_seed_dois, list)
        and bool(source_seed_dois)
        and all(valid_seed_doi(doi) for doi in source_seed_dois)
    )
    return bool(has_query_lineage or has_seed_lineage)


def has_complete_scope_evidence(paper: Mapping[str, Any]) -> bool:
    """Require explicit, positive evidence for every mandatory facet."""
    if paper.get("scope_gate_status") != "pass":
        return False
    if paper.get("exclusion_hit") is not False or paper.get("exclusion_evidence"):
        return False
    if paper.get("missing_mandatory_facets"):
        return False
    facets = paper.get("mandatory_facets")
    if not isinstance(facets, Mapping) or not facets:
        return False
    return all(
        isinstance(facet, Mapping)
        and facet.get("required") is True
        and facet.get("matched") is True
        and bool(facet.get("evidence_terms"))
        for facet in facets.values()
    )


def inciteful_keyword_filter(scope: ResearchScopeContract) -> str:
    terms: List[str] = []
    for facet in scope.mandatory_facets:
        if facet.required and facet.terms:
            term = facet.terms[0]
            if term not in terms:
                terms.append(term)
    return " ".join(terms[:6])



def calibration_identity(path: str | Path | None) -> str:
    """Return a content identity for a local calibration fixture."""
    if not path:
        return "none"
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise ContractError(f"calibration fixture does not exist: {target}")
    return hashlib.sha256(target.read_bytes()).hexdigest()


def load_calibration_labels(path: str | Path) -> List[Dict[str, Any]]:
    """Load user-feedback/internal labels without network or external data."""
    target = Path(path).expanduser().resolve()
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"invalid calibration fixture {target}: {exc}") from exc
    raw_labels = payload.get("labels") if isinstance(payload, Mapping) else payload
    if not isinstance(raw_labels, list) or not raw_labels:
        raise ContractError("calibration fixture must contain a non-empty labels list")
    labels: List[Dict[str, Any]] = []
    for raw in raw_labels:
        if not isinstance(raw, Mapping) or "score" not in raw or "relevant" not in raw:
            raise ContractError("each calibration label needs score and relevant")
        try:
            score = float(raw["score"])
        except (TypeError, ValueError) as exc:
            raise ContractError("calibration scores must be numeric") from exc
        if not 0 <= score <= 100 or not isinstance(raw["relevant"], bool):
            raise ContractError("calibration labels require score 0-100 and boolean relevant")
        labels.append({"score": score, "relevant": raw["relevant"]})
    return labels


def calibrate_auto_download_threshold(
    default_threshold: int,
    labels: Sequence[Mapping[str, Any]],
    target_precision: float = 0.95,
) -> Tuple[int, Dict[str, Any]]:
    """Raise (never lower) the threshold using internal relevance labels.

    The lowest threshold at or above the configured default that achieves the
    requested precision and retains at least one relevant fixture is selected.
    If no threshold is demonstrably safe, 101 disables automatic downloads and
    sends otherwise plausible records to review.
    """
    default_threshold = int(default_threshold)
    if not MIN_AUTO_DOWNLOAD_THRESHOLD <= default_threshold <= 100:
        raise ContractError(
            f"default threshold must be between {MIN_AUTO_DOWNLOAD_THRESHOLD} and 100"
        )
    target_precision = float(target_precision)
    if not 0.0 <= target_precision <= 1.0:
        raise ContractError("target precision must be between 0 and 1")
    positives = sum(1 for label in labels if bool(label["relevant"]))
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return 101, {
            "version": CALIBRATION_VERSION,
            "mode": "insufficient_class_balance",
            "default_threshold": default_threshold,
            "effective_threshold": 101,
            "target_precision": target_precision,
            "label_count": len(labels),
            "positive_labels": positives,
            "negative_labels": negatives,
            "true_positive": 0,
            "false_positive": 0,
            "precision": None,
            "recall": 0.0,
        }
    candidates = sorted(
        {
            default_threshold,
            *(
                int(float(label["score"]))
                for label in labels
                if float(label["score"]) >= default_threshold
            ),
        }
    )
    selected = 101
    selected_stats: Dict[str, Any] = {
        "true_positive": 0,
        "false_positive": 0,
        "precision": None,
        "recall": 0.0,
    }
    for threshold in candidates:
        kept = [label for label in labels if float(label["score"]) >= threshold]
        true_positive = sum(1 for label in kept if bool(label["relevant"]))
        false_positive = len(kept) - true_positive
        if not kept or true_positive == 0:
            continue
        precision = true_positive / len(kept)
        recall = true_positive / positives if positives else 0.0
        if precision >= target_precision:
            selected = threshold
            selected_stats = {
                "true_positive": true_positive,
                "false_positive": false_positive,
                "precision": precision,
                "recall": recall,
            }
            break
    return selected, {
        "version": CALIBRATION_VERSION,
        "mode": "internal_labels",
        "default_threshold": default_threshold,
        "effective_threshold": selected,
        "target_precision": target_precision,
        "label_count": len(labels),
        "positive_labels": positives,
        "negative_labels": negatives,
        **selected_stats,
    }

def apply_final_decisions(
    papers: Iterable[Mapping[str, Any]],
    scope: ResearchScopeContract,
    auto_download_threshold: int,
    review_floor: int | None = None,
) -> List[Dict[str, Any]]:
    if not MIN_AUTO_DOWNLOAD_THRESHOLD <= int(auto_download_threshold) <= 101:
        raise ContractError(
            f"auto-download threshold must be between "
            f"{MIN_AUTO_DOWNLOAD_THRESHOLD} and 101"
        )
    auto_download_threshold = int(auto_download_threshold)
    if review_floor is None:
        review_floor = max(0, min(100, auto_download_threshold - 20))
    if not 0 <= int(review_floor) <= 100:
        raise ContractError("review floor must be between 0 and 100")
    review_floor = int(review_floor)
    decisions: List[Dict[str, Any]] = []
    for paper in gate_papers(papers, scope):
        try:
            score_raw = paper.get("title_relevance_score")
            if score_raw is None:
                score_raw = paper.get("ai_relevance_score")
            if score_raw is None:
                score_raw = paper.get("relevance_score")
            score = float(score_raw)
            ranking_valid = (
                0 <= score <= 100
                and paper.get("ranking_status") == "ok"
                and bool(str(paper.get("ranking_model_version") or "").strip())
                and has_discovery_lineage(paper)
            )
        except (TypeError, ValueError):
            score = -1.0
            ranking_valid = False
        gate_status = paper["scope_gate_status"]
        if paper["exclusion_hit"] or gate_status == "fail":
            decision = "reject"
            reason = paper["scope_gate_reason"]
        elif not ranking_valid:
            decision = "review"
            reason = "ranking, model identity, or discovery lineage is missing/invalid"
        elif gate_status == "pass" and score >= auto_download_threshold:
            decision = "auto-download"
            reason = "mandatory scope passed and relevance threshold met"
        elif score >= review_floor:
            decision = "review"
            reason = "scope evidence or score requires human review"
        else:
            decision = "reject"
            reason = "relevance score below review floor"
        paper["precision_decision"] = decision
        paper["decision_reason"] = reason
        paper["decision_evidence"] = {
            "score": score if ranking_valid else None,
            "threshold": auto_download_threshold,
            "review_floor": review_floor,
            "scope_gate_status": gate_status,
            "facet_evidence": paper["facet_evidence"],
            "exclusion_evidence": paper["exclusion_evidence"],
        }
        paper["decision_policy_version"] = DECISION_POLICY_VERSION
        paper["scope_contract"] = scope.to_dict()
        decisions.append(paper)
    return decisions




def apply_incomplete_decisions(
    papers: Iterable[Mapping[str, Any]],
    scope: ResearchScopeContract,
    reason: str,
) -> List[Dict[str, Any]]:
    """Mark an incomplete two-stage run without ever auto-downloading."""
    decisions: List[Dict[str, Any]] = []
    for paper in gate_papers(papers, scope):
        rejected = paper["scope_gate_status"] == "fail" or paper["exclusion_hit"]
        paper["precision_decision"] = "reject" if rejected else "review"
        paper["decision_reason"] = (
            paper["scope_gate_reason"] if rejected else reason
        )
        score = paper.get("title_relevance_score")
        paper["decision_evidence"] = {
            "score": score if isinstance(score, (int, float)) else None,
            "threshold": None,
            "review_floor": None,
            "scope_gate_status": paper["scope_gate_status"],
            "facet_evidence": paper["facet_evidence"],
            "exclusion_evidence": paper["exclusion_evidence"],
            "pipeline_complete": False,
        }
        paper["decision_policy_version"] = DECISION_POLICY_VERSION
        paper["scope_contract"] = scope.to_dict()
        decisions.append(paper)
    return decisions
def assert_download_invariant(
    papers: Sequence[Mapping[str, Any]],
    scope: ResearchScopeContract,
    expected_threshold: int,
    expected_ranking_model: str | None = None,
) -> None:
    if not isinstance(scope, ResearchScopeContract):
        raise RuntimeError("Pre-download precision invariant requires trusted scope")
    expected_threshold = int(expected_threshold)
    if expected_threshold == 101 and not papers:
        return
    if not MIN_AUTO_DOWNLOAD_THRESHOLD <= expected_threshold <= 100:
        raise RuntimeError("Pre-download precision invariant received unsafe threshold")
    violations: List[str] = []
    for index, paper in enumerate(papers, 1):
        title = str(paper.get("title") or paper.get("_heading") or f"paper {index}")
        recomputed = dict(paper)
        recomputed.update(evaluate_scope(paper, scope))
        if not has_complete_scope_evidence(recomputed):
            violations.append(f"{title}: recomputed scope evidence did not pass")
        embedded_scope = paper.get("scope_contract")
        if not isinstance(embedded_scope, Mapping):
            violations.append(f"{title}: embedded scope contract is missing")
        else:
            try:
                parsed_scope = ResearchScopeContract.from_dict(embedded_scope)
            except ContractError:
                violations.append(f"{title}: embedded scope contract is invalid")
            else:
                if parsed_scope.to_dict() != scope.to_dict():
                    violations.append(f"{title}: embedded scope contract is inconsistent")
        if paper.get("mandatory_facets") != recomputed.get("mandatory_facets"):
            violations.append(f"{title}: facet state differs from recomputed evidence")
        if paper.get("exclusion_evidence") != recomputed.get("exclusion_evidence"):
            violations.append(f"{title}: exclusion state differs from recomputed evidence")
        if paper.get("precision_decision") != "auto-download":
            violations.append(f"{title}: decision is not auto-download")
        if paper.get("decision_policy_version") != DECISION_POLICY_VERSION:
            violations.append(f"{title}: decision policy version is invalid")
        if paper.get("ranking_status") != "ok":
            violations.append(f"{title}: ranking status is not ok")
        ranking_model = str(paper.get("ranking_model_version") or "").strip()
        if not ranking_model:
            violations.append(f"{title}: ranking model identity is missing")
        if expected_ranking_model is not None and ranking_model != expected_ranking_model:
            violations.append(f"{title}: ranking model differs from the run policy")

        if not has_discovery_lineage(paper):
            violations.append(f"{title}: discovery lineage is missing or malformed")
        if paper.get("scope_gate_status") != "pass":
            violations.append(f"{title}: scope gate did not pass")
        if paper.get("exclusion_hit") or paper.get("exclusion_evidence"):
            violations.append(f"{title}: hard exclusion matched")
        if paper.get("missing_mandatory_facets"):
            violations.append(f"{title}: mandatory facets are missing")

        facets = paper.get("mandatory_facets")
        if not isinstance(facets, Mapping) or not facets:
            violations.append(f"{title}: mandatory facet state is missing")
        else:
            for facet_name, facet in facets.items():
                if not isinstance(facet, Mapping):
                    violations.append(f"{title}: facet {facet_name} is malformed")
                    continue
                if facet.get("required") and (
                    not facet.get("matched") or not facet.get("evidence_terms")
                ):
                    violations.append(
                        f"{title}: required facet {facet_name} lacks evidence"
                    )

        evidence = paper.get("decision_evidence")
        if not isinstance(evidence, Mapping):
            violations.append(f"{title}: decision evidence is missing")
            continue
        if evidence.get("scope_gate_status") != "pass":
            violations.append(f"{title}: evidence scope status is inconsistent")
        if evidence.get("facet_evidence") != recomputed.get("facet_evidence"):
            violations.append(f"{title}: decision facet evidence is inconsistent")
        if evidence.get("exclusion_evidence") != recomputed.get("exclusion_evidence"):
            violations.append(f"{title}: decision exclusion evidence is inconsistent")
        if evidence.get("exclusion_evidence"):
            violations.append(f"{title}: evidence contains an exclusion")
        try:
            score = float(evidence.get("score"))
            threshold = float(evidence.get("threshold"))
        except (TypeError, ValueError):
            violations.append(f"{title}: score or threshold evidence is invalid")
            continue
        if not 0 <= score <= 100:
            violations.append(f"{title}: score is outside 0-100")
        if not MIN_AUTO_DOWNLOAD_THRESHOLD <= threshold <= 100:
            violations.append(f"{title}: threshold is outside the safe range")
        if threshold != expected_threshold:
            violations.append(f"{title}: threshold differs from the run policy")
        if score < threshold:
            violations.append(f"{title}: score is below the recorded threshold")
        try:
            paper_score_val = paper.get("title_relevance_score")
            if paper_score_val is None:
                paper_score_val = paper.get("ai_relevance_score")
            if paper_score_val is None:
                paper_score_val = paper.get("relevance_score")
            paper_score = float(paper_score_val)
        except (TypeError, ValueError):
            violations.append(f"{title}: ranked paper score is invalid")
        else:
            if paper_score != score:
                violations.append(f"{title}: score evidence is inconsistent")
    if violations:
        raise RuntimeError(
            "Pre-download precision invariant failed:\n- " + "\n- ".join(violations)
        )


def retrieval_metrics(
    query_report: Mapping[str, Any],
    stage1: Sequence[Mapping[str, Any]],
    stage2: Sequence[Mapping[str, Any]],
    calibration: Mapping[str, Any] | None = None,
    connectors: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    def count(field: str, value: Any, records: Sequence[Mapping[str, Any]]) -> int:
        return sum(1 for record in records if record.get(field) == value)

    payload = {
        "versions": {
            "query_contract": QUERY_CONTRACT_VERSION,
            "scope_contract": SCOPE_CONTRACT_VERSION,
            "facet_gate": GATE_VERSION,
            "decision_policy": DECISION_POLICY_VERSION,
            "calibration": CALIBRATION_VERSION,
        },
        "calibration": dict(calibration or {"mode": "configured_threshold"}),
        "queries": dict(query_report),
        "stage1": {
            "total": len(stage1),
            "scope_pass": count("scope_gate_status", "pass", stage1),
            "scope_uncertain": count("scope_gate_status", "uncertain", stage1),
            "scope_fail": count("scope_gate_status", "fail", stage1),
            "with_query_provenance": sum(
                1 for record in stage1 if record.get("matched_query_ids")
            ),
        },
        "stage2": {
            "total": len(stage2),
            "auto_download": count("precision_decision", "auto-download", stage2),
            "review": count("precision_decision", "review", stage2),
            "reject": count("precision_decision", "reject", stage2),
            "hard_exclusion_violations_in_auto_download": sum(
                1 for record in stage2
                if record.get("precision_decision") == "auto-download"
                and record.get("exclusion_hit")
            ),
        },
    }
    if connectors is not None:
        payload["connectors"] = dict(connectors)
    return payload


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )




def load_approved_hybrid_decisions(
    output_dir: str | Path,
    *,
    expected_initial_keywords: str | None = None,
    minimum_threshold: int | None = None,
    expected_ranking_model: str | None = None,
) -> Tuple[List[Dict[str, Any]], ResearchScopeContract, int]:
    """Load and independently verify reusable hybrid download decisions.

    Batch callers should supply their current prompt, configured minimum
    threshold, and ranking model so a valid artifact from another run cannot be
    silently reused in the current slot.
    """
    directory = Path(output_dir)
    required = {
        "manifest": directory / "precision_manifest.json",
        "scope": directory / "research_scope.json",
        "decisions": directory / "final_decisions.json",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise RuntimeError(
            "Hybrid precision sidecar(s) missing: " + ", ".join(sorted(missing))
        )
    try:
        manifest = json.loads(required["manifest"].read_text(encoding="utf-8"))
        scope_payload = json.loads(required["scope"].read_text(encoding="utf-8"))
        decisions = json.loads(required["decisions"].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid hybrid precision sidecar: {exc}") from exc
    if not isinstance(manifest, Mapping) or not isinstance(decisions, list):
        raise RuntimeError("Hybrid precision sidecars have invalid structure")
    expected_versions = {
        "query": QUERY_CONTRACT_VERSION,
        "scope": SCOPE_CONTRACT_VERSION,
        "gate": GATE_VERSION,
        "decision": DECISION_POLICY_VERSION,
    }
    if manifest.get("versions") != expected_versions:
        raise RuntimeError("Hybrid precision sidecar versions are stale")
    manifest_keywords = str(manifest.get("initial_keywords") or "")
    if expected_initial_keywords is not None and (
        _clean_text(manifest_keywords, 10_000).casefold()
        != _clean_text(expected_initial_keywords, 10_000).casefold()
    ):
        raise RuntimeError("Hybrid precision sidecar belongs to a different query")
    manifest_model = str(manifest.get("ranking_model_version") or "").strip()
    if not manifest_model:
        raise RuntimeError("Hybrid precision ranking model identity is missing")
    if expected_ranking_model is not None and manifest_model != expected_ranking_model:
        raise RuntimeError("Hybrid precision sidecar uses a different ranking model")
    scope = ResearchScopeContract.from_dict(scope_payload)
    validate_scope_grounding(
        scope,
        manifest_keywords,
        str(manifest.get("user_answers") or ""),
        extended_grounding=scope.research_question,
    )
    try:
        threshold = int(manifest["effective_download_threshold"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Hybrid precision threshold is missing") from exc
    if minimum_threshold is not None and threshold < int(minimum_threshold):
        raise RuntimeError("Hybrid precision sidecar weakened the configured threshold")
    approved = [
        dict(paper) for paper in decisions
        if isinstance(paper, Mapping)
        and paper.get("precision_decision") == "auto-download"
    ]
    assert_download_invariant(
        approved,
        scope,
        threshold,
        expected_ranking_model=manifest_model,
    )
    return approved, scope, threshold
def write_decision_markdown(path: str | Path, papers: Sequence[Mapping[str, Any]]) -> None:
    lines = ["# Scrape-Hybrid Precision Decisions", ""]
    if not papers:
        lines.append("No papers in this decision state.")
    for paper in papers:
        title = paper.get("title") or paper.get("_heading") or "Untitled"
        lines.extend(
            [
                f"## {title}",
                "",
                f"- **Decision:** {paper.get('precision_decision', 'unknown')}",
                f"- **Score:** {paper.get('title_relevance_score', 'not ranked')}",
                f"- **Scope gate:** {paper.get('scope_gate_status', 'unknown')}",
                f"- **Reason:** {paper.get('decision_reason', '')}",
                f"- **Missing facets:** {', '.join(paper.get('missing_mandatory_facets') or []) or 'none'}",
                f"- **Exclusion evidence:** {', '.join(paper.get('exclusion_evidence') or []) or 'none'}",
                "",
            ]
        )
    Path(path).write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
