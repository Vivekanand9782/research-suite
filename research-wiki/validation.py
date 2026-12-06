"""Output validation for structured summaries.

The 12-section contract is sourced from `prompts.py` so this module and
`genai_client.validate_structured_summary` can never disagree (Task 1 of
the ingestion-prompt overhaul plan).

Public surface:

* `REQUIRED_HEADERS` — list[str] of the 12 ordered section headings.
* `ValidationResult` — dataclass returned by `SummaryValidator.validate`.
* `SummaryValidator` — `.validate(text)`.
"""
import re
from typing import List
from dataclasses import dataclass

from prompts import required_headers as _required_headers
from molecular_roles import find_role_contradictions


# REQUIRED_HEADERS is now sourced from prompts.REQUIRED_SECTIONS so there is
# exactly one place the 12-heading contract lives. Kept as a module-level
# list[str] for backwards compatibility — historical callers iterate over it
# directly.
REQUIRED_HEADERS: List[str] = _required_headers()


@dataclass
class ValidationResult:
    valid: bool
    missing_sections: List[str]
    errors: List[str]
    warnings: List[str]
    score: float  # 0-100


class SummaryValidator:
    """Validates structured summaries."""

    def __init__(self):
        self.min_section_length = 20  # chars

    def validate(self, summary: str) -> ValidationResult:
        missing = []
        errors = []
        warnings = []
        found_headers = []

        # Determine paper type from frontmatter or heading structure
        paper_type = "primary_research"
        fm_match = re.search(r"^---\n(.*?)\n---", summary, re.DOTALL)
        if fm_match:
            fm_text = fm_match.group(1)
            pt_match = re.search(r"^paper_type:\s*(\w+)", fm_text, re.MULTILINE)
            if pt_match:
                paper_type = pt_match.group(1)
            elif "Reviewed Literature & Inclusion Criteria" in summary:
                paper_type = "review"
            elif "Correction Summary" in summary and "Original Citation" in summary:
                paper_type = "correction_notice"
        elif "Reviewed Literature & Inclusion Criteria" in summary:
            paper_type = "review"
        elif "Correction Summary" in summary and "Original Citation" in summary:
            paper_type = "correction_notice"

        import prompts
        required_headers_list = prompts.headers_for(paper_type)

        # Check each required header
        for header in required_headers_list:
            pattern = rf"(?i)^##\s*{re.escape(header)}\s*$"
            if re.search(pattern, summary, re.MULTILINE):
                found_headers.append(header)
                # Check if section has content
                match = re.search(pattern + r"\n+(.+?)(?=\n##|\Z)", summary, re.DOTALL | re.MULTILINE)
                if match:
                    content = match.group(1).strip()
                    if len(content) < self.min_section_length:
                        warnings.append(f"Section '{header}' has minimal content")
                else:
                    warnings.append(f"Section '{header}' may be empty")
            else:
                missing.append(header)

        # Check YAML frontmatter
        if not re.search(r'^---\n', summary, re.MULTILINE):
            errors.append("Missing YAML frontmatter")

        # Check wikilinks
        wikilinks = re.findall(r'\[\[(.*?)\]\]', summary)
        if len(wikilinks) < 3:
            warnings.append(f"Very few wikilinks ({len(wikilinks)}) - entities may not be linked")

        # Flag high-confidence ontology contradictions without invalidating
        # historical summaries that predate structured molecular-role fields.
        warnings.extend(find_role_contradictions(summary))

        # Calculate score
        score = 100
        score -= len(missing) * 10
        score -= len(errors) * 15
        score -= len(warnings) * 3
        score = max(0, score)

        valid = len(missing) == 0 and len(errors) == 0

        return ValidationResult(
            valid=valid,
            missing_sections=missing,
            errors=errors,
            warnings=warnings,
            score=score
        )
