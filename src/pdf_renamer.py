import os
import sys
import argparse
import pymupdf
import json
import re
import unicodedata
import threading
from concurrent.futures import ThreadPoolExecutor

# Thread-safe printing setup to prevent interleaved lines in parallel mode
_original_print = print
print_lock = threading.Lock()

def safe_print(*args, **kwargs):
    with print_lock:
        _original_print(*args, **kwargs)

print = safe_print

# Local metadata resolution (no GenAI)
if __package__:
    from .paper_metadata import extract_doi_from_pdf, resolve_metadata
else:
    from paper_metadata import extract_doi_from_pdf, resolve_metadata

CONVENTION_REGEX = re.compile(r'^[a-z0-9]+_(unknown|[0-9]{4})_[a-z0-9]+(_[a-z0-9]+){0,2}$')

def extract_first_two_pages(pdf_path):
    try:
        with pymupdf.open(pdf_path) as doc:
            text = ""
            for i in range(min(2, len(doc))):
                text += doc[i].get_text()
            return text
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
        return None

def normalize_string(s):
    # Convert unicode characters to ASCII equivalents if possible (e.g. López -> Lopez)
    s = unicodedata.normalize('NFKD', str(s))
    s = s.encode('ascii', 'ignore').decode('ascii')
    
    s = s.strip()
    # Strip special characters but keep spaces and underscores
    s = re.sub(r'[^a-zA-Z0-9\s_]', '', s)
    # Replace spaces with underscores
    s = re.sub(r'\s+', '_', s)
    # Collapse multiple underscores into one
    s = re.sub(r'_+', '_', s)
    return s.strip('_')

def make_deterministic_slug(title, max_words=3):
    STOP_WORDS = {
        "a", "an", "the", "and", "or", "but", "of", "for", "in", "on", "at", "by", 
        "to", "with", "from", "is", "was", "were", "are", "it", "its", "that", "this", 
        "these", "those", "as", "into", "through", "about", "using", "under", "over", 
        "above", "below", "between", "among", "against", "their", "our", "your",
        "my", "some", "any", "no", "not", "been", "be", "has", "have", "had", "do", "does",
        "did"
    }
    # Convert to lowercase and strip
    cleaned = str(title).lower().strip()
    # Strip basic HTML tags
    cleaned = re.sub(r'<[^>]*>', '', cleaned)
    # Keep lowercase alphanumeric characters, spaces, hyphens and underscores
    cleaned = re.sub(r'[^a-z0-9\s_-]', '', cleaned)
    # Replace hyphens and underscores with spaces to tokenize cleanly
    cleaned = re.sub(r'[-_]', ' ', cleaned)
    
    # Split into words
    words = cleaned.split()
    # Filter out stop words and keep purely alphanumeric words
    filtered = [w for w in words if w not in STOP_WORDS and w.isalnum()]
    
    # Take first max_words
    slug_words = filtered[:max_words]
    
    # If no words left, fallback to first few valid words
    if not slug_words and words:
        slug_words = [w for w in words if w.isalnum()][:max_words]
        
    return "_".join(slug_words)

def _extract_year_from_text(text: str) -> str | None:
    """Pull a 4-digit year from text as fallback."""
    m = re.search(r"\b((?:19|20)\d{2})\b", text)
    return m.group(1) if m else None


def get_metadata_offline(pdf_path: str) -> dict:
    """Resolve metadata via DOI lookup, falling back to first-page heuristics.

    Returns dict with keys ``lastname``, ``year``, ``title`` compatible with
    ``create_filename()``.
    """
    # 1. Try DOI-based resolution
    doi = extract_doi_from_pdf(pdf_path)
    if doi:
        meta = resolve_metadata(doi)
        if meta and meta.get("authors") and meta.get("year") and meta.get("title"):
            return {
                "lastname": (meta["authors"][0].split(",")[0]
                             if meta["authors"] else "Unknown"),
                "year": meta["year"],
                "title": meta["title"],
            }

    # 2. Fallback: scan first pages for a year
    text = extract_first_two_pages(pdf_path)
    year = _extract_year_from_text(text) if text else None
    print(f"  [!] No resolvable DOI found for {os.path.basename(pdf_path)}; using fallback year={year or 'unknown'}")
    return {
        "lastname": "Unknown",
        "year": year or "Unknown",
        "title": "Unknown",
    }

def create_filename(lastname, year, title):
    # Normalize author and year
    lastname = normalize_string(lastname).lower()
    year_str = normalize_string(str(year))
    if not year_str or year_str.lower() in ("none", "unknown", "unknownyear"):
        year_str = "unknown"
    else:
        year_str = year_str.lower()
        
    # Generate slug and reduce max_words dynamically to satisfy the 50-character limit
    base_name = ""
    for max_words in (3, 2, 1):
        slug = make_deterministic_slug(title, max_words=max_words)
        base_name = f"{lastname}_{year_str}_{slug}"
        if len(base_name) <= 50:
            break
            
    # Hard character limit as a last resort fallback
    if len(base_name) > 50:
        base_name = base_name[:50]
        
    base_name = base_name.rstrip('_')
    return base_name

# A lock to serialize filesystem modifications and prevent race conditions when renaming/deduplicating
file_lock = threading.Lock()

def _slug_overlap(slug_tokens: set, title_tokens: set) -> float:
    """Fraction of slug tokens that also appear in the resolved title."""
    if not slug_tokens or not title_tokens:
        return 0.0
    return len(slug_tokens & title_tokens) / len(slug_tokens)


def _title_tokens(title: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", (title or "").lower()) if len(t) >= 4}


def _slug_tokens(basename: str) -> set:
    """Content tokens encoded in an Author_Year_Title slug."""
    parts = re.sub(r"_[0-9a-f]{8,10}$", "", basename).split("_")
    if len(parts) < 3:
        return set()
    return {t for t in _title_tokens("_".join(parts[2:])) if not t.isdigit()}


def verify_name_matches_content(pdf_path: str, basename: str) -> bool:
    """Check that an existing filename still describes the PDF it points at.

    A PDF whose name already follows the convention is normally left alone.
    That is unsafe: a file can arrive already named for the wrong paper (a
    mis-fetched PDF saved under a requested citation's name), and skipping it
    preserves the wrong label forever. This resolves the PDF's own DOI and
    compares the canonical title with the title encoded in the filename.

    Returns True when the name is verified, unverifiable (no DOI), or clearly
    correct. Only a confirmed contradiction returns False.
    """
    doi = extract_doi_from_pdf(pdf_path)
    if not doi:
        return True  # nothing authoritative to compare against
    meta = resolve_metadata(doi)
    if not meta or not meta.get("title"):
        return True
    slug_tokens = _slug_tokens(basename)
    title_tokens = _title_tokens(meta["title"])
    if not slug_tokens or not title_tokens:
        return True
    return _slug_overlap(slug_tokens, title_tokens) >= 0.34


def deduplicate_and_rename(targets, dry_run=False, workers=4):
    def process_single_pdf(pdf_path):
        if not os.path.exists(pdf_path) or not pdf_path.lower().endswith('.pdf'):
            return
            
        # Check if the file already conforms to the naming convention
        basename = os.path.splitext(os.path.basename(pdf_path))[0]
        if CONVENTION_REGEX.match(basename):
            # Already named correctly by convention, but the name may still be
            # wrong: verify it against the PDF's own DOI before accepting it.
            if not verify_name_matches_content(pdf_path, basename):
                print(f"  [!] Name/content mismatch for {os.path.basename(pdf_path)}; renaming from PDF metadata")
                metadata = get_metadata_offline(pdf_path)
            else:
                return
        else:
            print(f"  [*] Auto-renaming {pdf_path}")
            metadata = get_metadata_offline(pdf_path)
        
        new_basename = create_filename(metadata.get('lastname', 'Unknown'), metadata.get('year', 'Unknown'), metadata.get('title', 'Unknown'))
        new_filename = new_basename + ".pdf"
        
        dir_name = os.path.dirname(pdf_path)
        new_path = os.path.join(dir_name, new_filename)
        
        with file_lock:
            if not os.path.exists(pdf_path):
                return

            if new_path != pdf_path and os.path.exists(new_path):
                size_current = os.path.getsize(pdf_path)
                size_existing = os.path.getsize(new_path)
                
                print(f"  [!] Duplicate found for: {new_filename}")
                if size_current > size_existing:
                    if not dry_run:
                        try:
                            os.remove(new_path)
                            os.rename(pdf_path, new_path)
                            print(f"      Renamed & replaced smaller file -> {new_filename}")
                        except Exception as e:
                            print(f"      Error during file operations: {e}")
                else:
                    if not dry_run:
                        try:
                            os.remove(pdf_path)
                            print(f"      Deleted duplicate -> {pdf_path}")
                        except Exception as e:
                            print(f"      Error during deletion: {e}")
            elif new_path != pdf_path:
                print(f"  [+] Renamed {os.path.basename(pdf_path)} -> {new_filename}")
                if not dry_run:
                    try:
                        os.rename(pdf_path, new_path)
                    except Exception as e:
                        print(f"      Error renaming file: {e}")

    if workers > 1 and len(targets) > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(process_single_pdf, targets))
    else:
        for pdf_path in targets:
            process_single_pdf(pdf_path)


def main():
    parser = argparse.ArgumentParser(description="Rename and deduplicate PDFs based on metadata.")
    parser.add_argument("target", help="Path to a PDF file or a directory containing PDFs.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would happen without making changes.")
    parser.add_argument("--workers", type=int, default=4, help="Number of concurrent workers.")

    args = parser.parse_args()
    target_path = os.path.abspath(args.target)

    targets = []
    if os.path.isfile(target_path):
        targets.append(target_path)
    elif os.path.isdir(target_path):
        for root, dirs, files in os.walk(target_path):
            for f in files:
                if f.lower().endswith('.pdf'):
                    targets.append(os.path.join(root, f))
    else:
        print(f"Error: Target {target_path} does not exist.")
        sys.exit(1)

    print(f"Found {len(targets)} PDF(s) to process in {target_path}...")
    deduplicate_and_rename(targets, dry_run=args.dry_run, workers=args.workers)


if __name__ == "__main__":
    main()
