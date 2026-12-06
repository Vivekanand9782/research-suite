"""Document input shared by citation and overlap checks."""
import os
import re
import subprocess
import tempfile
from pathlib import Path


def ensure_markdown_doc(path: Path) -> Path:
    if path.suffix.lower() != ".docx":
        return path
    try:
        result = subprocess.run(
            ["pandoc", "-f", "docx", "-t", "gfm", "--wrap=none", str(path.resolve())],
            check=True, capture_output=True, encoding="utf-8",
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"Cannot check {path.name}: a successful Pandoc conversion is required.") from exc
    # Pandoc escapes the literal brackets used by the citation protocol.
    text = result.stdout.replace(r"\[", "[").replace(r"\]", "]")
    target = path.with_suffix(".extracted.md")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(text.encode("utf-8"))
            out.flush()
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
    return target


def find_manifest(markdown: Path) -> Path | None:
    stem = markdown.stem.removesuffix(".extracted")
    clean = re.sub(r"(_FINAL|_audited_cycle\d+|_cycle\d+|_extracted)+$", "", stem)
    for directory in (markdown.parent, markdown.parent.parent):
        for name in (f"{stem}.citations.json", f"{clean}.citations.json", "rebuilt_citations.json", "citations.json"):
            if (directory / name).is_file():
                return directory / name
    return None
