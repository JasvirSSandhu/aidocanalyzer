"""
document_parser.py — Turns an uploaded contract (PDF / DOCX / TXT) into a list of clauses.

Pipeline position: the very first step. The Ingestion Agent calls
    load_document()       file → clean text
    split_into_clauses()  clean text → [Clause, Clause, ...]

Chunking strategy (viva point): we do *semantic, structure-aware* chunking. Instead of
cutting the text every N characters (which would split a clause in half), we detect the
contract's own clause headings ("3. FEES AND PAYMENT", "Section 3: Fees", "ARTICLE III")
and keep each clause together as one chunk. A clause is the natural unit of meaning in a
contract, so it is also the right unit for embeddings and comparison.
"""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path
from typing import TypedDict

import config

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt")


class Clause(TypedDict):
    """One clause of a contract. `clause_id` is unique across both documents (e.g. 'A-3')."""

    clause_id: str
    doc_id: str
    clause_number: str
    clause_title: str
    text: str
    char_start: int


class DocumentError(Exception):
    """Raised with a friendly, user-facing message when a document cannot be read."""


# --------------------------------------------------------------------------------------
# Number helpers (shared with the knowledge graph and rule analyzer)
# --------------------------------------------------------------------------------------
def parse_indian_number(value: str) -> float:
    """Parse numbers written with Indian digit grouping: '4,00,000' -> 400000.0, '1.5' -> 1.5."""
    cleaned = value.replace(",", "").replace(" ", "").strip()
    if not cleaned:
        raise ValueError("empty number")
    return float(cleaned)


def format_inr(amount: float) -> str:
    """Format a number with Indian digit grouping: 1050000 -> '10,50,000'."""
    integer = int(round(amount))
    digits = str(abs(integer))
    if len(digits) <= 3:
        grouped = digits
    else:
        last_three = digits[-3:]
        rest = digits[:-3]
        pairs = []
        while len(rest) > 2:
            pairs.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            pairs.insert(0, rest)
        grouped = ",".join(pairs + [last_three])
    return ("-" if integer < 0 else "") + grouped


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_document(source: str | Path | bytes, filename: str | None = None) -> str:
    """
    Read a .pdf / .docx / .txt file (from a path or raw bytes) and return normalized text.

    `filename` is required when `source` is bytes (we need the extension).
    Raises DocumentError with a friendly message on any problem.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        filename = filename or path.name
        if not path.exists():
            raise DocumentError(f"File not found: {path}")
        data = path.read_bytes()
    else:
        data = source
    if not filename:
        raise DocumentError("A filename is needed to know the file type.")

    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentError(
            f"Unsupported file type '{extension or 'none'}'. Please upload a PDF, DOCX or TXT file."
        )
    if not data:
        raise DocumentError(f"'{filename}' is empty.")

    try:
        if extension == ".pdf":
            raw = _read_pdf(data)
        elif extension == ".docx":
            raw = _read_docx(data)
        else:
            raw = _read_txt(data)
    except DocumentError:
        raise
    except Exception as exc:  # corrupted file, wrong format, etc.
        raise DocumentError(f"Could not read '{filename}': the file looks damaged or is not a valid "
                            f"{extension[1:].upper()} ({type(exc).__name__}).") from exc

    text = normalize_text(raw)
    if len(text.strip()) < 20:
        raise DocumentError(f"'{filename}' contains no readable text.")
    return text


def _read_pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "") for page in reader.pages]
    text = "\n".join(pages)
    if len(text.strip()) < 20:
        raise DocumentError(
            "No extractable text — this PDF looks like a scanned image. OCR is not supported; "
            "please upload a text-based PDF, DOCX or TXT."
        )
    return text


def _read_docx(data: bytes) -> str:
    from docx import Document

    document = Document(io.BytesIO(data))
    return "\n".join(paragraph.text for paragraph in document.paragraphs)


def _read_txt(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------------------
_BANNER_LINE = re.compile(r"^\s*SYNTHETIC SAMPLE CONTRACT\b.*$", re.IGNORECASE)
_PAGE_FOOTER = re.compile(r"^\s*(?:Page\s+)?\d+\s*(?:of\s+\d+)?\s*$", re.IGNORECASE)


def normalize_text(raw: str) -> str:
    """
    Clean extracted text while keeping the line structure (needed to spot headings):
      * unify line endings / odd spaces / curly quotes,
      * join words broken across lines with a hyphen ('Lock-\\nin' -> 'Lock-in'),
      * drop page footers and the synthetic-sample banner,
      * collapse runs of spaces and blank lines.
    """
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(" ", " ").replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    # Hyphenated line break: keep the hyphen (contract words like 'lock-in' are real hyphens).
    text = re.sub(r"(\w)-[ \t]*\n[ \t]*(\w)", r"\1-\2", text)

    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if _BANNER_LINE.match(line) or _PAGE_FOOTER.match(line):
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------------------
# Heading detection
# --------------------------------------------------------------------------------------
_SMALL_WORDS = {"and", "or", "of", "to", "for", "in", "on", "the", "a", "an", "by", "with", "at", "from"}

# "3. FEES AND PAYMENT" or "3) Fees and Payment"   (note: "3.1 ..." is NOT matched → sub-clause)
_NUMBERED = re.compile(r"^(\d{1,3})[.)]\s+([A-Za-z][A-Za-z0-9'&,/\- ]{1,90})$")
# "Clause 3 – Fees and Payment" / "Section 3: Fees and Payment"
_CLAUSE_SECTION = re.compile(r"^(?:Clause|Section)\s+(\d{1,3})\s*[:.)\-–—]\s*(.{2,90})$", re.IGNORECASE)
# "ARTICLE III" / "ARTICLE III - FEES" / "Article 3: Fees"
_ARTICLE = re.compile(r"^ARTICLE\s+([IVXLCDM]+|\d{1,3})\b\s*[:.\-–—]?\s*(.{0,90})$", re.IGNORECASE)
_SIGNATURE_START = re.compile(r"^\s*(IN WITNESS WHEREOF|SIGNED AND DELIVERED|SIGNATURES?\s*:?$)", re.IGNORECASE)


def smart_title_case(title: str) -> str:
    """'VENDOR'S RIGHT TO SUSPEND' -> "Vendor's Right to Suspend"; 'TERM AND LOCK-IN' -> 'Term and Lock-in'."""
    words = title.strip().strip(".:").split()
    result = []
    for index, word in enumerate(words):
        lower = word.lower()
        if index > 0 and lower in _SMALL_WORDS:
            result.append(lower)
        else:
            result.append(lower[:1].upper() + lower[1:])
    return " ".join(result)


def _roman_to_int(roman: str) -> int:
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total, previous = 0, 0
    for char in reversed(roman.upper()):
        value = values[char]
        total = total - value if value < previous else total + value
        previous = max(previous, value)
    return total


def _looks_like_title(title: str) -> bool:
    """Reject body-text lines that merely start with a number."""
    title = title.strip()
    if not title or title.endswith((".", ";", ",")) or len(title.split()) > 12:
        return False
    if title.isupper():
        return True
    significant = [w for w in title.split() if w.lower() not in _SMALL_WORDS]
    capitalized = [w for w in significant if w[:1].isupper()]
    return bool(significant) and len(capitalized) / len(significant) >= 0.6


def detect_heading(line: str) -> tuple[str, str] | None:
    """Return (clause_number, raw_title) if `line` is a clause heading, else None."""
    line = line.strip()
    match = _NUMBERED.match(line)
    if match and _looks_like_title(match.group(2)):
        return match.group(1), match.group(2)
    match = _CLAUSE_SECTION.match(line)
    if match and _looks_like_title(match.group(2)):
        return match.group(1), match.group(2)
    match = _ARTICLE.match(line)
    if match:
        raw_number = match.group(1)
        number = str(int(raw_number)) if raw_number.isdigit() else str(_roman_to_int(raw_number))
        title = match.group(2).strip() or f"Article {raw_number.upper()}"
        if _looks_like_title(title) or title.startswith("Article"):
            return number, title
    return None


# --------------------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------------------
def _join_body(lines: list[str]) -> str:
    return re.sub(r"\s+", " ", " ".join(line for line in lines if line)).strip()


def split_into_clauses(text: str, doc_id: str) -> list[Clause]:
    """
    Split normalized contract text into clauses.

    * Text before the first heading becomes clause '0' titled 'Preamble'.
    * Sub-clauses (3.1, (a), ...) are not headings, so they stay inside their parent clause.
    * The signature block ('IN WITNESS WHEREOF ...') is excluded.
    * If fewer than 3 headings are found we fall back to paragraph chunks and log a warning.
    """
    lines = text.split("\n")
    offsets: list[int] = []
    position = 0
    for line in lines:
        offsets.append(position)
        position += len(line) + 1

    # Cut off the signature block.
    end_index = len(lines)
    for index, line in enumerate(lines):
        if _SIGNATURE_START.match(line):
            end_index = index
            break
    lines = lines[:end_index]

    headings = [(index, detect_heading(line)) for index, line in enumerate(lines)]
    headings = [(index, found) for index, found in headings if found]

    if len(headings) < 3:
        logger.warning("[Parser] Only %d headings found in doc %s — falling back to paragraph chunks.",
                       len(headings), doc_id)
        return _paragraph_fallback(lines, offsets, doc_id)

    clauses: list[Clause] = []
    first_heading_index = headings[0][0]
    preamble_text = _join_body(lines[:first_heading_index])
    if preamble_text:
        clauses.append(Clause(clause_id=f"{doc_id}-0", doc_id=doc_id, clause_number="0",
                              clause_title="Preamble", text=preamble_text, char_start=0))

    used_ids: set[str] = set()
    for position_in_list, (line_index, (number, raw_title)) in enumerate(headings):
        next_index = headings[position_in_list + 1][0] if position_in_list + 1 < len(headings) else len(lines)
        body = _join_body(lines[line_index + 1:next_index])
        clause_id = f"{doc_id}-{number}"
        suffix = 2
        while clause_id in used_ids:  # duplicate numbering in a messy document
            clause_id = f"{doc_id}-{number}.{suffix}"
            suffix += 1
        used_ids.add(clause_id)
        clauses.append(Clause(clause_id=clause_id, doc_id=doc_id, clause_number=number,
                              clause_title=smart_title_case(raw_title), text=body,
                              char_start=offsets[line_index]))
    logger.info("[Parser] doc %s: %d clauses (incl. preamble)", doc_id, len(clauses))
    return clauses


def _paragraph_fallback(lines: list[str], offsets: list[int], doc_id: str) -> list[Clause]:
    """Chunk by blank-line-separated paragraphs when the document has no recognizable headings."""
    clauses: list[Clause] = []
    buffer: list[str] = []
    start_line = 0
    for index, line in enumerate(lines + [""]):
        if line:
            if not buffer:
                start_line = index
            buffer.append(line)
            continue
        if buffer:
            body = _join_body(buffer)
            number = str(len(clauses) + 1)
            title = " ".join(body.split()[:6]).rstrip(".,;:")
            clauses.append(Clause(clause_id=f"{doc_id}-{number}", doc_id=doc_id, clause_number=number,
                                  clause_title=smart_title_case(title), text=body,
                                  char_start=offsets[start_line] if start_line < len(offsets) else 0))
            buffer = []
    return clauses


def load_and_split(path: str | Path, doc_id: str) -> list[Clause]:
    """Convenience helper used by tests and scripts."""
    return split_into_clauses(load_document(path), doc_id)


if __name__ == "__main__":
    sample = config.SAMPLE_DATA_DIR / "pair1_software_services" / "v2.pdf"
    for clause in load_and_split(sample, "B"):
        print(f"{clause['clause_id']:>6}  {clause['clause_title']:<45} {clause['text'][:60]}...")
