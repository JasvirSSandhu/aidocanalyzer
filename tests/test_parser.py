"""
test_parser.py — Checks that PDF, DOCX and TXT give the same clauses, the preamble is
found, the signature block is excluded, and Indian-format numbers parse correctly.
"""

from __future__ import annotations

import pytest

from conftest import FORMATS, PAIRS, load_expected, sample_path
from document_parser import (
    DocumentError,
    detect_heading,
    format_inr,
    load_and_split,
    load_document,
    parse_indian_number,
    smart_title_case,
    split_into_clauses,
)


@pytest.mark.parametrize("pair", PAIRS)
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_formats_agree(pair: str, version: str) -> None:
    results = {fmt: load_and_split(sample_path(pair, version, fmt), "A") for fmt in FORMATS}
    reference = results["txt"]
    for fmt, clauses in results.items():
        assert len(clauses) == len(reference), fmt
        assert [c["clause_title"] for c in clauses] == [c["clause_title"] for c in reference], fmt
        assert [c["text"] for c in clauses] == [c["text"] for c in reference], fmt


@pytest.mark.parametrize("pair", PAIRS)
def test_preamble_and_signature(pair: str) -> None:
    clauses = load_and_split(sample_path(pair, "v1", "pdf"), "A")
    assert clauses[0]["clause_title"] == "Preamble"
    assert clauses[0]["clause_number"] == "0"
    assert "Agreement" in clauses[0]["text"]
    assert all("IN WITNESS WHEREOF" not in c["text"] for c in clauses)
    assert all("SYNTHETIC SAMPLE CONTRACT" not in c["text"] for c in clauses)


def test_expected_titles_present() -> None:
    expected = load_expected("pair1_software_services")
    titles_a = {c["clause_title"] for c in load_and_split(sample_path(PAIRS[0], "v1", "txt"), "A")}
    titles_b = {c["clause_title"] for c in load_and_split(sample_path(PAIRS[0], "v2", "txt"), "B")}
    assert expected["missing"][0]["title"] in titles_a
    assert expected["added"][0]["title"] in titles_b
    assert expected["missing"][0]["title"] not in titles_b


def test_renumbering_is_present() -> None:
    clauses_b = load_and_split(sample_path(PAIRS[0], "v2", "txt"), "B")
    ip = next(c for c in clauses_b if c["clause_title"] == "Intellectual Property")
    assert ip["clause_number"] == "6"  # was clause 7 in v1


def test_indian_number_parser() -> None:
    assert parse_indian_number("4,00,000") == 400000
    assert parse_indian_number("10,50,000") == 1050000
    assert parse_indian_number("1.5") == 1.5
    assert format_inr(1050000) == "10,50,000"
    assert format_inr(400000) == "4,00,000"
    assert format_inr(999) == "999"


def test_heading_styles() -> None:
    assert detect_heading("3. FEES AND PAYMENT") == ("3", "FEES AND PAYMENT")
    assert detect_heading("3) Fees and Payment") == ("3", "Fees and Payment")
    assert detect_heading("Clause 3 – Fees and Payment") == ("3", "Fees and Payment")
    assert detect_heading("Section 3: Fees and Payment") == ("3", "Fees and Payment")
    assert detect_heading("ARTICLE III")[0] == "3"
    assert detect_heading("3.1 The Client shall pay the fee.") is None
    assert detect_heading("30 days after the invoice date the Client shall pay.") is None
    assert smart_title_case("VENDOR'S RIGHT TO SUSPEND AND TERMINATE") == "Vendor's Right to Suspend and Terminate"
    assert smart_title_case("TERM AND LOCK-IN") == "Term and Lock-in"


def test_subclauses_stay_in_parent() -> None:
    text = ("PREAMBLE TEXT here.\n1. FEES\n1.1 The Client shall pay.\n(a) monthly.\n"
            "2. TERM\nTwelve months.\n3. LAW\nIndia.")
    clauses = split_into_clauses(text, "A")
    assert [c["clause_title"] for c in clauses] == ["Preamble", "Fees", "Term", "Law"]
    assert "1.1 The Client shall pay." in clauses[1]["text"] and "(a) monthly." in clauses[1]["text"]


def test_paragraph_fallback() -> None:
    clauses = split_into_clauses("First paragraph here.\n\nSecond paragraph here.", "A")
    assert len(clauses) == 2


def test_friendly_errors() -> None:
    with pytest.raises(DocumentError, match="Unsupported"):
        load_document(b"hello world, this is some text", "contract.xlsx")
    with pytest.raises(DocumentError):
        load_document(b"", "empty.txt")
