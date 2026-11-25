"""
test_rag_engine.py — Checks the neural alignment: identical clauses score high,
renumbered clauses are matched by meaning (not by number), the assignment is one-to-one,
and Missing / Added clauses are exactly the planted ones.
"""

from __future__ import annotations

import pytest

import rag_engine
from conftest import PAIRS, load_expected, sample_path
from document_parser import load_and_split


@pytest.fixture(scope="module")
def alignments() -> dict[str, dict]:
    results = {}
    for pair in PAIRS:
        clauses_a = load_and_split(sample_path(pair, "v1", "txt"), "A")
        clauses_b = load_and_split(sample_path(pair, "v2", "txt"), "B")
        run_id = f"test-{pair}"
        rag_engine.index_clauses(clauses_a, clauses_b, run_id)
        results[pair] = rag_engine.align_clauses(clauses_a, clauses_b, run_id)
        rag_engine.cleanup_index(run_id)
    return results


@pytest.mark.parametrize("pair", PAIRS)
def test_identical_clauses_score_high(alignments: dict, pair: str) -> None:
    unchanged = [row for row in alignments[pair]["alignments"] if row["status"] == "unchanged"]
    assert unchanged
    for row in unchanged:
        assert row["combined"] >= 0.9, row


def test_renumbered_clause_aligns(alignments: dict) -> None:
    rows = alignments["pair1_software_services"]["alignments"]
    ip = next(row for row in rows if row["a_title"] == "Intellectual Property")
    assert (ip["a_number"], ip["b_number"]) == ("7", "6")
    assert ip["b_title"] == "Intellectual Property"
    assert ip["status"] == "unchanged"


@pytest.mark.parametrize("pair", PAIRS)
def test_alignment_is_one_to_one_and_by_title(alignments: dict, pair: str) -> None:
    rows = alignments[pair]["alignments"]
    a_ids = [row["clause_a_id"] for row in rows]
    b_ids = [row["clause_b_id"] for row in rows]
    assert len(a_ids) == len(set(a_ids))
    assert len(b_ids) == len(set(b_ids))
    for row in rows:
        assert row["a_title"] == row["b_title"]  # our samples never rename a kept clause


@pytest.mark.parametrize("pair", PAIRS)
def test_missing_added_and_changed(alignments: dict, pair: str) -> None:
    expected = load_expected(pair)
    result = alignments[pair]
    assert sorted(c["clause_title"] for c in result["missing"]) == sorted(m["title"] for m in expected["missing"])
    assert sorted(c["clause_title"] for c in result["added"]) == sorted(a["title"] for a in expected["added"])
    changed = sorted(row["a_title"] for row in result["alignments"] if row["status"] == "changed")
    assert changed == sorted(c["a"] for c in expected["changed"])


def test_score_matrix_shape(alignments: dict) -> None:
    matrix = alignments["pair1_software_services"]["score_matrix"]
    assert len(matrix["combined"]) == len(matrix["a_labels"])
    assert len(matrix["combined"][0]) == len(matrix["b_labels"])


def test_bm25_tokenizer_keeps_numbers() -> None:
    tokens = rag_engine.tokenize_for_bm25("Pay INR 4,00,000 within thirty (30) days")
    assert "400000" in tokens and "30" in tokens and "thirty" in tokens and "inr" in tokens


def test_rrf_prefers_items_in_both_lists() -> None:
    scores = rag_engine.reciprocal_rank_fusion([[1, 2, 3], [2, 4]])
    assert max(scores, key=scores.get) == 2


def test_sigmoid_range() -> None:
    import numpy as np

    values = rag_engine.sigmoid(np.array([-10.0, 0.0, 10.0]))
    assert values[0] < 0.01 and abs(values[1] - 0.5) < 1e-6 and values[2] > 0.99
