"""
test_knowledge_graph.py — The v1 contracts must be internally consistent (zero issues);
each v2 must show exactly its planted inconsistency (R1 for pair 1, R2 for pair 2).
Also checks entity extraction, the cross-document diff and the pyvis rendering.
"""

from __future__ import annotations

import pytest

import knowledge_graph as kg
from conftest import PAIRS, load_expected, sample_path
from document_parser import load_and_split


def build(pair: str, version: str, fmt: str = "txt") -> dict:
    doc_id = "A" if version == "v1" else "B"
    return kg.build_knowledge_graph(load_and_split(sample_path(pair, version, fmt), doc_id), doc_id)


@pytest.mark.parametrize("pair", PAIRS)
@pytest.mark.parametrize("fmt", ["txt", "pdf", "docx"])
def test_v1_is_consistent(pair: str, fmt: str) -> None:
    assert build(pair, "v1", fmt)["inconsistencies"] == []


@pytest.mark.parametrize("pair", PAIRS)
@pytest.mark.parametrize("fmt", ["txt", "pdf", "docx"])
def test_v2_has_exactly_the_planted_issue(pair: str, fmt: str) -> None:
    expected = load_expected(pair)["inconsistencies"]
    issues = build(pair, "v2", fmt)["inconsistencies"]
    assert len(issues) == len(expected) == 1
    issue, wanted = issues[0], expected[0]
    assert issue["rule_id"] == wanted["rule"]
    assert sorted([issue["clause_a_title"], issue["clause_b_title"]]) == sorted(wanted["clauses"])
    assert issue["quote_a"] and issue["quote_b"] and issue["explanation"]


def test_r1_values() -> None:
    issue = build("pair1_software_services", "v2")["inconsistencies"][0]
    assert {issue["value_a"], issue["value_b"]} == {"60 days", "30 days"}


def test_r2_values() -> None:
    issue = build("pair2_commercial_lease", "v2")["inconsistencies"][0]
    assert {issue["value_a"], issue["value_b"]} == {"INR 1,75,000", "INR 9,00,000"}
    assert "10,50,000" in issue["explanation"]


def test_inr_and_duration_parsing() -> None:
    amounts = kg.extract_amounts("a monthly fee of INR 4,00,000 and a cap of INR 5,00,000.")
    assert [a["value"] for a in amounts] == [400000, 500000]
    durations = kg.extract_durations("within thirty (30) days, a term of 12 months, ninety (90) days' notice")
    assert [(d["value"], d["unit"]) for d in durations] == [(30, "day"), (12, "month"), (90, "day")]
    assert durations[1]["days"] == 360
    assert [p["value"] for p in kg.extract_percentages("five percent (5%) and 1.5% per month")] == [5, 1.5]


def test_parties_and_graph_structure() -> None:
    result = build("pair1_software_services", "v1")
    assert [p["role"] for p in result["parties"]] == ["Client", "Vendor"]
    assert result["parties"][0]["name"] == "Acme Analytics Pvt. Ltd."
    graph = kg.graph_from_node_link(result["graph"])
    types = {attrs["type"] for _, attrs in graph.nodes(data=True)}
    assert {"Party", "Clause", "Amount", "Duration", "Jurisdiction", "Obligation"} <= types
    relations = {attrs["relation"] for _, _, attrs in graph.edges(data=True)}
    assert {"MENTIONS", "HAS_OBLIGATION", "DEFINED_IN", "APPLIES_TO"} <= relations


def test_entity_diff_flags_changes() -> None:
    a = build("pair2_commercial_lease", "v1")["entities"]
    b = build("pair2_commercial_lease", "v2")["entities"]
    rows = {row["role"]: row for row in kg.entity_diff(a, b)}
    assert rows["rent"]["status"] == "changed"
    assert rows["jurisdiction"]["status"] == "changed"
    assert rows["security_deposit"]["status"] == "same"
    assert rows["renewal_term"]["status"] == "only in A"


def test_render_pyvis_returns_html() -> None:
    html = kg.render_pyvis(build("pair1_software_services", "v2")["graph"])
    assert "<html" in html.lower() and "vis" in html.lower()
