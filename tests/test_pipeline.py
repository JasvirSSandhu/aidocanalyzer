"""
test_pipeline.py — End-to-end tests of the LangGraph agent pipeline (mock LLM mode).

Checks that the full run finds exactly the planted Missing / Added / Changed clauses and
inconsistencies, that severities meet the minimums, that every finding is verified with
verbatim quotes, and that the reports carry the disclaimer at the top and bottom.
Also proves the Critic's self-correction loop with a deliberately "hallucinating" fake LLM.
"""

from __future__ import annotations

import io

import pytest

import config
import evaluate
from agents import check_finding
from conftest import PAIRS, load_expected, sample_path
from document_parser import load_document
from graph import run_pipeline
from llm_client import LLMClient
from report_generator import build_json, build_pdf


def run(pair: str, fmt: str, llm: LLMClient | None = None, save: bool = False) -> dict:
    text_a = load_document(sample_path(pair, "v1", fmt))
    text_b = load_document(sample_path(pair, "v2", fmt))
    return run_pipeline(text_a, text_b, f"v1.{fmt}", f"v2.{fmt}",
                        settings={"save_reports": save, "report_name": f"test_{pair}_{fmt}"},
                        llm=llm or LLMClient("mock"))


@pytest.fixture(scope="module")
def states() -> dict[tuple[str, str], dict]:
    return {(pair, fmt): run(pair, fmt, save=(fmt == "pdf")) for pair in PAIRS for fmt in ("txt", "pdf")}


@pytest.mark.parametrize("pair", PAIRS)
@pytest.mark.parametrize("fmt", ["txt", "pdf"])
def test_detects_exactly_the_planted_items(states: dict, pair: str, fmt: str) -> None:
    state = states[(pair, fmt)]
    scores = evaluate.compare(evaluate.detected_items(state), evaluate.expected_items(load_expected(pair)))
    for category, score in scores.items():
        assert score["fp"] == 0 and score["fn"] == 0, (category, score)


@pytest.mark.parametrize("pair", PAIRS)
def test_no_unchanged_clause_flagged(states: dict, pair: str) -> None:
    state = states[(pair, "txt")]
    unchanged = set(load_expected(pair)["unchanged"])
    changed_titles = {f["clause_a_title"] for f in state["findings"] if f["type"] == "changed"}
    assert not (changed_titles & unchanged)
    assert {a["a_title"] for a in state["alignments"] if a["status"] == "unchanged"} == unchanged


@pytest.mark.parametrize("pair", PAIRS)
def test_severities_meet_minimums(states: dict, pair: str) -> None:
    assert evaluate.severity_failures(states[(pair, "pdf")], load_expected(pair)) == []


@pytest.mark.parametrize("pair", PAIRS)
@pytest.mark.parametrize("fmt", ["txt", "pdf"])
def test_findings_verified_and_quotes_verbatim(states: dict, pair: str, fmt: str) -> None:
    state = states[(pair, fmt)]
    clauses = {c["clause_id"]: c for c in state["clauses_a"] + state["clauses_b"]}
    assert state["findings"] and not state["rejected_findings"]
    for f in state["findings"]:
        assert f["verified"] is True
        for side in ("a", "b"):
            if f[f"quote_{side}"]:
                assert f[f"quote_{side}"] in clauses[f[f"clause_{side}_ref"]]["text"]


def test_overall_risk_and_logs(states: dict) -> None:
    state = states[(PAIRS[0], "txt")]
    assert state["overall_risk"] == "High"
    assert state["llm_mode"] == "mock"
    for agent in ("IngestionAgent", "KnowledgeGraphAgent", "AlignmentAgent", "AnalyzerAgent", "CriticAgent",
                  "ReportAgent"):
        assert any(line.startswith(f"[{agent}] start") for line in state["logs"]), agent
        assert any(line.startswith(f"[{agent}] finish") for line in state["logs"]), agent
    assert len(state["agent_timings"]) >= 6


@pytest.mark.parametrize("pair", PAIRS)
def test_reports_contain_disclaimer_twice(states: dict, pair: str) -> None:
    from pypdf import PdfReader

    state = states[(pair, "pdf")]
    assert state["report_markdown"].count(config.DISCLAIMER) >= 2
    pdf_text = " ".join(page.extract_text() for page in PdfReader(io.BytesIO(build_pdf(state))).pages)
    pdf_text = " ".join(pdf_text.split())
    assert pdf_text.count("must not be relied upon as legal advice") >= 2
    assert "Risk Breakdown" in pdf_text and "Critic Verification Log" in pdf_text
    assert build_json(state).count("NOT LEGAL ADVICE") >= 2
    for path in state["report_paths"].values():
        assert config.PROJECT_ROOT.joinpath(path).exists()


def test_critic_rejects_hallucinated_quote(states: dict) -> None:
    state = states[(PAIRS[0], "txt")]
    clauses = {c["clause_id"]: c for c in state["clauses_a"] + state["clauses_b"]}
    good = next(f for f in state["findings"] if f["type"] == "changed")
    assert check_finding(good, clauses) == []
    bad = {**good, "quote_b": "The Client shall pay within ninety (90) days.", "summary": "Now 90 days."}
    problems = check_finding(bad, clauses)
    assert any("verbatim" in p for p in problems) and any("90" in p for p in problems)
    assert check_finding({**good, "clause_a_ref": "A-99"}, clauses)


class HallucinatingLLM(LLMClient):
    """Fake non-mock LLM. First answer per clause invents quotes/numbers; `fix_on_retry`
    decides whether it behaves after the Critic's feedback."""

    def __init__(self, fix_on_retry: bool) -> None:
        super().__init__("mock")
        self.mode, self.model, self.fix_on_retry = "fake", "fake-llm", fix_on_retry

    def complete_json(self, system: str, user: str, schema_hint: str) -> dict:
        if "fact-checker" in system:
            return {"supported": "yes", "reason": "fake"}
        if "executive summaries" in system:
            return {"executive_summary": "Fake executive summary written by the test LLM for the report."}
        if "CLAUSE TEXT:" in user:  # missing / added explanation
            return {"summary": "This clause matters.", "risk_explanation": "It shifts risk.", "severity": "Low"}
        if "REJECTED" in user and self.fix_on_retry:
            return {"summary": "The clause was revised.", "risk_explanation": "Check it.", "severity": "Low",
                    "category": "payment"}
        return {"summary": "The fee became INR 99,99,999.", "risk_explanation": "Invented.", "severity": "Low",
                "category": "payment", "quote_a": "words that are not in clause A", "quote_b": "nor in clause B"}


def test_critic_loop_retries_then_accepts() -> None:
    state = run(PAIRS[0], "txt", llm=HallucinatingLLM(fix_on_retry=True))
    results = [entry["result"] for entry in state["critic_log"]]
    assert "sent back to analyzer" in results and state["retry_count"] == 1
    assert all(f["verified"] for f in state["findings"]) and not state["rejected_findings"]
    assert any(f["source"] == "llm" for f in state["findings"])
    assert evaluate.severity_failures(state, load_expected(PAIRS[0])) == []  # rubric floor beats LLM "Low"


def test_critic_loop_auto_repairs_when_retry_fails() -> None:
    state = run(PAIRS[1], "txt", llm=HallucinatingLLM(fix_on_retry=False))
    results = [entry["result"] for entry in state["critic_log"]]
    assert "auto-repaired" in results
    repaired = [f for f in state["findings"] if f["source"] == "rule (auto-repaired)"]
    assert repaired and all(f["verified"] for f in state["findings"])
    scores = evaluate.compare(evaluate.detected_items(state), evaluate.expected_items(load_expected(PAIRS[1])))
    assert all(s["recall"] == 1.0 for s in scores.values())
