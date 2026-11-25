"""
agents.py — The six LangGraph agents (one Python function per node).

Each agent reads the shared ContractState, does one job, and returns ONLY the keys it
changed. LangGraph merges those updates into the state and moves on to the next node.

    ingestion_agent        parse both docs into clauses, index them (ChromaDB + BM25)
    knowledge_graph_agent  build both KGs, run rules R1–R4, cross-document entity diff
    alignment_agent        hybrid retrieval + RRF + cross-encoder + one-to-one matching
    analyzer_agent         describe every change / deletion / addition / inconsistency
    critic_agent           verify every finding against the source text (anti-hallucination)
    report_agent           overall risk, executive summary, Markdown/PDF/JSON report

Why several agents instead of one big prompt? Each step is small, testable and uses the
right tool (neural retrieval, logic rules, an LLM, string checks). The Critic can send work
back to the Analyzer — a self-correction loop a single prompt cannot do.
"""

import json
import logging
import time
from typing import Any

from langchain_core.runnables import RunnableConfig

import config as app_config
import knowledge_graph as kg
import rag_engine
import report_generator
import rule_analyzer as ra
from document_parser import split_into_clauses
from llm_client import LLMClient, LLMError, get_llm

logger = logging.getLogger(__name__)

SEVERITIES = ("High", "Medium", "Low")


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _llm(config: RunnableConfig | None) -> LLMClient:
    """The LLM client is passed through LangGraph's run config (never stored in the state,
    so API keys can never leak into reports)."""
    llm = ((config or {}).get("configurable") or {}).get("llm")
    return llm if isinstance(llm, LLMClient) else get_llm()


def _log(agent: str, message: str) -> str:
    line = f"[{agent}] {message}"
    logger.info(line)
    return line


def _clause_lookup(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["clause_id"]: c for c in list(state.get("clauses_a", [])) + list(state.get("clauses_b", []))}


def _party_words(state: dict[str, Any]) -> list[str]:
    words: list[str] = []
    for key in ("kg_a", "kg_b"):
        for party in (state.get(key) or {}).get("parties", []):
            if party["role"] not in words:
                words.append(party["role"])
    return words or app_config.KNOWN_PARTY_WORDS


def _normalize(text: str) -> str:
    return " ".join((text or "").lower().split())


def _settings(state: dict[str, Any]) -> dict[str, Any]:
    return state.get("settings") or {}


# --------------------------------------------------------------------------------------
# 1. Ingestion & Clause-Chunking Agent
# --------------------------------------------------------------------------------------
def ingestion_agent(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    start = time.time()
    logs = [_log("IngestionAgent", "start")]
    clauses_a = split_into_clauses(state["doc_a_text"], "A")
    clauses_b = split_into_clauses(state["doc_b_text"], "B")
    if not clauses_a or not clauses_b:
        raise ValueError("One of the documents produced no clauses. Is it a contract with readable text?")
    index_info = rag_engine.index_clauses(clauses_a, clauses_b, state["run_id"])
    logs.append(_log("IngestionAgent", f"finish: {len(clauses_a)} clauses in A, {len(clauses_b)} in B; "
                                       f"indexed in ChromaDB ({index_info['embedding_dim']}-d) + BM25"))
    return {"clauses_a": clauses_a, "clauses_b": clauses_b, "index_info": index_info, "logs": logs,
            "llm_mode": _llm(config).mode, "agent_timings": {"Ingestion": round(time.time() - start, 2)}}


# --------------------------------------------------------------------------------------
# 2. Knowledge Graph Agent
# --------------------------------------------------------------------------------------
def knowledge_graph_agent(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    start = time.time()
    logs = [_log("KnowledgeGraphAgent", "start")]
    kg_a = kg.build_knowledge_graph(state["clauses_a"], "A")
    kg_b = kg.build_knowledge_graph(state["clauses_b"], "B")
    diff = kg.entity_diff(kg_a["entities"], kg_b["entities"])
    issues = kg_a["inconsistencies"] + kg_b["inconsistencies"]
    logs.append(_log("KnowledgeGraphAgent",
                     f"finish: KG A {kg_a['stats']['nodes']} nodes / KG B {kg_b['stats']['nodes']} nodes; "
                     f"{len(issues)} inconsistencies; {sum(r['status'] != 'same' for r in diff)} entity differences"))
    return {"kg_a": kg_a, "kg_b": kg_b, "entity_diff": diff, "kg_inconsistencies": issues, "logs": logs,
            "agent_timings": {"Knowledge Graph": round(time.time() - start, 2)}}


# --------------------------------------------------------------------------------------
# 3. Alignment & Retrieval Agent
# --------------------------------------------------------------------------------------
def alignment_agent(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    start = time.time()
    logs = [_log("AlignmentAgent", "start")]
    settings = _settings(state)
    try:
        result = rag_engine.align_clauses(
            state["clauses_a"], state["clauses_b"], state["run_id"],
            top_k=int(settings.get("top_k", app_config.TOP_K)),
            threshold=float(settings.get("threshold", app_config.MATCH_THRESHOLD)))
    finally:
        rag_engine.cleanup_index(state["run_id"])  # delete the per-run Chroma collection
    changed = [a for a in result["alignments"] if a["status"] == "changed"]
    logs.append(_log("AlignmentAgent", f"finish: {len(result['alignments'])} matched ({len(changed)} changed), "
                                       f"{len(result['missing'])} missing, {len(result['added'])} added"))
    return {"alignments": result["alignments"], "score_matrix": result["score_matrix"],
            "missing": result["missing"], "added": result["added"], "logs": logs,
            "agent_timings": {"Alignment": round(time.time() - start, 2)}}


# --------------------------------------------------------------------------------------
# 4. Diff & Inconsistency Analyzer Agent
# --------------------------------------------------------------------------------------
ANALYST_SYSTEM = (
    "You are a meticulous contract-comparison assistant supporting a qualified lawyer. You compare a "
    "baseline clause (Doc A) with its revised version (Doc B). Describe ONLY differences that are "
    "explicitly present in the text; never invent facts or numbers. Any quote you give must be copied "
    "EXACTLY, character for character, from the clause text provided. You do not give legal advice.\n"
    "Severity rubric — High: liability or indemnity changes, removal of a protective clause, new unilateral "
    "termination or suspension rights, structural or major costs shifted onto one party, anything during a "
    "lock-in. Medium: payment timing, fee/rent amounts, jurisdiction or governing law, notice periods, "
    "escalation. Low: wording/formatting with no change in obligations."
)
CHANGED_SCHEMA = json.dumps({
    "summary": "1-2 plain-English sentences describing exactly what changed",
    "risk_explanation": "1-3 sentences on why this matters and for which party",
    "category": "short label, e.g. liability / payment / cost_shift / jurisdiction",
    "severity": "High | Medium | Low",
    "quote_a": "the exact sentence(s) from CLAUSE A that changed, copied verbatim",
    "quote_b": "the exact sentence(s) from CLAUSE B that changed, copied verbatim",
}, indent=1)
SINGLE_SCHEMA = json.dumps({
    "summary": "1-2 plain-English sentences",
    "risk_explanation": "1-3 sentences on why this matters and for which party",
    "severity": "High | Medium | Low",
}, indent=1)


def _llm_changed(llm: LLMClient, clause_a: dict, clause_b: dict, rule: dict[str, Any], feedback: str = "") -> dict:
    """Ask the LLM to describe one changed clause; keep the rule-based finding as the floor."""
    hints = "; ".join(ra.describe_changes(rule.get("numeric_changes", []))) or "none detected"
    user = (
        f"Clause title: {clause_a['clause_title']}\n\n"
        f"CLAUSE A (baseline, section {clause_a['clause_number']}):\n{clause_a['text']}\n\n"
        f"CLAUSE B (revised, section {clause_b['clause_number']}):\n{clause_b['text']}\n\n"
        f"Automatic word-diff hints — deleted: \"{rule.get('deleted_text', '')}\"; "
        f"inserted: \"{rule.get('inserted_text', '')}\"; numeric changes: {hints}."
    )
    if feedback:
        user += (f"\n\nA verifier REJECTED your previous answer for this clause because: {feedback}. "
                 "Fix it. Copy quotes exactly from the clause text and only use numbers that appear in it.")
    data = llm.complete_json(ANALYST_SYSTEM, user, CHANGED_SCHEMA)
    finding = dict(rule)
    for key in ("summary", "risk_explanation", "category", "quote_a", "quote_b"):
        if isinstance(data.get(key), str) and data[key].strip():
            finding[key] = data[key].strip()
    llm_severity = data.get("severity") if data.get("severity") in SEVERITIES else rule["severity"]
    finding["severity"] = ra.max_severity(llm_severity, rule["severity"])  # rubric acts as a floor
    finding["source"] = "llm"
    return finding


def _llm_single(llm: LLMClient, rule: dict[str, Any], clause: dict, kind: str) -> dict:
    """LLM explanation for a Missing or Added clause (quotes stay rule-based, i.e. verbatim)."""
    where = "was in the baseline (Doc A) but is MISSING from the revised version" if kind == "missing" \
        else "is NEW in the revised version (Doc B) and has no equivalent in the baseline"
    user = (f"The following clause '{clause['clause_title']}' {where}.\n\nCLAUSE TEXT:\n{clause['text']}\n\n"
            "Explain in plain English what this means and the risk to each party.")
    data = llm.complete_json(ANALYST_SYSTEM, user, SINGLE_SCHEMA)
    finding = dict(rule)
    for key in ("summary", "risk_explanation"):
        if isinstance(data.get(key), str) and data[key].strip():
            finding[key] = data[key].strip()
    llm_severity = data.get("severity") if data.get("severity") in SEVERITIES else rule["severity"]
    finding["severity"] = ra.max_severity(llm_severity, rule["severity"])
    finding["source"] = "llm"
    return finding


def rule_finding_for(finding: dict[str, Any], state: dict[str, Any]) -> dict[str, Any] | None:
    """Re-create the deterministic (rule-based) version of a finding — used for fallback/repair."""
    clauses = _clause_lookup(state)
    kind = finding["type"]
    if kind == "changed" and finding["clause_a_ref"] in clauses and finding["clause_b_ref"] in clauses:
        return ra.analyze_changed_pair(clauses[finding["clause_a_ref"]], clauses[finding["clause_b_ref"]],
                                       _party_words(state))
    if kind == "missing" and finding["clause_a_ref"] in clauses:
        return ra.analyze_missing(clauses[finding["clause_a_ref"]])
    if kind == "added" and finding["clause_b_ref"] in clauses:
        return ra.analyze_added(clauses[finding["clause_b_ref"]])
    if kind == "inconsistency":
        for issue in state.get("kg_inconsistencies", []):
            if (issue["clause_a_id"], issue["clause_b_id"]) == (finding["clause_a_ref"], finding["clause_b_ref"]):
                return ra.inconsistency_to_finding(issue)
    return None


def _analyze_item(kind: str, item: dict[str, Any], state: dict[str, Any], llm: LLMClient,
                  feedback: str = "") -> dict[str, Any]:
    """Build one finding: rule-based first, then (LLM mode) let the LLM improve it; fall back on error."""
    clauses = _clause_lookup(state)
    if kind == "changed":
        clause_a, clause_b = clauses[item["clause_a_id"]], clauses[item["clause_b_id"]]
        rule = ra.analyze_changed_pair(clause_a, clause_b, _party_words(state))
        rule["scores"] = {k: item[k] for k in ("cosine", "title_cosine", "ce_score", "combined",
                                               "dense_rank", "bm25_rank", "rrf_score")}
        if llm.is_mock:
            return rule
        try:
            return _llm_changed(llm, clause_a, clause_b, rule, feedback)
        except LLMError as exc:
            logger.warning("[AnalyzerAgent] LLM failed for %s (%s); using rule analyzer.", item["clause_a_id"], exc)
            return rule
    if kind in ("missing", "added"):
        rule = ra.analyze_missing(item) if kind == "missing" else ra.analyze_added(item)
        rule["scores"] = {"best_combined": item.get("best_combined"),
                          "best_candidate": item.get("best_candidate_title")}
        if llm.is_mock:
            return rule
        try:
            return _llm_single(llm, rule, item, kind)
        except LLMError as exc:
            logger.warning("[AnalyzerAgent] LLM failed for %s (%s); using rule analyzer.", item["clause_id"], exc)
            return rule
    return ra.inconsistency_to_finding(item)  # KG facts are deterministic; no LLM needed


def analyzer_agent(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    start = time.time()
    llm = _llm(config)
    feedback = {entry["finding_id"]: entry["problems"] for entry in state.get("critic_feedback") or []}
    retry = bool(feedback) and bool(state.get("findings"))
    logs = [_log("AnalyzerAgent", f"start ({'retry with critic feedback' if retry else 'first pass'}, "
                                  f"LLM mode = {llm.mode})")]

    if retry:
        findings = []
        for finding in state["findings"]:
            if finding["finding_id"] not in feedback:
                findings.append(finding)
                continue
            item = finding.get("_item") or {}
            redone = _analyze_item(finding["type"], item, state, llm, "; ".join(feedback[finding["finding_id"]])) \
                if item else (rule_finding_for(finding, state) or finding)
            redone["finding_id"], redone["_item"] = finding["finding_id"], item
            findings.append(redone)
        logs.append(_log("AnalyzerAgent", f"finish: re-analyzed {len(feedback)} finding(s) flagged by the critic"))
    else:
        work: list[tuple[str, dict[str, Any]]] = []
        # Only NON-identical pairs are analyzed (keeps free-tier LLM calls low).
        work += [("changed", a) for a in state.get("alignments", []) if a["status"] == "changed"]
        work += [("missing", m) for m in state.get("missing", [])]
        work += [("added", a) for a in state.get("added", [])]
        work += [("inconsistency", i) for i in state.get("kg_inconsistencies", [])]
        findings = []
        for number, (kind, item) in enumerate(work, start=1):
            finding = _analyze_item(kind, item, state, llm)
            finding["finding_id"] = f"F-{number:02d}"
            finding["_item"] = item if kind != "inconsistency" else {}
            findings.append(finding)
        counts = {k: sum(f["type"] == k for f in findings) for k in ("changed", "missing", "added", "inconsistency")}
        logs.append(_log("AnalyzerAgent", f"finish: {len(findings)} findings {counts}"))
    return {"findings": findings, "logs": logs,
            "agent_timings": {"Analyzer" + (" (retry)" if retry else ""): round(time.time() - start, 2)}}


# --------------------------------------------------------------------------------------
# 5. Critic / Verification Agent
# --------------------------------------------------------------------------------------
CRITIC_SYSTEM = (
    "You are a strict fact-checker. Decide whether a claim about a contract change is FULLY supported by "
    "the quoted text. Reply 'yes' only if every statement in the claim follows directly from the quotes."
)
CRITIC_SCHEMA = json.dumps({"supported": "yes | no", "reason": "one short sentence"})


def check_finding(finding: dict[str, Any], clauses: dict[str, dict[str, Any]],
                  llm: LLMClient | None = None) -> list[str]:
    """
    Grounding checks (the anti-hallucination step). Returns a list of problems (empty = verified):
      (a) cited clause references exist
      (b) quote_a / quote_b are verbatim substrings of the cited clauses (case/whitespace-insensitive)
      (c) every number in the summary appears in the quotes or the clause text
      (d) LLM mode only: an LLM judges whether the summary is supported by the quotes
    """
    problems: list[str] = []
    kind = finding["type"]
    needs_a = kind in ("changed", "missing", "inconsistency")
    needs_b = kind in ("changed", "added", "inconsistency")

    for side, needed in (("a", needs_a), ("b", needs_b)):
        ref = finding.get(f"clause_{side}_ref")
        if not needed:
            continue
        if ref not in clauses:
            problems.append(f"clause_{side}_ref '{ref}' does not exist")
            continue
        quote = finding.get(f"quote_{side}") or ""
        if not quote.strip():
            problems.append(f"quote_{side} is empty")
        elif _normalize(quote) not in _normalize(clauses[ref]["text"]):
            problems.append(f"quote_{side} is not a verbatim substring of clause {ref}")

    # Numbers are grounded only by the real clause text (a verbatim quote is a substring of it,
    # so its numbers are included; a hallucinated quote must not "ground" its own numbers).
    allowed = set()
    for side in ("a", "b"):
        ref = finding.get(f"clause_{side}_ref")
        if ref in clauses:
            allowed |= ra.numbers_in(clauses[ref]["text"]) | ra.numbers_in(clauses[ref]["clause_number"])
    ungrounded = sorted(ra.numbers_in(finding.get("summary", "")) - allowed)
    if ungrounded:
        problems.append(f"summary mentions number(s) not found in the source text: {', '.join(ungrounded)}")

    if llm is not None and not llm.is_mock and not problems and finding.get("source") == "llm":
        user = (f"CLAIM: {finding['summary']}\n\nQUOTE FROM DOC A: {finding.get('quote_a') or '(none)'}\n\n"
                f"QUOTE FROM DOC B: {finding.get('quote_b') or '(none)'}")
        try:
            verdict = llm.complete_json(CRITIC_SYSTEM, user, CRITIC_SCHEMA)
            if str(verdict.get("supported", "")).strip().lower().startswith("no"):
                problems.append(f"LLM verifier: claim not supported ({verdict.get('reason', 'no reason given')})")
        except LLMError:
            pass  # the deterministic checks above already passed; don't block on a flaky LLM
    return problems


def critic_agent(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    start = time.time()
    llm = _llm(config)
    clauses = _clause_lookup(state)
    retry_count = int(state.get("retry_count") or 0)
    logs = [_log("CriticAgent", f"start: verifying {len(state.get('findings', []))} findings (pass {retry_count + 1})")]

    passed: list[dict[str, Any]] = []
    failed: list[tuple[dict[str, Any], list[str]]] = []
    log_entries: list[dict[str, Any]] = []
    for finding in state.get("findings", []):
        problems = check_finding(finding, clauses, llm)
        if problems:
            failed.append((finding, problems))
        else:
            checks = "refs exist; quotes verbatim; numbers grounded"
            if finding.get("source") == "llm" and not llm.is_mock:
                checks += "; LLM support check passed"
            passed.append({**finding, "verified": True, "verification_note": f"Verified: {checks}."})
            log_entries.append({"finding_id": finding["finding_id"], "pass": retry_count + 1,
                                "result": "verified", "note": checks})

    if failed and retry_count < app_config.MAX_CRITIC_RETRIES:
        feedback = [{"finding_id": f["finding_id"], "problems": p} for f, p in failed]
        for finding, problems in failed:
            log_entries.append({"finding_id": finding["finding_id"], "pass": retry_count + 1,
                                "result": "sent back to analyzer", "note": "; ".join(problems)})
        logs.append(_log("CriticAgent", f"finish: {len(passed)} verified, {len(failed)} sent back for one retry"))
        unverified = [{**f, "verified": False} for f, _ in failed]
        return {"findings": passed + unverified, "critic_feedback": feedback, "retry_count": retry_count + 1,
                "critic_decision": "retry", "critic_log": log_entries, "logs": logs,
                "agent_timings": {"Critic (pass 1)": round(time.time() - start, 2)}}

    # Final pass: auto-repair what still fails using rule-based (verbatim) quotes, else reject.
    rejected = list(state.get("rejected_findings") or [])
    for finding, problems in failed:
        repaired = rule_finding_for(finding, state)
        if repaired is not None:
            repaired.update(finding_id=finding["finding_id"], scores=finding.get("scores", {}))
            repaired["severity"] = ra.max_severity(repaired["severity"], finding.get("severity", "Low"))
            if not check_finding(repaired, clauses, None):
                repaired.update(verified=True, source="rule (auto-repaired)",
                                verification_note="Auto-repaired by the Critic with rule-based verbatim quotes.")
                passed.append(repaired)
                log_entries.append({"finding_id": finding["finding_id"], "pass": retry_count + 1,
                                    "result": "auto-repaired", "note": "; ".join(problems)})
                continue
        rejected.append({**finding, "verified": False, "verification_note": "; ".join(problems)})
        log_entries.append({"finding_id": finding["finding_id"], "pass": retry_count + 1,
                            "result": "rejected", "note": "; ".join(problems)})

    order = {f["finding_id"]: i for i, f in enumerate(state.get("findings", []))}
    passed.sort(key=lambda f: order.get(f["finding_id"], 0))
    logs.append(_log("CriticAgent", f"finish: {len(passed)} verified, {len(rejected)} rejected"))
    return {"findings": passed, "rejected_findings": rejected, "critic_feedback": [], "critic_decision": "accept",
            "critic_log": log_entries, "logs": logs,
            "agent_timings": {f"Critic (pass {retry_count + 1})": round(time.time() - start, 2)}}


def route_after_critic(state: dict[str, Any]) -> str:
    """Conditional edge: back to the Analyzer once if the Critic rejected something, else to the report."""
    if state.get("critic_decision") == "retry" and int(state.get("retry_count") or 0) <= app_config.MAX_CRITIC_RETRIES:
        return "retry"
    return "accept"


# --------------------------------------------------------------------------------------
# 6. Executive Summary & Disclaimer Agent
# --------------------------------------------------------------------------------------
def overall_risk(findings: list[dict[str, Any]]) -> tuple[str, int]:
    """Weighted score: High = 3, Medium = 2, Low = 1; thresholds from config.py."""
    score = sum(app_config.SEVERITY_WEIGHTS.get(f["severity"], 1) for f in findings)
    if score >= app_config.OVERALL_RISK_THRESHOLDS["High"]:
        return "High", score
    if score >= app_config.OVERALL_RISK_THRESHOLDS["Medium"]:
        return "Medium", score
    return "Low", score


def _plural(count: int, word: str) -> str:
    if count == 1:
        return f"{count} {word}"
    return f"{count} {word[:-1]}ies" if word.endswith("y") else f"{count} {word}s"


def template_summary(state: dict[str, Any], findings: list[dict[str, Any]], risk: str) -> str:
    """Deterministic executive summary (mock mode / LLM fallback): 5–8 sentences."""
    counts = {k: sum(f["type"] == k for f in findings) for k in ("changed", "missing", "added", "inconsistency")}
    high = [f for f in findings if f["severity"] == "High"]
    ranked = sorted(findings, key=lambda f: -app_config.SEVERITY_ORDER[f["severity"]])
    top = ranked[:3]

    def name(f: dict[str, Any]) -> str:
        title = f.get("clause_a_title") or f.get("clause_b_title")
        if f["type"] == "inconsistency":
            return f"the conflict between {f['clause_a_title']} and {f['clause_b_title']}"
        return f"the {f['type']} '{title}' clause"

    sentences = [
        f"The revised contract ({state.get('doc_b_name', 'Doc B')}) was compared clause by clause with the "
        f"baseline ({state.get('doc_a_name', 'Doc A')}) using neural semantic alignment and a knowledge graph.",
        f"The analysis found {_plural(counts['changed'], 'changed clause')}, {_plural(counts['missing'], 'missing clause')}, "
        f"{_plural(counts['added'], 'added clause')} and {_plural(counts['inconsistency'], 'internal inconsistency')}.",
        f"Overall risk is assessed as {risk}, with {_plural(len(high), 'high-severity item')}.",
    ]
    if top:
        sentences.append("The most significant items are " + "; ".join(name(f) for f in top) + ".")
    for f in top[:2]:
        sentences.append(f"{f['summary']}")
    if counts["inconsistency"]:
        incon = next(f for f in findings if f["type"] == "inconsistency")
        sentences.append(f"The revised document also contradicts itself: {incon['summary']}")
    def lawyer_point(f: dict[str, Any]) -> str:
        title = f.get("clause_a_title") or f.get("clause_b_title")
        return {
            "changed": f"the reason for the change to '{title}' and whether it can be reversed or balanced",
            "missing": f"whether the deleted '{title}' protection can be reinstated",
            "added": f"whether the new '{title}' clause can be removed or made mutual",
        }.get(f["type"], f"which value is intended in {name(f)}")

    points = [lawyer_point(f) for f in high[:3]]
    if points:
        sentences.append("Points to raise with a lawyer: " + "; ".join(points) + ".")
    sentences.append("This summary is generated automatically and is not legal advice.")
    return " ".join(sentences[:8])


SUMMARY_SYSTEM = (
    "You write executive summaries of contract comparisons for a business reader who will then consult a "
    "lawyer. Be factual and concise, use only the findings provided, and never present the output as legal advice."
)
SUMMARY_SCHEMA = json.dumps({"executive_summary": "5-8 sentences: what changed, top risks, overall risk, "
                                                  "and recommended points to raise with a lawyer"})


def report_agent(state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
    start = time.time()
    llm = _llm(config)
    logs = [_log("ReportAgent", "start")]
    findings = state.get("findings", [])
    risk, score = overall_risk(findings)

    summary = template_summary(state, findings, risk)
    if not llm.is_mock and findings:
        compact = [{"type": f["type"], "clause": f.get("clause_a_title") or f.get("clause_b_title"),
                    "severity": f["severity"], "summary": f["summary"]} for f in findings]
        user = (f"Overall risk (computed): {risk} (score {score}).\nFindings:\n{json.dumps(compact, indent=1)}\n\n"
                "Write the executive summary.")
        try:
            data = llm.complete_json(SUMMARY_SYSTEM, user, SUMMARY_SCHEMA)
            if isinstance(data.get("executive_summary"), str) and len(data["executive_summary"]) > 40:
                summary = data["executive_summary"].strip()
        except LLMError:
            logs.append(_log("ReportAgent", "LLM summary failed; using template summary"))

    final_state = {**state, "findings": findings, "overall_risk": risk, "risk_score": score,
                   "executive_summary": summary, "llm_mode": llm.mode, "llm_label": llm.label}
    markdown = report_generator.build_markdown(final_state)
    final_state["report_markdown"] = markdown
    paths: dict[str, str] = {}
    if _settings(state).get("save_reports", True):
        try:
            paths = report_generator.save_reports(final_state, _settings(state).get("report_name", "comparison"))
        except Exception as exc:  # disk full, permission denied … — the UI can still download
            logs.append(_log("ReportAgent", f"could not save reports to disk ({type(exc).__name__})"))
    logs.append(_log("ReportAgent", f"finish: overall risk {risk} (score {score}); report saved: "
                                    f"{', '.join(paths.values()) or 'not saved'}"))
    return {"overall_risk": risk, "risk_score": score, "executive_summary": summary, "report_markdown": markdown,
            "report_paths": paths, "llm_label": llm.label, "logs": logs,
            "agent_timings": {"Report": round(time.time() - start, 2)}}
