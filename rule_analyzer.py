"""
rule_analyzer.py — Deterministic (non-AI) analysis of clause differences.

Used in two ways:
  1. Mock mode: it is the "brain" of the Analyzer Agent when no LLM key is configured.
  2. Safety net: if the LLM fails or its answer is rejected by the Critic, these rule-based
     findings (with guaranteed-verbatim quotes) are used instead.

What it does for a matched pair of clauses:
  * word-level diff (difflib.SequenceMatcher) → exact changed sentences as quote_a / quote_b
  * numeric changes (amounts, durations, percentages, courts) via the KG extractors
  * party-responsibility swaps ("Lessor shall … structural" → "Lessee shall … structural")
  * severity from the rubric in config.py + a templated plain-English summary and risk note
"""

from __future__ import annotations

import html
import re
from difflib import SequenceMatcher
from typing import Any

import config
import knowledge_graph as kg
from document_parser import Clause

ROLE_LABELS = {
    "payment_deadline": "Payment deadline", "late_payment_trigger": "Late-payment interest trigger",
    "monthly_fee": "Monthly fee", "rent": "Monthly rent", "security_deposit": "Security deposit",
    "liability_cap": "Liability cap", "term": "Term", "lock_in": "Lock-in period",
    "renewal_term": "Renewal term", "escalation_interval": "Escalation interval", "escalation": "Escalation rate",
    "notice_period": "Notice period", "cure_period": "Cure period", "months_multiplier": "Deposit multiplier",
    "jurisdiction": "Jurisdiction (courts)", "interest_rate": "Interest rate",
    "renewal_rent_cap": "Renewal rent cap", "other": "Time period", "amount": "Amount", "percentage": "Percentage",
}

RISK_TEXT = {
    "liability": "Liability terms decide how much a party can recover when something goes wrong. Capping, "
                 "narrowing or removing carve-outs can leave the other party badly under-compensated for "
                 "serious breaches such as data-protection failures.",
    "cost_shift": "A major cost or responsibility has moved from one party to the other. These costs can be "
                  "large and unpredictable, so the receiving party should budget for them or negotiate back.",
    "lock_in": "The change operates during the lock-in period, when the other party has committed not to "
               "leave. It removes the security that the lock-in was meant to provide.",
    "unilateral_right": "It gives one party a one-sided right to end or suspend the relationship, which "
                        "creates business-continuity risk for the other party.",
    "rent": "The recurring amount payable changes, directly affecting cash flow over the whole term and "
            "anything calculated from it (deposits, escalations).",
    "deposit": "The security deposit changes the amount of cash locked up with the other party.",
    "payment": "Payment timing or amounts change, which affects cash flow and when late-payment consequences start.",
    "jurisdiction": "Changing where disputes are heard can make litigation more expensive and less convenient "
                    "for one party.",
    "notice": "Notice periods decide how much time a party has to react before termination or other action.",
    "escalation": "Escalation terms change how quickly the price rises over time.",
    "term": "The duration or renewal of the agreement changes, affecting how long each party is committed.",
    "numeric_change": "A number in this clause changed; check that the new figure is intended and consistent "
                      "with related clauses.",
    "wording": "The wording changed without an obvious change in obligations; confirm that the meaning is the same.",
    "protective_removed": "A clause that protected a party has been removed entirely, so that protection no "
                          "longer exists in the revised contract.",
    "new_clause": "A new clause adds obligations or rights that did not exist before; review whether they "
                  "are balanced.",
    "inconsistency": "Two clauses in the same document contradict each other. Contradictions create "
                     "uncertainty and are a common source of disputes.",
}


# --------------------------------------------------------------------------------------
# Word-level diff helpers
# --------------------------------------------------------------------------------------
def _tokens(text: str) -> list[re.Match[str]]:
    return list(re.finditer(r"\S+", text))


def diff_opcodes(text_a: str, text_b: str) -> tuple[list[re.Match[str]], list[re.Match[str]], list[tuple]]:
    """Word-level diff (case-insensitive) between two texts."""
    tokens_a, tokens_b = _tokens(text_a), _tokens(text_b)
    matcher = SequenceMatcher(None, [t.group(0).lower() for t in tokens_a],
                              [t.group(0).lower() for t in tokens_b], autojunk=False)
    return tokens_a, tokens_b, matcher.get_opcodes()


def diff_html(text_a: str, text_b: str) -> tuple[str, str]:
    """Side-by-side HTML: deletions red strikethrough on the left, insertions green on the right."""
    tokens_a, tokens_b, opcodes = diff_opcodes(text_a, text_b)
    left: list[str] = []
    right: list[str] = []
    deleted = '<span style="background:#f8d7da;color:#842029;text-decoration:line-through;">{}</span>'
    inserted = '<span style="background:#d1e7dd;color:#0f5132;font-weight:600;">{}</span>'
    for tag, i1, i2, j1, j2 in opcodes:
        words_a = html.escape(" ".join(t.group(0) for t in tokens_a[i1:i2]))
        words_b = html.escape(" ".join(t.group(0) for t in tokens_b[j1:j2]))
        if tag == "equal":
            left.append(words_a)
            right.append(words_b)
        else:
            if words_a:
                left.append(deleted.format(words_a))
            if words_b:
                right.append(inserted.format(words_b))
    return " ".join(left), " ".join(right)


def changed_quotes(text_a: str, text_b: str) -> tuple[str, str, str, str]:
    """
    Return (quote_a, quote_b, deleted_words, inserted_words). The quotes are the full sentences
    that contain the changes, copied as exact substrings of each clause (verbatim by construction).
    """
    tokens_a, tokens_b, opcodes = diff_opcodes(text_a, text_b)
    spans_a: list[tuple[int, int]] = []
    spans_b: list[tuple[int, int]] = []
    deleted_words: list[str] = []
    inserted_words: list[str] = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue
        if i2 > i1:
            spans_a.append((tokens_a[i1].start(), tokens_a[i2 - 1].end()))
            deleted_words += [t.group(0) for t in tokens_a[i1:i2]]
        elif tokens_a:  # pure insertion: anchor on the neighbouring word in A
            anchor = tokens_a[min(i1, len(tokens_a) - 1)]
            spans_a.append((anchor.start(), anchor.end()))
        if j2 > j1:
            spans_b.append((tokens_b[j1].start(), tokens_b[j2 - 1].end()))
            inserted_words += [t.group(0) for t in tokens_b[j1:j2]]
        elif tokens_b:  # pure deletion: anchor on the neighbouring word in B
            anchor = tokens_b[min(j1, len(tokens_b) - 1)]
            spans_b.append((anchor.start(), anchor.end()))
    return (_covering_sentences(text_a, spans_a), _covering_sentences(text_b, spans_b),
            " ".join(deleted_words), " ".join(inserted_words))


def _covering_sentences(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans or not text:
        return ""
    sentences = kg.sentence_spans(text) or [(0, len(text))]
    hit = [s for s in sentences if any(start < s[1] and end > s[0] for start, end in spans)]
    if not hit:
        return text.strip()
    return text[hit[0][0]:hit[-1][1]].strip()


def leading_quote(text: str, max_sentences: int = 2) -> str:
    """First one or two sentences of a clause (verbatim) for Missing / Added findings."""
    spans = kg.sentence_spans(text)
    if not spans:
        return text.strip()
    return text[spans[0][0]:spans[min(max_sentences, len(spans)) - 1][1]].strip()


# --------------------------------------------------------------------------------------
# Semantic change detection
# --------------------------------------------------------------------------------------
def responsibility_shifts(text_a: str, text_b: str, parties: list[str] | None = None) -> list[dict[str, Any]]:
    """
    Which party 'shall' handle a cost keyword (structural, repair, cost …) in A vs in B.
    A shift = a party responsible in A is no longer responsible in B while someone else is.
    """
    party_words = parties or config.KNOWN_PARTY_WORDS
    pattern = re.compile(rf"\b({'|'.join(map(re.escape, party_words))})\s+shall\b")

    def mapping(text: str) -> dict[str, set[str]]:
        result: dict[str, set[str]] = {}
        for sentence in kg.split_sentences(text):
            match = pattern.search(sentence)
            if not match:
                continue
            lowered = sentence.lower()
            for keyword in config.COST_SHIFT_KEYWORDS:
                if keyword in lowered:
                    result.setdefault(keyword, set()).add(match.group(1))
        return result

    map_a, map_b = mapping(text_a), mapping(text_b)
    shifts = []
    for keyword in config.COST_SHIFT_KEYWORDS:
        before, after = map_a.get(keyword, set()), map_b.get(keyword, set())
        lost = before - after
        if lost and after:
            shifts.append({"keyword": keyword, "from": sorted(lost), "to": sorted(after)})
    return shifts


def entity_changes(clause_a: Clause, clause_b: Clause) -> list[dict[str, Any]]:
    """Compare extracted amounts/durations/percentages/courts (grouped by role) between two clauses."""
    def by_key(clause: Clause) -> dict[tuple[str, str], list[str]]:
        table: dict[tuple[str, str], list[str]] = {}
        for entity in kg.extract_entities([clause], clause["doc_id"]):
            table.setdefault((entity["type"], entity["role"]), [])
            if entity["display"] not in table[(entity["type"], entity["role"])]:
                table[(entity["type"], entity["role"])].append(entity["display"])
        return table

    table_a, table_b = by_key(clause_a), by_key(clause_b)
    changes = []
    for key in list(dict.fromkeys(list(table_a) + list(table_b))):
        values_a, values_b = table_a.get(key, []), table_b.get(key, [])
        if values_a == values_b:
            continue
        label = ROLE_LABELS.get(key[1], key[1].replace("_", " ").capitalize())
        if key[1] in ("other", "amount", "percentage"):
            label = {"Duration": "Time period", "Amount": "Amount", "Percentage": "Percentage",
                     "Jurisdiction": "Jurisdiction"}.get(key[0], label)
        changes.append({"type": key[0], "role": key[1], "label": label, "from": values_a, "to": values_b})
    return changes


def describe_changes(changes: list[dict[str, Any]]) -> list[str]:
    phrases = []
    for change in changes:
        before, after = ", ".join(change["from"]), ", ".join(change["to"])
        if before and after:
            phrases.append(f"{change['label']} changed from {before} to {after}")
        elif after:
            phrases.append(f"{change['label']} introduced: {after}")
        else:
            phrases.append(f"{change['label']} removed (was {before})")
    return phrases


def _contains_any(text: str, keywords: list[str]) -> bool:
    lowered = text.lower()
    return any(keyword in lowered for keyword in keywords)


def _medium_category(text: str) -> str | None:
    lowered = text.lower()
    for category in ("rent", "deposit", "payment", "jurisdiction", "notice", "escalation", "term"):
        for keyword in config.MEDIUM_TOPIC_KEYWORDS[category]:
            if category == "term":
                if re.search(r"\bterm\b|\brenewal\b", lowered):
                    return category
            elif keyword in lowered:
                return category
    return None


# --------------------------------------------------------------------------------------
# Severity rubric
# --------------------------------------------------------------------------------------
def assess_changed(title: str, quote_a: str, quote_b: str, inserted: str,
                   shifts: list[dict[str, Any]], changes: list[dict[str, Any]]) -> tuple[str, str]:
    """Return (severity, category) for a changed clause using the rubric in config.py."""
    focus = f"{title} {quote_a} {quote_b}"
    if _contains_any(focus, config.HIGH_RISK_TOPIC_KEYWORDS):
        return "High", "liability"
    if shifts:
        return "High", "cost_shift"
    if _contains_any(inserted, config.LOCK_IN_KEYWORDS):
        return "High", "lock_in"
    if _contains_any(inserted, config.UNILATERAL_RIGHT_KEYWORDS) and _contains_any(inserted, config.UNILATERAL_QUALIFIERS):
        return "High", "unilateral_right"
    category = _medium_category(focus)
    if category:
        return "Medium", category
    if changes:
        return "Medium", "numeric_change"
    return "Low", "wording"


def assess_missing(clause: Clause) -> tuple[str, str]:
    text = f"{clause['clause_title']} {clause['text']}"
    if _contains_any(clause["clause_title"], config.PROTECTIVE_CLAUSE_KEYWORDS):
        return "High", "protective_removed"
    if _contains_any(text, config.LOCK_IN_KEYWORDS):
        return "High", "lock_in"
    return "Medium", "protective_removed" if _contains_any(text, config.PROTECTIVE_CLAUSE_KEYWORDS) else "new_clause"


def assess_added(clause: Clause) -> tuple[str, str]:
    text = f"{clause['clause_title']} {clause['text']}"
    if _contains_any(text, config.UNILATERAL_RIGHT_KEYWORDS) and _contains_any(text, config.UNILATERAL_QUALIFIERS):
        return "High", "unilateral_right"
    if _contains_any(text, config.HIGH_RISK_TOPIC_KEYWORDS):
        return "High", "liability"
    if _contains_any(text, config.LOCK_IN_KEYWORDS):
        return "High", "lock_in"
    return "Medium", _medium_category(text) or "new_clause"


# --------------------------------------------------------------------------------------
# Finding builders
# --------------------------------------------------------------------------------------
def _base_finding(finding_type: str, clause_a: Clause | None, clause_b: Clause | None) -> dict[str, Any]:
    return {
        "finding_id": "",
        "type": finding_type,
        "clause_a_ref": clause_a["clause_id"] if clause_a else None,
        "clause_b_ref": clause_b["clause_id"] if clause_b else None,
        "clause_a_number": clause_a["clause_number"] if clause_a else None,
        "clause_b_number": clause_b["clause_number"] if clause_b else None,
        "clause_a_title": clause_a["clause_title"] if clause_a else None,
        "clause_b_title": clause_b["clause_title"] if clause_b else None,
        "quote_a": "", "quote_b": "", "summary": "", "risk_explanation": "",
        "category": "", "severity": "Low", "source": "rule", "verified": None, "verification_note": "",
    }


def analyze_changed_pair(clause_a: Clause, clause_b: Clause, parties: list[str] | None = None) -> dict[str, Any]:
    """One finding describing how clause_a (baseline) became clause_b (revised)."""
    quote_a, quote_b, deleted, inserted = changed_quotes(clause_a["text"], clause_b["text"])
    shifts = responsibility_shifts(clause_a["text"], clause_b["text"], parties)
    changes = entity_changes(clause_a, clause_b)
    severity, category = assess_changed(clause_a["clause_title"], quote_a, quote_b, inserted, shifts, changes)

    phrases = describe_changes(changes)
    for shift in shifts:
        phrases.append(f"responsibility for '{shift['keyword']}' moved from the {' and '.join(shift['from'])} "
                       f"to the {' and '.join(shift['to'])}")
    deleted_l, inserted_l = f" {deleted.lower()} ", f" {inserted.lower()} "
    if re.search(r"\b(either|each) party\b", deleted_l) and re.search(
            rf"\b({'|'.join(w.lower() for w in config.KNOWN_PARTY_WORDS)})\b", inserted_l):
        phrases.append("the clause now applies to one named party instead of both parties")
    if " not " in deleted_l and " not " not in inserted_l:
        phrases.append("a 'not' was removed, which can reverse the meaning of the sentence")
    elif " not " in inserted_l and " not " not in deleted_l:
        phrases.append("a 'not' was added, which can reverse the meaning of the sentence")

    title = clause_a["clause_title"]
    if phrases:
        summary = f"{title}: " + "; ".join(phrases) + "."
        summary = summary[0].upper() + summary[1:]
    else:
        summary = f"The wording of the {title} clause was revised."

    risk = RISK_TEXT.get(category, RISK_TEXT["wording"])
    if category == "cost_shift" and shifts:
        shift = shifts[0]
        risk = (f"Responsibility for {shift['keyword']} items shifts from the {' and '.join(shift['from'])} to the "
                f"{' and '.join(shift['to'])}. " + RISK_TEXT["cost_shift"])

    finding = _base_finding("changed", clause_a, clause_b)
    finding.update(quote_a=quote_a, quote_b=quote_b, summary=summary, risk_explanation=risk,
                   category=category, severity=severity, deleted_text=deleted, inserted_text=inserted,
                   numeric_changes=changes, responsibility_shifts=shifts)
    return finding


def analyze_missing(clause_a: Clause) -> dict[str, Any]:
    severity, category = assess_missing(clause_a)
    finding = _base_finding("missing", clause_a, None)
    finding.update(
        quote_a=leading_quote(clause_a["text"]),
        summary=f"The '{clause_a['clause_title']}' clause in the baseline has no counterpart in the revised "
                f"document; it appears to have been deleted.",
        risk_explanation=RISK_TEXT[category] if category in RISK_TEXT else RISK_TEXT["protective_removed"],
        category=category, severity=severity)
    return finding


def analyze_added(clause_b: Clause) -> dict[str, Any]:
    severity, category = assess_added(clause_b)
    finding = _base_finding("added", None, clause_b)
    finding.update(
        quote_b=leading_quote(clause_b["text"]),
        summary=f"A new '{clause_b['clause_title']}' clause appears in the revised document with no "
                f"equivalent in the baseline.",
        risk_explanation=RISK_TEXT.get(category, RISK_TEXT["new_clause"]),
        category=category, severity=severity)
    return finding


def inconsistency_to_finding(issue: dict[str, Any]) -> dict[str, Any]:
    """Convert a knowledge-graph inconsistency (both clauses in the SAME document) into a finding."""
    finding = _base_finding("inconsistency", None, None)
    finding.update(
        clause_a_ref=issue["clause_a_id"], clause_b_ref=issue["clause_b_id"],
        clause_a_number=issue["clause_a_number"], clause_b_number=issue["clause_b_number"],
        clause_a_title=issue["clause_a_title"], clause_b_title=issue["clause_b_title"],
        quote_a=issue["quote_a"], quote_b=issue["quote_b"],
        summary=f"Within Doc {issue['doc_id']}, {issue['clause_a_title']} ({issue['value_a']}) conflicts with "
                f"{issue['clause_b_title']} ({issue['value_b']}).",
        risk_explanation=f"{issue['explanation']} {RISK_TEXT['inconsistency']}",
        category=f"{issue['rule_id']}: {issue['rule_name']}", severity=issue.get("severity", "Medium"),
        rule_id=issue["rule_id"], doc_id=issue["doc_id"], value_a=issue["value_a"], value_b=issue["value_b"])
    return finding


def max_severity(first: str, second: str) -> str:
    return first if config.SEVERITY_ORDER.get(first, 0) >= config.SEVERITY_ORDER.get(second, 0) else second


def numbers_in(text: str) -> set[str]:
    """Numbers in a text with digit-group commas removed: 'INR 4,00,000 in 30 days' → {'400000', '30'}."""
    joined = re.sub(r"(?<=\d),(?=\d)", "", text or "")
    return {n.rstrip(".").lstrip("0") or "0" for n in re.findall(r"\d+(?:\.\d+)?", joined)}
