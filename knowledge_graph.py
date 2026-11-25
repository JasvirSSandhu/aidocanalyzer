"""
knowledge_graph.py — Builds a knowledge graph (KG) of each contract and checks it for
internal contradictions.

Why a KG on top of RAG? RAG compares clause A with clause B *across* documents. It cannot
notice that, *inside* Doc B, clause 3 now says "pay within 60 days" while clause 4 still
charges interest after 30 days. By extracting the facts (amounts, durations, parties,
courts) into typed nodes with roles, we can run simple logic rules over them:

  R1 payment-timing conflict   payment deadline ≠ late-payment trigger
  R2 deposit arithmetic        months × rent ≠ security deposit
  R3 same-role value conflict  e.g. two different "term" values in different clauses
  R4 jurisdiction conflict     more than one court city in one document

Extraction is rule-based (regular expressions) so it is deterministic and always on.
The graph is a networkx.MultiDiGraph and is drawn with pyvis (interactive HTML).
"""

from __future__ import annotations

import logging
import re
from typing import Any

import networkx as nx

import config
from document_parser import Clause, format_inr, parse_indian_number

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Regular expressions
# --------------------------------------------------------------------------------------
_UNIT_TO_DAYS = {"hour": 1 / 24, "day": 1, "week": 7, "month": 30, "year": 365}
DURATION_RE = re.compile(
    r"(?:\b([a-z]+(?:-[a-z]+)?)\s+)?\((\d+)\)\s*(hour|day|week|month|year)s?\b"   # thirty (30) days
    r"|\b(\d+)\s*(hour|day|week|month|year)s?\b",                                # 12 months
    re.IGNORECASE,
)
AMOUNT_RE = re.compile(r"\b(?:INR|Rs\.?)\s*(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s+per\s?cent\b", re.IGNORECASE)
JURISDICTION_RE = re.compile(r"\bcourts?\s+(?:at|in|of)\s+([A-Z][a-zA-Z]+)(?:,\s*([A-Z][a-zA-Z]+))?")
DEFINED_PARTY_RE = re.compile(
    r'\(\s*(?:hereinafter\s+(?:referred\s+to\s+as\s+)?)?(?:the\s+)?"([A-Z][A-Za-z ]+?)"\s*\)'
)
LEGAL_NAME_RE = re.compile(
    r"([A-Z][A-Za-z0-9&\-]*(?:\s+[A-Z][A-Za-z0-9&\-]*)*\s+(?:Pvt\.\s+Ltd\.|Private\s+Limited|Limited|Ltd\.|LLP|Inc\.|LLC))"
)
_ABBREVIATIONS = ("pvt.", "ltd.", "co.", "no.", "rs.", "a.m.", "p.m.", "viz.", "i.e.", "e.g.", "inc.", "st.")

# Roles whose value should be unique within one contract (used by rule R3).
R3_ROLES = {"monthly_fee", "rent", "security_deposit", "liability_cap", "term", "lock_in",
            "renewal_term", "escalation_interval"}
PAYMENT_TIMING_ROLES = {"payment_deadline", "late_payment_trigger"}

NODE_COLORS = {
    "Party": "#6F42C1", "Clause": "#0D6EFD", "Amount": "#198754", "Duration": "#FD7E14",
    "Percentage": "#20C997", "Jurisdiction": "#DC3545", "Obligation": "#6C757D",
}


# --------------------------------------------------------------------------------------
# Sentence splitting (keeps exact character offsets so quotes stay verbatim)
# --------------------------------------------------------------------------------------
def sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) character spans of each sentence. Splits on '. ' before a capital letter
    or quote, but not after abbreviations such as 'Pvt.', 'Ltd.' or 'a.m.'."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in re.finditer(r"[.;]\s+(?=[A-Z\"(])", text):
        candidate_end = match.start() + 1
        tail = text[max(start, candidate_end - 6):candidate_end].lower()
        if any(tail.endswith(abbr) for abbr in _ABBREVIATIONS):
            continue
        if text[start:candidate_end].strip():
            spans.append((start, candidate_end))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text.rstrip())))
    return spans


def split_sentences(text: str) -> list[str]:
    """Sentences as exact substrings of `text` (so they can be used as verbatim quotes)."""
    return [text[start:end].strip() for start, end in sentence_spans(text)]


# --------------------------------------------------------------------------------------
# Role assignment (which "job" does this number do in the contract?)
# --------------------------------------------------------------------------------------
def duration_role(sentence: str, start: int, end: int) -> str:
    s = sentence.lower()
    before = s[max(0, start - 45):start]
    after = s[end:end + 30]
    if re.match(r"^'?\s*(rent|fee)", after):
        return "months_multiplier"          # "six (6) months' Rent"
    if "cure" in before or "remedy" in before:
        return "cure_period"
    if "notice" in after:
        return "notice_period"
    if any(k in s for k in ("not paid", "accrue interest", "overdue", "late payment")):
        return "late_payment_trigger"
    if ("invoice" in s or re.search(r"\bpay", s)) and "within" in before:
        return "payment_deadline"
    if "escalat" in s:
        return "escalation_interval"
    if "lock-in" in s or "lock in" in s:
        return "lock_in"
    if "renew" in s:
        return "renewal_term"
    if re.search(r"\bterm\b", s) or "commenc" in s:
        return "term"
    return "other"


def amount_role(sentence: str) -> str:
    s = sentence.lower()
    if "deposit" in s:
        return "security_deposit"
    if "liab" in s:
        return "liability_cap"
    if re.search(r"\brent\b", s):
        return "rent"
    if "fee" in s:
        return "monthly_fee"
    return "amount"


def percentage_role(sentence: str) -> str:
    s = sentence.lower()
    if "renew" in s:
        return "renewal_rent_cap"
    if "escalat" in s or "increase" in s:
        return "escalation"
    if "interest" in s:
        return "interest_rate"
    return "percentage"


# --------------------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------------------
def extract_durations(text: str) -> list[dict[str, Any]]:
    """'thirty (30) days' → {'value': 30, 'unit': 'day', 'days': 30, 'display': '30 days', ...}."""
    results = []
    for match in DURATION_RE.finditer(text):
        number = match.group(2) or match.group(4)
        unit = (match.group(3) or match.group(5)).lower()
        value = int(number)
        results.append({"value": value, "unit": unit, "days": value * _UNIT_TO_DAYS[unit],
                        "display": f"{value} {unit}{'s' if value != 1 else ''}",
                        "start": match.start(), "end": match.end(), "matched": match.group(0)})
    return results


def extract_amounts(text: str) -> list[dict[str, Any]]:
    """'INR 4,00,000' → {'value': 400000.0, 'display': 'INR 4,00,000'}."""
    results = []
    for match in AMOUNT_RE.finditer(text):
        try:
            value = parse_indian_number(match.group(1).rstrip(","))
        except ValueError:
            continue
        results.append({"value": value, "display": f"INR {format_inr(value)}",
                        "start": match.start(), "end": match.end(), "matched": match.group(0)})
    return results


def extract_percentages(text: str) -> list[dict[str, Any]]:
    results = []
    for match in PERCENT_RE.finditer(text):
        value = float(match.group(1) or match.group(2))
        shown = f"{value:g}%"
        results.append({"value": value, "display": shown, "start": match.start(), "end": match.end(),
                        "matched": match.group(0)})
    return results


def extract_jurisdictions(text: str) -> list[dict[str, Any]]:
    results = []
    for match in JURISDICTION_RE.finditer(text):
        city = match.group(1)
        state = match.group(2)
        results.append({"value": city, "display": f"{city}, {state}" if state else city,
                        "start": match.start(), "end": match.end(), "matched": match.group(0)})
    return results


def extract_parties(clauses: list[Clause]) -> list[dict[str, str]]:
    """Defined party terms from the preamble, e.g. ('Client', 'Acme Analytics Pvt. Ltd.')."""
    preamble = next((c for c in clauses if c["clause_title"] == "Preamble"), None)
    source = preamble["text"] if preamble else (clauses[0]["text"] if clauses else "")
    parties: list[dict[str, str]] = []
    for match in DEFINED_PARTY_RE.finditer(source):
        term = match.group(1).strip()
        if term not in config.KNOWN_PARTY_WORDS or any(p["role"] == term for p in parties):
            continue
        window = source[max(0, match.start() - 400):match.start()]
        names = LEGAL_NAME_RE.findall(window)
        legal_name = names[-1].strip() if names else term
        legal_name = re.sub(r"^(?:And|Between|By)\s+", "", legal_name)
        parties.append({"role": term, "name": legal_name})
    if not parties:  # no preamble definitions: fall back to party words used with "shall"
        found = []
        for clause in clauses:
            for word in config.KNOWN_PARTY_WORDS:
                if re.search(rf"\b{word}\s+shall\b", clause["text"]) and word not in found:
                    found.append(word)
        parties = [{"role": word, "name": word} for word in found]
    return parties


def extract_entities(clauses: list[Clause], doc_id: str) -> list[dict[str, Any]]:
    """Every amount / duration / percentage / jurisdiction, with its role, clause and sentence."""
    entities: list[dict[str, Any]] = []
    for clause in clauses:
        for sentence in split_sentences(clause["text"]):
            found: list[tuple[str, dict[str, Any], str]] = []
            for item in extract_amounts(sentence):
                found.append(("Amount", item, amount_role(sentence)))
            for item in extract_durations(sentence):
                found.append(("Duration", item, duration_role(sentence, item["start"], item["end"])))
            for item in extract_percentages(sentence):
                found.append(("Percentage", item, percentage_role(sentence)))
            for item in extract_jurisdictions(sentence):
                found.append(("Jurisdiction", item, "jurisdiction"))
            for entity_type, item, role in found:
                entities.append({
                    "entity_id": f"{entity_type.lower()}:{clause['clause_id']}:{len(entities)}",
                    "type": entity_type, "role": role, "value": item["value"],
                    "unit": item.get("unit", ""), "days": item.get("days"),
                    "display": item["display"], "matched": item["matched"],
                    "doc_id": doc_id, "clause_id": clause["clause_id"],
                    "clause_number": clause["clause_number"], "clause_title": clause["clause_title"],
                    "sentence": sentence,
                })
    return entities


def extract_obligations(clauses: list[Clause], parties: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Sentences of the form 'The <Party> shall …' become obligation nodes."""
    party_words = [p["role"] for p in parties] or config.KNOWN_PARTY_WORDS
    pattern = re.compile(rf"\b(?:the\s+)?({'|'.join(map(re.escape, party_words))})\s+shall\s+(?:also\s+)?(.+)",
                         re.IGNORECASE)
    obligations = []
    for clause in clauses:
        if clause["clause_title"] == "Preamble":
            continue
        for sentence in split_sentences(clause["text"]):
            match = pattern.search(sentence)
            if not match:
                continue
            party = next(p for p in party_words if p.lower() == match.group(1).lower())
            action = match.group(2).rstrip(".")
            short = action if len(action) <= 70 else action[:67].rsplit(" ", 1)[0] + "…"
            obligations.append({"obligation_id": f"obl:{clause['clause_id']}:{len(obligations)}",
                                "party": party, "text": sentence, "label": f"{party} shall {short}",
                                "clause_id": clause["clause_id"], "clause_number": clause["clause_number"],
                                "clause_title": clause["clause_title"]})
    return obligations


# --------------------------------------------------------------------------------------
# Inconsistency rules
# --------------------------------------------------------------------------------------
def _inconsistency(rule_id: str, rule_name: str, first: dict[str, Any], second: dict[str, Any],
                   value_a: str, value_b: str, explanation: str, severity: str = "Medium") -> dict[str, Any]:
    return {
        "rule_id": rule_id, "rule_name": rule_name, "doc_id": first["doc_id"],
        "clause_a_id": first["clause_id"], "clause_a_number": first["clause_number"],
        "clause_a_title": first["clause_title"], "quote_a": first["sentence"], "value_a": value_a,
        "clause_b_id": second["clause_id"], "clause_b_number": second["clause_number"],
        "clause_b_title": second["clause_title"], "quote_b": second["sentence"], "value_b": value_b,
        "explanation": explanation, "severity": severity,
    }


def find_inconsistencies(entities: list[dict[str, Any]], doc_id: str) -> list[dict[str, Any]]:
    """Run rules R1–R4 on ONE document's entities."""
    issues: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def add(issue: dict[str, Any]) -> None:
        key = (issue["rule_id"], *sorted([issue["clause_a_id"], issue["clause_b_id"]]))
        if key not in seen:
            seen.add(key)
            issues.append(issue)

    # R1 — payment timing: the deadline to pay and the point at which late interest starts must agree.
    timing = [e for e in entities if e["type"] == "Duration" and e["role"] in PAYMENT_TIMING_ROLES]
    for index, first in enumerate(timing):
        for second in timing[index + 1:]:
            if first["clause_id"] != second["clause_id"] and abs(first["days"] - second["days"]) > 0.01:
                add(_inconsistency(
                    "R1", "Payment-timing conflict", first, second, first["display"], second["display"],
                    f"§{first['clause_number']} {first['clause_title']} gives {first['display']} "
                    f"({first['role'].replace('_', ' ')}) but §{second['clause_number']} "
                    f"{second['clause_title']} uses {second['display']} ({second['role'].replace('_', ' ')}). "
                    "A payer could be charged late-payment interest before the payment is actually due.",
                ))

    # R2 — deposit arithmetic: "six (6) months' Rent, being INR 9,00,000" must equal 6 × monthly rent.
    rents = [e for e in entities if e["type"] == "Amount" and e["role"] in ("rent", "monthly_fee")]
    multipliers = [e for e in entities if e["type"] == "Duration" and e["role"] == "months_multiplier"]
    for multiplier in multipliers:
        deposits = [e for e in entities if e["type"] == "Amount" and e["role"] == "security_deposit"
                    and e["clause_id"] == multiplier["clause_id"]]
        for deposit in deposits:
            for rent in rents:
                if rent["clause_id"] == deposit["clause_id"]:
                    continue
                expected = multiplier["value"] * rent["value"]
                if abs(expected - deposit["value"]) > 1:
                    add(_inconsistency(
                        "R2", "Deposit arithmetic mismatch", rent, deposit, rent["display"], deposit["display"],
                        f"§{deposit['clause_number']} {deposit['clause_title']} says the deposit equals "
                        f"{multiplier['value']} months' rent, being {deposit['display']}, but "
                        f"§{rent['clause_number']} {rent['clause_title']} sets rent at {rent['display']}; "
                        f"{multiplier['value']} x {rent['display']} = INR {format_inr(expected)}. "
                        "The two clauses cannot both be right.",
                    ))

    # R3 — same role, different values in different clauses (fees, rent, deposit, cap, term, lock-in…).
    by_role: dict[str, list[dict[str, Any]]] = {}
    for entity in entities:
        if entity["role"] in R3_ROLES and entity["type"] in ("Amount", "Duration"):
            by_role.setdefault(entity["role"], []).append(entity)
    for role, items in by_role.items():
        for index, first in enumerate(items):
            for second in items[index + 1:]:
                first_value = first["days"] if first["type"] == "Duration" else first["value"]
                second_value = second["days"] if second["type"] == "Duration" else second["value"]
                if first["clause_id"] != second["clause_id"] and abs(first_value - second_value) > 0.01:
                    add(_inconsistency(
                        "R3", "Same-role value conflict", first, second, first["display"], second["display"],
                        f"The {role.replace('_', ' ')} is {first['display']} in §{first['clause_number']} "
                        f"{first['clause_title']} but {second['display']} in §{second['clause_number']} "
                        f"{second['clause_title']}.",
                    ))

    # R4 — more than one court city named in the same document.
    courts = [e for e in entities if e["type"] == "Jurisdiction"]
    for index, first in enumerate(courts):
        for second in courts[index + 1:]:
            if first["value"] != second["value"]:
                add(_inconsistency(
                    "R4", "Jurisdiction conflict", first, second, first["display"], second["display"],
                    f"Courts at {first['display']} (§{first['clause_number']}) and courts at "
                    f"{second['display']} (§{second['clause_number']}) are both named; it is unclear "
                    "where disputes must be filed.",
                ))

    for number, issue in enumerate(issues, start=1):
        issue["inconsistency_id"] = f"KG-{doc_id}-{number}"
    return issues


# --------------------------------------------------------------------------------------
# Graph construction
# --------------------------------------------------------------------------------------
def build_graph(clauses: list[Clause], doc_id: str, entities: list[dict[str, Any]],
                parties: list[dict[str, str]], obligations: list[dict[str, Any]]) -> nx.MultiDiGraph:
    """Nodes: Party, Clause, Amount, Duration, Percentage, Jurisdiction, Obligation.
    Edges: MENTIONS, HAS_OBLIGATION, DEFINED_IN, APPLIES_TO."""
    graph = nx.MultiDiGraph(doc_id=doc_id)
    preamble_id = next((c["clause_id"] for c in clauses if c["clause_title"] == "Preamble"), None)

    for clause in clauses:
        graph.add_node(clause["clause_id"], type="Clause", label=f"§{clause['clause_number']} {clause['clause_title']}",
                       title=clause["text"][:300])
    for party in parties:
        node_id = f"party:{party['role']}"
        graph.add_node(node_id, type="Party", label=party["role"], title=party["name"])
        if preamble_id:
            graph.add_edge(node_id, preamble_id, relation="DEFINED_IN")

    for entity in entities:
        node_id = f"jurisdiction:{entity['value']}" if entity["type"] == "Jurisdiction" else entity["entity_id"]
        graph.add_node(node_id, type=entity["type"], label=entity["display"],
                       title=f"role: {entity['role']}\n{entity['sentence']}", role=entity["role"])
        graph.add_edge(entity["clause_id"], node_id, relation="MENTIONS")
        for party in parties:
            if re.search(rf"\b{re.escape(party['role'])}\b", entity["sentence"]):
                graph.add_edge(node_id, f"party:{party['role']}", relation="APPLIES_TO")
                break

    for obligation in obligations:
        graph.add_node(obligation["obligation_id"], type="Obligation", label=obligation["label"][:40] + "…",
                       title=obligation["text"])
        if graph.has_node(f"party:{obligation['party']}"):
            graph.add_edge(f"party:{obligation['party']}", obligation["obligation_id"], relation="HAS_OBLIGATION")
        graph.add_edge(obligation["obligation_id"], obligation["clause_id"], relation="DEFINED_IN")
    return graph


def graph_to_node_link(graph: nx.MultiDiGraph) -> dict[str, Any]:
    """JSON-friendly representation stored in the LangGraph state."""
    try:
        return nx.node_link_data(graph, edges="links")
    except TypeError:  # older networkx without the `edges` keyword
        return nx.node_link_data(graph)


def graph_from_node_link(data: dict[str, Any]) -> nx.MultiDiGraph:
    try:
        return nx.node_link_graph(data, directed=True, multigraph=True, edges="links")
    except TypeError:
        return nx.node_link_graph(data, directed=True, multigraph=True)


def build_knowledge_graph(clauses: list[Clause], doc_id: str) -> dict[str, Any]:
    """Full KG for one document: entities, parties, obligations, graph and inconsistencies."""
    parties = extract_parties(clauses)
    entities = extract_entities(clauses, doc_id)
    obligations = extract_obligations(clauses, parties)
    graph = build_graph(clauses, doc_id, entities, parties, obligations)
    inconsistencies = find_inconsistencies(entities, doc_id)
    logger.info("[KG] doc %s: %d nodes, %d edges, %d entities, %d inconsistencies",
                doc_id, graph.number_of_nodes(), graph.number_of_edges(), len(entities), len(inconsistencies))
    return {"doc_id": doc_id, "graph": graph_to_node_link(graph), "entities": entities, "parties": parties,
            "obligations": obligations, "inconsistencies": inconsistencies,
            "stats": {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges()}}


def entity_diff(entities_a: list[dict[str, Any]], entities_b: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cross-document table: role → value(s) in A vs value(s) in B (ignores 'other' roles)."""
    def collect(entities: list[dict[str, Any]]) -> dict[tuple[str, str], list[str]]:
        table: dict[tuple[str, str], list[str]] = {}
        for entity in entities:
            if entity["role"] in ("other", "amount", "percentage"):
                continue
            label = f"{entity['display']} (§{entity['clause_number']})"
            table.setdefault((entity["role"], entity["type"]), [])
            if label not in table[(entity["role"], entity["type"])]:
                table[(entity["role"], entity["type"])].append(label)
        return table

    def values_only(labels: list[str]) -> set[str]:
        return {label.rsplit(" (§", 1)[0] for label in labels}

    table_a, table_b = collect(entities_a), collect(entities_b)
    rows = []
    for key in sorted(set(table_a) | set(table_b)):
        a_labels, b_labels = table_a.get(key, []), table_b.get(key, [])
        if not a_labels:
            status = "only in B"
        elif not b_labels:
            status = "only in A"
        elif values_only(a_labels) == values_only(b_labels):
            status = "same"
        else:
            status = "changed"
        rows.append({"role": key[0], "type": key[1], "doc_a": "; ".join(a_labels) or "—",
                     "doc_b": "; ".join(b_labels) or "—", "status": status})
    return rows


# --------------------------------------------------------------------------------------
# Visualisation
# --------------------------------------------------------------------------------------
def render_pyvis(graph_data: dict[str, Any] | nx.MultiDiGraph, height: str = "620px") -> str:
    """Interactive HTML (physics on, colour-coded by node type). Falls back to plotly on error."""
    graph = graph_data if isinstance(graph_data, nx.Graph) else graph_from_node_link(graph_data)
    try:
        from pyvis.network import Network

        net = Network(height=height, width="100%", directed=True, cdn_resources="in_line", bgcolor="#ffffff")
        for node_id, attrs in graph.nodes(data=True):
            node_type = attrs.get("type", "Clause")
            net.add_node(str(node_id), label=str(attrs.get("label", node_id)), title=str(attrs.get("title", "")),
                         color=NODE_COLORS.get(node_type, "#999999"),
                         shape="box" if node_type == "Clause" else "dot",
                         size=28 if node_type == "Party" else 14)
        for source, target, attrs in graph.edges(data=True):
            net.add_edge(str(source), str(target), title=attrs.get("relation", ""), label=attrs.get("relation", ""),
                         font={"size": 8}, arrows="to")
        net.toggle_physics(True)
        return net.generate_html(notebook=False)
    except Exception as exc:  # pragma: no cover - only when pyvis breaks
        logger.warning("[KG] pyvis failed (%s); falling back to plotly", exc)
        return plotly_graph_figure(graph).to_html(include_plotlyjs="cdn", full_html=True)


def plotly_graph_figure(graph_data: dict[str, Any] | nx.MultiDiGraph):
    """Static plotly network drawing (fallback when pyvis is unavailable)."""
    import plotly.graph_objects as go

    graph = graph_data if isinstance(graph_data, nx.Graph) else graph_from_node_link(graph_data)
    positions = nx.spring_layout(nx.Graph(graph), seed=42)
    edge_x, edge_y = [], []
    for source, target in graph.edges():
        edge_x += [positions[source][0], positions[target][0], None]
        edge_y += [positions[source][1], positions[target][1], None]
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line={"width": 0.6, "color": "#bbb"},
                                hoverinfo="none", showlegend=False))
    for node_type, color in NODE_COLORS.items():
        nodes = [n for n, a in graph.nodes(data=True) if a.get("type") == node_type]
        if nodes:
            figure.add_trace(go.Scatter(
                x=[positions[n][0] for n in nodes], y=[positions[n][1] for n in nodes], mode="markers",
                name=node_type, marker={"size": 12, "color": color},
                text=[graph.nodes[n].get("label", n) for n in nodes], hoverinfo="text"))
    figure.update_layout(height=600, xaxis={"visible": False}, yaxis={"visible": False},
                         margin={"l": 10, "r": 10, "t": 10, "b": 10})
    return figure


if __name__ == "__main__":
    from document_parser import load_and_split

    for pair in config.SAMPLE_PAIRS.values():
        for version in ("v1", "v2"):
            kg = build_knowledge_graph(load_and_split(config.SAMPLE_DATA_DIR / pair / f"{version}.txt", "B"), "B")
            print(f"\n=== {pair} {version}: {kg['stats']} parties={kg['parties']}")
            for entity in kg["entities"]:
                print(f"   {entity['type']:<12} {entity['display']:<16} role={entity['role']:<22} §{entity['clause_number']}")
            for issue in kg["inconsistencies"]:
                print(f"   !! {issue['rule_id']} {issue['explanation']}")
