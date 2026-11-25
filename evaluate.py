"""
evaluate.py — Measures detection quality against the ground truth in expected.json.

Runs both sample pairs in all three formats (txt / pdf / docx) and prints precision,
recall and F1 for each category: changed, missing, added, inconsistency.

    precision = correct detections / all detections      ("how many alarms were real?")
    recall    = correct detections / all planted items   ("how many real issues did we catch?")
    F1        = harmonic mean of the two

Usage:
    python evaluate.py          # offline mock mode (deterministic, default)
    python evaluate.py --llm    # use the LLM configured in .env
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any

import config

CATEGORIES = ("changed", "missing", "added", "inconsistency")


def detected_items(state: dict[str, Any]) -> dict[str, set]:
    """What the pipeline reported, in a form comparable with expected.json."""
    items: dict[str, set] = {c: set() for c in CATEGORIES}
    for f in state.get("findings", []):
        if f["type"] == "changed":
            items["changed"].add((f["clause_a_title"], f["clause_b_title"]))
        elif f["type"] == "missing":
            items["missing"].add(f["clause_a_title"])
        elif f["type"] == "added":
            items["added"].add(f["clause_b_title"])
        elif f["type"] == "inconsistency":
            items["inconsistency"].add((f.get("rule_id"), frozenset([f["clause_a_title"], f["clause_b_title"]])))
    return items


def expected_items(expected: dict[str, Any]) -> dict[str, set]:
    return {
        "changed": {(c["a"], c["b"]) for c in expected["changed"]},
        "missing": {m["title"] for m in expected["missing"]},
        "added": {a["title"] for a in expected["added"]},
        "inconsistency": {(i["rule"], frozenset(i["clauses"])) for i in expected["inconsistencies"]},
    }


def compare(detected: dict[str, set], expected: dict[str, set]) -> dict[str, dict[str, float]]:
    scores = {}
    for category in CATEGORIES:
        tp = len(detected[category] & expected[category])
        fp = len(detected[category] - expected[category])
        fn = len(expected[category] - detected[category])
        precision = tp / (tp + fp) if tp + fp else 1.0
        recall = tp / (tp + fn) if tp + fn else 1.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores[category] = {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}
    return scores


def severity_failures(state: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """Findings whose severity is below the min_severity in expected.json."""
    order = config.SEVERITY_ORDER
    minimums: dict[tuple, str] = {}
    for c in expected["changed"]:
        minimums[("changed", c["a"])] = c["min_severity"]
    for m in expected["missing"]:
        minimums[("missing", m["title"])] = m["min_severity"]
    for a in expected["added"]:
        minimums[("added", a["title"])] = a["min_severity"]
    for i in expected["inconsistencies"]:
        minimums[("inconsistency", i["rule"])] = i["min_severity"]
    failures = []
    for f in state.get("findings", []):
        key = (f["type"], f.get("rule_id") if f["type"] == "inconsistency" else
               (f["clause_b_title"] if f["type"] == "added" else f["clause_a_title"]))
        wanted = minimums.get(key)
        if wanted and order[f["severity"]] < order[wanted]:
            failures.append(f"{f['finding_id']} {key}: {f['severity']} < {wanted}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Precision / recall of the contract analyzer")
    parser.add_argument("--llm", action="store_true", help="use the LLM from .env instead of mock mode")
    args = parser.parse_args()
    if not args.llm:
        os.environ["LLM_PROVIDER"] = "mock"
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING)

    from document_parser import load_document
    from graph import run_pipeline
    from llm_client import get_llm

    llm = get_llm()
    print(f"LLM mode: {llm.label}\n")
    totals = {c: {"tp": 0, "fp": 0, "fn": 0} for c in CATEGORIES}
    header = f"{'pair':<26}{'fmt':<6}" + "".join(f"{c:>16}" for c in CATEGORIES) + "   severity"
    print(header)
    print("-" * len(header))
    all_ok = True
    for folder in config.SAMPLE_PAIRS.values():
        expected = json.loads((config.SAMPLE_DATA_DIR / folder / "expected.json").read_text(encoding="utf-8"))
        for fmt in ("txt", "pdf", "docx"):
            text_a = load_document(config.SAMPLE_DATA_DIR / folder / f"v1.{fmt}")
            text_b = load_document(config.SAMPLE_DATA_DIR / folder / f"v2.{fmt}")
            state = run_pipeline(text_a, text_b, f"v1.{fmt}", f"v2.{fmt}", settings={"save_reports": False}, llm=llm)
            scores = compare(detected_items(state), expected_items(expected))
            sev = severity_failures(state, expected)
            all_ok &= not sev and all(s["f1"] == 1.0 for s in scores.values())
            cells = "".join(f"{'P=%.2f R=%.2f' % (s['precision'], s['recall']):>16}" for s in scores.values())
            print(f"{folder:<26}{fmt:<6}{cells}   {'ok' if not sev else '; '.join(sev)}")
            for category, s in scores.items():
                for key in ("tp", "fp", "fn"):
                    totals[category][key] += s[key]

    print("\nOverall (all pairs × all formats)")
    print(f"{'category':<16}{'TP':>5}{'FP':>5}{'FN':>5}{'precision':>12}{'recall':>9}{'F1':>7}")
    for category, t in totals.items():
        precision = t["tp"] / (t["tp"] + t["fp"]) if t["tp"] + t["fp"] else 1.0
        recall = t["tp"] / (t["tp"] + t["fn"]) if t["tp"] + t["fn"] else 1.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        print(f"{category:<16}{t['tp']:>5}{t['fp']:>5}{t['fn']:>5}{precision:>12.0%}{recall:>9.0%}{f1:>7.2f}")
    print("\nRESULT:", "all planted items found with no false positives and correct severities" if all_ok
          else "some items were missed, wrongly flagged or under-rated (see above)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
