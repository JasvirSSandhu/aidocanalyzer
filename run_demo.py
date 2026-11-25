"""
run_demo.py — Command-line demo: runs the full agent pipeline on a sample contract pair,
prints a coloured summary and saves the Markdown / PDF / JSON reports.

This is the backup demo if the browser misbehaves during the exam:

    python run_demo.py --pair 1 --format pdf
    python run_demo.py --pair 2 --format docx --mock
    python run_demo.py --doc-a my_old.pdf --doc-b my_new.pdf
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import config

COLORS = {"High": "\033[91m", "Medium": "\033[93m", "Low": "\033[92m", "bold": "\033[1m", "dim": "\033[2m",
          "cyan": "\033[96m", "reset": "\033[0m"}


def color(text: str, name: str) -> str:
    return f"{COLORS.get(name, '')}{text}{COLORS['reset']}"


def main() -> int:
    parser = argparse.ArgumentParser(description="AI Contract Analyzer — command-line demo")
    parser.add_argument("--pair", type=int, choices=[1, 2], default=1, help="sample pair (1 = software, 2 = lease)")
    parser.add_argument("--format", choices=["txt", "pdf", "docx"], default="pdf", help="sample file format")
    parser.add_argument("--doc-a", help="path to your own baseline contract (overrides --pair)")
    parser.add_argument("--doc-b", help="path to your own revised contract")
    parser.add_argument("--mock", action="store_true", help="force offline mock mode (no LLM)")
    parser.add_argument("--verbose", action="store_true", help="show agent log lines as they happen")
    args = parser.parse_args()

    try:  # make ANSI colours work in the classic Windows console
        import colorama

        colorama.just_fix_windows_console()
    except Exception:
        pass
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.mock:
        os.environ["LLM_PROVIDER"] = "mock"
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    for noisy in ("httpx", "chromadb", "sentence_transformers", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    from document_parser import DocumentError, load_document
    from graph import NODE_LABELS, run_pipeline
    from llm_client import get_llm

    if args.doc_a or args.doc_b:
        if not (args.doc_a and args.doc_b):
            parser.error("--doc-a and --doc-b must be given together")
        path_a, path_b = Path(args.doc_a), Path(args.doc_b)
        report_name = f"{path_a.stem}_vs_{path_b.stem}"
    else:
        folder = list(config.SAMPLE_PAIRS.values())[args.pair - 1]
        path_a = config.SAMPLE_DATA_DIR / folder / f"v1.{args.format}"
        path_b = config.SAMPLE_DATA_DIR / folder / f"v2.{args.format}"
        report_name = f"{folder}_{args.format}"
        if not path_a.exists():
            print("Sample data not found — generating it now…")
            import data_generator

            data_generator.generate_all()

    try:
        text_a, text_b = load_document(path_a), load_document(path_b)
    except DocumentError as exc:
        print(color(f"Error: {exc}", "High"))
        return 1

    llm = get_llm()
    print(color("\n" + "=" * 78, "dim"))
    print(color(" AI CONTRACT ANALYZER — command-line demo", "bold"))
    print(color("=" * 78, "dim"))
    print(color(config.DISCLAIMER_PLAIN, "High"))
    print(f"\n Doc A (baseline): {path_a}\n Doc B (revised):  {path_b}\n LLM mode: {llm.label}\n")
    print(" Loading neural models (first run downloads ~200 MB)…")

    started = time.time()

    def on_update(node: str, update: dict) -> None:
        timing = next(iter((update.get("agent_timings") or {}).values()), 0.0)
        print(f"   {color('OK', 'Low')}  {NODE_LABELS.get(node, node):<42} {timing:6.2f}s")

    state = run_pipeline(text_a, text_b, path_a.name, path_b.name,
                         settings={"report_name": report_name}, llm=llm, on_update=on_update)

    findings = state["findings"]
    risk = state["overall_risk"]
    print(f"\n Pipeline finished in {time.time() - started:.1f}s")
    print(color(f"\n OVERALL RISK: {risk}  (score {state['risk_score']})", risk))
    counts = {k: sum(f["type"] == k for f in findings) for k in ("changed", "missing", "added", "inconsistency")}
    print(f" Changed: {counts['changed']}   Missing: {counts['missing']}   Added: {counts['added']}   "
          f"Inconsistencies: {counts['inconsistency']}   Rejected by critic: {len(state.get('rejected_findings', []))}\n")

    for f in findings:
        refs = " <-> ".join(x for x in (f.get("clause_a_ref"), f.get("clause_b_ref")) if x)
        title = f.get("clause_a_title") or f.get("clause_b_title")
        print(f" {color(f['severity'].upper().ljust(6), f['severity'])} {f['finding_id']} "
              f"{f['type'].upper():<13} {refs:<12} {title}")
        print(color(f"        {f['summary']}", "dim"))

    print(color("\n Executive summary", "bold"))
    print(f" {state['executive_summary']}\n")
    if state.get("report_paths"):
        print(color(" Reports saved:", "cyan"))
        for kind, path in state["report_paths"].items():
            print(f"   {kind.upper():<4} {path}")
    print(color("\n" + config.DISCLAIMER_PLAIN, "High"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
