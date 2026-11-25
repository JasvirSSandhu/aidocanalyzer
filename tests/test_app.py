"""
test_app.py — Drives the Streamlit app headlessly with streamlit.testing.v1.AppTest:
the page renders without exceptions, the disclaimer banner is present, and loading a
sample + clicking Run produces the metrics and the six result tabs.
"""

from __future__ import annotations

import os

import pytest
from streamlit.testing.v1 import AppTest

import config

APP_PATH = config.PROJECT_ROOT / "app.py"


def _all_markdown(at: AppTest) -> str:
    return "\n".join(str(m.value) for m in at.markdown)


def test_app_renders_with_disclaimer() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=300)
    at.run()
    assert not at.exception
    assert config.DISCLAIMER_BODY in _all_markdown(at)
    assert "NOT LEGAL ADVICE" in _all_markdown(at)
    assert at.button(key="run_analysis").disabled  # nothing loaded yet


@pytest.mark.parametrize("pair_label", list(config.SAMPLE_PAIRS))
def test_load_sample_and_run(pair_label: str) -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=300)
    at.run()
    at.selectbox(key="sample_pair").set_value(pair_label).run()
    at.selectbox(key="sample_format").set_value("PDF").run()
    at.button(key="load_sample").click().run()
    assert not at.exception
    assert not at.button(key="run_analysis").disabled

    at.button(key="run_analysis").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 6
    labels = [m.label for m in at.metric]
    for expected in ("✏️ Changed", "➖ Missing", "➕ Added", "⚠️ Inconsistencies", "🔴 High severity"):
        assert expected in labels
    values = {m.label: m.value for m in at.metric}
    assert values["➖ Missing"] == "1" and values["➕ Added"] == "1" and values["⚠️ Inconsistencies"] == "1"
    assert "Overall Risk" in _all_markdown(at)
    assert config.DISCLAIMER_BODY in _all_markdown(at)  # banner still there after the run

    # switching the KG document re-runs the script but must not re-run the analysis
    at.radio(key="kg_doc").set_value("Doc B — Revised").run()
    assert not at.exception
    assert len(at.tabs) == 6


@pytest.mark.skipif(not os.getenv("GROQ_API_KEY") or os.getenv("LLM_PROVIDER") == "mock",
                    reason="live LLM smoke test needs GROQ_API_KEY and LLM_PROVIDER != mock")
def test_live_groq_smoke() -> None:  # pragma: no cover - optional
    from llm_client import LLMClient

    client = LLMClient("groq", api_key=os.environ["GROQ_API_KEY"])
    data = client.complete_json("You are a test.", "Return ok=true.", '{"ok": true}')
    assert isinstance(data, dict)
