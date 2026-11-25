"""
conftest.py — Shared pytest setup.

Forces offline Mock mode for the LLM (so tests never need an API key or internet),
and provides small helpers for locating the sample contracts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

# Must be set before llm_client reads the environment.
os.environ["LLM_PROVIDER"] = "mock"

import config  # noqa: E402

PAIRS = ["pair1_software_services", "pair2_commercial_lease"]
FORMATS = ["txt", "pdf", "docx"]


def sample_path(pair: str, version: str, fmt: str) -> Path:
    return config.SAMPLE_DATA_DIR / pair / f"{version}.{fmt}"


def load_expected(pair: str) -> dict:
    return json.loads((config.SAMPLE_DATA_DIR / pair / "expected.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session", autouse=True)
def ensure_sample_data() -> None:
    """Generate the sample data if it is missing (e.g. on a fresh clone)."""
    if not sample_path(PAIRS[0], "v1", "txt").exists():
        import data_generator

        data_generator.generate_all()
