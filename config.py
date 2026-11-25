"""
config.py — Central settings for the AI Contract Analyzer.

Every other module imports its knobs from here: model names, retrieval weights,
thresholds, the severity rubric and the mandatory NOT-LEGAL-ADVICE disclaimer.
Keeping them in one place means you can tune the system (or explain it in a viva)
without hunting through the code.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent
SAMPLE_DATA_DIR: Path = PROJECT_ROOT / "sample_data"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

SAMPLE_PAIRS: dict[str, str] = {
    "Software Services Agreement": "pair1_software_services",
    "Commercial Lease Agreement": "pair2_commercial_lease",
}

# Banner printed on every synthetic file; the parser strips it out again.
SYNTHETIC_BANNER: str = "SYNTHETIC SAMPLE CONTRACT — FOR ACADEMIC DEMONSTRATION ONLY"

# --------------------------------------------------------------------------------------
# Mandatory disclaimer (used verbatim in the UI banner and at the top + bottom of reports)
# --------------------------------------------------------------------------------------
DISCLAIMER_BODY: str = (
    "This tool is an academic demonstration of AI and deep-learning techniques. "
    "Its output is generated automatically, may be incomplete or incorrect, and must not be "
    "relied upon as legal advice or as a substitute for review by a qualified lawyer. "
    "Always have contracts reviewed by a licensed legal professional before signing or acting on them."
)
DISCLAIMER: str = "⚠️ **NOT LEGAL ADVICE.** " + DISCLAIMER_BODY
# Plain version for places that cannot render Markdown or emoji (PDF default fonts, console).
DISCLAIMER_PLAIN: str = "NOT LEGAL ADVICE. " + DISCLAIMER_BODY

# --------------------------------------------------------------------------------------
# Neural models (both are small; they run fine on CPU)
# --------------------------------------------------------------------------------------
# Bi-encoder: turns each clause into a 384-dimensional vector (an "embedding").
EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
# Cross-encoder: reads two clauses together and outputs one relevance score.
CROSS_ENCODER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# --------------------------------------------------------------------------------------
# Retrieval + alignment settings
# --------------------------------------------------------------------------------------
TOP_K: int = 5                 # candidates taken from dense search AND from BM25
RRF_K: int = 60                # Reciprocal Rank Fusion constant (standard value from the RRF paper)
W_DENSE: float = 0.50          # weight of bi-encoder cosine similarity
W_CE: float = 0.35             # weight of cross-encoder score (sigmoid of the logit)
W_TITLE: float = 0.15          # weight of cosine similarity between clause titles
# Combined score needed to call two clauses "the same clause". Tuned on the samples:
# worst TRUE changed pair = 0.949, best WRONG pair left after one-to-one matching = 0.811
# (Renewal Option vs Redevelopment: the ms-marco cross-encoder saturates near 1.0 for any two
# lease clauses). 0.88 sits halfway, giving a ~0.07 safety margin on both sides.
MATCH_THRESHOLD: float = 0.88

# --------------------------------------------------------------------------------------
# LLM settings (provider/model are read from .env; these are defaults)
# --------------------------------------------------------------------------------------
DEFAULT_GROQ_MODEL: str = "llama-3.3-70b-versatile"
DEFAULT_OPENAI_MODEL: str = "gpt-4o-mini"
LLM_TEMPERATURE: float = 0.0   # 0 = deterministic, no creative "guessing"
LLM_TIMEOUT_SECONDS: float = 60.0
LLM_MAX_RETRIES: int = 3
LLM_BACKOFF_BASE_SECONDS: float = 2.0

# --------------------------------------------------------------------------------------
# Agent workflow
# --------------------------------------------------------------------------------------
MAX_CRITIC_RETRIES: int = 1    # how many times the Critic may send findings back to the Analyzer

# --------------------------------------------------------------------------------------
# Severity rubric
# --------------------------------------------------------------------------------------
SEVERITY_ORDER: dict[str, int] = {"Low": 1, "Medium": 2, "High": 3}
SEVERITY_WEIGHTS: dict[str, int] = {"High": 3, "Medium": 2, "Low": 1}
# Overall risk = sum of weights. Score >= HIGH -> "High", >= MEDIUM -> "Medium", else "Low".
OVERALL_RISK_THRESHOLDS: dict[str, int] = {"High": 9, "Medium": 4}
SEVERITY_COLORS: dict[str, str] = {"High": "#DC3545", "Medium": "#FD7E14", "Low": "#198754"}

SEVERITY_RUBRIC: dict[str, list[str]] = {
    "High": [
        "Liability or indemnity changes",
        "Removal of a protective clause (confidentiality, renewal, data protection)",
        "New unilateral termination or suspension rights",
        "Structural or major cost shifted onto one party",
        "Anything that operates during a lock-in period",
    ],
    "Medium": [
        "Payment timing",
        "Fee / rent amount",
        "Jurisdiction or governing law",
        "Notice periods",
        "Escalation",
    ],
    "Low": ["Wording or formatting with no change in obligations"],
}

# Keyword lists used by rule_analyzer.py to apply the rubric above.
HIGH_RISK_TOPIC_KEYWORDS: list[str] = ["liabil", "indemn"]
PROTECTIVE_CLAUSE_KEYWORDS: list[str] = [
    "confidential", "renew", "data protection", "indemn", "insurance", "liabil", "warrant",
]
UNILATERAL_RIGHT_KEYWORDS: list[str] = ["terminat", "suspend"]
UNILATERAL_QUALIFIERS: list[str] = [
    "sole discretion", "at any time", "immediate effect", "without liability", "no compensation",
]
LOCK_IN_KEYWORDS: list[str] = ["lock-in", "lock in"]
COST_SHIFT_KEYWORDS: list[str] = ["structural", "repair", "cost", "insurance", "tax"]
MEDIUM_TOPIC_KEYWORDS: dict[str, list[str]] = {
    "payment": ["payment", "invoice", "fee", "pay "],
    "rent": ["rent"],
    "deposit": ["deposit"],
    "jurisdiction": ["jurisdiction", "governing law", "courts"],
    "notice": ["notice"],
    "escalation": ["escalat"],
    "term": ["term", "renewal"],
}

# Party words the analyzer looks for when checking who "shall" do something.
KNOWN_PARTY_WORDS: list[str] = [
    "Client", "Vendor", "Lessor", "Lessee", "Licensor", "Licensee", "Buyer", "Seller",
    "Supplier", "Customer", "Contractor", "Company", "Employer", "Employee", "Landlord", "Tenant",
]

# --------------------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------------------
# Keep Chroma quiet and offline-friendly.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
