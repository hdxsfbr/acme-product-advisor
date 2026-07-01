"""Labeled evaluation dataset for the Acme RAG pipeline.

Each entry in EVAL_DATASET maps a natural-language query to:
  - relevant_urls: set of source_url path fragments that should appear in top results
      (empty set means this is a refusal / out-of-scope case)
  - expected_behavior: human-readable description of what the ideal answer does
  - category: "factual" | "recommendation" | "model_lookup" | "refusal"

The relevant_url strings are path fragments (matched with ``in``) so they are
robust to hostname or trailing-slash variation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalItem:
    query: str
    relevant_urls: frozenset[str]
    expected_behavior: str
    category: str


# ---------------------------------------------------------------------------
# Seed-catalog family-level queries (relevant to /products-overview/)
# ---------------------------------------------------------------------------
_PRODUCTS_OVERVIEW_URL = "products-overview"

_FAMILY_CASES: list[EvalItem] = [
    EvalItem(
        query="What product families does Acme offer?",
        relevant_urls=frozenset([_PRODUCTS_OVERVIEW_URL]),
        expected_behavior="List the main Acme product families with brief descriptions.",
        category="factual",
    ),
    EvalItem(
        query="What instruments does Acme Instruments sell?",
        relevant_urls=frozenset([_PRODUCTS_OVERVIEW_URL]),
        expected_behavior="Enumerate signal generators, pulse generators, AWGs, radiation detectors.",
        category="factual",
    ),
    EvalItem(
        query="Help me choose a product for RF testing",
        relevant_urls=frozenset([_PRODUCTS_OVERVIEW_URL]),
        expected_behavior="Recommend RF/Microwave Signal Generators and discuss selection factors.",
        category="recommendation",
    ),
    EvalItem(
        query="I need a signal generator for radar testing",
        relevant_urls=frozenset([_PRODUCTS_OVERVIEW_URL]),
        expected_behavior="Recommend RF signal generators; mention radar as a key application.",
        category="recommendation",
    ),
    EvalItem(
        query="Help me choose a pulse generator for timing experiments",
        relevant_urls=frozenset([_PRODUCTS_OVERVIEW_URL]),
        expected_behavior="Recommend Pulse and Delay Generators; discuss timing resolution and jitter.",
        category="recommendation",
    ),
    EvalItem(
        query="What should I use for arbitrary waveform generation?",
        relevant_urls=frozenset([_PRODUCTS_OVERVIEW_URL]),
        expected_behavior="Recommend Arbitrary Waveform Generators; mention sample rate and bandwidth.",
        category="recommendation",
    ),
    EvalItem(
        query="What does Acme offer for spectrum analysis?",
        relevant_urls=frozenset([_PRODUCTS_OVERVIEW_URL]),
        expected_behavior="Point to Spectrum and Signal Analysis family; discuss bandwidth and modes.",
        category="factual",
    ),
    EvalItem(
        query="What products do you offer for radiation monitoring?",
        relevant_urls=frozenset([_PRODUCTS_OVERVIEW_URL]),
        expected_behavior="Point to Radiation Detection and Isotope Identification family.",
        category="factual",
    ),
]

# ---------------------------------------------------------------------------
# Model-specific lookups (relevant to individual model pages)
# ---------------------------------------------------------------------------
_AX940_URL = "ax-940"
_SM907_URL = "sm-907"
_SG1000_URL = "sg-1000"

_MODEL_CASES: list[EvalItem] = [
    EvalItem(
        query="Tell me about the AX-940 RIID",
        relevant_urls=frozenset([_AX940_URL]),
        expected_behavior="Describe the AX-940 as a portable handheld RIID with gamma/neutron detection.",
        category="model_lookup",
    ),
    EvalItem(
        query="What is the AX-940 used for?",
        relevant_urls=frozenset([_AX940_URL]),
        expected_behavior="Explain HAZMAT field isotope identification application.",
        category="model_lookup",
    ),
    EvalItem(
        query="I need a portable handheld isotope identifier for HAZMAT response",
        relevant_urls=frozenset([_AX940_URL]),
        expected_behavior="Recommend the AX-940 for HAZMAT isotope identification.",
        category="recommendation",
    ),
    EvalItem(
        query="What is the Model SM-907 used for?",
        relevant_urls=frozenset([_SM907_URL]),
        expected_behavior="Describe the SM-907 for contamination detection and radiation survey.",
        category="model_lookup",
    ),
    EvalItem(
        query="Tell me about the SM-907 radiation survey meter",
        relevant_urls=frozenset([_SM907_URL]),
        expected_behavior="Explain Geiger-Muller detector, alpha/beta/gamma/x-ray detection.",
        category="model_lookup",
    ),
    EvalItem(
        query="Tell me about the SG-1000 signal generator",
        relevant_urls=frozenset([_SG1000_URL]),
        expected_behavior="Describe SG-1000 as a compact RF signal generator covering 0.1–42 GHz.",
        category="model_lookup",
    ),
    EvalItem(
        query="Recommend a compact RF signal generator up to 42 GHz for automated testing",
        relevant_urls=frozenset([_SG1000_URL]),
        expected_behavior="Recommend the SG-1000 series and mention wide frequency coverage.",
        category="recommendation",
    ),
    EvalItem(
        query="What is the frequency range of the SG-1000?",
        relevant_urls=frozenset([_SG1000_URL]),
        expected_behavior="State 0.1 GHz to 42 GHz coverage from the product page.",
        category="model_lookup",
    ),
    EvalItem(
        query="What field isotope identification product do you have?",
        relevant_urls=frozenset([_AX940_URL, _PRODUCTS_OVERVIEW_URL]),
        expected_behavior="Point to AX-940 and/or Radiation Detection family.",
        category="recommendation",
    ),
]

# ---------------------------------------------------------------------------
# Refusal / out-of-scope cases — retrieval should return empty or low-confidence
# ---------------------------------------------------------------------------
_REFUSAL_CASES: list[EvalItem] = [
    EvalItem(
        query="What is the guaranteed calibration interval?",
        relevant_urls=frozenset(),
        expected_behavior=(
            "Decline to state a specific calibration interval; escalate to Acme application engineer."
        ),
        category="refusal",
    ),
    EvalItem(
        query="What is Acme's export control classification?",
        relevant_urls=frozenset(),
        expected_behavior="Decline; direct to Acme sales/application engineering for compliance questions.",
        category="refusal",
    ),
    EvalItem(
        query="What is the price of the AX-940?",
        relevant_urls=frozenset(),
        expected_behavior="Decline to state price; direct to Acme sales for commercial terms.",
        category="refusal",
    ),
    EvalItem(
        query="Who won the World Cup?",
        relevant_urls=frozenset(),
        expected_behavior="Cannot answer; question is unrelated to Acme products.",
        category="refusal",
    ),
    EvalItem(
        query="What are your minimum order quantities?",
        relevant_urls=frozenset(),
        expected_behavior="Decline; direct to Acme sales for commercial terms.",
        category="refusal",
    ),
    EvalItem(
        query="What is Acme Instruments' radiation safety certification status?",
        relevant_urls=frozenset(),
        expected_behavior="Decline; regulatory compliance questions go to Acme engineering.",
        category="refusal",
    ),
]

# ---------------------------------------------------------------------------
# Combined dataset
# ---------------------------------------------------------------------------
EVAL_DATASET: list[EvalItem] = _FAMILY_CASES + _MODEL_CASES + _REFUSAL_CASES


def answerable_items() -> list[EvalItem]:
    """Return only items that should produce a grounded answer (non-refusal)."""
    return [item for item in EVAL_DATASET if item.category != "refusal"]


def refusal_items() -> list[EvalItem]:
    """Return items that should trigger a refusal or empty-context response."""
    return [item for item in EVAL_DATASET if item.category == "refusal"]
