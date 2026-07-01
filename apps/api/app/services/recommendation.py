import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Product
from app.schemas import Citation, ProductRecommendation

CATEGORY_TERMS = {
    "RF & Microwave Signal Generators": ["signal generator", "rf", "microwave", "radar", "phase noise", "ghz", "synthesizer", "vector", "cw"],
    "Pulse and Delay Generators": ["pulse", "delay", "timing", "trigger", "channel", "jitter", "synchronization"],
    "High Voltage Pulse Generators": ["high voltage", "pulsed power", "laser diode driver", "high current", "capacitive", "directed energy", "pulser"],
    "High-Voltage Power Supplies": ["high voltage", "power supply", "dc power", "floating", "reversible", "regulation"],
    "Arbitrary Waveform Generators": ["arbitrary", "waveform", "awg", "arb", "stimulus"],
    "Radiation Detection and Isotope Identification": ["radiation", "isotope", "riid", "detector", "gamma", "neutron", "spectrometer", "survey"],
    "Custom Scintillation Detectors": ["scintillation", "scintillator", "crystal", "gamma spectroscopy", "neutron"],
}
REQUIREMENT_STOP_WORDS = {
    "about",
    "choose",
    "help",
    "need",
    "something",
    "tell",
    "that",
    "this",
    "what",
    "with",
}


def requirement_terms(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9-]+", text.lower())
        if len(token) > 3 and token not in REQUIREMENT_STOP_WORDS
    }


def extract_requirements(text: str) -> dict:
    lower = text.lower()
    frequency = re.findall(r"\b\d+(?:\.\d+)?\s*(?:mhz|ghz|khz|hz)\b", lower)
    channels = re.findall(r"\b\d+\s*(?:channel|channels|ch)\b", lower)
    return {
        "frequency_range": frequency,
        "channel_count": channels,
        "phase_noise": "phase noise" in lower,
        "field_use": any(term in lower for term in ["field", "portable", "handheld"]),
        "buyer_type": next((x for x in ["university", "research lab", "defense", "commercial"] if x in lower), None),
        "timeline": next((x for x in ["immediately", "this month", "3 months", "6 months"] if x in lower), None),
        "application_keywords": [term for terms in CATEGORY_TERMS.values() for term in terms if term in lower],
    }


def recommend(db: Session, requirements_text: str, limit: int = 3) -> tuple[list[ProductRecommendation], list[str]]:
    req = extract_requirements(requirements_text)
    requested_terms = requirement_terms(requirements_text)
    products = db.scalars(select(Product)).all()
    ranked = []
    for product in products:
        haystack = (
            f"{product.name} {product.model_number or ''} {product.category} "
            f"{product.short_description} {' '.join(product.applications)} "
            f"{' '.join(str(value) for value in product.key_specs.values())}"
        ).lower()
        matches = sorted({term for term in req["application_keywords"] if term in haystack})
        matches += sorted(term for term in requested_terms if term in haystack and term not in matches)
        category_terms = CATEGORY_TERMS.get(product.category, [])
        matches += [term for term in category_terms if term in requirements_text.lower() and term not in matches]
        ranked.append((len(matches), bool(product.model_number), product, matches))
    ranked.sort(key=lambda row: (row[0], row[1]), reverse=True)
    if ranked and ranked[0][0] > 0:
        ranked = [row for row in ranked if row[0] > 0]
    recommendations = []
    for score, _is_model, product, matches in ranked[:limit]:
        missing = []
        if not req["frequency_range"] and "Generator" in product.category:
            missing.append("required frequency range")
        if not req["timeline"]:
            missing.append("purchase timeline")
        confidence = "high" if score >= 2 else "medium" if score == 1 else "low"
        recommendations.append(
            ProductRecommendation(
                product_id=product.id,
                product_name=product.name,
                reason=f"Matches {', '.join(matches) if matches else product.category}; verify exact specifications before selection.",
                matched_requirements=matches,
                missing_requirements=missing,
                confidence=confidence,
                citations=[Citation(title=product.name, url=product.source_url)],
            )
        )
    questions = []
    if not req["application_keywords"]:
        questions.append("What instrument type or application are you evaluating?")
    if not req["frequency_range"]:
        questions.append("What operating frequency or timing range is required?")
    if not req["timeline"]:
        questions.append("What is your target purchase timeline?")
    return recommendations, questions[:3]
