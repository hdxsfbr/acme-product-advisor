import re
from dataclasses import dataclass

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.models import Product


@dataclass(frozen=True)
class ProductDefinition:
    slug: str
    name: str
    model_number: str
    category: str
    source_url: str
    description_pattern: str
    applications: list[str]
    spec_patterns: dict[str, str]


PRODUCT_DEFINITIONS = {
    "https://www.acme-instruments.example/ax-940/": ProductDefinition(
        slug="ax-940",
        name="AX-940 Handheld Radiation Isotope Identifier",
        model_number="AX-940",
        category="Radiation Detection and Isotope Identification",
        source_url="https://www.acme-instruments.example/ax-940/",
        description_pattern=r"(The AX-940.*?field environments\.)",
        applications=[
            "homeland security",
            "HAZMAT response",
            "environmental monitoring",
            "nuclear research",
            "first responder applications",
        ],
        spec_patterns={
            "detection_type": r"Detection Type:\s*([^:]+?)\s+Detector Size:",
            "detector_size": r"Detector Size:\s*([^:]+?)\s+GPS and CF Card",
            "energy_range": r"Energy Range\s+(.+?)\s+Controller I/O",
            "power": r"Power\s+(.+?)\s+Weight",
            "weight": r"Weight\s+(.+?)\s+Dimensions",
            "dimensions": r"Dimensions\s+(.+?)\s+Water/Dust Resistance",
            "water_dust_resistance": r"Water/Dust Resistance\s+(.+?)\s+Temperature Range",
            "temperature_range": r"Temperature Range\s+(.+?)\s+Controls",
        },
    ),
    "https://www.acme-instruments.example/sm-907/": ProductDefinition(
        slug="sm-907",
        name="Model SM-907 SM-series Radiation Survey Meter",
        model_number="Model SM-907",
        category="Radiation Detection Instruments",
        source_url="https://www.acme-instruments.example/sm-907/",
        description_pattern=r"(The SM-907.*?surveying\.)",
        applications=[
            "contamination detection",
            "radiological surveying",
            "radioactive food and water monitoring",
            "emergency response",
        ],
        spec_patterns={
            "detection_type": r"Detection type:\s*(.+?)\s+Weight:",
            "detector_type": r"Detector Type:\s*(.+?)\s+Detection type:",
            "weight": r"Weight:\s*(.+?)\s+Size:",
            "size": r"Size:\s*(.+?)\s+Applications",
            "display_modes": r"Display modes:\s*(.+?)\s+Digital LCD",
        },
    ),
    "https://www.acme-instruments.example/sg-1000/": ProductDefinition(
        slug="sg-1000-signal-generator",
        name="SG-1000 Series RF/Microwave Signal Generator",
        model_number="SG-1000",
        category="RF/Microwave Signal Generators",
        source_url="https://www.acme-instruments.example/sg-1000/",
        description_pattern=r"(The SG-1000 Series.*?microwave assemblies\.)",
        applications=[
            "automated testing",
            "antenna design",
            "EMC testing",
            "production verification",
            "aerospace and defense research",
            "wireless infrastructure design",
        ],
        spec_patterns={
            "frequency_coverage": r"Wide Frequency Coverage:\s*(.+?)\s+Adjustment Level:",
            "maximum_output_level": r"Adjustment Level:\s*(.+?)\s+Low Phase Noise",
            "modes": r"Mode of Operation\s+(.+?)\s+Control Interface",
            "control_interface": r"Control Interface\s+(.+?)\s+Power Supply",
            "power_supply": r"Power Supply\s+(.+?)\s+Size & Enclosure",
            "size_enclosure": r"Size & Enclosure\s+(.+?)\s+Weight",
            "weight": r"Weight\s+(.+?)\s+Acme SG-1000",
        },
    ),
}


def normalized_url(url: str) -> str:
    return url.split("#")[0].rstrip("/") + "/"


def extract_structured_product(url: str, text: str) -> dict | None:
    definition = PRODUCT_DEFINITIONS.get(normalized_url(url))
    if not definition:
        return None
    description_match = re.search(definition.description_pattern, text, re.IGNORECASE)
    if not description_match:
        return None
    key_specs = {}
    for name, pattern in definition.spec_patterns.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            key_specs[name] = " ".join(match.group(1).split()).strip(" .|")
    description = " ".join(description_match.group(1).split())
    return {
        "slug": definition.slug,
        "name": definition.name,
        "model_number": definition.model_number,
        "category": definition.category,
        "short_description": description,
        "long_description": description,
        "applications": definition.applications,
        "key_specs": key_specs,
        "source_url": definition.source_url,
    }


def upsert_structured_product(db: Session, data: dict) -> Product:
    product = db.scalar(
        select(Product).where(
            or_(Product.slug == data["slug"], Product.source_url == data["source_url"])
        )
    )
    if not product:
        product = Product(**data)
        db.add(product)
    else:
        for field, value in data.items():
            setattr(product, field, value)
    db.flush()
    return product
