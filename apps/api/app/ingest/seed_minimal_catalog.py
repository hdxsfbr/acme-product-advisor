import hashlib

from sqlalchemy import select

from app.core.database import SessionLocal, create_tables
from app.models import ChunkType, Document, DocumentChunk, DocumentType, Product
from app.services.embeddings import get_embedding_client

CATALOG = [
    {
        "slug": "rf-microwave-signal-generators",
        "name": "RF & Microwave Signal Generators",
        "category": "RF & Microwave Signal Generators",
        "description": "Analog and vector signal generators, agile synthesizers, and CW sources spanning kilohertz to 54 GHz, with single-tone purity, multichannel phase coherence, and fast switching for aerospace, defense, telecom, and advanced research.",
        "applications": ["aerospace and defense test", "telecom", "radar", "advanced research"],
        "specs": {"selection_factors": "frequency range, phase noise, output power, modulation, switching speed, phase coherence"},
        "url": "https://www.acme-instruments.example/rf-signal-generators.html",
    },
    {
        "slug": "pulse-delay-generators",
        "name": "Pulse and Delay Generators",
        "category": "Pulse and Delay Generators",
        "description": "Digital delay and pulse generators for laser synchronization, accelerator timing, and high-current fire sets, ranging from compact six-channel units to 24-channel rackmount systems with fine timing resolution and high drive.",
        "applications": ["laser synchronization", "accelerator timing", "detector synchronization", "fire sets"],
        "specs": {"selection_factors": "timing resolution, jitter, channel count, delay range, output drive, trigger modes"},
        "url": "https://www.acme-instruments.example/pulse-delay-generators.html",
    },
    {
        "slug": "high-voltage-pulse-generators",
        "name": "High Voltage Pulse Generators",
        "category": "High Voltage Pulse Generators",
        "description": "Directed Energy pulsed-power generators, laser diode drivers, and high-voltage / high-current supplies engineered for capacitive and low-impedance loads, delivering fast edge speeds at the load.",
        "applications": ["mass spectrometry", "laser systems", "LiDAR", "accelerators", "directed-energy research"],
        "specs": {"selection_factors": "output voltage, output current, edge speed, load type, pulse width, repetition rate"},
        "url": "https://www.acme-instruments.example/pulsed-power.html",
    },
    {
        "slug": "high-voltage-power-supplies",
        "name": "High-Voltage Power Supplies",
        "category": "High-Voltage Power Supplies",
        "description": "Digitally controlled high-voltage DC power supplies with reversible or floating output and tight, precisely controlled regulation on a single platform.",
        "applications": ["capacitor charging", "mass spectrometry", "X-ray systems", "semiconductor HV test", "electrostatic processes"],
        "specs": {"selection_factors": "output voltage, output current, output power, polarity (reversible/floating), stability and regulation"},
        "url": "https://www.acme-instruments.example/hv-power-supplies.html",
    },
    {
        "slug": "arbitrary-waveform-generators",
        "name": "Arbitrary Waveform Generators",
        "category": "Arbitrary Waveform Generators",
        "description": "Arbitrary waveform generators reaching high speeds, deep memory, and high output levels, with synchronized digital and analog channels and a touchscreen interface for custom signals and test stimulus.",
        "applications": ["radar and EW simulation", "optics and photonics", "device test", "research"],
        "specs": {"selection_factors": "sample rate, bandwidth, memory depth, channel count, output levels"},
        "url": "https://www.acme-instruments.example/arbitrary-waveform-generators.html",
    },
    {
        "slug": "radiation-detection-isotope-identification",
        "name": "Radiation Detection and Isotope Identification",
        "category": "Radiation Detection and Isotope Identification",
        "description": "Radiation detection and isotope identification systems — handheld detectors, RIIDs, search systems, and gamma spectrometers — built for speed, accuracy, and reliability in the field and lab.",
        "applications": ["homeland security", "nuclear power", "environmental monitoring", "emergency response"],
        "specs": {"selection_factors": "detector type, isotope library, sensitivity, energy resolution, portability, response time"},
        "url": "https://www.acme-instruments.example/radiation-detection.html",
    },
    {
        "slug": "scintillation-detectors",
        "name": "Custom Scintillation Detectors",
        "category": "Custom Scintillation Detectors",
        "description": "Custom scintillation detectors built from over twenty scintillation materials, pairing the right crystal with the right readout and electronics for gamma spectroscopy and dual-mode neutron and gamma detection.",
        "applications": ["gamma spectroscopy", "neutron and gamma detection", "custom detection systems"],
        "specs": {"selection_factors": "scintillation material, energy resolution, density and stopping power, readout electronics, application fit"},
        "url": "https://www.acme-instruments.example/scintillation-detectors.html",
    },
]


def seed() -> int:
    create_tables()
    embedding_client = get_embedding_client()
    count = 0
    with SessionLocal() as db:
        for item in CATALOG:
            product = db.scalar(select(Product).where(Product.slug == item["slug"]))
            if not product:
                product = Product(
                    slug=item["slug"], name=item["name"], model_number=None, category=item["category"],
                    short_description=item["description"], long_description=item["description"],
                    applications=item["applications"], key_specs=item["specs"], source_url=item["url"],
                )
                db.add(product)
                db.flush()
            text = f"{item['name']}. {item['description']} Applications: {', '.join(item['applications'])}. Selection factors: {item['specs']['selection_factors']}."
            content_hash = hashlib.sha256(text.encode()).hexdigest()
            document = db.scalar(select(Document).where(Document.content_hash == content_hash))
            if not document:
                document = Document(product_id=product.id, title=item["name"], source_url=item["url"], document_type=DocumentType.product_page, content_hash=content_hash)
                db.add(document)
                db.flush()
                db.add(DocumentChunk(
                    product_id=product.id,
                    document_id=document.id,
                    chunk_text=text,
                    chunk_type=ChunkType.product_overview,
                    chunk_metadata={"seeded": True},
                    embedding=embedding_client.embed(text),
                    embedding_model=embedding_client.model_id,
                    embedding_version=embedding_client.model_id,
                    source_title=item["name"],
                    source_url=item["url"],
                ))
                count += 1
        db.commit()
    return count


if __name__ == "__main__":
    print(f"Seeded {seed()} catalog documents")
