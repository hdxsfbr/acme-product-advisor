from sqlalchemy import select

from app.core.database import SessionLocal
from app.ingest.structured_products import extract_structured_product, upsert_structured_product
from app.models import Product


def test_extracts_target_structured_products():
    cases = [
        (
            "https://www.acme-instruments.example/ax-940/",
            "The AX-940 is a groundbreaking RIID engineered for demanding field "
            "environments. Detection Type: Gamma and Neutron Detector Size: 2x2, 3x3 GPS and "
            "CF Card Energy Range 18 keV - 3 MeV Controller I/O Ethernet Power 8 AA batteries "
            "Weight 4.5 lbs Dimensions 12x4x5 Water/Dust Resistance IP56 Temperature Range "
            "-20 to 50 C Controls keypad",
            "AX-940",
            "IP56",
        ),
        (
            "https://www.acme-instruments.example/sm-907/",
            "The SM-907 is a compact handheld radiation detector for contamination "
            "detection and surveying. Detector Type: Geiger-Muller Detection type: Alpha, "
            "Beta, Gamma, X-Ray Weight: 350 grams Size: 150 x 80 x 30 mm Applications field "
            "Display modes: mR/hr, CPM Digital LCD display",
            "Model SM-907",
            "Geiger-Muller",
        ),
        (
            "https://www.acme-instruments.example/sg-1000/",
            "The SG-1000 Series is a compact signal generator platform for RF development "
            "and microwave assemblies. Wide Frequency Coverage: 0.1 GHz to 42 GHz Adjustment "
            "Level: up to +15 dBm Low Phase Noise Mode of Operation CW, Sweep Mode Control "
            "Interface USB and Ethernet Power Supply USB-C Size & Enclosure compact Weight "
            "1.3 lbs Acme SG-1000",
            "SG-1000",
            "0.1 GHz to 42 GHz",
        ),
    ]
    for url, text, model_number, expected_spec in cases:
        product = extract_structured_product(url, text)
        assert product
        assert product["model_number"] == model_number
        assert expected_spec in " ".join(product["key_specs"].values())


def test_structured_product_upsert_is_idempotent(client):
    data = extract_structured_product(
        "https://www.acme-instruments.example/ax-940/",
        "The AX-940 is a field-ready RIID for demanding field environments. "
        "Detection Type: Gamma and Neutron Detector Size: 2x2 GPS and CF Card",
    )
    assert data
    with SessionLocal() as db:
        first = upsert_structured_product(db, data)
        first_id = first.id
        data["applications"] = ["emergency response"]
        second = upsert_structured_product(db, data)
        db.commit()
        assert second.id == first_id
        assert second.applications == ["emergency response"]
        assert len(db.scalars(select(Product).where(Product.slug == "ax-940")).all()) == 1

    response = client.get("/api/products/ax-940")
    assert response.status_code == 200
    assert response.json()["model_number"] == "AX-940"


def test_structured_model_ranks_above_family_for_specific_requirements(client):
    products = [
        extract_structured_product(
            "https://www.acme-instruments.example/ax-940/",
            "The AX-940 is a handheld RIID for demanding field environments. "
            "Detection Type: Gamma and Neutron Detector Size: 2x2 GPS and CF Card",
        ),
        extract_structured_product(
            "https://www.acme-instruments.example/sm-907/",
            "The SM-907 is a compact handheld radiation detector for contamination "
            "detection and surveying. Detector Type: Geiger-Muller Detection type: Alpha, "
            "Beta, Gamma, X-Ray Weight: 350 grams Size: compact Applications field",
        ),
        extract_structured_product(
            "https://www.acme-instruments.example/sg-1000/",
            "The SG-1000 Series is a compact signal generator for automated testing and "
            "microwave assemblies. Wide Frequency Coverage: 0.1 GHz to 42 GHz Adjustment "
            "Level: +15 dBm Low Phase Noise",
        ),
    ]
    with SessionLocal() as db:
        for product in products:
            assert product
            upsert_structured_product(db, product)
        db.commit()

    cases = [
        ("portable handheld isotope identifier for HAZMAT response", "AX-940"),
        ("handheld alpha beta gamma survey meter", "Model SM-907"),
        ("compact signal generator to 42 GHz for automated testing", "SG-1000"),
    ]
    for requirements, expected_model in cases:
        body = client.post("/api/recommend", json={"requirements": requirements}).json()
        assert body["recommendations"][0]["product_name"].startswith(expected_model)
