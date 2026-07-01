import os

os.environ["DATABASE_URL"] = "sqlite:///./test.db"
os.environ["MOCK_LLM"] = "true"

import pytest
from fastapi.testclient import TestClient

from app.core.database import Base, engine
from app.ingest.seed_minimal_catalog import seed
from app.main import app


@pytest.fixture()
def client():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    seed()
    return TestClient(app)
