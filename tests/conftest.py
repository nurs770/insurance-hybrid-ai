import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LOG_DB", str(ROOT / "logs" / "test_decisions.db"))


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)


@pytest.fixture
def normal():
    """Қалыпты клиент."""
    return {"age": 35, "sex": "female", "bmi": 27.5, "children": 2, "smoker": "no", "region": "northwest"}
