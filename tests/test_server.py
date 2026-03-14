import os
import tempfile
import pytest
from fastapi.testclient import TestClient
from dataset.generate import generate_dataset

@pytest.fixture
def dataset_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_dataset(tmpdir, images_per_category=2)
        yield tmpdir

@pytest.fixture
def client(dataset_dir, monkeypatch):
    monkeypatch.setenv("DATASET_DIR", dataset_dir)
    monkeypatch.setenv("LLAMA_SERVER_URL", "https://llama.ai.rkth.io")
    # Need to reload module to pick up env var changes
    import importlib
    import server.main
    importlib.reload(server.main)
    from server.main import app
    return TestClient(app)

def test_categories_endpoint(client):
    resp = client.get("/api/categories")
    assert resp.status_code == 200
    data = resp.json()
    cats = data["categories"]
    assert len(cats) == 12
    for cat in cats:
        assert "id" in cat
        assert "name" in cat
        assert "task_count" in cat
        assert cat["task_count"] == 2
