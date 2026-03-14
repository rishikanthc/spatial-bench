"""Smoke test: generate dataset, start server, verify endpoints respond correctly."""

import json
import os
import tempfile

from fastapi.testclient import TestClient
from dataset.generate import generate_dataset


def test_full_pipeline_categories():
    """Verify dataset generation -> server categories endpoint pipeline."""
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_dataset(tmpdir, images_per_category=2)
        os.environ["DATASET_DIR"] = tmpdir
        os.environ["LLAMA_SERVER_URL"] = "https://llama.ai.rkth.io"

        import importlib
        import server.main
        importlib.reload(server.main)
        from server.main import app

        client = TestClient(app)
        resp = client.get("/api/categories")
        assert resp.status_code == 200
        cats = resp.json()["categories"]
        # 9 localization + 9 grid = 18 categories
        assert len(cats) == 18

        # Verify each category has correct task count and parent_category
        for cat in cats:
            assert cat["task_count"] == 2
            assert cat["parent_category"] in ("localization", "grid_localization")

        # Verify manifest images are loadable
        with open(os.path.join(tmpdir, "manifest.json")) as f:
            manifest = json.load(f)
        for img in manifest["images"]:
            assert os.path.exists(os.path.join(tmpdir, img["path"]))
