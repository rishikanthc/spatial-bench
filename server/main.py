"""FastAPI eval server for spatial reasoning benchmark."""

import json
import os

import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "https://llama.ai.rkth.io")
DATASET_DIR = os.environ.get("DATASET_DIR", "dataset/output")

app = FastAPI()

def _load_manifest() -> dict:
    manifest_path = os.path.join(DATASET_DIR, "manifest.json")
    with open(manifest_path) as f:
        return json.load(f)

@app.get("/api/models")
async def get_models():
    async with httpx.AsyncClient(verify=False) as client:
        resp = await client.get(f"{LLAMA_SERVER_URL}/v1/models")
        data = resp.json()
    models = data.get("data", [])
    return {"models": [{"id": m["id"], "object": m.get("object", "model")} for m in models]}

@app.get("/api/categories")
async def get_categories():
    manifest = _load_manifest()
    cats: dict[str, int] = {}
    for img in manifest["images"]:
        cat = img["category"]
        cats[cat] = cats.get(cat, 0) + 1

    return {
        "categories": [
            {
                "id": cat_id,
                "name": cat_id.replace("_", " ").replace("x", "\u00d7", 1),
                "description": f"Resolution {cat_id.split('_')[0]}, shape size {cat_id.split('_')[1]}",
                "task_count": count,
            }
            for cat_id, count in sorted(cats.items())
        ]
    }
