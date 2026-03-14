# Spatial Bench Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers-extended-cc:executing-plans to implement this plan task-by-task.

**Goal:** Build a benchmark for evaluating small multimodal LLMs on spatial reasoning (bounding box prediction) with programmatic dataset generation, a FastAPI eval server, and a React eval UI.

**Architecture:** Python dataset generator produces images + manifest. FastAPI server loads manifest, proxies models from llama-server, runs evaluations via WebSocket streaming with GBNF-constrained decoding for bounding box JSON output. React eval-ui (existing template) gets minimal modifications for prompt configuration.

**Tech Stack:** Python 3.11+, Pillow, FastAPI, uvicorn, httpx, React/TypeScript (Vite)

---

### Task 1: Project Setup and Scorer

**Files:**
- Create: `server/scorer.py`
- Create: `server/requirements.txt`
- Create: `tests/test_scorer.py`

**Step 1: Create requirements.txt**

```
# server/requirements.txt
fastapi>=0.115.0
uvicorn[standard]>=0.34.0
httpx>=0.28.0
pillow>=11.0.0
websockets>=14.0
```

**Step 2: Write scorer tests**

```python
# tests/test_scorer.py
from server.scorer import compute_iou, score_bbox

def test_iou_perfect_overlap():
    box = {"x": 10, "y": 20, "width": 50, "height": 50}
    assert compute_iou(box, box) == 1.0

def test_iou_no_overlap():
    a = {"x": 0, "y": 0, "width": 10, "height": 10}
    b = {"x": 100, "y": 100, "width": 10, "height": 10}
    assert compute_iou(a, b) == 0.0

def test_iou_partial_overlap():
    a = {"x": 0, "y": 0, "width": 10, "height": 10}
    b = {"x": 5, "y": 5, "width": 10, "height": 10}
    # intersection: 5x5=25, union: 100+100-25=175
    assert abs(compute_iou(a, b) - 25/175) < 1e-6

def test_score_bbox_returns_iou_and_errors():
    pred = {"x": 12, "y": 22, "width": 48, "height": 52}
    gt   = {"x": 10, "y": 20, "width": 50, "height": 50}
    result = score_bbox(pred, gt)
    assert 0 < result["iou"] < 1
    assert result["error_x"] == 2
    assert result["error_y"] == 2
    assert result["error_width"] == 2
    assert result["error_height"] == 2

def test_score_bbox_perfect():
    box = {"x": 10, "y": 20, "width": 50, "height": 50}
    result = score_bbox(box, box)
    assert result["iou"] == 1.0
    assert result["error_x"] == 0
```

**Step 3: Run tests to verify they fail**

Run: `cd /Users/zade/Code/spatial-bench && python -m pytest tests/test_scorer.py -v`
Expected: FAIL — module not found

**Step 4: Implement scorer**

```python
# server/scorer.py
from typing import TypedDict

class BBox(TypedDict):
    x: int
    y: int
    width: int
    height: int

def compute_iou(pred: BBox, gt: BBox) -> float:
    """Intersection over Union for two bounding boxes."""
    x1 = max(pred["x"], gt["x"])
    y1 = max(pred["y"], gt["y"])
    x2 = min(pred["x"] + pred["width"], gt["x"] + gt["width"])
    y2 = min(pred["y"] + pred["height"], gt["y"] + gt["height"])

    if x2 <= x1 or y2 <= y1:
        return 0.0

    intersection = (x2 - x1) * (y2 - y1)
    area_pred = pred["width"] * pred["height"]
    area_gt = gt["width"] * gt["height"]
    union = area_pred + area_gt - intersection

    if union == 0:
        return 0.0

    return intersection / union

def score_bbox(pred: BBox, gt: BBox) -> dict:
    """Score a predicted bounding box against ground truth.
    Returns IoU and per-component absolute pixel errors."""
    return {
        "iou": compute_iou(pred, gt),
        "error_x": abs(pred["x"] - gt["x"]),
        "error_y": abs(pred["y"] - gt["y"]),
        "error_width": abs(pred["width"] - gt["width"]),
        "error_height": abs(pred["height"] - gt["height"]),
    }
```

**Step 5: Run tests to verify they pass**

Run: `cd /Users/zade/Code/spatial-bench && python -m pytest tests/test_scorer.py -v`
Expected: All 5 PASS

**Step 6: Commit**

```bash
git add server/scorer.py server/requirements.txt tests/test_scorer.py
git commit -m "feat: add bbox scorer with IoU and per-component error"
```

---

### Task 2: Dataset Generator

**Files:**
- Create: `dataset/generate.py`
- Create: `tests/test_generate.py`

**Step 1: Write generator tests**

```python
# tests/test_generate.py
import json
import os
import tempfile
from dataset.generate import generate_dataset

def test_generate_creates_manifest():
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_dataset(output_dir=tmpdir, images_per_category=2)
        manifest_path = os.path.join(tmpdir, "manifest.json")
        assert os.path.exists(manifest_path)
        with open(manifest_path) as f:
            manifest = json.load(f)
        # 4 resolutions x 3 sizes x 2 images = 24
        assert len(manifest["images"]) == 24

def test_generate_images_exist():
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_dataset(output_dir=tmpdir, images_per_category=1)
        with open(os.path.join(tmpdir, "manifest.json")) as f:
            manifest = json.load(f)
        for entry in manifest["images"]:
            img_path = os.path.join(tmpdir, entry["path"])
            assert os.path.exists(img_path), f"Missing: {entry['path']}"

def test_bbox_within_image_bounds():
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_dataset(output_dir=tmpdir, images_per_category=2)
        with open(os.path.join(tmpdir, "manifest.json")) as f:
            manifest = json.load(f)
        for entry in manifest["images"]:
            w, h = entry["resolution"]
            bb = entry["bbox"]
            assert bb["x"] >= 0 and bb["y"] >= 0
            assert bb["x"] + bb["width"] <= w
            assert bb["y"] + bb["height"] <= h

def test_manifest_entry_fields():
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_dataset(output_dir=tmpdir, images_per_category=1)
        with open(os.path.join(tmpdir, "manifest.json")) as f:
            manifest = json.load(f)
        entry = manifest["images"][0]
        assert "id" in entry
        assert "path" in entry
        assert "resolution" in entry
        assert "shape" in entry
        assert "shape_size_category" in entry
        assert "bbox" in entry
        assert "category" in entry
```

**Step 2: Run tests to verify they fail**

Run: `cd /Users/zade/Code/spatial-bench && python -m pytest tests/test_generate.py -v`
Expected: FAIL — module not found

**Step 3: Implement generator**

```python
# dataset/generate.py
"""Programmatic dataset generator for spatial reasoning benchmark."""

import json
import os
import random
from PIL import Image, ImageDraw

RESOLUTIONS = [(224, 224), (384, 384), (512, 512), (768, 768)]
SIZE_CATEGORIES = {
    "small": 0.08,
    "medium": 0.20,
    "large": 0.40,
}

def _generate_positions(n: int, img_w: int, img_h: int, radius: int, seed: int = 42) -> list[tuple[int, int]]:
    """Generate n positions for the circle center, ensuring bbox stays within bounds."""
    rng = random.Random(seed)
    positions = []
    margin = radius
    # Use a grid-based approach with jitter for good coverage
    grid_size = max(2, int(n ** 0.5))
    cell_w = (img_w - 2 * margin) / grid_size
    cell_h = (img_h - 2 * margin) / grid_size

    for i in range(n):
        row = i // grid_size
        col = i % grid_size
        # Center of grid cell with random jitter
        cx = int(margin + col * cell_w + cell_w / 2 + rng.randint(-int(cell_w * 0.3), int(cell_w * 0.3)))
        cy = int(margin + row * cell_h + cell_h / 2 + rng.randint(-int(cell_h * 0.3), int(cell_h * 0.3)))
        # Clamp to valid range
        cx = max(margin, min(img_w - margin, cx))
        cy = max(margin, min(img_h - margin, cy))
        positions.append((cx, cy))
    return positions


def generate_dataset(output_dir: str, images_per_category: int = 10, seed: int = 42) -> str:
    """Generate the full dataset. Returns path to manifest.json."""
    os.makedirs(output_dir, exist_ok=True)
    manifest_images = []

    for res_w, res_h in RESOLUTIONS:
        for size_name, size_pct in SIZE_CATEGORIES.items():
            category = f"{res_w}x{res_h}_{size_name}"
            cat_dir = os.path.join(output_dir, category)
            os.makedirs(cat_dir, exist_ok=True)

            diameter = max(4, int(min(res_w, res_h) * size_pct))
            radius = diameter // 2

            positions = _generate_positions(
                images_per_category, res_w, res_h, radius, seed=seed
            )

            for idx, (cx, cy) in enumerate(positions):
                # Create image
                img = Image.new("RGB", (res_w, res_h), "white")
                draw = ImageDraw.Draw(img)
                x0 = cx - radius
                y0 = cy - radius
                x1 = cx + radius
                y1 = cy + radius
                draw.ellipse([x0, y0, x1, y1], fill="red")

                # Save
                filename = f"{idx + 1:03d}.png"
                rel_path = f"{category}/{filename}"
                img.save(os.path.join(output_dir, rel_path))

                # Bounding box (top-left corner + width/height)
                bbox_x = x0
                bbox_y = y0
                bbox_w = x1 - x0
                bbox_h = y1 - y0

                manifest_images.append({
                    "id": f"{category}_{idx + 1:03d}",
                    "path": rel_path,
                    "resolution": [res_w, res_h],
                    "shape": "circle",
                    "shape_size_category": size_name,
                    "bbox": {"x": bbox_x, "y": bbox_y, "width": bbox_w, "height": bbox_h},
                    "category": category,
                })

    manifest = {"images": manifest_images}
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest_path


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "dataset/output"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    path = generate_dataset(out, images_per_category=n)
    print(f"Generated dataset: {path}")
```

**Step 4: Run tests to verify they pass**

Run: `cd /Users/zade/Code/spatial-bench && python -m pytest tests/test_generate.py -v`
Expected: All 4 PASS

**Step 5: Generate the actual dataset**

Run: `cd /Users/zade/Code/spatial-bench && python -m dataset.generate dataset/output 10`
Expected: Creates `dataset/output/manifest.json` and 120 PNG files

**Step 6: Commit**

```bash
git add dataset/generate.py tests/test_generate.py
git commit -m "feat: add programmatic dataset generator with 12 categories"
```

Note: Do NOT commit `dataset/output/` — add it to `.gitignore`.

---

### Task 3: FastAPI Server — Models and Categories Endpoints

**Files:**
- Create: `server/__init__.py` (empty)
- Create: `server/main.py`
- Create: `dataset/__init__.py` (empty)
- Create: `tests/__init__.py` (empty)
- Create: `.gitignore`

**Step 1: Create .gitignore**

```
# .gitignore
dataset/output/
__pycache__/
*.pyc
.pytest_cache/
node_modules/
dist/
.venv/
```

**Step 2: Create `__init__.py` files**

Create empty `server/__init__.py`, `dataset/__init__.py`, and `tests/__init__.py`.

**Step 3: Write server tests for REST endpoints**

```python
# tests/test_server.py
import json
import os
import tempfile
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from dataset.generate import generate_dataset

@pytest.fixture
def dataset_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_dataset(tmpdir, images_per_category=2)
        yield tmpdir

@pytest.fixture
def client(dataset_dir):
    os.environ["DATASET_DIR"] = dataset_dir
    os.environ["LLAMA_SERVER_URL"] = "https://llama.ai.rkth.io"
    # Re-import to pick up env vars
    import importlib
    import server.main
    importlib.reload(server.main)
    from server.main import app
    return TestClient(app)

def test_categories_endpoint(client, dataset_dir):
    resp = client.get("/api/categories")
    assert resp.status_code == 200
    data = resp.json()
    cats = data["categories"]
    # 4 resolutions x 3 sizes = 12 categories
    assert len(cats) == 12
    for cat in cats:
        assert "id" in cat
        assert "name" in cat
        assert "task_count" in cat
        assert cat["task_count"] == 2

def test_models_endpoint_proxies(client):
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = lambda: {"data": [{"id": "test-model", "object": "model"}]}

    with patch("server.main.httpx.AsyncClient.get", return_value=mock_response):
        resp = client.get("/api/models")
        assert resp.status_code == 200
        data = resp.json()
        assert "models" in data
```

**Step 4: Run tests to verify they fail**

Run: `cd /Users/zade/Code/spatial-bench && python -m pytest tests/test_server.py -v`
Expected: FAIL

**Step 5: Implement server with REST endpoints**

```python
# server/main.py
"""FastAPI eval server for spatial reasoning benchmark."""

import json
import os

import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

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
    # OpenAI format uses "data", we return "models" for the UI
    models = data.get("data", [])
    return {"models": [{"id": m["id"], "object": m.get("object", "model")} for m in models]}

@app.get("/api/categories")
async def get_categories():
    manifest = _load_manifest()
    # Group by category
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
```

**Step 6: Run tests to verify they pass**

Run: `cd /Users/zade/Code/spatial-bench && python -m pytest tests/test_server.py -v`
Expected: PASS

**Step 7: Commit**

```bash
git add server/__init__.py server/main.py dataset/__init__.py tests/__init__.py tests/test_server.py .gitignore
git commit -m "feat: add FastAPI server with models proxy and categories endpoint"
```

---

### Task 4: Eval Runner — llama.cpp Client with GBNF

**Files:**
- Create: `server/eval_runner.py`
- Create: `tests/test_eval_runner.py`

**Step 1: Write eval runner tests**

```python
# tests/test_eval_runner.py
import json
from unittest.mock import AsyncMock, patch, MagicMock
import pytest
from server.eval_runner import build_completion_request, parse_bbox_response, GBNF_GRAMMAR

def test_gbnf_grammar_is_valid_string():
    assert "root" in GBNF_GRAMMAR
    assert '"x"' in GBNF_GRAMMAR
    assert '"y"' in GBNF_GRAMMAR
    assert '"width"' in GBNF_GRAMMAR
    assert '"height"' in GBNF_GRAMMAR

def test_parse_bbox_response_valid():
    raw = '{"x": 10, "y": 20, "width": 50, "height": 50}'
    result = parse_bbox_response(raw)
    assert result == {"x": 10, "y": 20, "width": 50, "height": 50}

def test_parse_bbox_response_invalid():
    result = parse_bbox_response("not json")
    assert result is None

def test_build_completion_request():
    req = build_completion_request(
        prompt="Find the shape",
        image_b64="abc123",
        sampling_params={"temperature": 0.1, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "repeat_penalty": 1.1, "n_predict": 512, "seed": 42},
    )
    assert req["grammar"] == GBNF_GRAMMAR
    assert "image_data" in req
    assert req["image_data"][0]["data"] == "abc123"
    assert req["temperature"] == 0.1
```

**Step 2: Run tests to verify they fail**

Run: `cd /Users/zade/Code/spatial-bench && python -m pytest tests/test_eval_runner.py -v`
Expected: FAIL

**Step 3: Implement eval runner**

```python
# server/eval_runner.py
"""Evaluation runner — sends images to llama-server with GBNF-constrained decoding."""

import base64
import json
import os
import time
from typing import Any

import httpx

LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "https://llama.ai.rkth.io")

GBNF_GRAMMAR = r'''root   ::= "{" ws "\"x\"" ws ":" ws int "," ws "\"y\"" ws ":" ws int "," ws "\"width\"" ws ":" ws int "," ws "\"height\"" ws ":" ws int ws "}"
int    ::= [0-9]+
ws     ::= [ \t\n]*'''

DEFAULT_PROMPT = "Locate the shape in this image and return its bounding box as JSON with keys x, y, width, height in pixel coordinates."


def build_completion_request(
    prompt: str,
    image_b64: str,
    sampling_params: dict[str, Any],
) -> dict:
    """Build the request body for llama-server /completion endpoint."""
    return {
        "prompt": prompt,
        "image_data": [{"data": image_b64, "id": 10}],
        "grammar": GBNF_GRAMMAR,
        "temperature": sampling_params.get("temperature", 0.1),
        "top_p": sampling_params.get("top_p", 0.9),
        "top_k": sampling_params.get("top_k", 40),
        "min_p": sampling_params.get("min_p", 0.05),
        "repeat_penalty": sampling_params.get("repeat_penalty", 1.1),
        "n_predict": sampling_params.get("n_predict", 512),
        "seed": sampling_params.get("seed", 42),
        "stream": False,
    }


def parse_bbox_response(raw: str) -> dict | None:
    """Parse the JSON bounding box from model output. Returns None on failure."""
    try:
        data = json.loads(raw.strip())
        if all(k in data for k in ("x", "y", "width", "height")):
            return {
                "x": int(data["x"]),
                "y": int(data["y"]),
                "width": int(data["width"]),
                "height": int(data["height"]),
            }
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    return None


def load_image_as_base64(image_path: str) -> str:
    """Read an image file and return its base64-encoded contents."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


async def run_completion(
    prompt: str,
    image_b64: str,
    sampling_params: dict[str, Any],
) -> dict:
    """Send a completion request to llama-server and return the response.
    Returns dict with keys: content, tokens_per_sec, latency_ms, tokens_generated."""
    req_body = build_completion_request(prompt, image_b64, sampling_params)

    t0 = time.monotonic()
    async with httpx.AsyncClient(verify=False, timeout=120.0) as client:
        resp = await client.post(f"{LLAMA_SERVER_URL}/completion", json=req_body)
        resp.raise_for_status()

    latency_ms = (time.monotonic() - t0) * 1000
    data = resp.json()

    content = data.get("content", "")
    tokens_generated = data.get("tokens_predicted", 0)
    tokens_per_sec = (
        tokens_generated / (latency_ms / 1000) if latency_ms > 0 else 0
    )

    return {
        "content": content,
        "tokens_per_sec": tokens_per_sec,
        "latency_ms": latency_ms,
        "tokens_generated": tokens_generated,
    }
```

**Step 4: Run tests to verify they pass**

Run: `cd /Users/zade/Code/spatial-bench && python -m pytest tests/test_eval_runner.py -v`
Expected: All 4 PASS

**Step 5: Commit**

```bash
git add server/eval_runner.py tests/test_eval_runner.py
git commit -m "feat: add eval runner with GBNF constrained decoding for llama.cpp"
```

---

### Task 5: WebSocket Eval Endpoint

**Files:**
- Modify: `server/main.py` — add WebSocket `/ws/eval` handler

**Step 1: Add WebSocket handler to main.py**

Append the following to `server/main.py`:

```python
# Add these imports at the top of main.py (merge with existing)
import base64
from server.eval_runner import run_completion, parse_bbox_response, DEFAULT_PROMPT, load_image_as_base64
from server.scorer import score_bbox

@app.websocket("/ws/eval")
async def websocket_eval(ws: WebSocket):
    await ws.accept()
    try:
        # Receive start message
        start_msg = await ws.receive_json()
        model = start_msg.get("model", "")
        categories = start_msg.get("categories", [])
        sampling_params = start_msg.get("samplingParams", {})
        prompt = start_msg.get("prompt", DEFAULT_PROMPT)

        manifest = _load_manifest()

        # Filter tasks by selected categories
        tasks = [img for img in manifest["images"] if img["category"] in categories]
        total_tasks = len(tasks)

        # Group by category for scoring
        category_results: dict[str, list] = {}
        task_index = 0

        for task in tasks:
            cat = task["category"]
            if cat not in category_results:
                category_results[cat] = []

            # Notify task start
            await ws.send_json({
                "type": "task_start",
                "category": cat,
                "taskIndex": task_index,
                "taskName": task["id"],
            })

            # Load image and run completion
            image_path = os.path.join(DATASET_DIR, task["path"])
            image_b64 = load_image_as_base64(image_path)

            result = await run_completion(prompt, image_b64, sampling_params)

            # Send stats
            await ws.send_json({
                "type": "stats",
                "tokensPerSec": result["tokens_per_sec"],
                "latencyMs": result["latency_ms"],
                "tokensGenerated": result["tokens_generated"],
            })

            # Stream the token output (already complete since stream=False)
            await ws.send_json({
                "type": "token",
                "text": result["content"],
            })

            # Score
            pred_bbox = parse_bbox_response(result["content"])
            gt_bbox = task["bbox"]
            if pred_bbox:
                scores = score_bbox(pred_bbox, gt_bbox)
            else:
                scores = {"iou": 0.0, "error_x": -1, "error_y": -1, "error_width": -1, "error_height": -1}

            task_result = {
                "category": cat,
                "task_index": task_index,
                "task_name": task["id"],
                "prompt": prompt,
                "response": result["content"],
                "expected": json.dumps(gt_bbox),
                "score": {"score": scores["iou"], "details": scores},
                "tokens_per_sec": result["tokens_per_sec"],
                "latency_ms": result["latency_ms"],
                "tokens_generated": result["tokens_generated"],
            }
            category_results[cat].append(task_result)

            # Notify task complete
            await ws.send_json({
                "type": "task_complete",
                "category": cat,
                "taskIndex": task_index,
                "score": scores["iou"],
                "response": result["content"],
                "expected": json.dumps(gt_bbox),
                "details": scores,
            })

            task_index += 1

        # Send category scores
        cat_scores = {}
        all_task_results = []
        for cat_id, results in category_results.items():
            cat_score = sum(r["score"]["score"] for r in results) / len(results) if results else 0
            cat_scores[cat_id] = cat_score
            all_task_results.append({
                "category": cat_id,
                "score": cat_score,
                "task_results": results,
            })
            await ws.send_json({
                "type": "category_complete",
                "category": cat_id,
                "score": cat_score,
            })

        # Send final results
        overall_score = sum(cat_scores.values()) / len(cat_scores) if cat_scores else 0
        await ws.send_json({
            "type": "eval_complete",
            "overallScore": overall_score,
            "results": {
                "model": model,
                "overall_score": overall_score,
                "category_results": all_task_results,
                "sampling_params": sampling_params,
            },
        })

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
```

**Step 2: Test manually**

Run: `cd /Users/zade/Code/spatial-bench && python -m uvicorn server.main:app --reload --port 8000`
Verify: Server starts without import errors.

**Step 3: Commit**

```bash
git add server/main.py
git commit -m "feat: add WebSocket eval endpoint with llama.cpp integration"
```

---

### Task 6: Frontend — Prompt Dialog Component

**Files:**
- Create: `eval-ui/src/components/PromptDialog.tsx`

**Step 1: Implement PromptDialog**

```tsx
// eval-ui/src/components/PromptDialog.tsx
import { useState, useRef, useEffect } from 'react';

interface Props {
  value: string;
  onChange: (prompt: string) => void;
}

const DEFAULT_PROMPT = "Locate the shape in this image and return its bounding box as JSON with keys x, y, width, height in pixel coordinates.";

export { DEFAULT_PROMPT };

export function PromptDialog({ value, onChange }: Props) {
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState(value);
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    if (open) {
      setDraft(value);
      dialogRef.current?.showModal();
    } else {
      dialogRef.current?.close();
    }
  }, [open, value]);

  const handleSave = () => {
    onChange(draft);
    setOpen(false);
  };

  const handleReset = () => {
    setDraft(DEFAULT_PROMPT);
  };

  const truncated = value.length > 80 ? value.slice(0, 80) + '...' : value;

  return (
    <div style={{ marginTop: 24 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
        <label style={{
          fontSize: '0.75rem', textTransform: 'uppercase',
          letterSpacing: '0.1em', color: 'var(--text-secondary)',
        }}>
          Prompt
        </label>
        <button
          onClick={() => setOpen(true)}
          style={{
            fontSize: '0.75rem', color: 'var(--accent)',
            padding: '4px 12px', border: '1px solid var(--accent)',
          }}
        >
          Edit
        </button>
      </div>
      <p style={{
        fontSize: '0.8125rem', color: 'var(--text-secondary)',
        marginTop: 6, fontStyle: 'italic',
      }}>
        {truncated}
      </p>

      <dialog
        ref={dialogRef}
        onClose={() => setOpen(false)}
        style={{
          maxWidth: 560, width: '90%', padding: 32,
          border: '1px solid var(--border)',
          background: 'var(--bg)', color: 'var(--text)',
        }}
      >
        <h3 style={{ fontSize: '1rem', fontWeight: 400, marginBottom: 16 }}>
          Edit Prompt
        </h3>
        <textarea
          value={draft}
          onChange={e => setDraft(e.target.value)}
          rows={6}
          style={{
            width: '100%', padding: 12, fontSize: '0.875rem',
            border: '1px solid var(--border)', background: 'var(--surface)',
            color: 'var(--text)', fontFamily: 'inherit', resize: 'vertical',
          }}
        />
        <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 16 }}>
          <button
            onClick={handleReset}
            style={{ fontSize: '0.8125rem', color: 'var(--text-secondary)' }}
          >
            Reset to default
          </button>
          <div style={{ display: 'flex', gap: 12 }}>
            <button
              onClick={() => setOpen(false)}
              style={{
                padding: '8px 20px', fontSize: '0.875rem',
                color: 'var(--text-secondary)', border: '1px solid var(--border)',
              }}
            >
              Cancel
            </button>
            <button
              onClick={handleSave}
              style={{
                padding: '8px 20px', fontSize: '0.875rem',
                color: '#fff', background: 'var(--accent)', border: 'none',
              }}
            >
              Save
            </button>
          </div>
        </div>
      </dialog>
    </div>
  );
}
```

**Step 2: Commit**

```bash
git add eval-ui/src/components/PromptDialog.tsx
git commit -m "feat: add prompt dialog component with edit/reset functionality"
```

---

### Task 7: Frontend — Wire Prompt into App and WebSocket

**Files:**
- Modify: `eval-ui/src/App.tsx`
- Modify: `eval-ui/src/hooks/useWebSocket.ts`

**Step 1: Update useWebSocket to accept prompt**

In `eval-ui/src/hooks/useWebSocket.ts`, change the `start` function signature to include `prompt`:

```typescript
// Change the start callback to accept prompt parameter:
const start = useCallback(
  (model: string, categories: string[], samplingParams: SamplingParams, prompt: string) => {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${protocol}//${window.location.host}/ws/eval`);
    wsRef.current = ws;

    ws.onopen = () => {
      ws.send(JSON.stringify({ type: "start_eval", model, categories, samplingParams, prompt }));
    };
    ws.onmessage = (e) => {
      const msg: WSMessage = JSON.parse(e.data);
      onMessage(msg);
    };
    ws.onerror = () => onMessage({ type: "error", message: "WebSocket connection error" });
    ws.onclose = () => { wsRef.current = null; };
  },
  [onMessage]
);
```

**Step 2: Update App.tsx to use PromptDialog**

Add to imports in `App.tsx`:

```typescript
import { PromptDialog, DEFAULT_PROMPT } from "./components/PromptDialog";
```

Add state:

```typescript
const [prompt, setPrompt] = useState(DEFAULT_PROMPT);
```

Add `<PromptDialog>` after `<ModelSelector>` in setup screen:

```tsx
<ModelSelector value={model} onChange={setModel} />
<PromptDialog value={prompt} onChange={setPrompt} />
```

Update `handleStart` to pass prompt:

```typescript
start(model, selectedCategories, params, prompt);
```

**Step 3: Verify frontend builds**

Run: `cd /Users/zade/Code/spatial-bench/eval-ui && npm run build`
Expected: Build succeeds

**Step 4: Commit**

```bash
git add eval-ui/src/App.tsx eval-ui/src/hooks/useWebSocket.ts
git commit -m "feat: wire prompt dialog into app and WebSocket start message"
```

---

### Task 8: End-to-End Integration Test

**Files:**
- Create: `tests/test_integration.py`

**Step 1: Write integration smoke test**

```python
# tests/test_integration.py
"""Smoke test: generate dataset, start server, verify endpoints respond correctly."""

import json
import os
import tempfile

from fastapi.testclient import TestClient
from dataset.generate import generate_dataset


def test_full_pipeline_categories():
    """Verify dataset generation → server categories endpoint pipeline."""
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
        assert len(cats) == 12

        # Verify each category has correct task count
        for cat in cats:
            assert cat["task_count"] == 2

        # Verify manifest images are loadable
        with open(os.path.join(tmpdir, "manifest.json")) as f:
            manifest = json.load(f)
        for img in manifest["images"]:
            assert os.path.exists(os.path.join(tmpdir, img["path"]))
```

**Step 2: Run all tests**

Run: `cd /Users/zade/Code/spatial-bench && python -m pytest tests/ -v`
Expected: All tests PASS

**Step 3: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: add integration smoke test for dataset-to-server pipeline"
```

---

### Task 9: Generate Dataset and Manual E2E Verification

**Step 1: Generate the dataset**

Run: `cd /Users/zade/Code/spatial-bench && python -m dataset.generate dataset/output 10`

**Step 2: Start the backend**

Run: `cd /Users/zade/Code/spatial-bench && pip install -r server/requirements.txt && python -m uvicorn server.main:app --reload --port 8000`

**Step 3: Start the frontend**

Run: `cd /Users/zade/Code/spatial-bench/eval-ui && npm run dev`

**Step 4: Verify in browser**

- Open `http://localhost:5173`
- Confirm model dropdown loads from llama-server
- Confirm 12 categories appear with 10 tasks each
- Click "Edit" next to Prompt — verify dialog opens with default prompt
- Select a single small category, run eval
- Verify live progress streams, results show IoU scores and per-component errors

**Step 5: Commit any fixes**

```bash
git add -A
git commit -m "chore: dataset generated, e2e verified"
```
