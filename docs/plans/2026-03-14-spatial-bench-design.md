# Spatial Bench — Design Document

## Overview

A benchmark for evaluating small multimodal language models on spatial reasoning tasks. The benchmark tests whether models can localize a shape in an image and predict its bounding box accurately.

## Components

### 1. Dataset Generator (Python)

Standalone script that programmatically generates images and ground truth labels.

**Shape:** Single filled red circle on white background (minimal starting point, expandable).

**Position strategy:** 10 images per category — positions spread across the image using a grid-like distribution plus random offsets to cover center, edges, and corners.

**Resolution x Size matrix (12 categories, 120 images total):**

| Resolution | Small (8%) | Medium (20%) | Large (40%) |
|------------|-----------|-------------|-------------|
| 224x224    | category  | category    | category    |
| 384x384    | category  | category    | category    |
| 512x512    | category  | category    | category    |
| 768x768    | category  | category    | category    |

Shape size is percentage of image dimension (e.g., 8% of 224 = ~18px diameter).

**Output structure:**
```
dataset/output/{resolution}_{size}/NNN.png
dataset/output/manifest.json
```

**Manifest format:**
```json
{
  "images": [
    {
      "id": "224x224_small_001",
      "path": "224x224_small/001.png",
      "resolution": [224, 224],
      "shape": "circle",
      "shape_size_category": "small",
      "bbox": {"x": 45, "y": 102, "width": 18, "height": 18},
      "category": "224x224_small"
    }
  ]
}
```

### 2. Backend Eval Server (Python/FastAPI)

Serves the API the eval-ui frontend expects, runs evaluations against llama-server.

**Endpoints:**
- `GET /api/models` — proxies model list from `https://llama.ai.rkth.io/v1/models`
- `GET /api/categories` — reads manifest, returns the 12 categories with task counts
- `WS /api/eval` — runs evaluation, streams progress via WebSocket

**llama.cpp integration:**
- Uses `/completion` endpoint for GBNF grammar support
- Image sent as base64 in `image_data` field
- GBNF grammar constrains output to: `{"x": <int>, "y": <int>, "width": <int>, "height": <int>}`
- Chat template handling delegated to llama-server (assumed pre-configured)

**Prompt:** Configurable from UI. Default: "Locate the shape in this image and return its bounding box as JSON with keys x, y, width, height in pixel coordinates."

**Scoring:**
- IoU (Intersection over Union) — primary metric, 0-1
- Per-component absolute pixel error — x, y, width, height individually

**File structure:**
```
server/
  main.py          — FastAPI app, endpoints, WebSocket handler
  eval_runner.py   — evaluation logic, llama.cpp client
  scorer.py        — IoU + per-component scoring
  requirements.txt
```

### 3. Frontend (eval-ui modifications)

Minimal changes to existing template:

- **Prompt dialog:** Button near model selector opens a modal with textarea for prompt editing. Default prompt shown as truncated one-liner in main UI.
- **Prompt in WebSocket message:** Prompt value included in the eval start payload.
- **Results details:** Show IoU and per-component errors in task result details.
- Everything else (model selector, sampling config, categories, live progress, results) works as-is from the template.

## Bounding Box Format

Absolute pixel coordinates: `{"x": int, "y": int, "width": int, "height": int}` where x,y is top-left corner.

## GBNF Grammar

```
root   ::= "{" ws "\"x\"" ws ":" ws int "," ws "\"y\"" ws ":" ws int "," ws "\"width\"" ws ":" ws int "," ws "\"height\"" ws ":" ws int ws "}"
int    ::= [0-9]+
ws     ::= [ \t\n]*
```

## Scoring Details

**IoU:** intersection_area / union_area of predicted vs ground truth boxes.

**Per-component error:** absolute difference in pixels for each of x, y, width, height. Reported individually to diagnose whether model fails on position vs size.
