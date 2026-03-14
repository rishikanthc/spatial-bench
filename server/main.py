"""FastAPI eval server for spatial reasoning benchmark."""

import json
import os

import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from server.eval_runner import run_completion, parse_bbox_response, DEFAULT_PROMPT, load_image_as_base64
from server.scorer import score_bbox

LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "https://llama.ai.rkth.io")
DATASET_DIR = os.environ.get("DATASET_DIR", "dataset/output")

from fastapi.staticfiles import StaticFiles

app = FastAPI()

# Serve dataset images at /dataset/
app.mount("/dataset", StaticFiles(directory=DATASET_DIR), name="dataset")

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

            result = await run_completion(model, prompt, image_b64, sampling_params)

            # Send stats
            await ws.send_json({
                "type": "stats",
                "tokensPerSec": result["tokens_per_sec"],
                "latencyMs": result["latency_ms"],
                "tokensGenerated": result["tokens_generated"],
            })

            # Stream the token output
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
                "score": {"score": scores["iou"], "details": {**scores, "image_path": f"/dataset/{task['path']}"}},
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
