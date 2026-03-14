"""FastAPI eval server for spatial reasoning benchmark."""

import json
import os

import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from server.eval_runner import (
    run_completion, parse_bbox_response, parse_grid_response,
    DEFAULT_PROMPT, grid_prompt, load_image_as_base64,
    BBOX_GBNF_GRAMMAR, grid_gbnf_grammar,
)
from server.scorer import score_bbox, score_grid

LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "https://llama.ai.rkth.io")
DATASET_DIR = os.environ.get("DATASET_DIR", "dataset/output")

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
    # Group by category, track parent_category
    cats: dict[str, dict] = {}
    for img in manifest["images"]:
        cat = img["category"]
        if cat not in cats:
            cats[cat] = {
                "count": 0,
                "parent_category": img.get("parent_category", "localization"),
                "task_type": img.get("task_type", "localization"),
            }
        cats[cat]["count"] += 1

    def format_name(cat_id: str) -> str:
        # loc_512x512_small -> 512x512 small
        # grid_3x3_512x512 -> 3x3 grid 512x512
        if cat_id.startswith("loc_"):
            parts = cat_id[4:]
            return parts.replace("_", " ").replace("x", "\u00d7", 1)
        elif cat_id.startswith("grid_"):
            parts = cat_id[5:].split("_")
            grid = parts[0].replace("x", "\u00d7")
            res = parts[1].replace("x", "\u00d7")
            return f"{grid} grid {res}"
        return cat_id

    return {
        "categories": [
            {
                "id": cat_id,
                "name": format_name(cat_id),
                "description": f"{info['task_type']} task",
                "task_count": info["count"],
                "parent_category": info["parent_category"],
                "task_type": info["task_type"],
            }
            for cat_id, info in sorted(cats.items())
        ]
    }

@app.websocket("/ws/eval")
async def websocket_eval(ws: WebSocket):
    await ws.accept()
    try:
        start_msg = await ws.receive_json()
        model = start_msg.get("model", "")
        categories = start_msg.get("categories", [])
        sampling_params = start_msg.get("samplingParams", {})
        prompt_override = start_msg.get("prompt", "")

        manifest = _load_manifest()
        tasks = [img for img in manifest["images"] if img["category"] in categories]

        category_results: dict[str, list] = {}
        task_index = 0

        for task in tasks:
            cat = task["category"]
            task_type = task.get("task_type", "localization")
            if cat not in category_results:
                category_results[cat] = []

            await ws.send_json({
                "type": "task_start",
                "category": cat,
                "taskIndex": task_index,
                "taskName": task["id"],
            })

            image_path = os.path.join(DATASET_DIR, task["path"])
            image_b64 = load_image_as_base64(image_path)

            # Select grammar and prompt based on task type
            if task_type == "grid_localization":
                grid_n = task["grid_size"]
                grammar = grid_gbnf_grammar(grid_n)
                prompt = prompt_override if prompt_override else grid_prompt(grid_n)
            else:
                grammar = BBOX_GBNF_GRAMMAR
                prompt = prompt_override if prompt_override else DEFAULT_PROMPT

            result = await run_completion(model, prompt, image_b64, sampling_params, grammar)

            await ws.send_json({
                "type": "stats",
                "tokensPerSec": result["tokens_per_sec"],
                "latencyMs": result["latency_ms"],
                "tokensGenerated": result["tokens_generated"],
            })

            await ws.send_json({
                "type": "token",
                "text": result["content"],
            })

            # Score based on task type
            gt = task["ground_truth"]
            extra_details = {
                "image_path": f"/dataset/{task['path']}",
                "task_type": task_type,
            }

            if task_type == "grid_localization":
                pred = parse_grid_response(result["content"])
                if pred:
                    scores = score_grid(pred, gt, grid_size=grid_n)
                else:
                    scores = {"exact_match": 0.0, "manhattan_distance": -1, "chebyshev_distance": -1, "normalized_distance": 1.0, "pred_row": -1, "pred_col": -1, "gt_row": gt["row"], "gt_col": gt["col"]}
                primary_score = scores["exact_match"]
                extra_details["grid_size"] = task["grid_size"]
            else:
                pred_bbox = parse_bbox_response(result["content"])
                if pred_bbox:
                    scores = score_bbox(pred_bbox, gt)
                else:
                    scores = {"iou": 0.0, "error_x": -1, "error_y": -1, "error_width": -1, "error_height": -1}
                primary_score = scores["iou"]

            task_result = {
                "category": cat,
                "task_index": task_index,
                "task_name": task["id"],
                "prompt": prompt,
                "response": result["content"],
                "expected": json.dumps(gt),
                "score": {"score": primary_score, "details": {**scores, **extra_details}},
                "tokens_per_sec": result["tokens_per_sec"],
                "latency_ms": result["latency_ms"],
                "tokens_generated": result["tokens_generated"],
            }
            category_results[cat].append(task_result)

            await ws.send_json({
                "type": "task_complete",
                "category": cat,
                "taskIndex": task_index,
                "score": primary_score,
                "response": result["content"],
                "expected": json.dumps(gt),
                "details": {**scores, **extra_details},
            })

            task_index += 1

        # Category and overall scores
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
