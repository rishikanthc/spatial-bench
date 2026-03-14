"""Evaluation runner — sends images to llama-server with GBNF-constrained decoding."""

import base64
import json
import os
import time
from typing import Any

import httpx

LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "https://llama.ai.rkth.io")

GBNF_GRAMMAR = """\
root   ::= "{" ws "\"x\"" ws ":" ws int "," ws "\"y\"" ws ":" ws int "," ws "\"width\"" ws ":" ws int "," ws "\"height\"" ws ":" ws int ws "}"
int    ::= [0-9]+
ws     ::= [ \\t\\n]*\
"""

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
