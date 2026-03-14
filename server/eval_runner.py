"""Evaluation runner — sends images to llama-server with GBNF-constrained decoding."""

import base64
import json
import os
import time
from typing import Any

import httpx

LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "https://llama.ai.rkth.io")

# --- GBNF Grammars ---

# Localization: {"x": N, "y": N, "width": N, "height": N} where N is 0-9999
BBOX_GBNF_GRAMMAR = r"""root   ::= "{" ws "\"x\"" ws ":" ws int "," ws "\"y\"" ws ":" ws int "," ws "\"width\"" ws ":" ws int "," ws "\"height\"" ws ":" ws int ws "}"
int    ::= "0" | [1-9] [0-9]? [0-9]? [0-9]?
ws     ::= [ \t\n]*"""


def grid_gbnf_grammar(grid_size: int) -> str:
    """Generate GBNF grammar for grid localization with range-restricted coordinates.
    For a 3x3 grid: row/col in [0,1,2]. For 6x6: [0..5]. For 9x9: [0..8]."""
    max_val = grid_size - 1
    if max_val <= 9:
        # Single digit range: "0" | "1" | ... | "N"
        digits = " | ".join(f'"{i}"' for i in range(max_val + 1))
        coord_rule = f"coord  ::= {digits}"
    else:
        coord_rule = 'coord  ::= "0" | [1-9] [0-9]?'

    return f"""root   ::= "{{" ws "\\"row\\"" ws ":" ws coord "," ws "\\"col\\"" ws ":" ws coord ws "}}"
{coord_rule}
ws     ::= [ \\t\\n]*"""


# --- Prompts ---

DEFAULT_PROMPT = """\
You are a vision system that detects simple geometric shapes in images.

Your task is to locate the target shape in the image and return a bounding box.

Definition of Bounding Box
The bounding box should tightly enclose the visible pixels of the shape.

Use the following coordinate system:

\u2022 The origin (0,0) is the TOP-LEFT corner of the image
\u2022 x increases to the right
\u2022 y increases downward
\u2022 width and height are measured in pixels

Bounding Box Format

Return ONLY valid JSON with the following fields:

{{
  "x": <integer>,
  "y": <integer>,
  "width": <integer>,
  "height": <integer>
}}

Where:

x = horizontal coordinate of the top-left corner of the box
y = vertical coordinate of the top-left corner of the box
width = width of the box in pixels
height = height of the box in pixels

Requirements

\u2022 The bounding box must tightly contain the shape
\u2022 Do NOT include extra padding
\u2022 Do NOT include explanation text
\u2022 Do NOT output anything except JSON
\u2022 Coordinates must be integers

If the shape cannot be confidently detected, return:

{{
  "x": -1,
  "y": -1,
  "width": -1,
  "height": -1
}}"""


def grid_prompt(grid_size: int) -> str:
    """Generate a carefully constructed prompt for grid localization tasks."""
    max_idx = grid_size - 1
    return f"""\
You are a vision system that analyzes grid images.

The image shows a {grid_size}\u00d7{grid_size} grid with black lines on a white background. Exactly one cell is shaded blue.

Your task: identify which cell is shaded blue and return its position.

Grid Coordinate System

\u2022 The grid has {grid_size} rows and {grid_size} columns
\u2022 Row 0 is the TOP row, row {max_idx} is the BOTTOM row
\u2022 Column 0 is the LEFT column, column {max_idx} is the RIGHT column
\u2022 Coordinates are zero-indexed integers from 0 to {max_idx}

Step-by-step approach:
1. Look at the grid and find the blue shaded cell
2. Count rows from the top (starting at 0) to determine the row
3. Count columns from the left (starting at 0) to determine the column

Response Format

Return ONLY valid JSON:

{{
  "row": <integer 0-{max_idx}>,
  "col": <integer 0-{max_idx}>
}}

Requirements

\u2022 row and col must be integers from 0 to {max_idx}
\u2022 Do NOT include explanation text
\u2022 Do NOT output anything except JSON"""


# --- Request building ---

def build_chat_completion_request(
    model: str,
    prompt: str,
    image_b64: str,
    sampling_params: dict[str, Any],
    grammar: str | None = None,
) -> dict:
    """Build the request body for llama-server /v1/chat/completions endpoint."""
    req = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                    },
                    {
                        "type": "text",
                        "text": prompt,
                    },
                ],
            }
        ],
        "max_tokens": sampling_params.get("n_predict", 512),
        "temperature": sampling_params.get("temperature", 0.1),
        "top_p": sampling_params.get("top_p", 0.9),
        "top_k": sampling_params.get("top_k", 40),
        "min_p": sampling_params.get("min_p", 0.05),
        "repeat_penalty": sampling_params.get("repeat_penalty", 1.1),
        "seed": sampling_params.get("seed", 42),
    }
    if grammar:
        req["grammar"] = grammar
    return req


# --- Response parsing ---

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


def parse_grid_response(raw: str) -> dict | None:
    """Parse the JSON grid coordinate from model output. Returns None on failure."""
    try:
        data = json.loads(raw.strip())
        if "row" in data and "col" in data:
            return {"row": int(data["row"]), "col": int(data["col"])}
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    return None


# --- Utilities ---

def load_image_as_base64(image_path: str) -> str:
    """Read an image file and return its base64-encoded contents."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


async def run_completion(
    model: str,
    prompt: str,
    image_b64: str,
    sampling_params: dict[str, Any],
    grammar: str | None = None,
) -> dict:
    """Send a chat completion request to llama-server and return the response.
    Returns dict with keys: content, tokens_per_sec, latency_ms, tokens_generated."""
    req_body = build_chat_completion_request(model, prompt, image_b64, sampling_params, grammar)

    t0 = time.monotonic()
    async with httpx.AsyncClient(verify=False, timeout=120.0) as client:
        resp = await client.post(f"{LLAMA_SERVER_URL}/v1/chat/completions", json=req_body)
        resp.raise_for_status()

    latency_ms = (time.monotonic() - t0) * 1000
    data = resp.json()

    content = data["choices"][0]["message"]["content"]
    tokens_generated = data.get("usage", {}).get("completion_tokens", 0)
    timings = data.get("timings", {})
    tokens_per_sec = timings.get("predicted_per_second",
        tokens_generated / (latency_ms / 1000) if latency_ms > 0 else 0
    )

    return {
        "content": content,
        "tokens_per_sec": tokens_per_sec,
        "latency_ms": latency_ms,
        "tokens_generated": tokens_generated,
    }
