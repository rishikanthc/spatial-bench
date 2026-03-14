# tests/test_eval_runner.py
from server.eval_runner import build_chat_completion_request, parse_bbox_response, BBOX_JSON_SCHEMA

def test_bbox_json_schema_has_required_fields():
    assert BBOX_JSON_SCHEMA["type"] == "object"
    for key in ("x", "y", "width", "height"):
        assert key in BBOX_JSON_SCHEMA["properties"]
        assert BBOX_JSON_SCHEMA["properties"][key]["type"] == "integer"
    assert set(BBOX_JSON_SCHEMA["required"]) == {"x", "y", "width", "height"}

def test_parse_bbox_response_valid():
    raw = '{"x": 10, "y": 20, "width": 50, "height": 50}'
    result = parse_bbox_response(raw)
    assert result == {"x": 10, "y": 20, "width": 50, "height": 50}

def test_parse_bbox_response_invalid():
    result = parse_bbox_response("not json")
    assert result is None

def test_build_chat_completion_request():
    req = build_chat_completion_request(
        model="test-model",
        prompt="Find the shape",
        image_b64="abc123",
        sampling_params={"temperature": 0.1, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "repeat_penalty": 1.1, "n_predict": 512, "seed": 42},
    )
    assert req["json_schema"] == BBOX_JSON_SCHEMA
    assert req["model"] == "test-model"
    assert req["messages"][0]["role"] == "user"
    assert req["messages"][0]["content"][0]["type"] == "image_url"
    assert "abc123" in req["messages"][0]["content"][0]["image_url"]["url"]
    assert req["messages"][0]["content"][1]["text"] == "Find the shape"
    assert req["temperature"] == 0.1
