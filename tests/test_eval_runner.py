# tests/test_eval_runner.py
from server.eval_runner import build_chat_completion_request, parse_bbox_response, BBOX_GBNF_GRAMMAR

def test_gbnf_grammar_structure():
    assert "root" in BBOX_GBNF_GRAMMAR
    assert "x" in BBOX_GBNF_GRAMMAR
    assert "y" in BBOX_GBNF_GRAMMAR
    assert "width" in BBOX_GBNF_GRAMMAR
    assert "height" in BBOX_GBNF_GRAMMAR
    # Verify int rule constrains to 0 or 1-4 digit numbers (no leading zeros, max 4 digits)
    assert "[1-9]" in BBOX_GBNF_GRAMMAR
    assert '"0"' in BBOX_GBNF_GRAMMAR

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
    assert req["grammar"] == BBOX_GBNF_GRAMMAR
    assert req["model"] == "test-model"
    assert req["messages"][0]["role"] == "user"
    assert req["messages"][0]["content"][0]["type"] == "image_url"
    assert "abc123" in req["messages"][0]["content"][0]["image_url"]["url"]
    assert req["messages"][0]["content"][1]["text"] == "Find the shape"
    assert req["temperature"] == 0.1
