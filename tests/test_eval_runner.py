# tests/test_eval_runner.py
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
