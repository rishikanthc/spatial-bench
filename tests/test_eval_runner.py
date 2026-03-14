# tests/test_eval_runner.py
from server.eval_runner import build_chat_completion_request, parse_bbox_response, parse_grid_response, BBOX_GBNF_GRAMMAR, grid_gbnf_grammar

def test_bbox_gbnf_grammar_structure():
    assert "root" in BBOX_GBNF_GRAMMAR
    assert "x" in BBOX_GBNF_GRAMMAR
    assert "width" in BBOX_GBNF_GRAMMAR
    assert "[1-9]" in BBOX_GBNF_GRAMMAR

def test_grid_gbnf_grammar_3x3():
    g = grid_gbnf_grammar(3)
    assert "row" in g
    assert "col" in g
    assert '"0"' in g
    assert '"2"' in g
    # Should not allow 3 or higher
    assert '"3"' not in g

def test_grid_gbnf_grammar_9x9():
    g = grid_gbnf_grammar(9)
    assert '"8"' in g
    assert '"9"' not in g

def test_parse_bbox_response_valid():
    raw = '{"x": 10, "y": 20, "width": 50, "height": 50}'
    result = parse_bbox_response(raw)
    assert result == {"x": 10, "y": 20, "width": 50, "height": 50}

def test_parse_bbox_response_invalid():
    result = parse_bbox_response("not json")
    assert result is None

def test_parse_grid_response_valid():
    result = parse_grid_response('{"row": 1, "col": 2}')
    assert result == {"row": 1, "col": 2}

def test_parse_grid_response_invalid():
    result = parse_grid_response('{"x": 1}')
    assert result is None

def test_build_chat_completion_request():
    req = build_chat_completion_request(
        model="test-model",
        prompt="Find the shape",
        image_b64="abc123",
        sampling_params={"temperature": 0.1, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "repeat_penalty": 1.1, "n_predict": 512, "seed": 42},
        grammar=BBOX_GBNF_GRAMMAR,
    )
    assert req["grammar"] == BBOX_GBNF_GRAMMAR
    assert req["model"] == "test-model"
    assert req["messages"][0]["role"] == "user"
    assert "abc123" in req["messages"][0]["content"][0]["image_url"]["url"]
    assert req["temperature"] == 0.1

def test_build_chat_completion_request_no_grammar():
    req = build_chat_completion_request(
        model="test-model",
        prompt="test",
        image_b64="abc",
        sampling_params={},
    )
    assert "grammar" not in req
