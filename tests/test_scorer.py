from server.scorer import compute_iou, score_bbox, score_grid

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

def test_score_grid_exact_match():
    result = score_grid({"row": 1, "col": 2}, {"row": 1, "col": 2}, grid_size=3)
    assert result["exact_match"] == 1.0
    assert result["manhattan_distance"] == 0
    assert result["chebyshev_distance"] == 0

def test_score_grid_wrong_cell():
    result = score_grid({"row": 0, "col": 0}, {"row": 2, "col": 2}, grid_size=3)
    assert result["exact_match"] == 0.0
    assert result["manhattan_distance"] == 4
    assert result["chebyshev_distance"] == 2

def test_score_grid_adjacent():
    result = score_grid({"row": 1, "col": 1}, {"row": 1, "col": 2}, grid_size=6)
    assert result["exact_match"] == 0.0
    assert result["manhattan_distance"] == 1
    assert result["chebyshev_distance"] == 1
