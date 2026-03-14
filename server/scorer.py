from typing import TypedDict

class BBox(TypedDict):
    x: int
    y: int
    width: int
    height: int

def compute_iou(pred: BBox, gt: BBox) -> float:
    x1 = max(pred["x"], gt["x"])
    y1 = max(pred["y"], gt["y"])
    x2 = min(pred["x"] + pred["width"], gt["x"] + gt["width"])
    y2 = min(pred["y"] + pred["height"], gt["y"] + gt["height"])

    if x2 <= x1 or y2 <= y1:
        return 0.0

    intersection = (x2 - x1) * (y2 - y1)
    area_pred = pred["width"] * pred["height"]
    area_gt = gt["width"] * gt["height"]
    union = area_pred + area_gt - intersection

    if union == 0:
        return 0.0

    return intersection / union

def score_bbox(pred: BBox, gt: BBox) -> dict:
    return {
        "iou": compute_iou(pred, gt),
        "error_x": abs(pred["x"] - gt["x"]),
        "error_y": abs(pred["y"] - gt["y"]),
        "error_width": abs(pred["width"] - gt["width"]),
        "error_height": abs(pred["height"] - gt["height"]),
    }


class GridCoord(TypedDict):
    row: int
    col: int

def score_grid(pred: GridCoord, gt: GridCoord, grid_size: int = 1) -> dict:
    """Score a grid localization prediction.
    Returns exact match, Manhattan distance, and Chebyshev distance.
    Distances are normalized by (grid_size - 1) so they range 0-1."""
    exact = pred["row"] == gt["row"] and pred["col"] == gt["col"]
    dr = abs(pred["row"] - gt["row"])
    dc = abs(pred["col"] - gt["col"])
    manhattan = dr + dc
    chebyshev = max(dr, dc)
    max_dist = max(1, grid_size - 1)
    return {
        "exact_match": 1.0 if exact else 0.0,
        "manhattan_distance": manhattan,
        "chebyshev_distance": chebyshev,
        "normalized_distance": manhattan / (2 * max_dist),
        "pred_row": pred["row"],
        "pred_col": pred["col"],
        "gt_row": gt["row"],
        "gt_col": gt["col"],
    }
