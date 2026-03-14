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
