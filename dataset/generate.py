"""Programmatic dataset generator for spatial reasoning benchmark."""

import json
import os
import random
from PIL import Image, ImageDraw

RESOLUTIONS = [(224, 224), (384, 384), (512, 512), (768, 768)]
SIZE_CATEGORIES = {
    "small": 0.08,
    "medium": 0.20,
    "large": 0.40,
}

def _generate_positions(n: int, img_w: int, img_h: int, radius: int, seed: int = 42) -> list[tuple[int, int]]:
    """Generate n positions for the circle center, ensuring bbox stays within bounds."""
    rng = random.Random(seed)
    positions = []
    margin = radius
    grid_size = max(2, int(n ** 0.5))
    cell_w = (img_w - 2 * margin) / grid_size
    cell_h = (img_h - 2 * margin) / grid_size

    for i in range(n):
        row = i // grid_size
        col = i % grid_size
        cx = int(margin + col * cell_w + cell_w / 2 + rng.randint(-int(cell_w * 0.3), int(cell_w * 0.3)))
        cy = int(margin + row * cell_h + cell_h / 2 + rng.randint(-int(cell_h * 0.3), int(cell_h * 0.3)))
        cx = max(margin, min(img_w - margin, cx))
        cy = max(margin, min(img_h - margin, cy))
        positions.append((cx, cy))
    return positions


def generate_dataset(output_dir: str, images_per_category: int = 10, seed: int = 42) -> str:
    """Generate the full dataset. Returns path to manifest.json."""
    os.makedirs(output_dir, exist_ok=True)
    manifest_images = []

    for res_w, res_h in RESOLUTIONS:
        for size_name, size_pct in SIZE_CATEGORIES.items():
            category = f"{res_w}x{res_h}_{size_name}"
            cat_dir = os.path.join(output_dir, category)
            os.makedirs(cat_dir, exist_ok=True)

            diameter = max(4, int(min(res_w, res_h) * size_pct))
            radius = diameter // 2

            positions = _generate_positions(
                images_per_category, res_w, res_h, radius, seed=seed
            )

            for idx, (cx, cy) in enumerate(positions):
                img = Image.new("RGB", (res_w, res_h), "white")
                draw = ImageDraw.Draw(img)
                x0 = cx - radius
                y0 = cy - radius
                x1 = cx + radius
                y1 = cy + radius
                draw.ellipse([x0, y0, x1, y1], fill="red")

                filename = f"{idx + 1:03d}.png"
                rel_path = f"{category}/{filename}"
                img.save(os.path.join(output_dir, rel_path))

                bbox_x = x0
                bbox_y = y0
                bbox_w = x1 - x0
                bbox_h = y1 - y0

                manifest_images.append({
                    "id": f"{category}_{idx + 1:03d}",
                    "path": rel_path,
                    "resolution": [res_w, res_h],
                    "shape": "circle",
                    "shape_size_category": size_name,
                    "bbox": {"x": bbox_x, "y": bbox_y, "width": bbox_w, "height": bbox_h},
                    "category": category,
                })

    manifest = {"images": manifest_images}
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest_path


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "dataset/output"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    path = generate_dataset(out, images_per_category=n)
    print(f"Generated dataset: {path}")
