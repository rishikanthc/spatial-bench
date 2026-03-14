"""Programmatic dataset generator for spatial reasoning benchmark."""

import json
import os
import random
from PIL import Image, ImageDraw

RESOLUTIONS = [(512, 512), (768, 768), (1024, 1024)]

# === Localization category ===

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


def _generate_localization(output_dir: str, images_per_category: int, seed: int) -> list[dict]:
    """Generate localization images: single red circle on white background."""
    entries = []
    for res_w, res_h in RESOLUTIONS:
        for size_name, size_pct in SIZE_CATEGORIES.items():
            category = f"loc_{res_w}x{res_h}_{size_name}"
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

                entries.append({
                    "id": f"{category}_{idx + 1:03d}",
                    "path": rel_path,
                    "resolution": [res_w, res_h],
                    "task_type": "localization",
                    "shape": "circle",
                    "shape_size_category": size_name,
                    "ground_truth": {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0},
                    "category": category,
                    "parent_category": "localization",
                })
    return entries


# === Grid Localization category ===

GRID_SIZES = [3, 6, 9]

def _generate_grid_image(
    res_w: int, res_h: int, grid_n: int, shaded_row: int, shaded_col: int,
) -> Image.Image:
    """Generate a grid image with black lines on white, one cell shaded blue."""
    img = Image.new("RGB", (res_w, res_h), "white")
    draw = ImageDraw.Draw(img)

    margin = int(min(res_w, res_h) * 0.05)
    grid_w = res_w - 2 * margin
    grid_h = res_h - 2 * margin
    cell_w = grid_w / grid_n
    cell_h = grid_h / grid_n

    # Shade the target cell blue
    cx0 = margin + int(shaded_col * cell_w)
    cy0 = margin + int(shaded_row * cell_h)
    cx1 = margin + int((shaded_col + 1) * cell_w)
    cy1 = margin + int((shaded_row + 1) * cell_h)
    draw.rectangle([cx0, cy0, cx1, cy1], fill="#4A90D9")

    # Draw grid lines
    line_width = max(1, int(min(res_w, res_h) * 0.003))
    for i in range(grid_n + 1):
        # Vertical lines
        x = margin + int(i * cell_w)
        draw.line([(x, margin), (x, res_h - margin)], fill="black", width=line_width)
        # Horizontal lines
        y = margin + int(i * cell_h)
        draw.line([(margin, y), (res_w - margin, y)], fill="black", width=line_width)

    return img


def _generate_grid_localization(output_dir: str, images_per_category: int, seed: int) -> list[dict]:
    """Generate grid localization images: NxN grid with one blue cell."""
    entries = []
    rng = random.Random(seed)

    for grid_n in GRID_SIZES:
        for res_w, res_h in RESOLUTIONS:
            category = f"grid_{grid_n}x{grid_n}_{res_w}x{res_h}"
            cat_dir = os.path.join(output_dir, category)
            os.makedirs(cat_dir, exist_ok=True)

            # Generate random cell positions, avoiding duplicates
            all_cells = [(r, c) for r in range(grid_n) for c in range(grid_n)]
            rng.shuffle(all_cells)
            selected = all_cells[:images_per_category]

            for idx, (row, col) in enumerate(selected):
                img = _generate_grid_image(res_w, res_h, grid_n, row, col)

                filename = f"{idx + 1:03d}.png"
                rel_path = f"{category}/{filename}"
                img.save(os.path.join(output_dir, rel_path))

                entries.append({
                    "id": f"{category}_{idx + 1:03d}",
                    "path": rel_path,
                    "resolution": [res_w, res_h],
                    "task_type": "grid_localization",
                    "grid_size": grid_n,
                    "ground_truth": {"row": row, "col": col},
                    "category": category,
                    "parent_category": "grid_localization",
                })
    return entries


# === Main generator ===

def generate_dataset(output_dir: str, images_per_category: int = 10, seed: int = 42) -> str:
    """Generate the full dataset. Returns path to manifest.json."""
    os.makedirs(output_dir, exist_ok=True)

    entries = []
    entries.extend(_generate_localization(output_dir, images_per_category, seed))
    entries.extend(_generate_grid_localization(output_dir, images_per_category, seed))

    manifest = {"images": entries}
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
