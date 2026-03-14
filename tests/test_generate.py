import json
import os
import tempfile
from dataset.generate import generate_dataset

def test_generate_creates_manifest():
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_dataset(output_dir=tmpdir, images_per_category=2)
        manifest_path = os.path.join(tmpdir, "manifest.json")
        assert os.path.exists(manifest_path)
        with open(manifest_path) as f:
            manifest = json.load(f)
        # 3 resolutions x 3 sizes = 9 localization + 3 grid_sizes x 3 resolutions = 9 grid = 18 categories
        # 18 categories x 2 images = 36
        assert len(manifest["images"]) == 36

def test_generate_images_exist():
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_dataset(output_dir=tmpdir, images_per_category=1)
        with open(os.path.join(tmpdir, "manifest.json")) as f:
            manifest = json.load(f)
        for entry in manifest["images"]:
            img_path = os.path.join(tmpdir, entry["path"])
            assert os.path.exists(img_path), f"Missing: {entry['path']}"

def test_bbox_within_image_bounds():
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_dataset(output_dir=tmpdir, images_per_category=2)
        with open(os.path.join(tmpdir, "manifest.json")) as f:
            manifest = json.load(f)
        for entry in manifest["images"]:
            if entry["task_type"] != "localization":
                continue
            w, h = entry["resolution"]
            bb = entry["ground_truth"]
            assert bb["x"] >= 0 and bb["y"] >= 0
            assert bb["x"] + bb["width"] <= w
            assert bb["y"] + bb["height"] <= h

def test_manifest_entry_fields():
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_dataset(output_dir=tmpdir, images_per_category=1)
        with open(os.path.join(tmpdir, "manifest.json")) as f:
            manifest = json.load(f)
        for entry in manifest["images"]:
            assert "id" in entry
            assert "path" in entry
            assert "resolution" in entry
            assert "task_type" in entry
            assert "ground_truth" in entry
            assert "category" in entry
            assert "parent_category" in entry

def test_grid_entries_have_valid_coords():
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_dataset(output_dir=tmpdir, images_per_category=2)
        with open(os.path.join(tmpdir, "manifest.json")) as f:
            manifest = json.load(f)
        for entry in manifest["images"]:
            if entry["task_type"] != "grid_localization":
                continue
            gt = entry["ground_truth"]
            grid_n = entry["grid_size"]
            assert 0 <= gt["row"] < grid_n
            assert 0 <= gt["col"] < grid_n
