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
        # 4 resolutions x 3 sizes x 2 images = 24
        assert len(manifest["images"]) == 24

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
            w, h = entry["resolution"]
            bb = entry["bbox"]
            assert bb["x"] >= 0 and bb["y"] >= 0
            assert bb["x"] + bb["width"] <= w
            assert bb["y"] + bb["height"] <= h

def test_manifest_entry_fields():
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_dataset(output_dir=tmpdir, images_per_category=1)
        with open(os.path.join(tmpdir, "manifest.json")) as f:
            manifest = json.load(f)
        entry = manifest["images"][0]
        assert "id" in entry
        assert "path" in entry
        assert "resolution" in entry
        assert "shape" in entry
        assert "shape_size_category" in entry
        assert "bbox" in entry
        assert "category" in entry
