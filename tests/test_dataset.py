import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile


BINARY = Path(sys.argv.pop(1)).resolve()
# An 8x6 grayscale JPEG generated for these tests.
JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRof"
    "Hh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAAGAAgBAREA/8QAFAAB"
    "AAAAAAAAAAAAAAAAAAAABv/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8APv/Z"
)


def frame(name, *categories):
    return {"name": name, "labels": [{"category": category} for category in categories]}


class DatasetLoaderTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="visionx-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "dataset with spaces"
        self.labels = self.root / "labels/det_20"
        self.labels.mkdir(parents=True)
        self.train = self.root / "images/100k/train"
        self.train.mkdir(parents=True)

    def write_annotations(self, frames, split="train"):
        (self.labels / f"det_{split}.json").write_text(json.dumps(frames), encoding="utf-8")

    def run_loader(self, limit=1, split="train"):
        return subprocess.run(
            [BINARY, "--dataset", self.root, "--split", split, "--limit", str(limit)],
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_archive_staging_and_all_splits(self):
        directory = self.root.parent
        image_zip = directory / "images.zip"
        annotation_zip = directory / "labels.zip"
        notice = directory / "license.txt"
        notice.write_text("Generated test images.")
        with ZipFile(image_zip, "w") as images, ZipFile(annotation_zip, "w") as annotations:
            for split in ("train", "val", "test"):
                images.writestr(f"bdd100k/images/100k/{split}/sample.jpg", JPEG)
                annotations.writestr(f"100k/{split}/sample.json", json.dumps({
                    "name": "sample", "frames": [{"objects": [{"category": "bus", "box2d": {}}]}],
                }))
        staged = directory / "staged"
        command = [
            sys.executable, Path(__file__).resolve().parents[1] / "scripts/prepare_bdd_archives.py",
            "--images", image_zip, "--labels", annotation_zip, "--license", notice,
            "--output", staged, "--train", "1", "--val", "1", "--test", "1",
        ]
        prepared = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertEqual(prepared.returncode, 0, prepared.stderr)
        loaded = subprocess.run([BINARY, "--dataset", staged, "--split", "all", "--limit", "3"],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(loaded.returncode, 0, loaded.stderr)
        report = json.loads(loaded.stdout)
        self.assertEqual(report["selected_count"], 3)
        self.assertEqual(report["label_counts"]["bus"], 3)
        self.assertEqual(set(report["annotation_paths"]), {"train", "val", "test"})

    def test_deterministic_selection_and_label_counts(self):
        for name in ("c.jpg", "b.jpg", "a.jpg"):
            (self.train / name).write_bytes(JPEG)
        frames = [
            frame("c.jpg", "truck"),
            frame("b.jpg", "bus", "bus", "motor", "trailer"),
            frame("a.jpg", "pedestrian", "bicycle"),
        ]
        self.write_annotations(frames)
        first = self.run_loader(limit=2)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.write_annotations(frames[::-1])
        self.assertEqual(first.stdout, self.run_loader(limit=2).stdout)

        report = json.loads(first.stdout)
        self.assertTrue(report["complete"])
        self.assertEqual(report["annotation_release"], "Detection 2020")
        self.assertEqual([entry["id"] for entry in report["selected"]], [0, 1])
        self.assertEqual(
            [entry["relative_path"] for entry in report["selected"]],
            ["images/100k/train/a.jpg", "images/100k/train/b.jpg"],
        )
        self.assertEqual(
            [(entry["width"], entry["height"]) for entry in report["selected"]], [(8, 6), (8, 6)]
        )
        bits = report["label_bits"]
        self.assertEqual(report["selected"][1]["label_mask"], (1 << bits["bus"]) | (1 << bits["motorcycle"]))
        self.assertEqual(report["label_counts"]["bus"], 1)
        self.assertEqual(report["label_counts"]["truck"], 0)

    def test_invalid_records_reported_and_valid_image_selected(self):
        for name in ("duplicate.jpg", "orphan.jpg", "nolabels.jpg", "unknown.jpg", "valid.jpg"):
            (self.train / name).write_bytes(JPEG)
        (self.train / "corrupt.jpg").write_bytes(b"this is not an image")
        (self.train / "truncated.jpg").write_bytes(JPEG[:-2])
        (self.train / "link.jpg").symlink_to("valid.jpg")
        (self.train / "directory.jpg").mkdir()
        self.write_annotations([
            frame("valid.jpg"),
            frame("link.jpg", "car"),
            frame("../outside.jpg", "car"),
            frame("unknown.jpg", "unrecognized object"),
            frame("duplicate.jpg", "car"),
            frame("duplicate.jpg", "truck"),
            frame("Missing.jpg", "car"),
            frame("corrupt.jpg", "car"),
            frame("truncated.jpg", "car"),
            frame("directory.jpg", "car"),
            {"name": "nolabels.jpg"},
        ])
        result = self.run_loader()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(len(report["selected"]), 1)
        self.assertEqual(report["selected"][0]["relative_path"], "images/100k/train/valid.jpg")
        self.assertEqual(report["selected"][0]["label_mask"], 0)
        reasons = {entry["filename"]: entry["reason"] for entry in report["excluded"]}
        self.assertEqual(reasons, {
            "../outside.jpg": "invalid_filename",
            "Missing.jpg": "missing_image",
            "corrupt.jpg": "invalid_jpeg",
            "directory.jpg": "not_a_regular_image_file",
            "duplicate.jpg": "duplicate_annotation",
            "link.jpg": "symlink_image",
            "nolabels.jpg": "missing_or_invalid_labels",
            "orphan.jpg": "missing_annotation",
            "truncated.jpg": "invalid_jpeg",
            "unknown.jpg": "unknown_category",
        })

    def test_validation_split_with_same_name_stays_separate(self):
        validation = self.root / "images/100k/val"
        validation.mkdir()
        (validation / "same.jpg").write_bytes(JPEG)
        (self.train / "same.jpg").write_bytes(JPEG)
        self.write_annotations([frame("same.jpg", "bus")])
        self.write_annotations([frame("same.jpg", "bicycle")], split="val")
        result = self.run_loader(split="val")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["annotation_path"], "labels/det_20/det_val.json")
        self.assertEqual(report["selected"][0]["relative_path"], "images/100k/val/same.jpg")
        self.assertEqual(report["label_counts"]["bus"], 0)
        self.assertEqual(report["label_counts"]["bicycle"], 1)

    def test_shortage_is_an_auditable_failure(self):
        self.write_annotations([])
        result = self.run_loader()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("selected 0 of 1 requested", result.stderr)
        self.assertFalse(json.loads(result.stdout)["complete"])

    def test_bad_json_and_trailing_data_do_not_emit_a_manifest(self):
        for content in ('{"frames": []}', '[{"name":"a.jpg","name":"b.jpg"}]', '[{},]', "[] {}"):
            with self.subTest(content=content):
                (self.labels / "det_train.json").write_text(content, encoding="utf-8")
                result = self.run_loader()
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, "")

    def test_default_scale_assigns_all_5000_ids(self):
        count = 5000
        names = [f"{i:05}.jpg" for i in range(count)]
        for name in names:
            (self.train / name).write_bytes(JPEG)
        self.write_annotations([frame(name, "car") for name in reversed(names)])
        result = subprocess.run([BINARY, "--dataset", self.root], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["label_counts"]["car"], count)
        self.assertEqual(report["selected_count"], count)
        self.assertEqual([entry["id"] for entry in report["selected"]], list(range(count)))
        self.assertEqual(
            [entry["relative_path"] for entry in report["selected"]],
            [f"images/100k/train/{name}" for name in names],
        )
        self.assertEqual(report["excluded"], [])


if __name__ == "__main__":
    unittest.main()
