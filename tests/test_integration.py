"""Exercise the real encoder, index, four search modes, benchmark and Flask API."""

import base64
import csv
from concurrent.futures import ThreadPoolExecutor
import io
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from frontend.app import create_app
from frontend.runner import MODES, ROOT, run_search
from scripts.benchmark import run_benchmark


JPEG_A = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwg"
    "JC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIy"
    "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAAYACADASIAAhEBAxEB/8QA"
    "GgAAAQUBAAAAAAAAAAAAAAAAAAEEBQYHA//EAC0QAAEBBAYJBQAAAAAAAAAAAAABAgMEEQUSExUWVAYhNU"
    "FkoqPR4XFzgbHB/8QAGAEAAgMAAAAAAAAAAAAAAAAABAUBAgb/xAAlEQABAwMDAwUAAAAAAAAAAAABAgMR"
    "AAQFEhNRBnHBITEyQbH/2gAMAwEAAhEDEQA/AEo2AvGJac2tnJhWp1Z70T9JXC/GdLyN9GtovPZX7Qt"
    "Jns5lry1uy2yuBA+h5FG4+yYeZ1LTJ7mq9hfjOl5K8aEZ6HdO5C5vNzfVMRHoB7zwBxQ+TtmmNG2Imf"
    "FdoaLfwbxXjhuo0qVVWSLq+fQd35SOY5GewAPXbO3dVqcbSTyQDS9D7qBCVEDvRflI5jkZ7EcAFmbZl"
    "mdpATPAA/Khbq3Pmonua//Z"
)
JPEG_B = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwg"
    "JC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIy"
    "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAAYACADASIAAhEBAxEB/8QA"
    "GQAAAwADAAAAAAAAAAAAAAAAAAEFAgMG/8QAKRAAAQICBwkBAAAAAAAAAAAAAAECAxEEBhITFDHBMkRRVG"
    "FigYKTof/EABgBAQADAQAAAAAAAAAAAAAAAAUDBAYH/8QAIxEAAgEDBAEFAAAAAAAAAAAAAQMCAAQRBRJB"
    "YQYhUbGywf/aAAwDAQACEQMRAD8AhudZSZhedP0cTZ8msNtkLmvMhTui6VaXNqGOhk5PJ/DREpcKDK9"
    "exk8rTkSYsdQ+agfRCJWHdvbQiD9v48i5TFm4xzn5oXWVIRclKYbRHsnOQDyeK71URcxWG8AAyMWTiMA"
    "kVQXd3Co7VsIHRIqDWRqJhZd+hBADo+hEy09ZPf2NRzZNkt8ySfc+tf/Z"
)


class IntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory(prefix="visionx-integration-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.dataset = cls.root / "bdd100k"
        cls.index = cls.root / "index"
        cls.model = ROOT / "models/mobilenetv2.onnx"
        cls.binary = ROOT / "build/visionx"
        cls.benchmark = cls.root / "benchmark.csv"
        images = cls.dataset / "images/100k/train"
        annotations = cls.dataset / "labels/det_20"
        images.mkdir(parents=True)
        annotations.mkdir(parents=True)
        cls.query_image = images / "a.jpg"
        for name, image in (("a.jpg", JPEG_A), ("b.jpg", JPEG_B), ("c.jpg", JPEG_A)):
            (images / name).write_bytes(image)
        frames = [
            {"name": name, "labels": [{"category": category} for category in cats]}
            for name, cats in (("c.jpg", ("bus", "car")), ("a.jpg", ("bus",)), ("b.jpg", ("person",)))
        ]
        (annotations / "det_train.json").write_text(json.dumps(frames))
        cls.build_command = [
            cls.binary, "--build-index", "--dataset", cls.dataset, "--index", cls.index,
            "--model", cls.model, "--limit", "3",
        ]
        built = subprocess.run(cls.build_command, capture_output=True, text=True, timeout=60)
        if built.returncode:
            raise RuntimeError(built.stderr)

    def search(self, mode, **query):
        return run_search(self.binary, self.index, mode, 20, model=self.model, **query)

    def app(self, **overrides):
        settings = {
            "TESTING": True, "DATASET": self.dataset, "INDEX": self.index, "MODEL": self.model,
            "BINARY": self.binary, "BENCHMARK": self.benchmark, "INDEX_CATALOG": self.root / "catalog",
        }
        settings.update(overrides)
        return create_app(settings)

    def test_four_modes_and_empty_mpi_shard(self):
        baseline = None
        for mode, (ranks, threads) in MODES.items():
            result = self.search(mode, label="bus")
            self.assertEqual((result["ranks"], result["threads_per_rank"]), (ranks, threads))
            self.assertEqual(result["mode"], mode)
            self.assertEqual(result["total_matches"], 2)
            self.assertEqual([row["id"] for row in result["results"]], [0, 2])
            self.assertEqual(sum(row["images_scanned"] for row in result["rank_stats"]), 3)
            if mode == "mpi":
                self.assertEqual([row["images_scanned"] for row in result["rank_stats"]], [1, 1, 1, 0])
            if baseline is None:
                baseline = result["results"]
            self.assertEqual(baseline, result["results"])
        result = self.search("hybrid", label="bus,car", schedule="guided")
        self.assertEqual(result["total_matches"], 1)
        self.assertEqual(result["results"][0]["id"], 2)
        self.assertEqual(self.search("openmp", label="train", schedule="dynamic")["results"], [])

    def test_similarity_and_ties_across_modes(self):
        baseline = None
        for mode in MODES:
            result = self.search(mode, image=self.query_image)
            self.assertIsNone(result["total_matches"])
            self.assertEqual([row["id"] for row in result["results"]], [0, 2, 1])
            self.assertAlmostEqual(result["results"][0]["score"], 1.0, places=5)
            self.assertLess(result["results"][-1]["score"], result["results"][0]["score"])
            baseline = result["results"] if baseline is None else baseline
            self.assertEqual(result["results"], baseline)

    def test_batch_scatter_and_dynamic_partitioning(self):
        batch = self.root / "queries.json"
        batch.write_text(json.dumps([
            {"label": "bus", "top_k": 1},
            {"image": str(self.query_image)},
            {"label": "bus,car"},
        ]))
        baseline = run_search(self.binary, self.index, "sequential", 20, batch=batch, model=self.model)
        self.assertEqual(baseline["query_count"], 3)
        self.assertEqual([len(q["results"]) for q in baseline["queries"]], [1, 3, 1])

        for distribution in ("direct", "scatter", "dynamic"):
            with self.subTest(distribution=distribution):
                result = run_search(self.binary, self.index, "hybrid", 20, batch=batch, model=self.model,
                                    distribution=distribution, chunk_size=1)
                self.assertEqual(result["query_count"], 3)
                for query, reference in zip(result["queries"], baseline["queries"], strict=True):
                    self.assertEqual(query["results"], reference["results"])
                    self.assertEqual(query["total_matches"], reference["total_matches"])
                    self.assertEqual(query["distribution"], distribution)
                    self.assertEqual(query["index_load_seconds"], result["index_load_seconds"])
                    self.assertGreaterEqual(query["mpi_seconds"], 0)
                    self.assertGreaterEqual(query["cpu_utilization"], 0)
                    self.assertEqual(sum(
                        thread["images_scanned"] for rank in query["rank_stats"] for thread in rank["thread_stats"]
                    ), 3)
                    if distribution == "dynamic":
                        self.assertEqual(query["rank_stats"][0]["images_scanned"], 0)
                        self.assertEqual(query["rank_stats"][1]["images_scanned"], 3)

    def test_combined_splits_and_parallel_incremental_indexing(self):
        for split in ("val", "test"):
            directory = self.dataset / "images/100k" / split
            directory.mkdir(exist_ok=True)
            (directory / f"{split}.jpg").write_bytes(JPEG_B)
            file = self.dataset / "labels/det_20" / f"det_{split}.json"
            file.write_text(json.dumps([{"name": f"{split}.jpg", "labels": [{"category": "train"}]}]))
        base = self.root / "combined-base"
        expanded = self.root / "combined-expanded"
        common = [
            self.binary, "--build-index", "--dataset", self.dataset, "--model", self.model,
            "--split", "all", "--index-workers", "2",
        ]
        for additional in (["--index", base, "--limit", "3"], [
            "--index", expanded, "--append-from", base, "--limit", "5",
        ]):
            built = subprocess.run(common + additional, capture_output=True, text=True, timeout=60)
            self.assertEqual(built.returncode, 0, built.stderr)
            self.assertIn("progress", built.stderr)
        previous = (base / "embeddings.bin").read_bytes()
        self.assertTrue((expanded / "embeddings.bin").read_bytes().startswith(previous))
        manifest = json.loads((expanded / "manifest.json").read_text())
        self.assertEqual(manifest["reused_embeddings"], 3)
        self.assertEqual(manifest["index_workers"], 2)
        self.assertEqual(manifest["dataset_selection"]["split"], "all")
        self.assertEqual(len(manifest["dataset_selection"]["annotation_paths"]), 3)
        result = run_search(self.binary, expanded, "mpi", 20, label="train", distribution="scatter")
        self.assertEqual([row["path"] for row in result["results"]], [
            "images/100k/val/val.jpg", "images/100k/test/test.jpg",
        ])

    def test_corrupt_index_and_existing_destination_fail(self):
        duplicate = subprocess.run(self.build_command, capture_output=True, text=True, timeout=20)
        self.assertNotEqual(duplicate.returncode, 0)
        embedding = self.index / "embeddings.bin"
        original = embedding.read_bytes()
        self.assertEqual(len(original), 3 * 1280 * 4)
        try:
            embedding.write_bytes(original[:-4])
            with self.assertRaisesRegex(RuntimeError, "Invalid or unreadable binary embedding"):
                self.search("mpi", label="bus")
        finally:
            embedding.write_bytes(original)

    def test_missing_and_incompatible_models_fail_without_publishing_an_index(self):
        output = self.root / "index-bad-model"
        for model in (self.root / "missing.onnx", ROOT / "build/mobilenetv2-12.onnx"):
            if model.name == "mobilenetv2-12.onnx" and not model.is_file():
                continue
            with self.subTest(model=model.name):
                result = subprocess.run([
                    self.binary, "--build-index", "--dataset", self.dataset, "--index", output,
                    "--model", model, "--limit", "3",
                ], capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 1)
                if model.is_file():
                    self.assertIn("1280-value pooled feature output", result.stderr)
                self.assertFalse(output.exists())
                self.assertEqual(list(self.root.glob("index-bad-model.tmp.*")), [])

    def test_flask_and_measured_benchmark(self):
        rows = run_benchmark(self.binary, self.index, self.benchmark, label="bus", repeats=1)
        self.assertEqual(len(rows), 4)
        with self.app().test_client() as client:
            self.assertIn(b"Road-scene search", client.get("/").data)
            self.assertEqual(client.get("/api/status").json["indexed_images"], 3)
            self.assertEqual(len(client.get("/api/benchmark").json["modes"]), 4)
            result = client.post("/api/search", json={"labels": ["bus", "car"], "mode": "hybrid"})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json["results"][0]["id"], 2)
            with client.get("/api/images/2") as image:
                self.assertEqual(image.data, JPEG_A)
            self.assertEqual(client.get("/api/images/7").status_code, 404)
            self.assertEqual(client.post("/api/search", json={"label": "bus", "top_k": True}).status_code, 400)
            self.assertEqual(client.post("/api/search", json={"label": "truck", "mode": "other"}).status_code, 400)
            self.assertEqual(client.post("/api/search-image", data={"image": (io.BytesIO(b"bad"), "a.jpg")}).status_code, 400)
            response = client.post("/api/search-image", data={"image": (io.BytesIO(JPEG_A), "reference.jpg")})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json["results"][0]["id"], 0)

    def test_benchmark_rejects_invalid_workers_and_mixed_workloads(self):
        path = self.root / "malformed-benchmark.csv"
        baseline = {
            "index_id": hashlib.sha256((self.index / "manifest.json").read_bytes()).hexdigest(),
            "query": "example batch", "top_k": 20, "schedule": "static", "distribution": "direct",
            "mode": "sequential", "total_threads": 1, "images_scanned": 3, "query_count": 2,
            "process_seconds": 0.1, "engine_seconds": 0.06, "search_seconds": 0.05,
            "scan_seconds": 0.04, "index_load_seconds": 0.01, "query_prepare_seconds": 0.001,
        }
        openmp = dict(baseline, mode="openmp", total_threads=4)

        def write_rows(rows):
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=baseline)
                writer.writeheader()
                writer.writerows(rows)

        with self.app(BATCH_BENCHMARK=path).test_client() as client:
            write_rows([baseline, openmp])
            correct = client.get("/api/benchmark?profile=batch").json
            self.assertEqual(correct["query_count"], 2)
            self.assertEqual([mode["workers"] for mode in correct["modes"]], [1, 4])
            for changed in (
                dict(openmp, total_threads=0),
                dict(openmp, distribution="dynamic"),
                dict(openmp, query_count=3),
                dict(openmp, process_seconds="nan"),
            ):
                with self.subTest(changed=changed):
                    write_rows([baseline, changed])
                    self.assertEqual(client.get("/api/benchmark?profile=batch").json, {"modes": []})

    def test_status_and_search_agree_when_assets_are_missing(self):
        with TemporaryDirectory(prefix="visionx-incomplete-") as temp:
            partial = Path(temp)
            app = self.app(INDEX=partial)
            shutil.copyfile(self.index / "manifest.json", partial / "manifest.json")
            with app.test_client() as client, patch("frontend.app.run_search") as launch:
                self.assertFalse(client.get("/api/status").json["ready"])
                self.assertEqual(client.post("/api/search", json={"label": "bus"}).status_code, 503)
                launch.assert_not_called()
                (partial / "embeddings.bin").write_bytes(b"short")
                shutil.copyfile(self.index / "metadata.csv", partial / "metadata.csv")
                self.assertFalse(client.get("/api/status").json["ready"])
                shutil.copyfile(self.index / "embeddings.bin", partial / "embeddings.bin")
                (partial / "metadata.csv").write_bytes(b"id,relative_path,label_mask\n0,images/100k/train/a.jpg,16\n")
                self.assertFalse(client.get("/api/status").json["ready"])
                self.assertEqual(client.post("/api/search", json={"label": "bus"}).status_code, 503)
                shutil.copyfile(self.index / "metadata.csv", partial / "metadata.csv")
                self.assertTrue(client.get("/api/status").json["ready"])
                app.config["BINARY"] = partial / "missing-executable"
                status = client.get("/api/status").json
                self.assertFalse(status["ready"])
                self.assertIn("executable", status["reason"])
                self.assertEqual(client.post("/api/search", json={"label": "bus"}).status_code, 503)
                launch.assert_not_called()
                app.config["BINARY"] = self.binary
                app.config["MODEL"] = partial / "missing-model"
                status = client.get("/api/status").json
                self.assertTrue(status["ready"])
                self.assertFalse(status["image_ready"])
                image = {"image": (io.BytesIO(JPEG_A), "query.jpg")}
                self.assertEqual(client.post("/api/search-image", data=image).status_code, 503)
                launch.assert_not_called()

    def test_route_errors_and_request_recovery(self):
        with self.app().test_client() as client:
            self.assertEqual(client.get("/api/search").status_code, 405)
            self.assertEqual(client.get("/api/unknown").status_code, 404)
            for payload in ({"labels": [{"name": "bus"}]}, {"label": "water"}, {"label": "bus", "top_k": 1001},
                            {"label": "bus", "schedule": "invalid"}):
                self.assertEqual(client.post("/api/search", json=payload).status_code, 400)
            self.assertEqual(client.post("/api/search", data="{", content_type="application/json").status_code, 400)
            bad_image = {"image": (io.BytesIO(JPEG_A[:-2]), "truncated.jpg")}
            response = client.post("/api/search-image", data=bad_image)
            self.assertEqual(response.status_code, 422)
            oversized = {"image": (io.BytesIO(b"\xff\xd8" + bytes(12 * 1024 * 1024)), "large.jpg")}
            self.assertEqual(client.post("/api/search-image", data=oversized).status_code, 413)
            response = client.post("/api/search", json={"label": "train", "top_k": 1000})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json["total_matches"], 0)
            self.assertEqual(response.json["results"], [])

    def test_busy_and_timeout_release_the_search_slot(self):
        app = self.app()
        entered, release = Event(), Event()
        results = {"results": []}

        def launch(*args, **kwargs):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("Test did not release the search.")
            return results

        def search():
            with app.test_client() as client:
                return client.post("/api/search", json={"label": "bus"})

        with patch("frontend.app.run_search", side_effect=launch), ThreadPoolExecutor(max_workers=1) as worker:
            original = worker.submit(search)
            try:
                self.assertTrue(entered.wait(10))
                self.assertEqual(search().status_code, 429)
            finally:
                release.set()
            self.assertEqual(original.result(timeout=10).status_code, 200)
        with patch("frontend.app.run_search", side_effect=[TimeoutError(), results]):
            self.assertEqual(search().status_code, 504)
            self.assertEqual(search().status_code, 200)

    def test_index_job_and_dataset_selection(self):
        source = self.root / "managed-dataset"
        shutil.copytree(self.dataset, source)
        (source / "images/100k/train/0.jpg").write_bytes(JPEG_B)
        path = source / "labels/det_20/det_train.json"
        annotations = json.loads(path.read_bytes())
        annotations.append({"name": "0.jpg", "labels": [{"category": "motorcycle"}]})
        path.write_text(json.dumps(annotations))
        with self.app(DATASET=source).test_client() as client:
            def wait_for_result():
                deadline = monotonic() + 40
                while monotonic() < deadline:
                    status = client.get("/api/index-jobs/expanded").json
                    if status["state"] in ("complete", "failed"):
                        return status
                    sleep(0.05)
                self.fail("Index job did not reach a terminal state.")

            self.assertEqual(client.post("/api/index-jobs", json={"name": "../escape"}).status_code, 400)
            failed = client.post("/api/index-jobs", json={
                "name": "expanded", "split": "train", "limit": 5, "workers": 2,
            })
            self.assertEqual(failed.status_code, 202)
            self.assertEqual(wait_for_result()["state"], "failed")
            self.assertFalse((self.root / "catalog/expanded").exists())
            job = client.post("/api/index-jobs", json={
                "name": "expanded", "split": "train", "limit": 4, "workers": 2, "base": "default",
            })
            self.assertEqual(job.status_code, 202)
            status = wait_for_result()
            self.assertEqual(status["state"], "complete", status)
            self.assertEqual(status["processed"], 4)
            indexes = {item["id"]: item for item in client.get("/api/datasets").json["indexes"]}
            self.assertEqual(indexes["expanded"]["reused"], 3)
            self.assertEqual(indexes["expanded"]["category_counts"]["motorcycle"], 1)
            self.assertEqual(client.get("/api/status?dataset=expanded").json["indexed_images"], 4)
            self.assertEqual(client.get("/api/status?dataset=default").json["indexed_images"], 3)
            found = client.post("/api/search", json={"label": "motorcycle", "dataset": "expanded",
                                                    "distribution": "scatter", "mode": "mpi"})
            self.assertEqual(found.status_code, 200)
            self.assertEqual(found.json["results"][0]["id"], 3)
            with client.get("/api/images/3?dataset=expanded") as thumbnail:
                self.assertEqual(thumbnail.data, JPEG_B)
            self.assertEqual(client.get("/api/images/3?dataset=default").status_code, 404)


if __name__ == "__main__":
    unittest.main()
