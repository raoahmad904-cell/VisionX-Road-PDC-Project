"""Manage local VisionX indexes built from the configured BDD100K dataset root."""

import json
import os
import re
import subprocess
from threading import Lock, Thread


INDEX_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}\Z")
SPLITS = ("train", "val", "test", "all")


class Catalog:
    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        self.lock = Lock()
        self.jobs = {}

    def path(self, dataset):
        if dataset == "default":
            return self.config["INDEX"]
        if not isinstance(dataset, str) or not INDEX_NAME.fullmatch(dataset):
            return None
        location = self.config["INDEX_CATALOG"] / dataset
        return location if location.is_dir() and not location.is_symlink() else None

    def source(self):
        root = self.config["DATASET"]
        available = {}
        for split in SPLITS[:-1]:
            directory = root / "images/100k" / split
            labeled = any((root / "labels" / release / f"det_{split}.json").is_file()
                          for release in ("det_20", "berkeley_per_image"))
            try:
                with os.scandir(directory) as items:
                    count = sum(item.name.endswith(".jpg") and item.is_file(follow_symlinks=False) for item in items)
            except OSError:
                count = 0
            available[split] = {"images": count, "annotated": labeled}
        return available

    def snapshot(self):
        ids = ["default"]
        directory = self.config["INDEX_CATALOG"]
        if directory.is_dir():
            try:
                ids.extend(sorted(entry.name for entry in directory.iterdir() if self.path(entry.name) is not None
                                  and entry.name != "default"))
            except OSError:
                pass
        indexes = []
        for name in ids:
            path = self.path(name)
            try:
                manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
                selection = manifest["dataset_selection"]
                indexes.append({
                    "id": name, "indexed": manifest["n"], "split": selection["split"],
                    "release": selection["annotation_release"], "category_counts": selection["label_counts"],
                    "excluded": len(selection.get("excluded", [])), "reused": manifest.get("reused_embeddings", 0),
                    "index_workers": manifest.get("index_workers", 1),
                })
            except (OSError, ValueError, AttributeError, KeyError, TypeError):
                pass
        with self.lock:
            jobs = {name: dict(job) for name, job in self.jobs.items()}
        return {"indexes": indexes, "jobs": jobs, "source": self.source()}

    def job(self, name):
        with self.lock:
            job = self.jobs.get(name)
            return dict(job) if job is not None else None

    def start(self, name, split, limit, workers, base):
        directory = self.config["INDEX_CATALOG"]
        location = directory / name
        with self.lock:
            if location.exists() or location.is_symlink():
                return None, "An index with that name already exists.", 409
            if any(job["state"] in ("validating", "encoding") for job in self.jobs.values()):
                return None, "An index build is already in progress.", 409
            directory.mkdir(parents=True, exist_ok=True)
            argv = [
                str(self.config["BINARY"]), "--build-index", "--dataset", str(self.config["DATASET"]),
                "--index", str(location), "--model", str(self.config["MODEL"]), "--split", split,
                "--limit", str(limit), "--index-workers", str(workers),
            ]
            if base:
                argv.extend(("--append-from", str(base)))
            job = {"id": name, "state": "validating", "processed": 0, "total": limit}
            self.jobs[name] = job
            Thread(target=self._build, args=(name, argv), daemon=True, name=f"index-{name}").start()
            return dict(job), None, 202

    def _build(self, name, argv):
        detail = "The index could not be built."
        status = 1
        try:
            with subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) as process:
                for raw in process.stderr:
                    line = raw.strip()
                    fields = line.split()
                    if len(fields) == 3 and fields[0] == "progress" and fields[1].isdigit():
                        with self.lock:
                            self.jobs[name].update(state="encoding", processed=int(fields[1]))
                    elif line and not line.startswith("\x1b"):
                        detail = line[:240]
                status = process.wait()
        except OSError:
            self.logger.exception("Could not launch index build %s", name)
        with self.lock:
            job = self.jobs[name]
            if status == 0:
                job.update(state="complete", processed=job["total"])
            else:
                job.update(state="failed", error=detail)
