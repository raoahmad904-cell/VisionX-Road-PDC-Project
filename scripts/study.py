"""Measure batch search scalability, scheduling, distribution and CPU utilization."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

from frontend.runner import MODES, ROOT, available_cpus, run_search
from .benchmark import summarize_run, write_csv


def sample_index(source, destination, size):
    destination.mkdir()
    manifest = json.loads((source / "manifest.json").read_bytes())
    manifest["n"] = size
    selection = manifest["dataset_selection"]
    rows = selection["selected"][:size]
    selection.update(requested_count=size, selected_count=size, selected=rows)
    selection["label_counts"] = {
        label: sum(bool(row["label_mask"] & (1 << bit)) for row in rows)
        for label, bit in selection["label_bits"].items()
    }
    (destination / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with ((source / "metadata.csv").open(newline="") as original,
          (destination / "metadata.csv").open("w", newline="") as subset):
        reader = csv.reader(original)
        writer = csv.writer(subset, lineterminator="\n")
        for _ in range(size + 1):
            writer.writerow(next(reader))
    remaining = size * manifest["d"] * 4
    with ((source / "embeddings.bin").open("rb") as original,
          (destination / "embeddings.bin").open("wb") as subset):
        while remaining:
            block = original.read(min(remaining, 1024 * 1024))
            if not block:
                raise ValueError("The source embedding file is truncated.")
            subset.write(block)
            remaining -= len(block)


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
            temp_path = Path(file.name)
            json.dump(payload, file, indent=2, allow_nan=False)
            file.write("\n")
        os.replace(temp_path, path)
    finally:
        if temp_path:
            temp_path.unlink(missing_ok=True)


def run_study(binary, index, model, image, sizes, repeats, output):
    cpus = available_cpus()
    if cpus < 4:
        raise ValueError("The four-mode study needs at least four CPU slots.")
    source = (index / "manifest.json").read_bytes()
    count = json.loads(source)["n"]
    if not sizes or any(not 1 <= size <= count for size in sizes):
        raise ValueError(f"Choose study sizes between 1 and {count}.")
    size_tests = [("size", size, mode, workers, "static", "direct")
                  for size in sizes for mode, workers in MODES.items()]
    controls = [
        ("schedule", count, "hybrid", (2, 2), schedule, "direct") for schedule in ("static", "dynamic", "guided")
    ] + [
        ("distribution", count, "mpi", (4, 1), "static", distribution)
        for distribution in ("direct", "scatter", "dynamic")
    ] + [
        ("workers", count, mode, workers, "static", "direct")
        for mode, workers in (("sequential", (1, 1)), ("openmp", (1, 2)),
                              ("hybrid", (2, 2)), ("hybrid", (2, 4)))
        if workers[0] * workers[1] <= cpus
    ]
    checks = {}
    samples = {}
    with TemporaryDirectory(prefix="visionx-study-") as temporary:
        directory = Path(temporary)
        subsets = {count: index}
        for size in sizes:
            if size != count:
                subsets[size] = directory / f"index-{size}"
                sample_index(index, subsets[size], size)
        batch = directory / "queries.json"
        queries = [{"label": "bus"}, {"label": "car,pedestrian"}]
        if image:
            queries.append({"image": str(image.resolve())})
        batch.write_text(json.dumps(queries), encoding="utf-8")
        for name, size, mode, workers, schedule, distribution in size_tests + controls:
            key = (size, mode, workers, schedule, distribution)
            if key not in samples:
                samples[key] = []
                for repeat in range(repeats + 1):
                    started = perf_counter()
                    run = run_search(binary, subsets[size], mode, 20, batch=batch, model=model,
                                     workers=workers, schedule=schedule, distribution=distribution, timeout=90)
                    signature, values = summarize_run(run, perf_counter() - started)
                    if checks.setdefault(size, signature) != signature:
                        raise RuntimeError(f"Search results differed at the {size}-image workload.")
                    if repeat:
                        samples[key].append(dict(values, repeat=repeat))
                print(f"{size:6} {mode:10} {schedule:7} {distribution:7} {workers}", flush=True)

    points = []
    raw = []
    for name, size, mode, workers, schedule, distribution in size_tests + controls:
        tagged = dict(study=name, size=size, mode=mode, ranks=workers[0], threads=workers[1],
                      schedule=schedule, distribution=distribution)
        runs = samples[(size, mode, workers, schedule, distribution)]
        raw.extend(dict(run, **tagged) for run in runs)
        medians = {key: median([run[key] for run in runs]) for key in (
            "process_seconds", "search_seconds", "index_load_seconds", "mpi_seconds",
            "index_mpi_seconds", "scan_seconds", "cpu_utilization", "total_threads",
        )}
        points.append(dict(tagged, measured=medians))
    write_csv(output.with_suffix(".csv"), tuple(raw[0]), raw)
    atomic_json(output, dict(index_id=hashlib.sha256(source).hexdigest(), repeats=repeats,
                             query_count=len(queries), points=points))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=ROOT / "index")
    parser.add_argument("--model", type=Path, default=ROOT / "models/mobilenetv2.onnx")
    parser.add_argument("--binary", type=Path, default=ROOT / "build/visionx")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[500, 2500, 5000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "results/study.json")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10:
        parser.error("Choose 1 to 10 measured repetitions.")
    try:
        run_study(args.binary.resolve(), args.index.resolve(), args.model.resolve(), args.image,
                  sorted(set(args.sizes)), args.repeats, args.output.resolve())
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Study failed: {error}\n")


if __name__ == "__main__":
    main()
