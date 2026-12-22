"""Measure the same query in sequential, OpenMP, MPI and hybrid modes."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter

from frontend.runner import DISTRIBUTIONS, MODES, ROOT, SCHEDULES, available_cpus, run_search


TIMINGS = (
    "index_load_seconds", "query_prepare_seconds", "scan_seconds",
    "search_seconds", "engine_seconds", "process_seconds", "mpi_seconds", "index_mpi_seconds",
    "cpu_seconds", "cpu_utilization",
)
CSV_FIELDS = (
    "index_id", "query", "top_k", "schedule", "distribution", "mode", "repeat",
    "ranks", "threads_per_rank", "total_threads", "images_scanned", "query_count", "batch_process_seconds", *TIMINGS,
)


def write_csv(destination, fields, records):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=destination.parent, delete=False) as file:
            temp_path = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        os.replace(temp_path, destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def summarize_run(run, elapsed):
    queries = run.get("queries", [run])
    signature = [(result["total_matches"], [(row["id"], row["score"]) for row in result["results"]])
                 for result in queries]
    row = {key: queries[0][key] for key in ("mode", "ranks", "threads_per_rank", "total_threads", "images_scanned")}
    row["index_load_seconds"] = run["index_load_seconds"]
    row["index_mpi_seconds"] = queries[0]["index_mpi_seconds"]
    row["process_seconds"] = elapsed / len(queries)
    row["batch_process_seconds"] = elapsed
    row["query_count"] = len(queries)
    for name in ("scan_seconds", "search_seconds", "query_prepare_seconds", "mpi_seconds",
                 "cpu_seconds", "cpu_utilization"):
        row[name] = sum(result[name] for result in queries) / len(queries)
    row["engine_seconds"] = (run["batch_seconds"] + row["index_load_seconds"]) / len(queries) \
        if "queries" in run else run["engine_seconds"]
    if any(result["images_scanned"] != row["images_scanned"] for result in queries):
        raise RuntimeError("Searches did not scan the same number of images.")
    return signature, row


def run_benchmark(binary, index, destination, *, label=None, image=None, batch=None, model=None, top_k=20,
                  repeats=5, schedule="static", distribution="direct"):
    if available_cpus() < 4:
        raise ValueError("Four available CPU slots are required for the four-mode comparison.")
    index_id = hashlib.sha256((index / "manifest.json").read_bytes()).hexdigest()
    query = label if label is not None else (batch or image).name
    arguments = {"label": label, "image": image, "batch": batch, "model": model, "schedule": schedule,
                 "distribution": distribution}
    baseline = None
    measurements = []
    for repeat in range(repeats + 1):
        # Rotate mode order to reduce systematic cache and thermal bias.
        modes = list(MODES)
        for mode in modes[repeat % len(modes):] + modes[:repeat % len(modes)]:
            started = perf_counter()
            result = run_search(binary, index, mode, top_k, **arguments)
            elapsed = perf_counter() - started
            signature, row = summarize_run(result, elapsed)
            if baseline is None:
                baseline = signature
            ranks, threads = MODES[mode]
            expected = ranks * threads
            if distribution == "dynamic" and ranks > 1:
                expected = None  # Small dynamic workloads can leave some workers idle.
            if baseline != signature or (expected is not None and row["total_threads"] != expected):
                raise RuntimeError(f"Results or actual worker counts differ in {mode}.")
            if repeat:
                row.update(index_id=index_id, query=query, top_k=top_k, repeat=repeat,
                           schedule=schedule, distribution=distribution)
                measurements.append(row)

    write_csv(destination, CSV_FIELDS, measurements)
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--query")
    query.add_argument("--image", type=Path)
    query.add_argument("--batch", type=Path)
    parser.add_argument("--index", type=Path, default=ROOT / "index")
    parser.add_argument("--model", type=Path, default=ROOT / "models/mobilenetv2.onnx")
    parser.add_argument("--binary", type=Path, default=ROOT / "build/visionx")
    parser.add_argument("--output", type=Path, default=ROOT / "results/benchmark.csv")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--schedule", choices=SCHEDULES, default="static")
    parser.add_argument("--distribution", choices=DISTRIBUTIONS, default="direct")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 50 or not 1 <= args.top_k <= 1000:
        parser.error("Use 1–50 repeats and a top-K of 1–1000.")
    try:
        rows = run_benchmark(
            args.binary.resolve(), args.index.resolve(), args.output, label=args.query, image=args.image,
            batch=args.batch, model=args.model, top_k=args.top_k, repeats=args.repeats, schedule=args.schedule,
            distribution=args.distribution,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Benchmark stopped: {error}\n")
    for mode in MODES:
        times = [row["process_seconds"] for row in rows if row["mode"] == mode]
        print(f"{mode:10} {median(times) * 1000:9.2f} ms median process time ({len(times)} runs)")
    print(f"Saved {len(rows)} measured runs to {args.output}")


if __name__ == "__main__":
    main()
