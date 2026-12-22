import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
from statistics import median
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore

from flask import Flask, abort, jsonify, render_template, request, send_file

from .catalog import Catalog, INDEX_NAME, SPLITS
from .runner import DISTRIBUTIONS, MODES, ROOT, SCHEDULES, available_cpus, run_search


CATEGORIES = ("pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle",
              "traffic light", "traffic sign")
METRICS = ("process_seconds", "engine_seconds", "search_seconds", "scan_seconds",
           "index_load_seconds", "query_prepare_seconds")
EXTRA_METRICS = ("mpi_seconds", "index_mpi_seconds", "cpu_utilization")


def create_app(overrides=None):
    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=12 * 1024 * 1024,
        DATASET=Path(os.getenv("VISIONX_DATASET", ROOT / "dataset/bdd100k")).resolve(),
        INDEX=Path(os.getenv("VISIONX_INDEX", ROOT / "index")).resolve(),
        MODEL=Path(os.getenv("VISIONX_MODEL", ROOT / "models/mobilenetv2.onnx")).resolve(),
        BINARY=Path(os.getenv("VISIONX_BIN", ROOT / "build/visionx")).resolve(),
        BENCHMARK=Path(os.getenv("VISIONX_BENCHMARK", ROOT / "results/benchmark.csv")).resolve(),
        BATCH_BENCHMARK=Path(os.getenv("VISIONX_BATCH_BENCHMARK", ROOT / "results/benchmark-batch.csv")).resolve(),
        STUDY=Path(os.getenv("VISIONX_STUDY", ROOT / "results/study.json")).resolve(),
        FULL_STUDY=Path(os.getenv("VISIONX_FULL_STUDY", ROOT / "results/full-bdd100k-study.json")).resolve(),
        INDEX_CATALOG=Path(os.getenv("VISIONX_INDEX_CATALOG", ROOT / "indices")).resolve(),
    )
    if overrides:
        app.config.update(overrides)
    search_slot = BoundedSemaphore(1)
    catalog = Catalog(app.config, app.logger)
    modes = {name: {"ranks": p, "threads": t, "available": p * t <= available_cpus()}
             for name, (p, t) in MODES.items()}

    def manifest(directory):
        return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))

    def ready_index(directory):
        try:
            if directory is None:
                raise ValueError("Unknown dataset")
            info = manifest(directory)
            count, dimension = info["n"], info["d"]
            selection = info["dataset_selection"]
            if (type(info["index_version"]) is not int or info["index_version"] != 1
                    or type(count) is not int or not 1 <= count <= 100000
                    or type(dimension) is not int or dimension != 1280
                    or info["dtype"] != "float32" or info["endianness"] != "little"
                    or selection["complete"] is not True or type(selection["selected_count"]) is not int
                    or selection["selected_count"] != count
                    or selection["split"] not in SPLITS or not isinstance(selection["annotation_release"], str)):
                raise ValueError("Invalid index manifest")
            embeddings = directory / "embeddings.bin"
            if not embeddings.is_file() or embeddings.stat().st_size != count * dimension * 4:
                raise ValueError("Incomplete index files")
            with (directory / "metadata.csv").open("rb") as metadata:
                if metadata.readline() != b"id,relative_path,label_mask\n" or sum(1 for _ in metadata) != count:
                    raise ValueError("Incomplete index metadata")
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise RuntimeError("The search index is missing, incomplete or incompatible.") from error
        binary = app.config["BINARY"]
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise RuntimeError("The search executable is unavailable.")
        return info

    def model_available():
        model = app.config["MODEL"]
        return model.is_file() and os.access(model, os.R_OK)

    @app.get("/")
    def home():
        return render_template("index.html", categories=CATEGORIES, modes=modes, schedules=SCHEDULES,
                               distributions=DISTRIBUTIONS, splits=SPLITS)

    @app.get("/api/status")
    def status():
        dataset = request.args.get("dataset", "default")
        try:
            info = ready_index(catalog.path(dataset))
            selection = info["dataset_selection"]
            return jsonify(ready=True, indexed_images=info["n"], split=selection["split"],
                           release=selection["annotation_release"], mode_configs=modes,
                           image_ready=model_available())
        except RuntimeError as error:
            return jsonify(ready=False, indexed_images=0, mode_configs=modes, image_ready=False,
                           reason=str(error))

    def search_options(body, multipart=False):
        mode = body.get("mode", "sequential")
        schedule = body.get("schedule", "static")
        distribution = body.get("distribution", "direct")
        dataset = body.get("dataset", "default")
        top_k = body.get("top_k", "20" if multipart else 20)
        if multipart and isinstance(top_k, str) and top_k.isascii() and top_k.isdecimal() and len(top_k) <= 4:
            top_k = int(top_k)
        if not isinstance(mode, str) or mode not in modes or not modes[mode]["available"]:
            return None
        if (schedule not in SCHEDULES or distribution not in DISTRIBUTIONS or not isinstance(dataset, str)
                or not INDEX_NAME.fullmatch(dataset) or type(top_k) is not int or not 1 <= top_k <= 1000):
            return None
        return mode, schedule, distribution, dataset, top_k

    def execute(options, **query):
        mode, schedule, distribution, dataset, top_k = options
        directory = catalog.path(dataset)
        if not search_slot.acquire(blocking=False):
            return jsonify(error="A search is running. Try again shortly."), 429
        try:
            try:
                ready_index(directory)
            except RuntimeError as error:
                return jsonify(error=str(error)), 503
            if query.get("image") is not None and not model_available():
                return jsonify(error="The image search encoder is unavailable."), 503
            response = run_search(
                app.config["BINARY"], directory, mode, top_k, model=app.config["MODEL"],
                schedule=schedule, distribution=distribution, **query,
            )
            response["dataset"] = dataset
            return jsonify(response)
        except TimeoutError:
            return jsonify(error="Search timed out."), 504
        except RuntimeError as error:
            app.logger.warning("Search engine failed: %s", error)
            if "Cannot decode JPEG image:" in str(error):
                return jsonify(error="The uploaded JPEG could not be decoded."), 422
            return jsonify(error="The search engine could not complete the request."), 503
        except (OSError, ValueError) as error:
            app.logger.warning("Search launcher failed: %s", error)
            return jsonify(error="The search engine is unavailable."), 503
        finally:
            search_slot.release()

    @app.post("/api/search")
    def search_labels():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="Expected a JSON object."), 400
        options = search_options(body)
        labels = body.get("labels")
        if isinstance(body.get("label"), str) and labels is None:
            labels = [body["label"]]
        if (not options or not isinstance(labels, list) or not 1 <= len(labels) <= len(CATEGORIES)
                or any(label not in CATEGORIES for label in labels)):
            return jsonify(error="Select valid categories, a search mode and a result limit."), 400
        return execute(options, label=",".join(dict.fromkeys(labels)))

    @app.post("/api/search-image")
    def search_image():
        options = search_options(request.form, multipart=True)
        upload = request.files.get("image")
        if not options or upload is None or upload.stream.read(2) != b"\xff\xd8":
            return jsonify(error="Choose a JPEG image and valid search settings."), 400
        upload.stream.seek(0)
        try:
            with TemporaryDirectory(prefix="visionx-query-") as temp:
                path = Path(temp) / "query.jpg"
                upload.save(path)
                return execute(options, image=path)
        except OSError as error:
            app.logger.warning("Could not store the uploaded image: %s", error)
            return jsonify(error="The uploaded image could not be saved."), 503

    @app.errorhandler(413)
    def file_too_large(_):
        return jsonify(error="The upload limit is 12 MB."), 413

    @app.get("/api/images/<int:image_id>")
    def image_by_id(image_id):
        try:
            directory = catalog.path(request.args.get("dataset", "default"))
            if directory is None:
                abort(404)
            info = manifest(directory)
            if image_id >= info["n"]:
                abort(404)
            split = info["dataset_selection"]["split"]
            with (directory / "metadata.csv").open(encoding="utf-8", newline="") as file:
                row = next((row for row in csv.DictReader(file) if row["id"] == str(image_id)), None)
            if not row:
                abort(404)
            relative = PurePosixPath(row["relative_path"])
            if (len(relative.parts) != 4 or relative.parts[:2] != ("images", "100k")
                    or relative.parts[2] not in SPLITS[:-1] or (split != "all" and relative.parts[2] != split)):
                abort(404)
            base = app.config["DATASET"] / "images/100k" / relative.parts[2]
            if base.resolve() != base:
                abort(404)
            path = (app.config["DATASET"] / row["relative_path"]).resolve()
            if path.parent != base or path.suffix != ".jpg" or not path.is_file():
                abort(404)
            return send_file(path, mimetype="image/jpeg")
        except (OSError, KeyError, ValueError, TypeError):
            abort(404)

    @app.get("/api/benchmark")
    def benchmark():
        try:
            directory = catalog.path(request.args.get("dataset", "default"))
            if directory is None:
                return jsonify(modes=[])
            index_id = hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
            profile = "BATCH_BENCHMARK" if request.args.get("profile") == "batch" else "BENCHMARK"
            with app.config[profile].open(encoding="utf-8", newline="") as file:
                rows = [row for row in csv.DictReader(file) if row["index_id"] == index_id]
            if not rows:
                return jsonify(modes=[])
            workload = {
                (row["query"], int(row["top_k"]), row["schedule"], int(row["images_scanned"]),
                 row.get("distribution") or "direct", int(row.get("query_count") or 1))
                for row in rows
            }
            if len(workload) != 1:
                return jsonify(modes=[])
            query, top_k, schedule, images, distribution, query_count = workload.pop()
            if (not query or not 1 <= top_k <= 1000 or not 1 <= query_count <= 256
                    or images <= 0 or schedule not in SCHEDULES or distribution not in DISTRIBUTIONS
                    or any(row["mode"] not in MODES for row in rows)):
                return jsonify(modes=[])
            groups = []
            for mode in MODES:
                group = [row for row in rows if row["mode"] == mode]
                if not group:
                    continue
                workers = {int(row["total_threads"]) for row in group}
                if len(workers) != 1 or min(workers) <= 0:
                    return jsonify(modes=[])
                additional = [name for name in EXTRA_METRICS if all(row.get(name) for row in group)]
                measured = {name: [float(row[name]) for row in group] for name in (*METRICS, *additional)}
                if (any(not math.isfinite(value) or value < 0 for times in measured.values() for value in times)
                        or any(value > 100 for value in measured.get("cpu_utilization", ()))):
                    return jsonify(modes=[])
                timings = {name: median(times) for name, times in measured.items()}
                ranges = {name: [min(times), max(times)] for name, times in measured.items()}
                groups.append(dict(mode=mode, repeats=len(group), workers=workers.pop(),
                                   timings=timings, ranges=ranges))
            return jsonify(query=query, top_k=top_k, schedule=schedule, images=images, distribution=distribution,
                           query_count=query_count, modes=groups)
        except (OSError, ValueError, KeyError, TypeError, csv.Error):
            return jsonify(modes=[])

    @app.get("/api/study")
    def study():
        try:
            dataset = request.args.get("dataset", "default")
            directory = catalog.path(dataset)
            if directory is None:
                return jsonify(points=[])
            source = hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
            reports = [app.config["STUDY"]]
            if dataset == "full-bdd100k":
                reports.append(app.config["FULL_STUDY"])
            for path in reports:
                try:
                    report = json.loads(path.read_text(encoding="utf-8"))
                    if report["index_id"] == source:
                        return jsonify(report)
                except (OSError, ValueError, KeyError, TypeError):
                    continue
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return jsonify(points=[])

    @app.get("/api/datasets")
    def datasets():
        return jsonify(catalog.snapshot())

    @app.get("/api/index-jobs/<name>")
    def index_job(name):
        job = catalog.job(name)
        return jsonify(job) if job is not None else (jsonify(error="Index job not found."), 404)

    @app.post("/api/index-jobs")
    def build_index():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="Expected a JSON object."), 400
        name, split = body.get("name"), body.get("split", "train")
        limit, workers, base = body.get("limit"), body.get("workers", 1), body.get("base")
        if (not isinstance(name, str) or name == "default" or not INDEX_NAME.fullmatch(name) or split not in SPLITS
                or type(limit) is not int or not 1 <= limit <= 100000
                or type(workers) is not int or not 1 <= workers <= min(16, available_cpus())):
            return jsonify(error="Choose a valid index name, split, image count and worker count."), 400
        base_path = catalog.path(base) if base is not None else None
        if base is not None and base_path is None:
            return jsonify(error="The base index does not exist."), 400
        if not model_available() or not os.access(app.config["BINARY"], os.X_OK):
            return jsonify(error="The encoder or index executable is unavailable."), 503
        try:
            job, error, code = catalog.start(name, split, limit, workers, base_path)
        except OSError as exc:
            app.logger.warning("Could not start index builder: %s", exc)
            return jsonify(error="The index directory is unavailable."), 503
        return (jsonify(error=error) if error else jsonify(job)), code

    return app
