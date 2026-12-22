# VisionX-Road

VisionX-Road searches annotated BDD100K images by category or cosine similarity. The C backend builds a MobileNetV2 embedding index and searches it using sequential, OpenMP, MPI and hybrid execution. Flask launches the backend and displays results, shard statistics and measured benchmarks.

## Build and test

Run these commands from the project directory in Ubuntu or WSL.

```sh
sudo apt-get install build-essential openmpi-bin libopenmpi-dev libjansson-dev libjpeg-dev python3 python3-venv curl
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt onnx==1.20.1
mkdir -p build
curl -fL https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-linux-x64-1.23.2.tgz -o build/onnxruntime.tgz
tar -xzf build/onnxruntime.tgz -C build
curl -fL https://huggingface.co/onnxmodelzoo/mobilenetv2-12/resolve/main/mobilenetv2-12.onnx -o build/mobilenetv2-12.onnx
.venv/bin/python scripts/export_encoder.py build/mobilenetv2-12.onnx models/mobilenetv2.onnx
make
make smoke
make test
make integration PYTHON=.venv/bin/python
```

`make smoke` verifies two MPI ranks with two OpenMP threads each. `make test` covers selection, label masks, split isolation, invalid records and a 5,000-image synthetic import. `make integration` checks pretrained inference, ranking parity, batch queries, MPI scatter and dynamic dispatch, incremental builds, and Flask routes. The four-mode test uses four CPU slots. Set `ORT_HOME` to override the SDK path, or `DEPS_ROOT` to use a workspace-local extraction of the Jansson and libjpeg development packages. [ONNX Runtime SDK](https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2) [MobileNetV2 checkpoint](https://huggingface.co/onnxmodelzoo/mobilenetv2-12)

## Load BDD100K

Use the BDD100K **100K Images** and **Detection 2020 Labels** packages. Pass the extracted `bdd100k` directory as the dataset root. [BDD100K package and directory reference](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst)

```text
bdd100k/
  images/100k/train/
  images/100k/val/
  labels/det_20/det_train.json
  labels/det_20/det_val.json
```

Run a small train import, then generate the 5,000-image train manifest and a separate validation selection. Only the requested split needs to be present for each command.

```sh
./build/visionx-dataset --dataset dataset/bdd100k --split train --limit 20 > dataset/train-check.json
./build/visionx-dataset --dataset dataset/bdd100k --split train --limit 5000 > dataset/train-selection.json
./build/visionx-dataset --dataset dataset/bdd100k --split val --limit 20 > dataset/val-queries.json
```

The loader joins detection records to lowercase `.jpg` entries by exact basename and assigns zero-based IDs in filename order. Each selected file passes a full JPEG decode. The report lists label bits, per-class image counts, selected relative paths and exclusion reasons. Empty label lists are valid. The loader maps aliases from the BDD100K detection config and omits its documented ignored categories from label masks. Unexpected categories exclude the affected record for inspection. [BDD100K detection config](https://github.com/bdd100k/bdd100k/blob/master/bdd100k/configs/det.toml)

An insufficient selection returns exit status 1 with a diagnostic report marked `"complete": false`. Invalid annotation JSON or a missing split returns exit status 1 with a diagnostic on stderr. Use complete reports as index input.

If you have Berkeley's original per-image annotation ZIP, `scripts/prepare_bdd_archives.py --help` describes how to stage a subset from it and the original images archive. The loader looks for this release under `labels/berkeley_per_image/` when the requested Detection 2020 split file is absent. Its selection report and the resulting index identify the release used. The staging script records ZIP provenance and keeps the license notice with the subset. [BDD100K data license](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst)

This workspace stages all 100,000 real images and corresponding annotations from the original Berkeley archives (70,000 train, 10,000 validation and 20,000 test). The `indices/full-bdd100k` index contains all 100,000 verified images. See `dataset/bdd100k/provenance.json` for archive and individual-file verification and `results/full-bdd100k-verification.json` for index and query checks. The 5,000-image demo index and separate validation selection are also available.

Use `--split all` to select across annotated train, validation and test splits up to `--limit 100000`. The combined loader uses one annotation release and selects train, then validation, then test. To prepare all three from the original per-image ZIP, the staging script accepts `--train 70000 --val 10000 --test 20000` when corresponding images and annotations are present. For held-out evaluation, keep the validation split out of the training index. The 100,000-row capacity check uses a generated fixture and records its results in `results/capacity-check.json`.

## Build the index and search

```sh
./build/visionx --build-index --dataset dataset/bdd100k --index index --limit 5000
mpirun --bind-to none -np 1 ./build/visionx --index index --query bus --threads 1 --top-k 20
mpirun --bind-to none -np 1 ./build/visionx --index index --query bus --threads 4 --top-k 20
mpirun --bind-to none -np 4 ./build/visionx --index index --query bus --threads 1 --top-k 20
mpirun --bind-to none -np 2 ./build/visionx --index index --query bus --threads 2 --top-k 20
```

Provide an unused output path for each index build. The builder publishes the completed directory with `metadata.csv`, `embeddings.bin` and `manifest.json`. The manifest records the model fingerprint and preprocessing version. Image queries require the model used to build that index. Use `--image /path/to/query.jpg` in place of `--query bus`. Comma-separated categories such as `bus,car` use AND matching. Use `--schedule static|dynamic|guided` to select an OpenMP schedule.

### Build in parallel and extend an index

```sh
mkdir -p indices
./build/visionx --build-index --dataset dataset/bdd100k --split train --limit 5200 \
  --index indices/expanded-train --append-from index --index-workers 4
```

The bounded producer-consumer queue uses a mutex-protected ring and semaphores for free slots, pending work and completed encodings. Each worker owns an encoder. The writer preserves row order and publishes the new index after all work succeeds. Incremental builds preserve existing IDs, reuse compatible vectors and encode the new images. The source images and labels in the base index must be unchanged. Current manifests record image sizes and modification times. For older manifests, the builder checks that source images have not been modified since the base manifest was written.

### Batch queries and MPI workload distribution

A JSON batch file accepts up to 256 category or JPEG queries. Each entry can set its own top-K.

```json
[
  {"label": "bus,car", "top_k": 10},
  {"image": "/path/to/reference.jpg", "top_k": 20}
]
```

```sh
mpirun --bind-to none -np 4 ./build/visionx --index index --batch queries.json --threads 2
mpirun --bind-to none -np 4 ./build/visionx --index index --query bus --distribution scatter
mpirun --bind-to none -np 4 ./build/visionx --index index --query bus --distribution dynamic --chunk-size 256
```

Batch search loads the index once and reuses the image encoder across JPEG queries. Direct distribution assigns contiguous shards. Scatter uses `MPI_Scatter` for equal shards and `MPI_Scatterv` for uneven shards. Dynamic dispatch uses rank 0 as a coordinator when multiple ranks are available. Workers request more chunks as they finish. MPI time includes synchronization waits. Scan CPU utilization uses measured search-thread CPU time divided by available worker-thread time during the distributed search interval.

## Benchmark and start Flask

```sh
python3 -m scripts.benchmark --query bus --index index --repeats 5
python3 -m scripts.benchmark --batch queries.json --index index --repeats 5 --output results/benchmark-batch.csv
python3 -m scripts.study --index index --image /path/to/reference.jpg --sizes 500 2500 5000 --repeats 3
sh scripts/run_local.sh
```

Open [VisionX Road](http://127.0.0.1:5000). Configure alternate locations with `VISIONX_DATASET`, `VISIONX_INDEX`, `VISIONX_MODEL`, `VISIONX_BIN` and `VISIONX_BENCHMARK`. The benchmark runner uses one warm-up per mode and verifies consistent ranked IDs, scores and actual worker counts before publishing the CSV. Compare full process latency, which includes MPI launch and index I/O, with the measured scan-only and distributed-search phases. MPI ranks in this setup run on one machine.

The Datasets view shows staged splits, indexed images and category counts. It can build or extend a named index under `indices/` and report progress. Select that index from the Search view after it is published. The PDC Monitor shows per-rank and per-thread work, communication timing and CPU utilization. The Benchmark view shows the single-query and batch workloads, plus dataset-size, worker-count, OpenMP schedule and MPI distribution studies. The demo study uses `results/study.csv` and `results/study.json`. The full-index study covers 5,000, 25,000 and 100,000 images, with three measured repetitions per configuration, in `results/full-bdd100k-study.csv` and `results/full-bdd100k-study.json`. Batch process latency is amortized per query, with index load and full batch process time separately available in the CSV.

On Windows, `wsl -d Ubuntu -- sh scripts/run_local.sh` starts the same local interface from PowerShell. Select `full-bdd100k` in Search or Benchmarks. The full-dataset comparison is a five-query batch with five measured repetitions per mode, saved in `results/full-bdd100k-benchmark.csv`. Its distributed-search timing starts when query preparation finishes and runs through global Top-K ranking. The measured category workload for the demo index is in `results/benchmark.csv`. Set `VISIONX_BENCHMARK=results/benchmark-image.csv` before starting Flask to display the held-out image workload.
