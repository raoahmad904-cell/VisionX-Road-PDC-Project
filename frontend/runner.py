import json
import os
from pathlib import Path
import signal
import subprocess


ROOT = Path(__file__).resolve().parents[1]
MODES = {"sequential": (1, 1), "openmp": (1, 4), "mpi": (4, 1), "hybrid": (2, 2)}
SCHEDULES = ("static", "dynamic", "guided")
DISTRIBUTIONS = ("direct", "scatter", "dynamic")


def available_cpus():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def run_search(binary, index, mode, top_k, *, label=None, image=None, batch=None, model=None,
               schedule="static", distribution="direct", chunk_size=256, workers=None, timeout=60):
    ranks, threads = workers if workers is not None else MODES[mode]
    if ranks * threads > available_cpus():
        raise ValueError(f"{mode} requires {ranks * threads} available CPU slots.")
    command = [
        "mpirun", "--bind-to", "none", "-np", str(ranks), str(binary),
        "--index", str(index), "--threads", str(threads), "--top-k", str(top_k),
        "--schedule", schedule, "--distribution", distribution, "--chunk-size", str(chunk_size),
    ]
    if batch is not None:
        command.extend(("--batch", str(batch), "--model", str(model or ROOT / "models/mobilenetv2.onnx")))
    elif image is None:
        command.extend(("--query", label))
    else:
        command.extend(("--image", str(image), "--model", str(model)))
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as error:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            raise TimeoutError("Search exceeded the time limit.") from error
    if process.returncode:
        raise RuntimeError(stderr.strip()[-4000:] or f"Search process exited with status {process.returncode}.")
    try:
        result = json.loads(stdout)
    except ValueError as error:
        raise RuntimeError("Search engine returned invalid JSON.") from error
    if not isinstance(result, dict):
        raise RuntimeError("Search engine returned an invalid response.")
    return result
