"use strict";

const byId = (id) => document.getElementById(id);
const modeNames = {sequential: "Sequential", openmp: "OpenMP", mpi: "MPI", hybrid: "Hybrid"};
const count = new Intl.NumberFormat();
const milliseconds = (seconds) => `${(seconds * 1000).toFixed(seconds < 0.001 ? 3 : 1)} ms`;
const form = byId("search-form");
const submit = form.querySelector("button[type='submit']");
const datasetSelect = byId("search-dataset");
const benchmarkDataset = byId("benchmark-dataset");
let index = null;
let pending = false;
let measurements = null;
let studyReport = null;
let datasetReport = null;

function datasetUrl(path, parameters = {}) {
  return `${path}?${new URLSearchParams({dataset: datasetSelect.value, ...parameters})}`;
}

async function getJson(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) {
    throw new Error(body.error || "The request could not complete.");
  }
  return body;
}

function appendText(parent, tag, value, className) {
  const child = document.createElement(tag);
  child.textContent = value;
  if (className) child.className = className;
  parent.append(child);
  return child;
}

function metrics(target, values) {
  target.replaceChildren();
  for (const [label, value] of values) {
    const wrapper = document.createElement("div");
    appendText(wrapper, "dt", label);
    appendText(wrapper, "dd", value);
    target.append(wrapper);
  }
}

function addRow(target, values) {
  const row = document.createElement("tr");
  for (const value of values) appendText(row, "td", value);
  target.append(row);
}

function currentKind() {
  return form.elements.kind.value;
}

function updateForm() {
  const image = currentKind() === "image";
  byId("category-options").hidden = image;
  byId("upload-options").hidden = !image;
  const usable = index?.ready && (!image || index.image_ready);
  submit.disabled = pending || !usable;
  datasetSelect.disabled = pending;
  const config = index?.mode_configs?.[form.elements.mode.value];
  const dynamic = form.elements.distribution.value === "dynamic" && config?.ranks > 1;
  byId("worker-config").textContent = config
    ? dynamic
      ? `1 coordinator · ${config.ranks - 1} worker ${config.ranks === 2 ? "rank" : "ranks"} · ${config.threads} threads/worker`
      : `${config.ranks} MPI ${config.ranks === 1 ? "rank" : "ranks"} · ${config.threads} ${config.threads === 1 ? "thread" : "threads"}/rank`
    : "";
}

function announce(value, error = false) {
  const banner = byId("search-message");
  banner.textContent = value;
  banner.classList.toggle("error", error);
}

function renderSearch(result, responseSeconds) {
  metrics(byId("run-metrics"), [
    ["Index", result.dataset === "default" ? "Default index" : result.dataset],
    ["Execution mode", modeNames[result.mode]],
    ["Images scanned", count.format(result.images_scanned)],
    ["Search time", milliseconds(result.search_seconds)],
    ["Browser response", milliseconds(responseSeconds)],
  ]);
  const grid = byId("result-grid");
  grid.replaceChildren();
  byId("results-empty").hidden = result.results.length > 0;
  byId("results-empty").textContent = "No images matched the selected categories.";
  byId("result-count").textContent = result.total_matches === null
    ? `${count.format(result.returned_count)} returned`
    : `${count.format(result.returned_count)} of ${count.format(result.total_matches)} matches`;

  for (const match of result.results) {
    const card = document.createElement("article");
    card.className = "card";
    const image = document.createElement("img");
    image.src = `/api/images/${encodeURIComponent(match.id)}?${new URLSearchParams({dataset: result.dataset || "default"})}`;
    image.alt = match.labels.length ? `Road scene labeled ${match.labels.join(", ")}` : "Road scene";
    image.loading = "lazy";
    card.append(image);
    const body = document.createElement("div");
    body.className = "card-body";
    appendText(body, "h3", match.path.split("/").at(-1));
    if (match.labels.length) appendText(body, "p", match.labels.join(" · "));
    if (match.score !== null) appendText(body, "p", `Cosine similarity ${match.score.toFixed(4)}`);
    card.append(body);
    grid.append(card);
  }
  byId("monitor-empty").hidden = true;
  byId("monitor-details").hidden = false;
  metrics(byId("monitor-metrics"), [
    ["Index load", milliseconds(result.index_load_seconds)],
    ["Query preparation", milliseconds(result.query_prepare_seconds)],
    ["Slowest rank scan", milliseconds(result.scan_seconds)],
    ["Distributed search", milliseconds(result.search_seconds)],
    ["MPI time", milliseconds(result.mpi_seconds)],
    ["Index MPI time", milliseconds(result.index_mpi_seconds)],
    ["Scan CPU utilization", `${result.cpu_utilization.toFixed(1)}%`],
    ["Browser response", milliseconds(responseSeconds)],
  ]);
  const rankRows = byId("rank-rows");
  const threadRows = byId("thread-rows");
  rankRows.replaceChildren();
  threadRows.replaceChildren();
  for (const rank of result.rank_stats) {
    addRow(rankRows, [rank.rank, rank.threads, count.format(rank.images_scanned),
      rank.total_matches ?? "—", milliseconds(rank.scan_seconds)]);
    for (const thread of rank.thread_stats || []) {
      addRow(threadRows, [rank.rank, thread.thread, count.format(thread.images_scanned),
        thread.total_matches ?? "—", milliseconds(thread.scan_seconds), milliseconds(thread.cpu_seconds)]);
    }
  }
}

form.addEventListener("change", (event) => {
  updateForm();
  if (event.target.name === "kind" && !pending && index?.ready) {
    announce(currentKind() === "image" && !index.image_ready ? "Set the encoder model path to search by image." : "");
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (pending || !index?.ready) return;
  const fields = new FormData(form);
  const image = currentKind() === "image";
  const options = {method: "POST"};
  if (image) {
    const upload = form.elements.image.files[0];
    if (!upload || upload.size >= 12 * 1024 * 1024) {
      announce("Choose a JPEG smaller than 12 MB.", true);
      return;
    }
    fields.delete("kind");
    fields.delete("categories");
    options.body = fields;
  } else {
    const labels = fields.getAll("categories");
    if (!labels.length) {
      announce("Select at least one object category.", true);
      return;
    }
    options.headers = {"Content-Type": "application/json"};
    options.body = JSON.stringify({
      labels, dataset: fields.get("dataset"), mode: fields.get("mode"), schedule: fields.get("schedule"),
      distribution: fields.get("distribution"), top_k: Number(fields.get("top_k")),
    });
  }
  pending = true;
  updateForm();
  announce("Searching the index…");
  const started = performance.now();
  try {
    const result = await getJson(image ? "/api/search-image" : "/api/search", options);
    renderSearch(result, (performance.now() - started) / 1000);
    announce("Search complete.");
  } catch (error) {
    announce(error.message, true);
  } finally {
    pending = false;
    updateForm();
  }
});

function renderBars(target, entries, format) {
  target.replaceChildren();
  const maximum = Math.max(0, ...entries.map((entry) => entry.value || 0));
  for (const {label, value} of entries) {
    const item = document.createElement("li");
    appendText(item, "span", label);
    const track = appendText(item, "span", "", "track");
    track.setAttribute("aria-hidden", "true");
    appendText(track, "span", "", "bar").style.width = `${maximum ? (value || 0) * 100 / maximum : 0}%`;
    appendText(item, "span", value === null ? "—" : format(value), "bar-value");
    target.append(item);
  }
}

function renderBenchmark() {
  if (!measurements?.modes.length) return;
  const rows = measurements.modes;
  const metric = byId("benchmark-metric").value;
  const display = byId("benchmark-display").value;
  const baseline = rows.find((row) => row.mode === "sequential")?.timings[metric];
  const displayNames = {latency: "Median latency", throughput: "Throughput", speedup: "Speedup", efficiency: "Parallel efficiency"};
  const formats = {latency: milliseconds, throughput: (n) => `${count.format(Math.round(n))}/s`,
    speedup: (n) => `${n.toFixed(2)}×`, efficiency: (n) => `${n.toFixed(1)}%`};
  byId("benchmark-title").textContent = displayNames[display];
  const table = byId("benchmark-rows");
  table.replaceChildren();
  const chart = [];
  for (const row of rows) {
    const latency = row.timings[metric];
    const speedup = baseline > 0 && latency > 0 ? baseline / latency : null;
    const throughput = latency > 0 ? measurements.images / latency : null;
    const efficiency = speedup === null ? null : speedup * 100 / row.workers;
    chart.push({label: modeNames[row.mode], value: {latency, throughput, speedup, efficiency}[display]});
    const [low, high] = row.ranges[metric];
    addRow(table, [modeNames[row.mode], row.workers, row.repeats, `${milliseconds(low)} – ${milliseconds(high)}`,
      throughput === null ? "—" : count.format(Math.round(throughput)),
      speedup === null ? "—" : `${speedup.toFixed(2)}×`,
      efficiency === null ? "—" : `${efficiency.toFixed(1)}%`]);
  }
  renderBars(byId("benchmark-bars"), chart, formats[display]);
}

function renderStudy() {
  const bars = byId("study-bars");
  const summary = byId("study-description");
  const kind = byId("study-type").value;
  const metric = byId("study-metric").value;
  const rows = studyReport?.points?.filter((row) => row.study === kind) || [];
  if (!rows.length) {
    bars.replaceChildren();
    summary.textContent = "No measured experiment for this index.";
    return;
  }
  const labels = {
    size: (row) => `${count.format(row.size)} · ${modeNames[row.mode]}`,
    workers: (row) => `${row.ranks}×${row.threads} · ${modeNames[row.mode]}`,
    schedule: (row) => row.schedule,
    distribution: (row) => row.distribution,
  };
  summary.textContent = `Median of ${studyReport.repeats} measured batches · ${studyReport.query_count} queries per batch`;
  renderBars(bars, rows.map((row) => ({label: labels[kind](row), value: row.measured[metric]})),
    metric === "cpu_utilization" ? (value) => `${value.toFixed(1)}%` : milliseconds);
}

async function loadBenchmark() {
  const empty = byId("benchmark-empty");
  const selected = datasetSelect.value;
  const profile = byId("benchmark-profile").value;
  try {
    const [benchmark, study] = await Promise.all([
      getJson(datasetUrl("/api/benchmark", {profile})), getJson(datasetUrl("/api/study")),
    ]);
    if (datasetSelect.value !== selected || byId("benchmark-profile").value !== profile) return;
    measurements = benchmark;
    studyReport = study;
    renderStudy();
    empty.hidden = measurements.modes.length > 0;
    byId("benchmark-details").hidden = !empty.hidden;
    if (!empty.hidden) {
      empty.textContent = "No measured benchmark for this index. Run the benchmark script to populate this view.";
      return;
    }
    byId("benchmark-workload").textContent =
      `${measurements.query} · ${count.format(measurements.images)} images · ${measurements.query_count} ${measurements.query_count === 1 ? "query" : "queries"} per run · ${measurements.schedule} schedule · ${measurements.distribution} distribution`;
    renderBenchmark();
  } catch (error) {
    if (datasetSelect.value !== selected || byId("benchmark-profile").value !== profile) return;
    empty.hidden = false;
    empty.textContent = error.message;
    byId("benchmark-details").hidden = true;
  }
}

function renderDatasetCategories() {
  const selected = byId("category-index").value;
  const counts = datasetReport?.indexes.find((item) => item.id === selected)?.category_counts || {};
  metrics(byId("dataset-categories"), Object.entries(counts).map(([name, value]) => [name, count.format(value)]));
}

function fillIndexOptions(select, indexes, placeholder) {
  const current = select.value;
  select.replaceChildren();
  if (placeholder) appendText(select, "option", placeholder).value = "";
  for (const item of indexes) {
    appendText(select, "option", `${item.id === "default" ? "Default index" : item.id} · ${count.format(item.indexed)}`).value = item.id;
  }
  if ([...select.options].some((option) => option.value === current)) select.value = current;
}

async function loadDatasets() {
  const report = await getJson("/api/datasets");
  const initial = datasetReport === null;
  datasetReport = report;
  const {indexes, source} = datasetReport;
  fillIndexOptions(datasetSelect, indexes.length ? indexes : [{id: "default", indexed: 0}]);
  fillIndexOptions(benchmarkDataset, indexes.length ? indexes : [{id: "default", indexed: 0}]);
  if (initial && indexes.some((item) => item.id === "full-bdd100k")) {
    datasetSelect.value = "full-bdd100k";
    byId("benchmark-profile").value = "batch";
    byId("benchmark-metric").value = "search_seconds";
  }
  benchmarkDataset.value = datasetSelect.value;
  fillIndexOptions(byId("index-base"), indexes, "Build from images");
  fillIndexOptions(byId("category-index"), indexes);
  const total = Object.values(source).reduce((sum, split) => sum + split.images, 0);
  metrics(byId("dataset-summary"), [["Total staged images", count.format(total)], ...Object.entries(source).map(
    ([split, stats]) => [`${split} split`, `${count.format(stats.images)} images${stats.annotated ? " · labels available" : ""}`],
  )]);
  const rows = byId("dataset-rows");
  rows.replaceChildren();
  for (const item of indexes) {
    addRow(rows, [item.id, item.split, count.format(item.indexed), count.format(item.reused),
      item.index_workers, item.release]);
  }
  renderDatasetCategories();
}

let watchedJob = null;
async function watchJob(name) {
  watchedJob = name;
  const message = byId("index-job-message");
  const progress = byId("index-progress");
  const button = byId("index-form").querySelector("button");
  while (watchedJob === name) {
    const job = await getJson(`/api/index-jobs/${encodeURIComponent(name)}`);
    progress.hidden = job.state === "failed";
    progress.max = job.total;
    if (job.state === "validating") progress.removeAttribute("value");
    else progress.value = job.processed;
    if (job.state === "complete" || job.state === "failed") {
      message.textContent = job.state === "complete" ? `Index ${name} is ready.` : job.error;
      watchedJob = null;
      button.disabled = false;
      await loadDatasets();
      return;
    }
    message.textContent = job.state === "validating" ? "Validating the selected JPEGs…" :
      `Indexed ${count.format(job.processed)} of ${count.format(job.total)} images…`;
    await new Promise((resolve) => setTimeout(resolve, 850));
  }
}

byId("index-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const values = new FormData(form);
  const button = form.querySelector("button");
  button.disabled = true;
  try {
    const job = await getJson("/api/index-jobs", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({name: values.get("name"), split: values.get("split"), limit: Number(values.get("limit")),
        workers: Number(values.get("workers")), base: values.get("base") || null}),
    });
    await watchJob(job.id);
  } catch (error) {
    byId("index-job-message").textContent = error.message;
    watchedJob = null;
    button.disabled = false;
  }
});

function displayDatasets() {
  void loadDatasets().then(() => {
    const active = Object.values(datasetReport.jobs).find((job) => ["validating", "encoding"].includes(job.state));
    if (active && !watchedJob) {
      byId("index-form").querySelector("button").disabled = true;
      return watchJob(active.id);
    }
  }).catch((error) => { byId("index-job-message").textContent = error.message; });
}

async function loadStatus() {
  const selected = datasetSelect.value;
  index = null;
  updateForm();
  const indicator = byId("index-status");
  try {
    const status = await getJson(datasetUrl("/api/status"));
    if (datasetSelect.value !== selected) return;
    index = status;
    indicator.textContent = status.ready ? `${count.format(status.indexed_images)} indexed images` : "Index unavailable";
    indicator.title = status.ready ? `BDD100K ${status.split} · ${status.release}` : "";
    indicator.classList.toggle("ready", status.ready);
    announce(status.ready ? "" : status.reason || "Build the dataset index to enable search.");
    updateForm();
  } catch (error) {
    indicator.textContent = "Index status unavailable";
    announce(error.message, true);
  }
}

function showView() {
  let view = location.hash.slice(1);
  if (!["search", "monitor", "benchmarks", "datasets"].includes(view)) view = "search";
  for (const section of document.querySelectorAll(".view")) section.hidden = section.id !== view;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.dataset.view === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (view === "benchmarks" && datasetReport) void loadBenchmark();
  if (view === "datasets") displayDatasets();
}

function selectDataset(value) {
  datasetSelect.value = value;
  benchmarkDataset.value = value;
  byId("benchmark-profile").value = value === "full-bdd100k" ? "batch" : "single";
  void loadStatus();
  if (!byId("benchmarks").hidden) void loadBenchmark();
}

byId("benchmark-metric").addEventListener("change", renderBenchmark);
byId("benchmark-display").addEventListener("change", renderBenchmark);
byId("benchmark-profile").addEventListener("change", loadBenchmark);
byId("study-type").addEventListener("change", renderStudy);
byId("study-metric").addEventListener("change", renderStudy);
byId("category-index").addEventListener("change", renderDatasetCategories);
datasetSelect.addEventListener("change", () => selectDataset(datasetSelect.value));
benchmarkDataset.addEventListener("change", () => selectDataset(benchmarkDataset.value));
window.addEventListener("hashchange", showView);
showView();
void loadDatasets().catch(() => {}).finally(() => {
  void loadStatus();
  if (!byId("benchmarks").hidden) void loadBenchmark();
});
