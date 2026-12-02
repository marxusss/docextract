"use strict";

const $ = id => document.getElementById(id);
const clone = value => JSON.parse(JSON.stringify(value));
const pretty = value => JSON.stringify(value, null, 2);
const object = value => value !== null && typeof value === "object" && !Array.isArray(value);
const merge = (base, patch) => {
  if (!object(patch)) return clone(patch);
  const result = Object.fromEntries(Object.entries(base || {}).map(([key, value]) => [key, clone(value)]));
  for (const [key, value] of Object.entries(patch)) {
    Object.defineProperty(result, key, {
      value: object(value) && object(result[key]) ? merge(result[key], value) : clone(value),
      enumerable: true, writable: true, configurable: true
    });
  }
  return result;
};
const state = {
  profiles: null, types: null, token: "", config: null, files: [], mode: "prompt",
  definitions: {schema: pretty({type:"object",properties:{},required:[]}), metrics:"[]"},
  view: "results", run: null, runMode: null, running: false
};
const enumOptions = {
  "retrieval.strategy": [
    ["lexical", "BM25 / lexical"], ["dense", "Dense / embeddings"], ["rrf", "Hybrid RRF"],
    ["decision", "Decision model"], ["bm25_decision", "BM25 + decision"],
    ["rrf_decision", "RRF + decision"], ["text_sweep", "Text sweep"], ["all_pages", "All pages"]
  ],
  "retrieval.unit": [["page", "Pages"], ["chunk", "Chunks"]],
  "retrieval.bm25_algorithm": ["BM25L", "BM25Okapi", "BM25Plus"],
  "retrieval.schema_query_mode": ["combined", "fields", "balanced_fields", "planned"],
  "parsing.backend": [["native", "Native PDF"], ["docling", "Docling"], ["paddleocr", "PaddleOCR"], ["nemotron", "Nemotron Parse"]],
  "parsing.native_engine": ["pdfium", "pypdf"],
  "parsing.ocr_backend": ["auto", "onnxruntime", "torch"],
  "execution": [["standard", "Standard pipeline"], ["agent", "Agent"]],
  "extraction_mode": [["joint", "Joint extraction"], ["value", "Value only"], ["staged", "Staged"], ["staged_cited", "Staged + citations"]],
  "chunking.method": ["auto", "token", "docling", "word"],
  "decision.backend": ["cross_encoder", "systemone"],
  "decision.precision": ["bfloat16", "float16", "float32"]
};
for (const group of ["parsing", "embedding", "decision"]) enumOptions[group + ".device"] = ["auto", "cpu", "cuda", "mps"];
const strategyDescriptions = {
  lexical:"Rank evidence by matching terms with BM25.",
  dense:"Rank evidence by embedding similarity; requires the configured embedding runtime.",
  rrf:"Fuse lexical and dense ranks with reciprocal rank fusion. The lexical weight is configurable.",
  decision:"Score evidence with the configured decision model.",
  bm25_decision:"Select lexical candidates, then rerank with the decision model.",
  rrf_decision:"Fuse lexical and dense candidates, then rerank with the decision model.",
  text_sweep:"Review text with a configured relevance model.",
  all_pages:"Use all available pages without relevance ranking; context limits still apply."
};
const quickFields = [
  ["parsing.backend", "Parser"],
  ["retrieval.strategy", "Retrieval"],
  ["execution", "Execution"]
];
const readAt = (root, path) => path.split(".").reduce((value, key) => value?.[key], root);
function writeAt(root, path, value) {
  const parts = path.split(".");
  const leaf = parts.pop();
  const parent = parts.reduce((node, key) => node[key], root);
  parent[leaf] = value;
}
function node(tag, text, className) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (className) el.className = className;
  return el;
}
function option(value, label) {
  const el = node("option", label ?? value);
  el.value = value;
  return el;
}
function setStatus(message, error = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
}
function displayValue(control, value, type) {
  if (type.kind === "bool") control.checked = Boolean(value);
  else if (value === null || value === undefined) control.value = "";
  else if (type.kind === "tuple" || type.kind === "json") control.value = pretty(value);
  else control.value = String(value);
}
function readControl(control, type) {
  if (type.kind === "bool") return control.checked;
  const value = control.value;
  if (type.nullable && value === "") return null;
  if (type.kind === "int" || type.kind === "float") {
    if (value.trim() === "" || !Number.isFinite(Number(value))) throw new Error("Enter a valid number.");
    const parsed = Number(value);
    if (type.kind === "int" && !Number.isInteger(parsed)) throw new Error("Enter a whole number.");
    return parsed;
  }
  if (type.kind === "tuple" || type.kind === "json") return JSON.parse(value);
  return value;
}
function field(path, label, wide = false) {
  const type = readAt(state.types, path);
  if (!type) return document.createDocumentFragment();
  const wrapper = node("label", undefined, "field" + (wide ? " wide" : ""));
  wrapper.append(node("span", label));
  const choices = enumOptions[path];
  let control;
  if (choices) {
    control = document.createElement("select");
    if (type.nullable) control.append(option("", "Not set"));
    for (const choice of choices) control.append(Array.isArray(choice) ? option(...choice) : option(choice));
  } else {
    control = document.createElement("input");
    control.type = type.kind === "bool" ? "checkbox" : ["int", "float"].includes(type.kind) ? "number" : "text";
    if (type.kind === "float") control.step = "any";
    if (type.nullable) control.placeholder = "Not set";
  }
  control.dataset.configPath = path;
  control.setAttribute("aria-label", label);
  displayValue(control, readAt(state.config, path), type);
  control.addEventListener("change", () => {
    try {
      writeAt(state.config, path, readControl(control, type));
      $("profile").value = "custom";
      syncConfig();
      setStatus("Configuration updated.");
    } catch (error) {
      displayValue(control, readAt(state.config, path), type);
      setStatus(error.message, true);
    }
  });
  wrapper.append(control);
  return wrapper;
}
function syncConfig() {
  document.querySelectorAll("[data-config-path]").forEach(control => {
    const path = control.dataset.configPath;
    displayValue(control, readAt(state.config, path), readAt(state.types, path));
  });
  $("raw-config").value = pretty(state.config);
  const strategy = readAt(state.config, "retrieval.strategy");
  $("strategy-description").textContent = strategyDescriptions[strategy] || "Set a supported retrieval strategy.";
  const parsingOnly = state.mode === "parse";
  for (const path of ["retrieval.strategy", "execution"]) {
    $("quick").querySelector('[data-config-path="' + path + '"]').closest("label").hidden = parsingOnly;
  }
  $("strategy-description").hidden = parsingOnly;
  const chunk = state.config.retrieval.unit === "chunk";
  const hybrid = ["rrf", "rrf_decision"].includes(strategy);
  const weight = state.config.retrieval.rrf_lexical_weight;
  const dense = strategy === "dense" || (hybrid && weight < 1);
  const lexical = ["lexical", "bm25_decision"].includes(strategy) || (hybrid && weight > 0);
  const decision = ["decision", "bm25_decision", "rrf_decision"].includes(strategy);
  const visibility = {retrieval:!parsingOnly, inference:!parsingOnly,
    chunk:chunk && strategy !== "all_pages", pages:!chunk || strategy === "all_pages",
    embedding:dense, lexical, hybrid, decision, sweep:strategy === "text_sweep",
    agent:state.config.execution === "agent", reviewer:state.config.evaluation.require_semantic_review || strategy === "text_sweep",
    native:state.config.parsing.backend === "native", visual:["paddleocr", "nemotron"].includes(state.config.parsing.backend)};
  for (const element of document.querySelectorAll("[data-settings-group]")) {
    element.hidden = !visibility[element.dataset.settingsGroup];
  }
  const model = state.config.extraction.model;
  const endpoint = state.config.extraction.base_url;
  $("model-summary").hidden = parsingOnly;
  $("model-summary").textContent = model && endpoint ? "Model: " + model : "Model and endpoint: set in Model settings or server environment. Checked before extraction.";
}
function settingsSection(title, fields, key) {
  const details = node("details", undefined, "component-settings");
  if (key) details.dataset.settingsGroup = key;
  details.append(node("summary", title));
  const grid = node("div", undefined, "advanced-grid");
  grid.append(...fields.map(([path, label]) => field(path, label)));
  details.append(grid);
  return details;
}
function renderConfig() {
  $("quick").replaceChildren(...quickFields.map(args => field(...args)));
  const parser = settingsSection("Parser settings", [
    ["parsing.device", "Device"], ["parsing.cache_directory", "Cache directory"]
  ]);
  parser.append(
    settingsSection("Native PDF & OCR", [
      ["parsing.native_engine", "Engine"], ["parsing.ocr_fallback", "OCR fallback"],
      ["parsing.ocr_backend", "OCR backend"]
    ], "native"),
    settingsSection("Visual parser assets", [
      ["parsing.visual_python", "Worker Python"], ["parsing.visual_model_dir", "Model directory"],
      ["parsing.visual_layout_dir", "Layout directory"]
    ], "visual")
  );
  const retrieval = settingsSection("Retrieval settings", [
    ["retrieval.unit", "Evidence unit"], ["retrieval.max_input_tokens", "Context token limit"]
  ], "retrieval");
  retrieval.append(
    settingsSection("Page selection", [["retrieval.max_pages", "Maximum pages"],
      ["retrieval.neighbor_radius", "Neighbor pages"]], "pages"),
    settingsSection("Chunk construction", [["chunking.method", "Method"],
      ["chunking.max_tokens", "Maximum tokens"], ["chunking.max_words", "Maximum words"],
      ["chunking.split_overlap", "Overlap"], ["chunking.final_chunks", "Final chunks"]], "chunk"),
    settingsSection("Embedding model", [["embedding.model", "Model"],
      ["embedding.device", "Device"], ["embedding.batch_size", "Batch size"]], "embedding"),
    settingsSection("BM25", [["retrieval.bm25_algorithm", "Algorithm"],
      ["retrieval.bm25_k1", "k1"], ["retrieval.bm25_b", "b"]], "lexical"),
    settingsSection("Hybrid weights", [["retrieval.rrf_lexical_weight", "Lexical weight"]], "hybrid"),
    settingsSection("Decision model", [["decision.model", "Model"], ["decision.backend", "Backend"],
      ["decision.device", "Device"], ["decision.base_url", "Endpoint"]], "decision"),
    settingsSection("Text sweep", [["sweep.retain_irrelevant", "Retain irrelevant pages"]], "sweep")
  );
  const inference = settingsSection("Model settings", [
    ["extraction.model", "Extraction model"], ["extraction.base_url", "Inference endpoint"],
    ["extraction.allow_remote", "Allow remote endpoint"]
  ], "inference");
  inference.append(
    settingsSection("Extraction options", [["extraction_mode", "Extraction mode"],
      ["extraction.context_window", "Context window"], ["extraction.max_output_tokens", "Output limit"],
      ["extraction.structured_outputs", "Structured outputs"], ["extraction.evidence_retries", "Evidence retries"],
      ["evaluation.require_semantic_review", "Require semantic review"]]),
    settingsSection("Agent options", [["agent.request_limit", "Request limit"],
      ["agent.output_retries", "Output retries"]], "agent"),
    settingsSection("Reviewer model", [["reviewer.model", "Model"],
      ["reviewer.base_url", "Endpoint"], ["reviewer.allow_remote", "Allow remote endpoint"]], "reviewer")
  );
  $("advanced-fields").replaceChildren(parser, retrieval, inference);
  syncConfig();
}
function applyConfig(value) {
  if (!object(value)) throw new Error("Configuration must be a JSON object.");
  state.config = merge(state.profiles.defaults, value);
  $("profile").value = "custom";
  renderConfig();
}
function downloadJson(value, filename) {
  const url = URL.createObjectURL(new Blob([pretty(value)], {type:"application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function chooseFiles(files) {
  state.files = Array.from(files).filter(file => file.name.toLowerCase().endsWith(".pdf"));
  if (state.files.length) $("path").value = "";
  renderFiles();
}
function renderFiles() {
  const box = $("selection");
  box.hidden = state.files.length === 0;
  const size = state.files.reduce((sum, file) => sum + file.size, 0);
  const names = state.files.slice(0, 3).map(file => file.webkitRelativePath || file.name).join(", ");
  const text = state.files.length + " PDF" + (state.files.length === 1 ? "" : "s") + " · " +
    (size / 1048576).toFixed(1) + " MB · " + names + (state.files.length > 3 ? " …" : "");
  const clear = node("button", "Clear");
  clear.type = "button";
  clear.addEventListener("click", () => {
    state.files = [];
    $("files").value = "";
    $("folder").value = "";
    renderFiles();
  });
  box.replaceChildren(node("span", text), clear);
}
function setMode(mode) {
  if (["schema", "metrics"].includes(state.mode)) state.definitions[state.mode] = $("definition").value;
  state.mode = mode;
  document.querySelectorAll("[data-mode]").forEach(button => button.setAttribute("aria-pressed", String(button.dataset.mode === mode)));
  $("prompt-field").hidden = !["prompt", "schema"].includes(mode);
  $("definition-field").hidden = !["schema", "metrics"].includes(mode);
  $("load-definition").hidden = $("definition-field").hidden;
  $("trace").disabled = mode === "parse";
  if (["schema", "metrics"].includes(mode)) {
    $("definition-label").textContent = mode === "schema" ? "JSON Schema" : "Metric definition array";
    $("definition").value = state.definitions[mode];
  }
  const hints = {
    prompt:"A prompt without a schema requests a string value with evidence.",
    schema:"Define the extracted value using JSON Schema. Instructions are optional when the schema describes the task.",
    metrics:"Supply the toolkit's existing metric-definition array, including IDs, descriptions and schemas or units.",
    parse:"Parse the selected PDFs without invoking extraction inference."
  };
  $("mode-hint").textContent = hints[mode];
  if (state.config) syncConfig();
}
function block(title, value, parent) {
  if (value === undefined || value === null) return;
  const section = node("section", undefined, "result-section");
  section.append(node("h3", title), node("pre", pretty(value)));
  parent.append(section);
}
function selectedResult() {
  const documents = state.run?.result?.documents || {};
  const document = documents[$("document-select").value];
  return state.runMode === "parse" ? document : document?.[$("metric-select").value];
}
function updateMetrics() {
  const document = state.run?.result?.documents?.[$("document-select").value] || {};
  $("metric-field").hidden = state.runMode === "parse";
  $("metric-select").replaceChildren(...Object.keys(document).map(key => option(key)));
  renderResult();
}
function showRun(run, mode) {
  state.run = run;
  state.runMode = mode;
  const documents = run.result.documents || {};
  const errors = run.result.document_errors || {};
  $("run-summary").hidden = false;
  $("run-summary").replaceChildren(
    node("span", Object.keys(documents).length + " documents", "summary-item"),
    node("span", Object.keys(errors).length + " document errors", "summary-item"),
    node("span", run.elapsed_seconds.toFixed(2) + " s", "summary-item"),
    node("span", "Exit " + run.exit_code, "summary-item")
  );
  $("document-select").replaceChildren(...Object.keys(documents).map(key => option(key)));
  $("result-selectors").hidden = !Object.keys(documents).length;
  $("errors").hidden = !Object.keys(errors).length;
  $("error-content").textContent = pretty(errors);
  $("download").disabled = false;
  setView("results");
  updateMetrics();
}
function setView(view) {
  state.view = view;
  document.querySelectorAll("[data-view]").forEach(button => button.setAttribute("aria-pressed", String(button.dataset.view === view)));
  renderResult();
}
function renderResult() {
  const root = $("result-content");
  if (!state.run) return;
  root.replaceChildren();
  const result = selectedResult();
  if (!result) {
    root.append(node("p", "No result for this selection. See document errors.", "hint"));
    return;
  }
  if (state.runMode === "parse") {
    block("Parsed pages", result, root);
    return;
  }
  if (state.view === "results") {
    root.append(node("div", result.status || "Unknown status", "result-status"));
    if (result.reason) root.append(node("p", result.reason, "hint"));
    const value = result.value !== undefined ? result.value : result.unverified_candidate_value;
    if (value !== undefined && value !== null) root.append(node("div", typeof value === "string" ? value : pretty(value), "result-value mono"));
    if (result.verification) root.append(node("p", "Verification: " + result.verification, "hint"));
    block("Usage", result.usage, root);
    block("Error", result.error, root);
    const details = node("details");
    details.append(node("summary", "Raw result"), node("pre", pretty(result)));
    root.append(details);
  } else if (state.view === "evidence") {
    const citations = [
      ...(Array.isArray(result.evidence) ? result.evidence.map(item => [item, "Validated evidence"]) : []),
      ...(Array.isArray(result.candidate_source_citations) ? result.candidate_source_citations.map(item => [item, "Candidate citation"]) : [])
    ];
    if (!citations.length) root.append(node("p", "No citations recorded for this result.", "hint"));
    for (const [item, label] of citations) {
      const card = node("div", undefined, "evidence-item");
      card.append(node("strong", label + " · Page " + (item.page ?? "not recorded")));
      if (item.path !== undefined) card.append(node("small", " · " + (item.path || "root")));
      card.append(node("p", item.quote ?? item.exact_quote ?? pretty(item)));
      root.append(card);
    }
    block("Calculations", result.calculations, root);
  } else if (state.view === "retrieval") {
    const fields = ["pages_searched", "pages_read", "ranked_pages", "dropped_pages", "ranked_chunks",
      "dropped_chunks", "ranking_errors", "total_pages", "input_tokens", "preparation_seconds", "context_budget"];
    for (const key of fields) block(key.replaceAll("_", " "), result[key], root);
    if (!root.children.length) root.append(node("p", "This execution mode did not record retrieval details.", "hint"));
  } else {
    for (const key of ["model_trace", "trace", "fact_tool_trace", "reviewer_usage", "fact_tool_usage"]) block(key.replaceAll("_", " "), result[key], root);
    if (!root.children.length) root.append(node("p", "No model exchanges recorded. Enable private model exchanges before running.", "hint"));
  }
}
async function run() {
  if (state.running || !state.config) return;
  try {
    const path = $("path").value.trim();
    if (Boolean(path) === Boolean(state.files.length)) throw new Error("Choose uploaded PDFs or enter a local path.");
    const mode = state.mode;
    const metadata = {path, config:clone(state.config), mode, prompt:$("prompt").value, trace:$("trace").checked && mode !== "parse"};
    if (mode === "prompt" && !metadata.prompt.trim()) throw new Error("Enter extraction instructions.");
    if (["schema", "metrics"].includes(mode)) metadata.definition = JSON.parse($("definition").value);
    const data = new FormData();
    data.append("metadata", JSON.stringify(metadata));
    for (const file of state.files) data.append("pdf", file, file.webkitRelativePath || file.name);
    state.running = true;
    $("run").disabled = true;
    $("run").textContent = "Running extraction…";
    setStatus("Extraction is running on the local server.");
    const response = await fetch("/api/run", {method:"POST", headers:{"X-Playground-Token":state.token}, body:data});
    const payload = await response.json();
    if (!response.ok) throw new Error(typeof payload.error === "string" ? payload.error : payload.error?.message || "Extraction failed.");
    showRun(payload, mode);
    setStatus(payload.exit_code === 0 ? "Extraction completed." : "Extraction completed with errors. Inspect the results.", payload.exit_code !== 0);
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    state.running = false;
    $("run").disabled = !state.config;
    $("run").textContent = "Run extraction";
  }
}
$("pick-files").addEventListener("click", () => $("files").click());
$("pick-folder").addEventListener("click", () => $("folder").click());
for (const key of ["files", "folder"]) $(key).addEventListener("change", event => chooseFiles(event.target.files));
$("path").addEventListener("input", () => {
  if ($("path").value.trim() && state.files.length) {
    state.files = [];
    $("files").value = "";
    $("folder").value = "";
    renderFiles();
  }
});
for (const event of ["dragenter", "dragover"]) $("dropzone").addEventListener(event, e => {
  e.preventDefault(); $("dropzone").classList.add("dragging");
});
for (const event of ["dragleave", "drop"]) $("dropzone").addEventListener(event, e => {
  e.preventDefault(); $("dropzone").classList.remove("dragging");
  if (event === "drop") chooseFiles(e.dataTransfer.files);
});
document.querySelectorAll("[data-mode]").forEach(button => button.addEventListener("click", () => setMode(button.dataset.mode)));
document.querySelectorAll("[data-view]").forEach(button => button.addEventListener("click", () => setView(button.dataset.view)));
$("profile").addEventListener("change", () => {
  const profile = state.profiles?.[$("profile").value];
  if (profile) { state.config = clone(profile); renderConfig(); setStatus("Profile loaded."); }
});
$("import-config").addEventListener("click", () => $("config-file").click());
$("config-file").addEventListener("change", async event => {
  try { if (event.target.files[0]) applyConfig(JSON.parse(await event.target.files[0].text())); }
  catch (error) { setStatus(error.message, true); }
  finally { event.target.value = ""; }
});
$("export-config").addEventListener("click", () => { if (state.config) downloadJson(state.config, "extraction-config.json"); });
$("apply-raw").addEventListener("click", () => {
  try { applyConfig(JSON.parse($("raw-config").value)); setStatus("Configuration applied."); }
  catch (error) { setStatus(error.message, true); }
});
$("load-definition").addEventListener("click", () => $("definition-file").click());
$("definition-file").addEventListener("change", async event => {
  try { if (event.target.files[0]) $("definition").value = pretty(JSON.parse(await event.target.files[0].text())); }
  catch (error) { setStatus(error.message, true); }
  finally { event.target.value = ""; }
});
$("document-select").addEventListener("change", updateMetrics);
$("metric-select").addEventListener("change", renderResult);
$("download").addEventListener("click", () => { if (state.run) downloadJson(state.run, "extraction-results.json"); });
$("run").addEventListener("click", run);
setMode("prompt");
fetch("/api/config").then(response => {
  if (!response.ok) throw new Error("Could not load configuration.");
  return response.json();
}).then(data => {
  state.profiles = data.profiles;
  state.types = data.fields;
  state.token = data.token;
  state.config = clone(data.profiles.generic);
  renderConfig();
  $("run").disabled = false;
  setStatus("Ready. Select documents and configure extraction.");
}).catch(error => setStatus(error.message, true));
