/* oznach web UI - vanilla JS, no build step. */

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const state = {
  media: [],
  tags: [],
  pipeline: null,
  jobs: [],
  detail: null,
  models: null,
  modelsLoaded: false,
  // Set while a media-wide re-caption job runs, so the SSE stream can refresh
  // the scene cards as their captions land.
  captionWatch: null,
  // Dashboard: ids ticked in the media list, and the running bulk job.
  selected: new Set(),
  bulkJob: null,
  // Pipeline editor: node type registry, the working graph and the canvas.
  nodeSpecs: null,
  nodeTypeList: null,
  nodeClasses: null,
  pipelineDraft: null,
  lgCanvas: null,
  lgGraph: null,
  lgById: null,
  selectedNodeId: null,
  graphDirty: false,
};

/* ------------------------------------------------------------------ utils */
const TOKEN_KEY = "oznach_api_token";

function apiToken() {
  try {
    return localStorage.getItem(TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

async function api(path, options = {}) {
  const send = (token) =>
    fetch(path, {
      headers: {
        "Content-Type": "application/json",
        ...(token ? { "X-API-Token": token } : {}),
      },
      ...options,
    });
  let response = await send(apiToken());
  if (response.status === 401) {
    // The server has OZNACH_API_TOKEN set: ask once and remember it.
    const entered = window.prompt("API token required (OZNACH_API_TOKEN):", "");
    if (entered) {
      try {
        localStorage.setItem(TOKEN_KEY, entered.trim());
      } catch {
        /* private mode: keep it in memory only */
      }
      response = await send(entered.trim());
    }
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") {
        detail = body.detail;
      } else if (Array.isArray(body.detail)) {
        detail = body.detail
          .map((item) => {
            const where = Array.isArray(item.loc) ? item.loc.join(".") : "";
            return where ? `${where}: ${item.msg}` : item.msg;
          })
          .join("; ");
      } else {
        detail = JSON.stringify(body.detail ?? body);
      }
    } catch (_) {
      /* ignore */
    }
    throw new Error(`${response.status}: ${detail}`);
  }
  if (response.status === 204) return null;
  const type = response.headers.get("content-type") || "";
  if (type.includes("application/json")) return response.json();
  return response.text();
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key.startsWith("on") && typeof value === "function") {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else if (value !== null && value !== undefined && value !== false) {
      node.setAttribute(key, value === true ? "" : value);
    }
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function fmtTime(seconds) {
  if (seconds === null || seconds === undefined) return "";
  const total = Math.max(0, Number(seconds));
  const m = Math.floor(total / 60);
  const s = (total % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

function toast(message, kind = "info") {
  const node = el("div", { class: `toast ${kind}` }, message);
  document.body.append(node);
  setTimeout(() => node.remove(), 4000);
}

/* ---------------------------------------------------------------- models */
// Suggestions for the model inputs: every loaded model id from /v1/models.
// The inputs stay free-text, so an unknown or not-yet-loaded id still works.
function modelsFor(kind) {
  const all = state.models ?? [];
  // Skip pure image generators (e.g. image/photomodel:*) — they cannot caption.
  const chat = all.filter((model) => {
    const out = model.output_modalities ?? [];
    return !out.length || out.includes("text");
  });
  const models = chat.length ? chat : all;
  if (kind === "text") return models;
  const vision = models.filter((model) => (model.modalities ?? []).includes("image"));
  // Servers that do not report modalities: offer everything rather than nothing.
  return vision.length ? vision : models;
}

function fillModelDatalists() {
  for (const kind of ["image", "video", "text"]) {
    const list = $(`#model-options-${kind}`);
    if (!list) continue;
    // Value only: browsers render the datalist row from `label` when it is
    // present (Chrome showed "input: image" instead of the model id).
    list.replaceChildren(...modelsFor(kind).map((model) => el("option", { value: model.id })));
  }
}

async function loadModelOptions({ force = false } = {}) {
  const status = $("#models-status");
  if (state.modelsLoaded && !force) {
    fillModelDatalists();
    return state.models;
  }
  if (status) status.textContent = "loading…";
  try {
    const body = await api("/api/models");
    state.models = body.models ?? [];
    state.modelsLoaded = true;
    if (status) {
      const total = state.models.length;
      status.textContent = total ? `found ${total} model${total === 1 ? "" : "s"}` : "no models loaded";
    }
  } catch (error) {
    state.models = [];
    state.modelsLoaded = false;
    if (status) status.textContent = "model list unavailable — type an id";
  }
  fillModelDatalists();
  return state.models;
}

/* --------------------------------------------------------------- routing */
function showView(name) {
  $$(".view").forEach((view) => view.classList.remove("active"));
  const target = $(`#view-${name}`);
  if (target) target.classList.add("active");
  $$("nav a").forEach((link) => {
    link.classList.toggle("active", link.dataset.view === name);
  });
}

function route() {
  const hash = location.hash.replace(/^#\/?/, "") || "dashboard";
  const [view, param] = hash.split("/");
  if (view === "media" && param) {
    openMedia(Number(param));
    return;
  }
  showView(view);
  if (view === "dashboard") loadDashboard();
  if (view === "pipeline") loadPipeline();
  if (view === "tags") loadTags();
  if (view === "jobs") loadJobs();
}

/* ------------------------------------------------------------- dashboard */
async function loadStats() {
  try {
    const stats = await api("/api/stats");
    const cards = [
      ["media", stats.media],
      ["done", stats.media_done],
      ["errors", stats.media_error],
      ["scenes", stats.scenes],
      ["captions", stats.captions],
      ["tags", stats.tags],
      ["scene tags", stats.scene_tags],
    ];
    const container = $("#stat-cards");
    container.replaceChildren(
      ...cards.map(([label, value]) =>
        el("div", { class: "card" }, el("div", { class: "value" }, value), el("div", { class: "label" }, label))
      )
    );
  } catch (error) {
    $("#stat-cards").replaceChildren(el("div", { class: "output" }, `error: ${error.message}`));
  }
}

function mediaThumb(item) {
  return `/api/media/${item.id}/thumbnail`;
}

//: One page of the media list. Hundreds of items are fetched in chunks instead
//: of one huge request (and one huge DOM).
const MEDIA_PAGE = 200;

function mediaFilterParams(offset = 0, limit = MEDIA_PAGE) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  const query = $("#media-filter").value.trim();
  const status = $("#media-status").value;
  const captions = $("#media-captions").value;
  const captionQuery = $("#media-caption-query").value.trim();
  const tags = [$("#media-tag").value.trim(), $("#media-tag-extra").value.trim()].filter(Boolean);
  if (query) params.set("query", query);
  if (status) params.set("status", status);
  const scenes = $("#media-scenes").value;
  if (scenes === "yes") params.set("has_scenes", "true");
  if (scenes === "no") params.set("has_scenes", "false");
  if (captions === "yes") params.set("has_captions", "true");
  if (captions === "no") params.set("has_captions", "false");
  if (captionQuery) params.set("caption_query", captionQuery);
  for (const tag of tags) params.append("tag", tag);
  if (tags.length) params.set("tag_mode", $("#media-tag-mode").value);
  return params;
}

function paintSelection() {
  const label = $("#media-selection");
  const button = $("#bulk-recaption");
  const prepare = $("#bulk-prepare-selected");
  const remove = $("#bulk-delete");
  const count = state.selected.size;
  if (remove) remove.disabled = count === 0 || Boolean(state.bulkJob);
  if (label) label.textContent = count ? `${count} selected` : "none selected";
  if (button) {
    button.disabled = count === 0 || Boolean(state.bulkJob);
    button.textContent = count ? `Re-caption selected (${count})` : "Re-caption selected";
  }
  if (prepare) prepare.disabled = count === 0 || Boolean(state.bulkJob);
  const all = $("#media-select-all");
  if (all) {
    const visible = state.media.map((item) => item.id);
    all.checked = visible.length > 0 && visible.every((id) => state.selected.has(id));
    all.indeterminate = !all.checked && visible.some((id) => state.selected.has(id));
  }
}

function mediaRow(item) {
  const checked = state.selected.has(item.id);
  const checkbox = el("input", {
    type: "checkbox",
    class: "media-select",
    checked,
    title: "select for bulk re-caption",
  });
  checkbox.addEventListener("change", () => {
    if (checkbox.checked) state.selected.add(item.id);
    else state.selected.delete(item.id);
    paintSelection();
  });
  // The checkbox stays outside the link: a control inside an anchor is a
  // browser-dependent mess, and ticking a row should never navigate.
  const open = el(
    "a",
    { class: "media-open", href: `#/media/${item.id}`, draggable: "false" },
    el("img", { class: "thumb", src: mediaThumb(item), loading: "lazy", alt: "" }),
    el(
      "div",
      { class: "info" },
      item.title ? el("div", { class: "media-title-line" }, item.title) : null,
      el("div", { class: `path${item.title ? " with-title" : ""}` }, item.path),
      el(
        "div",
        { class: "meta" },
        `${item.kind} · ${item.scene_count} scenes · ${item.caption_count} captions`,
        item.duration ? ` · ${fmtTime(item.duration)}` : ""
      )
    ),
    el("span", { class: `badge ${item.status}` }, item.status)
  );
  return el(
    "div",
    { class: `media-row${checked ? " selected" : ""}` },
    checkbox,
    open
  );
}

async function loadMedia({ append = false } = {}) {
  const offset = append ? state.media.length : 0;
  const params = mediaFilterParams(offset);
  let page;
  try {
    page = await api(`/api/media?${params.toString()}`);
  } catch (error) {
    $("#media-list").replaceChildren(el("div", { class: "output" }, `error: ${error.message}`));
    return;
  }
  state.media = append ? [...state.media, ...page] : page;
  const visible = new Set(state.media.map((item) => item.id));
  // Drop selections that the current filter no longer shows.
  for (const id of [...state.selected]) if (!visible.has(id)) state.selected.delete(id);

  const list = $("#media-list");
  if (!state.media.length) {
    list.replaceChildren(
      el("div", { class: "output" }, "no media matches — clear the filters or ingest some paths")
    );
  } else if (append) {
    list.append(...page.map(mediaRow));
  } else {
    list.replaceChildren(...state.media.map(mediaRow));
  }
  paintMediaPager(page.length);
  paintSelection();
}

//: "Load more" only makes sense while a full page comes back; the count tells
//: you whether a filter is hiding the rest.
function paintMediaPager(lastPageSize) {
  const row = $("#media-more-row");
  const count = $("#media-count");
  if (!row) return;
  const more = lastPageSize >= MEDIA_PAGE;
  row.hidden = !state.media.length;
  if (count) {
    count.textContent = more
      ? `${state.media.length} shown — load more to see the rest`
      : `${state.media.length} shown`;
  }
  $("#media-more").hidden = !more;
}

async function loadMediaTagOptions() {
  try {
    const tags = await api("/api/tags?limit=10000");
    state.tags = tags;
    const options = $("#media-tag-options");
    if (options) {
      options.replaceChildren(...tags.map((tag) => el("option", { value: tag.name })));
    }
  } catch (_) {
    /* suggestions are a nicety */
  }
}

/* ------------------------------------------------------ bulk recaption */
function paintBulkJob(job) {
  const box = $("#bulk-progress");
  const label = $("#bulk-progress-label");
  const stop = $("#bulk-stop");
  if (!box) return;
  const total = job.total || 0;
  const finished = Math.min(total, (job.done || 0) + (job.failed || 0));
  const stopping = job.cancel_requested && !JOB_FINISHED.has(job.status);
  const waiting = job.status === "queued" || total === 0;
  box.hidden = false;
  box.classList.toggle("indeterminate", waiting || stopping);
  const bar = box.querySelector(".progress > span");
  if (bar) bar.style.width = total ? `${(finished / total) * 100}%` : "100%";
  if (label) {
    if (stopping) label.textContent = "stopping…";
    else if (waiting) label.textContent = job.status === "queued" ? "queued…" : "starting…";
    else label.textContent = `${finished}/${total} media`;
  }
  if (stop) {
    stop.hidden = JOB_FINISHED.has(job.status);
    stop.disabled = stopping;
  }
}

function resetBulkJob() {
  state.bulkJob = null;
  const box = $("#bulk-progress");
  if (box) {
    box.hidden = true;
    box.classList.remove("indeterminate");
  }
  $("#bulk-stop")?.setAttribute("hidden", "");
  for (const id of [
    "#bulk-all",
    "#bulk-missing",
    "#bulk-recaption",
    "#bulk-prepare-selected",
    "#bulk-prepare-missing",
    "#bulk-prepare-all",
  ]) {
    const button = $(id);
    if (button) button.disabled = false;
  }
  paintSelection();
}

const BULK_BUTTONS = [
  "#bulk-all",
  "#bulk-missing",
  "#bulk-recaption",
  "#bulk-prepare-selected",
  "#bulk-prepare-missing",
  "#bulk-prepare-all",
];

async function startBulkJob(path, payload, label, doneText) {
  if (state.bulkJob) return;
  for (const id of BULK_BUTTONS) {
    const button = $(id);
    if (button) button.disabled = true;
  }
  paintBulkJob({ status: "queued", total: 0, done: 0, failed: 0 });
  $("#bulk-progress-label").textContent = label;
  try {
    const job = await api(path, { method: "POST", body: JSON.stringify(payload) });
    state.bulkJob = job;
    paintBulkJob(job);
    const finished = await pollJob(job.id, {
      isAlive: () => true,
      onUpdate: (current) => paintBulkJob(current),
    });
    if (finished.status === "done") {
      toast(doneText(finished.result || {}), "ok");
      state.selected.clear();
    } else if (finished.status === "cancelled") {
      toast("bulk job stopped", "info");
    } else {
      toast(`error: ${finished.error || finished.status}`, "bad");
    }
  } catch (error) {
    toast(`error: ${error.message}`, "bad");
  } finally {
    resetBulkJob();
    await loadDashboard();
  }
}

function startBulkRecaption(scope, mediaIds = null, label = "re-captioning…") {
  const payload = { scope, force: true };
  if (mediaIds) payload.media_ids = mediaIds;
  return startBulkJob(
    "/api/media/recaption",
    payload,
    label,
    (result) => `${result.captions ?? 0} captions over ${result.scenes ?? 0} scenes`
  );
}

function startBulkPrepare(scope, { force = false, mediaIds = null, label = "detecting scenes…" } = {}) {
  const payload = { scope, force };
  if (mediaIds) payload.media_ids = mediaIds;
  return startBulkJob(
    "/api/media/prepare",
    payload,
    label,
    (result) => `${result.scenes ?? 0} scenes in ${result.media ?? 0} media`
  );
}

async function loadDashboard() {
  await Promise.all([loadStats(), loadMedia()]);
  if (!state.tags.length) loadMediaTagOptions();
}

/* ---------------------------------------------------------- media detail */
function seekVideoTo(video, seconds) {
  if (!video) return;
  const target = Math.max(0, Number(seconds) || 0);
  const wasPlaying = !video.paused;
  const apply = () => {
    try {
      video.currentTime = Math.min(target, video.duration || target);
    } catch (_) {
      /* metadata not ready yet */
    }
    if (wasPlaying) video.play().catch(() => {});
  };
  if (video.readyState >= 1) apply();
  else video.addEventListener("loadedmetadata", apply, { once: true });
}

function ensureVisible(node) {
  if (!node) return;
  const rect = node.getBoundingClientRect();
  if (rect.top < 0 || rect.bottom > window.innerHeight) {
    node.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

function buildSceneTimeline(detail, video) {
  const scenes = detail.scenes || [];
  const duration =
    Number(detail.duration) || (scenes.length ? Number(scenes[scenes.length - 1].end) : 0);
  if (!duration || !scenes.length) return null;

  const track = el("div", {
    class: "scene-track",
    title: "Click a scene to jump to its start",
  });
  const playhead = el("div", { class: "scene-playhead" });
  const segments = [];

  scenes.forEach((scene, index) => {
    const left = Math.max(0, Math.min(100, (scene.start / duration) * 100));
    const width = Math.max(0.5, Math.min(100 - left, ((scene.end - scene.start) / duration) * 100));
    const segment = el(
      "button",
      {
        type: "button",
        class: `scene-segment scene-color-${index % 6}`,
        style: `left:${left}%;width:${width}%`,
        title: `Scene ${index + 1} · ${fmtTime(scene.start)} → ${fmtTime(scene.end)}`,
      },
      el("span", { class: "scene-segment-label" }, String(index + 1))
    );
    segment.addEventListener("click", (event) => {
      event.stopPropagation();
      seekVideoTo(video, scene.start);
    });
    segments.push(segment);
    track.append(segment);
  });
  track.append(playhead);

  const legend = el(
    "div",
    { class: "scene-timeline-legend" },
    el("span", {}, "0:00"),
    el("span", {}, `${scenes.length} scene${scenes.length === 1 ? "" : "s"}`),
    el("span", {}, fmtTime(duration))
  );

  const timeline = el("div", { class: "scene-timeline" }, track, legend);

  const update = () => {
    const time = Number(video.currentTime) || 0;
    const ratio = duration ? Math.min(1, Math.max(0, time / duration)) : 0;
    playhead.style.left = `${ratio * 100}%`;
    scenes.forEach((scene, index) => {
      const active = time >= scene.start && time < scene.end;
      segments[index]?.classList.toggle("active", active);
    });
  };

  track.addEventListener("click", (event) => {
    if (event.target.closest(".scene-segment")) return;
    const rect = track.getBoundingClientRect();
    if (!rect.width) return;
    const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
    seekVideoTo(video, ratio * duration);
  });

  video.addEventListener("timeupdate", update);
  video.addEventListener("seeked", update);
  video.addEventListener("loadedmetadata", update);
  update();
  return timeline;
}

function renderSceneTags(box, scene) {
  box.replaceChildren(
    ...(scene.tags || []).map((tag) => el("span", { class: "tag" }, tag.tag.name))
  );
}

function outputCard(output, { onRerun = null } = {}) {
  const head = el("div", { class: "step" }, output.node_name || output.node_id);
  if (onRerun) {
    const rerun = el(
      "button",
      {
        class: "ghost tiny",
        title: `re-run just ${output.node_id} (its inputs are reused from the cache)`,
        onclick: () => onRerun(output.node_id),
      },
      "↻"
    );
    head.append(rerun);
  }
  if (output.finish_reason === "length") {
    head.append(
      el(
        "span",
        {
          class: "caption-warning",
          title: "the model hit its token/context limit — raise max_tokens or reduce max_frames",
        },
        "truncated"
      )
    );
  }
  if (output.kind === "tags") {
    const names = (() => {
      try {
        return JSON.parse(output.text);
      } catch {
        return [];
      }
    })();
    return el(
      "div",
      { class: "caption" },
      head,
      el("div", { class: "text" }, names.join(", ") || output.text)
    );
  }
  return el("div", { class: "caption" }, head, el("div", { class: "text" }, output.text));
}

function renderSceneCaptions(box, scene) {
  box.replaceChildren(...(scene.outputs || []).map(outputCard));
}

function sceneTimeLabel(scene) {
  return `${fmtTime(scene.start)} → ${fmtTime(scene.end)} (${fmtTime(scene.end - scene.start)})`;
}

function applySceneUpdate(article, updated) {
  article.querySelector(".scene-time").textContent = sceneTimeLabel(updated);
  renderSceneTags(article.querySelector(".scene-tags"), updated);
  renderSceneCaptions(article.querySelector(".scene-captions"), updated);
  const index = (state.detail?.scenes || []).findIndex((item) => item.id === updated.id);
  if (index >= 0) state.detail.scenes[index] = updated;
}

/* ------------------------------------------------------- scene captions */
// Captioning a scene is a background job (the HTTP call returns 202 with the
// job), so the card polls it and paints a progress bar until it settles.
const CAPTION_POLL_MS = 500;
const CAPTION_POLL_LIMIT_MS = 30 * 60 * 1000;
const JOB_FINISHED = new Set(["done", "failed", "cancelled"]);

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function sceneProgress(article) {
  const box = article.querySelector(".scene-progress");
  return {
    box,
    bar: box ? box.querySelector(".progress > span") : null,
    label: box ? box.querySelector(".scene-progress-label") : null,
  };
}

function paintSceneProgress(article, job) {
  const { box, bar, label } = sceneProgress(article);
  if (!box) return;
  const total = job.total || 0;
  const finished = Math.min(total, (job.done || 0) + (job.failed || 0));
  const stopping = job.cancel_requested && !JOB_FINISHED.has(job.status);
  const waiting = job.status === "queued" || total === 0;
  box.hidden = false;
  box.classList.toggle("indeterminate", waiting || stopping);
  if (bar) bar.style.width = total ? `${(finished / total) * 100}%` : "100%";
  if (label) {
    if (stopping) label.textContent = "stopping…";
    else if (waiting) label.textContent = job.status === "queued" ? "queued…" : "captioning…";
    else label.textContent = `step ${Math.max(1, finished)}/${total}`;
  }
}

async function pollJob(jobId, { isAlive, onUpdate }) {
  const started = Date.now();
  for (;;) {
    const job = await api(`/api/jobs/${jobId}`);
    if (!isAlive()) return null;
    onUpdate(job);
    if (JOB_FINISHED.has(job.status)) return job;
    if (Date.now() - started > CAPTION_POLL_LIMIT_MS) {
      throw new Error("caption job is still running — see the Jobs view");
    }
    await sleep(CAPTION_POLL_MS);
  }
}

/* ------------------------------------------------- media-wide recaption */
// "Re-run whole media" queues one job on the server that walks the scenes
// one at a time; the bar follows the job and the cards update from SSE events.
function paintMediaCaption(job) {
  const box = $("#media-caption-progress");
  const label = $("#media-caption-label");
  if (!box) return;
  const bar = box.querySelector(".progress > span");
  const total = job.total || 0;
  const finished = Math.min(total, (job.done || 0) + (job.failed || 0));
  const stopping = job.cancel_requested && !JOB_FINISHED.has(job.status);
  const waiting = job.status === "queued" || total === 0;
  box.hidden = false;
  box.classList.toggle("indeterminate", waiting || stopping);
  if (bar) bar.style.width = total ? `${(finished / total) * 100}%` : "100%";
  if (label) {
    if (stopping) label.textContent = "stopping…";
    else if (waiting) label.textContent = job.status === "queued" ? "queuing…" : "captioning…";
    else label.textContent = `${finished}/${total} nodes`;
  }
}

function resetMediaCaption() {
  const box = $("#media-caption-progress");
  const button = $("#media-recaption");
  const stop = $("#media-caption-stop");
  if (box) {
    box.hidden = true;
    box.classList.remove("indeterminate");
  }
  if (button) {
    button.disabled = false;
    button.textContent = "Re-run whole media";
  }
  if (stop) {
    stop.hidden = true;
    stop.disabled = false;
    stop.textContent = "Stop";
  }
}

async function cancelJob(jobId) {
  try {
    await api(`/api/jobs/${jobId}/cancel`, { method: "POST" });
  } catch (error) {
    toast(`error: ${error.message}`, "bad");
  }
}

function sceneArticle(sceneId) {
  return $(`.scene[data-scene-id="${sceneId}"]`);
}

async function refreshSceneCard(sceneId) {
  const article = sceneArticle(sceneId);
  if (!article) return;
  try {
    applySceneUpdate(article, await api(`/api/scenes/${sceneId}`));
  } catch (_) {
    /* the final refresh covers anything that failed here */
  }
}

//: Debounced: a media-level node finishing should repaint the header once, not
//: once per node.
function scheduleHeadRefresh() {
  clearTimeout(state.headTimer);
  state.headTimer = setTimeout(() => {
    if (state.detail) refreshSceneCards();
  }, 400);
}

//: Re-run a single media-level node (a title, a description). Its inputs come
//: from the cache, so only that node talks to the model.
function regenerateNode(nodeId) {
  if (!state.detail || state.captionWatch) return;
  startMediaCaption(state.detail.id, { nodeIds: [nodeId], label: `re-running ${nodeId}…` });
}

async function refreshSceneCards() {
  const mediaId = state.detail?.id;
  if (!mediaId) return;
  let detail;
  try {
    detail = await api(`/api/media/${mediaId}`);
  } catch (_) {
    return;
  }
  state.detail = detail;
  const head = $("#media-head");
  if (head) head.replaceWith(renderMediaHead(detail));
  const articles = $$("#media-detail .scene");
  if (articles.length !== detail.scenes.length) {
    // A job detected new scenes (or dropped some): the card list itself changed,
    // so rebuild the page instead of patching cards that do not exist yet.
    openMedia(detail.id);
    return;
  }
  for (const scene of detail.scenes) {
    const article = sceneArticle(scene.id);
    if (article) applySceneUpdate(article, scene);
  }
}

async function startMediaCaption(mediaId, { nodeIds = null, label = null } = {}) {
  if (state.captionWatch) return;
  const button = $("#media-recaption");
  button.disabled = true;
  button.textContent = label || "queuing…";
  paintMediaCaption({ status: "queued", total: 0, done: 0, failed: 0 });
  try {
    const job = await api(`/api/media/${mediaId}/caption`, {
      method: "POST",
      body: JSON.stringify({ force: true, node_ids: nodeIds }),
    });
    button.textContent = nodeIds ? "re-running…" : "captioning…";
    paintMediaCaption(job);
    const stop = $("#media-caption-stop");
    if (stop) {
      stop.hidden = false;
      stop.disabled = false;
      stop.textContent = "Stop";
    }
    state.captionWatch = { jobId: job.id, mediaId };
    const finished = await pollJob(job.id, {
      isAlive: () => true,
      onUpdate: (current) => paintMediaCaption(current),
    });
    await refreshSceneCards();
    if (finished.status === "done") {
      toast(nodeIds ? `${nodeIds.join(", ")} regenerated` : "every node re-ran", "ok");
    } else if (finished.status === "cancelled") {
      toast("caption job stopped", "info");
    } else {
      throw new Error(finished.error || `job ${finished.status}`);
    }
  } catch (error) {
    toast(`error: ${error.message}`, "bad");
  } finally {
    state.captionWatch = null;
    resetMediaCaption();
  }
}

async function startSceneCaption(article, scene) {
  if (article.dataset.captioning === "1") return;
  article.dataset.captioning = "1";
  const button = article.querySelector(".recaption");
  const stop = article.querySelector(".scene-stop");
  const { box, bar, label } = sceneProgress(article);
  button.disabled = true;
  button.textContent = "queuing…";
  if (box) box.hidden = false;
  if (bar) bar.style.width = "0%";
  if (label) label.textContent = "queued…";
  if (stop) {
    stop.disabled = false;
    stop.textContent = "Stop";
  }
  try {
    const job = await api(`/api/scenes/${scene.id}/caption`, {
      method: "POST",
      body: JSON.stringify({ force: true }),
    });
    article.dataset.captionJob = String(job.id);
    button.textContent = "working…";
    paintSceneProgress(article, job);
    const finished = await pollJob(job.id, {
      isAlive: () => article.isConnected,
      onUpdate: (current) => paintSceneProgress(article, current),
    });
    // Navigated away while it ran: the job finishes on its own.
    if (finished === null) return;
    if (finished.status === "done") {
      applySceneUpdate(article, await api(`/api/scenes/${scene.id}`));
      toast("scene re-captioned", "ok");
    } else if (finished.status === "cancelled") {
      // Steps that finished before the stop are still worth showing.
      applySceneUpdate(article, await api(`/api/scenes/${scene.id}`));
      toast("caption job stopped", "info");
    } else {
      // A failed job may still have produced outputs: show what landed.
      applySceneUpdate(article, await api(`/api/scenes/${scene.id}`));
      throw new Error(finished.error || `job ${finished.status}`);
    }
  } catch (error) {
    if (article.isConnected) toast(`error: ${error.message}`, "bad");
  } finally {
    delete article.dataset.captioning;
    delete article.dataset.captionJob;
    button.disabled = false;
    button.textContent = "Re-caption";
    if (stop) {
      stop.disabled = false;
      stop.textContent = "Stop";
    }
    if (box) {
      box.hidden = true;
      box.classList.remove("indeterminate");
    }
  }
}

// Title, status and the per-media results. Rebuilt in place after a job, so the
// page does not need a reload and the video keeps playing.
function renderMediaHead(detail) {
  // The projected title is the useful name; the file name stays as a subtitle.
  $("#media-title").textContent = detail.title || detail.path.split("/").pop();
  const parts = [
    el(
      "div",
      { class: "row" },
      el("span", { class: `badge ${detail.status}` }, detail.status),
      el("span", { class: "meta" }, `${detail.kind} · ${detail.width || "?"}×${detail.height || "?"}`),
      detail.duration ? el("span", { class: "meta" }, fmtTime(detail.duration)) : null,
      el(
        "a",
        { class: "button", href: `/api/media/${detail.id}/file`, target: "_blank" },
        "Open file"
      )
    ),
    el("div", { class: "media-path hint" }, detail.path),
  ];
  const outputs = (detail.outputs || []).filter((output) => output.kind !== "value");
  if (outputs.length) {
    parts.push(
      el(
        "div",
        { class: "media-outputs" },
        el("h4", {}, "Per-media results"),
        ...outputs.map((output) => outputCard(output, { onRerun: regenerateNode }))
      )
    );
  }
  return el("div", { class: "media-head", id: "media-head" }, ...parts);
}

async function openMedia(id) {
  showView("media");
  if (!state.captionWatch) resetMediaCaption();
  $("#media-detail").replaceChildren(el("div", { class: "output" }, "loading…"));
  let detail;
  try {
    detail = await api(`/api/media/${id}`);
  } catch (error) {
    $("#media-detail").replaceChildren(el("div", { class: "output" }, `error: ${error.message}`));
    return;
  }
  state.detail = detail;
  const container = $("#media-detail");
  const children = [renderMediaHead(detail)];
  let videoEl = null;
  if (detail.kind === "video") {
    videoEl = el("video", {
      class: "detail-video",
      src: `/api/media/${detail.id}/file`,
      controls: true,
      preload: "metadata",
    });
    children.push(videoEl);
    const timeline = buildSceneTimeline(detail, videoEl);
    if (timeline) children.push(timeline);
  }
  if (!detail.scenes.length) {
    children.push(el("div", { class: "output" }, "No scenes yet — press 'Re-detect scenes'."));
  }
  for (const scene of detail.scenes) {
    const tpl = $("#tpl-scene").content.cloneNode(true);
    const article = tpl.querySelector(".scene");
    article.dataset.sceneId = String(scene.id);
    article.querySelector(".scene-title").textContent = `Scene ${scene.idx + 1}`;
    article.querySelector(".scene-time").textContent = sceneTimeLabel(scene);
    const img = article.querySelector(".scene-thumb");
    img.src = `/api/scenes/${scene.id}/keyframe`;
    img.onerror = () => { img.style.opacity = "0.15"; };
    renderSceneTags(article.querySelector(".scene-tags"), scene);
    renderSceneCaptions(article.querySelector(".scene-captions"), scene);
    article.querySelector(".recaption").addEventListener("click", () => {
      // Update just this card when the job finishes: no full reload, no stale
      // fetch, and the video keeps its playback position.
      startSceneCaption(article, scene);
    });
    article.querySelector(".scene-stop").addEventListener("click", async (event) => {
      const stop = event.currentTarget;
      const jobId = Number(article.dataset.captionJob || 0);
      if (!jobId) return;
      stop.disabled = true;
      stop.textContent = "Stopping…";
      await cancelJob(jobId);
    });
    if (videoEl) {
      article.classList.add("clickable");
      article.addEventListener("click", (event) => {
        if (event.target.closest("button, a, input, textarea, select, summary, details")) return;
        const selection = window.getSelection();
        if (selection && selection.toString()) return;
        seekVideoTo(videoEl, scene.start);
        ensureVisible(videoEl);
      });
    }
    children.push(article);
  }
  container.replaceChildren(...children);
}

/* ------------------------------------------------------------- pipeline */
// Nodes are drawn on a litegraph canvas; every editable field lives in the DOM
// side panel. The graph JSON is the source of truth, the canvas is a view.

const NODE_GROUP_COLORS = {
  source: { color: "#3b6f5c", bgcolor: "#22453a" },
  llm: { color: "#5b4f86", bgcolor: "#322c4d" },
  detect: { color: "#3f7f8f", bgcolor: "#22454d" },
  aggregate: { color: "#8a6a2f", bgcolor: "#4a3a1c" },
  sink: { color: "#8a4457", bgcolor: "#4a2431" },
};

function emptyToNull(value) {
  const trimmed = String(value ?? "").trim();
  return trimmed === "" ? null : trimmed;
}

function nullableNumber(value) {
  const trimmed = String(value ?? "").trim();
  if (trimmed === "") return null;
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : null;
}

function numberOr(value, fallback) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function labelled(text, input, { wide = false } = {}) {
  return el("label", { class: wide ? "wide" : "" }, text, input);
}

function checkbox(label, className, checked, onChange) {
  const input = el("input", { type: "checkbox", class: className, checked });
  if (onChange) input.addEventListener("change", () => onChange(input));
  return el("label", { class: "check" }, input, label);
}

function nodeSpec(type) {
  return state.nodeSpecs ? state.nodeSpecs[type] : null;
}

function specDefaults(spec) {
  const fields = {};
  for (const widget of spec.widgets || []) {
    fields[widget.name] = widget.default === undefined ? null : structuredClone(widget.default);
  }
  return fields;
}

function uniqueNodeId(base, nodes) {
  const used = new Set(nodes.map((node) => node.id));
  if (!used.has(base)) return base;
  for (let index = 2; ; index += 1) {
    const candidate = `${base}_${index}`;
    if (!used.has(candidate)) return candidate;
  }
}

const LLM_TYPES = new Set(["prompt", "image", "video", "tags"]);

function previewFor(draft) {
  if (!draft) return "";
  if (draft.type === "literal") return draft.text || "";
  if (draft.type === "template") return draft.template || "";
  if (draft.type === "combine") return draft.label || "";
  if (draft.type === "nudenet") {
    const count = Array.isArray(draft.labels) ? draft.labels.length : 0;
    return `${count} labels, min ${draft.min_confidence ?? 0}`;
  }
  if (draft.type === "store_tags") return "writes scene tags";
  if (draft.type === "store_field") return `→ media.${draft.field || "title"}`;
  return "";
}

function truncate(text, limit = 260) {
  const value = String(text || "");
  return value.length > limit ? `${value.slice(0, limit - 1)}…` : value;
}

//: Wrap a preview into the few lines a node can show without a DOM editor.
function wrapPreview(text, width = 33, maxLines = 5) {
  const lines = [];
  for (const paragraph of truncate(text, width * maxLines).split("\n")) {
    let rest = paragraph;
    while (rest.length && lines.length < maxLines) {
      lines.push(rest.slice(0, width));
      rest = rest.slice(width);
    }
    if (lines.length >= maxLines) break;
  }
  const flat = lines.slice(0, maxLines);
  if (flat.length === maxLines && String(text).length > width * (maxLines - 1)) {
    flat[maxLines - 1] = `${flat[maxLines - 1].slice(0, width - 1)}…`;
  }
  return flat.join("\n");
}

function draftNode(nodeId) {
  return (state.pipelineDraft?.nodes || []).find((node) => node.id === nodeId) || null;
}

function paintDirty() {
  const save = $("#pipeline-save");
  if (!save) return;
  save.textContent = state.graphDirty ? "Save •" : "Save";
  save.classList.toggle("dirty", Boolean(state.graphDirty));
}

/* -- litegraph <> graph JSON ------------------------------------------- */
//: litegraph packs ports at 20px from the top of the node, so the preview text
//: has to start below them to stay readable.
function previewTop(slots) {
  return 24 + Math.max(1, slots) * 20;
}

function registerNodeClasses() {
  if (state.nodeClasses || typeof LiteGraph === "undefined") return;
  state.nodeClasses = {};
  for (const spec of state.nodeTypeList) {
    const group = NODE_GROUP_COLORS[spec.group] || NODE_GROUP_COLORS.llm;
    function OzNode() {
      this.flags = {};
      this.properties = {};
      for (const port of spec.inputs || []) {
        this.addInput(port.name, port.type);
      }
      for (const port of spec.outputs || []) {
        this.addOutput(port.name, port.type);
      }
      const slots = Math.max((spec.inputs || []).length, (spec.outputs || []).length);
      this.size = [230, previewTop(slots) + 60];
      this.color = group.color;
      this.bgcolor = group.bgcolor;
      this.previewText = "";
      this.ozEnabled = true;
      //: "caption" / "tags" nodes persist their result; "value" ones do not.
      this.ozStored = spec.output_kind && spec.output_kind !== "value";
    }
    OzNode.title = spec.label;
    OzNode.prototype.onConnectionsChange = function onConnectionsChange() {
      if (state.graphLoading) return;
      scheduleGraphSync();
    };
    OzNode.prototype.onDrawForeground = function drawNodeBody(ctx) {
      if (this.flags?.collapsed || !this.previewText) return;
      const top = previewTop(Math.max((this.inputs || []).length, (this.outputs || []).length));
      ctx.save();
      // Keep the preview inside the node body: litegraph does not clip for us.
      ctx.beginPath();
      ctx.rect(4, top - 11, this.size[0] - 8, this.size[1] - top + 8);
      ctx.clip();
      ctx.font = "11px monospace";
      ctx.fillStyle = this.ozEnabled === false ? "rgba(255,255,255,0.35)" : "rgba(255,255,255,0.72)";
      let y = top;
      for (const line of String(this.previewText).split("\n")) {
        ctx.fillText(line, 10, y);
        y += 12;
      }
      ctx.restore();
    };
    OzNode.prototype.onDrawForeground = function drawNode(ctx) {
      if (this.flags?.collapsed) return;
      const slots = Math.max((this.inputs || []).length, (this.outputs || []).length);
      const top = previewTop(slots);
      if (this.previewText) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(4, top - 11, this.size[0] - 8, this.size[1] - top + 8);
        ctx.clip();
        ctx.font = "11px monospace";
        ctx.fillStyle = this.ozEnabled === false ? "rgba(255,255,255,0.35)" : "rgba(255,255,255,0.72)";
        let y = top;
        for (const line of String(this.previewText).split("\n")) {
          ctx.fillText(line, 10, y);
          y += 12;
        }
        ctx.restore();
      }
      if (this.ozStored) {
        // Captions need no sink node: say so right on the node.
        ctx.save();
        ctx.font = "600 10px system-ui, sans-serif";
        ctx.fillStyle = "rgba(126, 230, 178, 0.95)";
        ctx.fillText(`⤓ saved per ${this.ozLevel || "node"}`, 10, this.size[1] - 5);
        ctx.restore();
      }
    };
    LiteGraph.registerNodeType(`oznach/${spec.type}`, OzNode);
    state.nodeClasses[spec.type] = OzNode;
  }
}

function buildGraph() {
  state.graphLoading = true;
  const graph = new LGraph();
  const byId = new Map();
  for (const draft of state.pipelineDraft.nodes) {
    const Ctor = state.nodeClasses[draft.type];
    if (!Ctor) continue;
    const node = new Ctor();
    node.ozId = draft.id;
    node.title = draft.name || nodeSpec(draft.type).label;
    node.ozEnabled = draft.enabled !== false;
    node.pos = Array.isArray(draft.pos) && draft.pos.length === 2 ? [...draft.pos] : [0, 0];
    graph.add(node);
    byId.set(draft.id, node);
  }
  for (const edge of state.pipelineDraft.edges) {
    const from = byId.get(edge.from);
    const to = byId.get(edge.to);
    if (!from || !to) continue;
    const fromSlot = (from.outputs || []).findIndex((port) => port.name === (edge.from_port || "text"));
    const toSlot = (to.inputs || []).findIndex((port) => port.name === edge.to_port);
    if (fromSlot < 0 || toSlot < 0) continue;
    from.connect(fromSlot, to, toSlot);
  }
  graph.onNodeRemoved = onCanvasNodeRemoved;
  state.graphLoading = false;
  return { graph, byId };
}

function refreshPreviews() {
  if (!state.lgById) return;
  const byId = new Map(state.pipelineDraft.nodes.map((node) => [node.id, node]));
  for (const draft of state.pipelineDraft.nodes) {
    const spec = nodeSpec(draft.type);
    if (!spec) continue;
    // A model call has no text of its own: show the prompt it is wired to, so
    // the graph reads like the prompt list it replaced.
    const upstream = state.pipelineDraft.edges.find(
      (candidate) =>
        candidate.to === draft.id &&
        previewFor(byId.get(candidate.from)) &&
        !LLM_TYPES.has(byId.get(candidate.from)?.type)
    );
    let text = previewFor(draft);
    if (!text) {
      text = upstream
        ? previewFor(byId.get(upstream.from))
        : LLM_TYPES.has(draft.type)
          ? "(connect a prompt)"
          : "";
    }
    const lgNode = state.lgById.get(draft.id);
    if (!lgNode) continue;
    lgNode.previewText = text ? wrapPreview(text) : "";
    const slots = Math.max((spec.inputs || []).length, (spec.outputs || []).length);
    const lines = lgNode.previewText ? lgNode.previewText.split("\n").length : 0;
    lgNode.size[1] = Math.max(
      62,
      previewTop(slots) + lines * 12 + (spec.output_kind !== "value" ? 16 : 6)
    );
    lgNode.title = draft.name || spec.label;
    lgNode.ozEnabled = draft.enabled !== false;
    lgNode.ozLevel = state.nodeLevels?.get(draft.id) || "";
    if (draft.enabled === false) {
      lgNode.title_color = "#8a8f9c";
    } else {
      delete lgNode.title_color;
    }
    if (state.lgCanvas) state.lgCanvas.setDirty(true);
  }
}

function fitGraphView(scaleLimit = 0.62) {
  const nodes = state.lgGraph?._nodes || [];
  const canvas = $("#graph");
  if (!nodes.length || !canvas) return;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const node of nodes) {
    minX = Math.min(minX, node.pos[0]);
    minY = Math.min(minY, node.pos[1] - 30);
    maxX = Math.max(maxX, node.pos[0] + node.size[0]);
    maxY = Math.max(maxY, node.pos[1] + node.size[1]);
  }
  const pad = 30;
  const fit = Math.min(
    1,
    (canvas.width - pad * 2) / Math.max(1, maxX - minX),
    (canvas.height - pad * 2) / Math.max(1, maxY - minY)
  );
  // Zooming below this makes the previews and the "saved" footer unreadable;
  // panning beats illegible.
  const scale = Math.max(scaleLimit, fit);
  const ds = state.lgCanvas.ds;
  ds.scale = scale;
  // Centre on the content when it does not fit at the readable scale.
  ds.offset[0] = (canvas.width / scale - (maxX - minX)) / 2 - minX;
  ds.offset[1] = (canvas.height / scale - (maxY - minY)) / 2 - minY;
  state.lgCanvas.setDirty(true, true);
}

function renderGraph() {
  if (typeof LiteGraph === "undefined") {
    $("#pipeline-output").textContent =
      "litegraph failed to load; use the raw JSON editor below to edit the graph";
    return;
  }
  registerNodeClasses();
  const { graph, byId } = buildGraph();
  const canvasEl = $("#graph");
  if (!state.lgCanvas) {
    state.lgCanvas = new LGraphCanvas(canvasEl, graph);
    state.lgCanvas.clear_background_color = true;
    state.lgCanvas.background_image = "";
    state.lgCanvas.links_render_mode = LiteGraph.SPLINE_LINK;
    state.lgCanvas.show_info = false;
    state.lgCanvas.render_canvas_border = false;
    state.lgCanvas.round_radius = 6;
    state.lgCanvas.onNodeSelected = (node) => {
      state.selectedNodeId = node.ozId;
      renderSidePanel(node.ozId);
    };
    state.lgCanvas.onNodeDeselected = () => {
      state.selectedNodeId = null;
      renderSidePanel(null);
    };
    state.lgCanvas.onNodeMoved = () => afterGraphEdit(true);
    canvasEl.addEventListener("mouseup", () => afterGraphEdit(true));
    window.addEventListener("mouseup", () => {
      if (state.lgCanvas) scheduleGraphSync();
    });
    // litegraph listens for keydown on the canvas itself, so it has to be
    // focusable for Delete to remove the selected node.
    canvasEl.addEventListener("pointerdown", () => canvasEl.focus());
    window.addEventListener("resize", () => {
      if (!state.lgCanvas) return;
      state.lgCanvas.resize();
      state.lgCanvas.setDirty(true);
    });
  } else {
    state.lgCanvas.setGraph(graph);
  }
  state.lgGraph = graph;
  state.lgById = byId;
  refreshPreviews();
  const fitCanvas = () => {
    if (!state.lgCanvas) return;
    state.lgCanvas.resize();
    state.lgCanvas.setDirty(true, true);
  };
  requestAnimationFrame(fitCanvas);
  setTimeout(() => {
    fitCanvas();
    if (state.pendingFit) {
      fitGraphView();
      state.pendingFit = false;
    }
  }, 60);
}

function onCanvasNodeRemoved(node) {
  if (!node || !node.ozId) return;
  state.pipelineDraft.nodes = state.pipelineDraft.nodes.filter((draft) => draft.id !== node.ozId);
  syncEdges();
  state.graphDirty = true;
  paintDirty();
  if (state.selectedNodeId === node.ozId) renderSidePanel(null);
}

function syncPositions() {
  for (const draft of state.pipelineDraft.nodes) {
    const lgNode = state.lgById?.get(draft.id);
    if (lgNode) draft.pos = [Math.round(lgNode.pos[0]), Math.round(lgNode.pos[1])];
  }
}

function syncEdges() {
  // Read the graph from the *input slots*: litegraph stores links as LLink
  // objects (`{origin_id, origin_slot, ...}`) whose shape is not the serialized
  // array, so iterating `graph.links` directly is a trap.
  const edges = [];
  const seen = new Set();
  for (const lgNode of state.lgGraph?._nodes || []) {
    if (!lgNode.ozId) continue;
    for (const [slot, input] of (lgNode.inputs || []).entries()) {
      if (input.link == null) continue;
      const link = state.lgGraph.links[input.link];
      if (!link) continue;
      const originId = link.origin_id ?? link[1];
      const originSlot = link.origin_slot ?? link[2];
      const source = state.lgGraph.getNodeById(originId);
      if (!source || !source.ozId) continue;
      const key = `${source.ozId}.${originSlot}->${lgNode.ozId}.${slot}`;
      if (seen.has(key)) continue;
      seen.add(key);
      edges.push({
        from: source.ozId,
        from_port: source.outputs?.[originSlot]?.name || "text",
        to: lgNode.ozId,
        to_port: input.name || "prompt",
      });
    }
  }
  state.pipelineDraft.edges = edges;
}

function scheduleGraphSync() {
  clearTimeout(state.syncTimer);
  state.syncTimer = setTimeout(() => afterGraphEdit(false), 0);
}

function graphSignature() {
  const nodes = (state.pipelineDraft?.nodes || []).map((node) => [
    node.id,
    node.pos ? [Math.round(node.pos[0]), Math.round(node.pos[1])] : null,
  ]);
  const edges = (state.pipelineDraft?.edges || [])
    .map((edge) => [edge.from, edge.from_port, edge.to, edge.to_port])
    .sort();
  return JSON.stringify([nodes, edges]);
}

function afterGraphEdit(movedOnly) {
  if (!state.lgGraph) return;
  const before = graphSignature();
  syncPositions();
  if (!movedOnly) syncEdges();
  refreshPreviews();
  // Selecting a node also emits mouseup; only a real change is worth a save.
  if (graphSignature() !== before) {
    state.graphDirty = true;
    paintDirty();
  }
}

/* -- side panel --------------------------------------------------------- */
function widgetInput(widget, value, onInput) {
  const common = { class: "w-input" };
  if (widget.kind === "toggle") {
    const input = el("input", { type: "checkbox", checked: Boolean(value) });
    input.addEventListener("change", () => onInput(input.checked));
    return input;
  }
  if (widget.kind === "combo") {
    const select = el("select", common);
    for (const option of widget.options || []) {
      select.append(el("option", { value: option, selected: option === value }, option));
    }
    select.addEventListener("change", () => onInput(select.value));
    return select;
  }
  if (widget.kind === "multi") {
    // A node field that is a list (NudeNet's labels): one checkbox per option.
    const box = el("div", { class: "multi" });
    const chosen = new Set(Array.isArray(value) ? value : []);
    for (const option of widget.options || []) {
      const input = el("input", { type: "checkbox", checked: chosen.has(option) });
      input.addEventListener("change", () => {
        if (input.checked) chosen.add(option);
        else chosen.delete(option);
        // Keep the option order, not the click order.
        onInput((widget.options || []).filter((name) => chosen.has(name)));
      });
      box.append(el("label", { class: "check" }, input, option.toLowerCase()));
    }
    return box;
  }
  if (widget.kind === "textarea" || widget.kind === "json") {
    const text = widget.kind === "json" && value !== null && value !== undefined
      ? JSON.stringify(value, null, 2)
      : value ?? "";
    const area = el("textarea", { ...common, rows: widget.kind === "json" ? 5 : 3, spellcheck: "false" });
    area.value = text;
    area.addEventListener("change", () => {
      if (widget.kind === "json") {
        const raw = area.value.trim();
        if (raw === "") {
          onInput(null);
          area.classList.remove("bad-input");
          return;
        }
        try {
          onInput(JSON.parse(raw));
          area.classList.remove("bad-input");
        } catch (error) {
          area.classList.add("bad-input");
          $("#pipeline-output").textContent = `${widget.name}: invalid JSON (${error.message})`;
        }
        return;
      }
      onInput(area.value);
    });
    return area;
  }
  const numeric = widget.kind === "number";
  const input = el("input", {
    ...common,
    type: numeric ? "number" : "text",
    value: value === null || value === undefined ? "" : String(value),
    step: numeric ? String(widget.step ?? "any") : undefined,
    min: numeric ? widget.minimum ?? undefined : undefined,
    max: numeric ? widget.maximum ?? undefined : undefined,
    spellcheck: "false",
  });
  input.addEventListener("change", () => {
    if (!numeric) {
      onInput(input.value === "" ? null : input.value);
      return;
    }
    const raw = input.value.trim();
    onInput(raw === "" ? null : Number(raw));
  });
  return input;
}

function setNodeField(draft, name, value) {
  if (value === null && draft[name] === undefined) return;
  draft[name] = value;
  if (name === "type") return;
  const lgNode = state.lgById?.get(draft.id);
  if (lgNode && name === "enabled") lgNode.ozEnabled = value !== false;
  if (lgNode && name === "name") lgNode.title = value || nodeSpec(draft.type).label;
  refreshPreviews();
  state.graphDirty = true;
  paintDirty();
}

const GROUP_LABELS = {
  source: "source",
  llm: "model call",
  detect: "local model",
  aggregate: "aggregate",
  sink: "database write",
};

const LEVEL_LABELS = {
  run: "once per run",
  media: "once per media item",
  scene: "once per scene",
};

function portSummary(spec, draft) {
  const edges = state.pipelineDraft.edges.filter((edge) => edge.to === draft.id);
  const inputs = (spec.inputs || []).map((port) => {
    const edge = edges.find((candidate) => candidate.to_port === port.name);
    return el(
      "div",
      { class: "port-line" },
      el("span", { class: `port-dot ${edge ? "on" : ""}` }),
      `${port.name}: ${port.type}${port.level ? ` (per ${port.level})` : ""}`,
      edge ? el("span", { class: "hint" }, ` ← ${edge.from}`) : port.optional
        ? el("span", { class: "hint" }, " optional")
        : el("span", { class: "hint bad" }, " required, not connected")
    );
  });
  if (!inputs.length) inputs.push(el("div", { class: "hint" }, "no inputs"));
  const outputs = (spec.outputs || []).map((port) =>
    el("div", { class: "port-line" }, el("span", { class: "port-dot on" }), `${port.name}: ${port.type}`)
  );
  return el(
    "div",
    { class: "ports" },
    el("div", { class: "ports-title" }, "inputs"),
    ...inputs,
    outputs.length ? el("div", { class: "ports-title" }, "outputs") : null,
    ...outputs
  );
}

function renderSidePanel(nodeId) {
  const side = $("#graph-side");
  if (!side) return;
  const draft = nodeId ? draftNode(nodeId) : null;
  if (!draft) {
    const nodes = state.pipelineDraft?.nodes || [];
    side.replaceChildren(
      el("p", { class: "hint" }, "Select a node to edit it. Drag from an output dot to an input dot to connect; press Delete to remove a selected node."),
      el("p", { class: "hint" }, `${nodes.length} nodes, ${(state.pipelineDraft?.edges || []).length} connections`),
      el(
        "div",
        { class: "side-legend" },
        ...Object.entries(NODE_GROUP_COLORS).map(([group, colors]) =>
          el("span", { class: "legend-item" }, el("span", { class: "legend-swatch", style: `background:${colors.color}` }), group)
        )
      )
    );
    return;
  }
  const spec = nodeSpec(draft.type);
  const level = state.nodeLevels?.get(draft.id);
  const group = NODE_GROUP_COLORS[spec.group] || NODE_GROUP_COLORS.llm;
  const parts = [
    el(
      "div",
      { class: "side-head" },
      el("strong", {}, spec.label),
      el(
        "span",
        { class: "type-chip", style: `background:${group.color}`, title: "node type" },
        draft.type
      )
    ),
    el(
      "div",
      { class: "side-meta" },
      // The type chip already shows the type; only the id is worth repeating
      // when it differs from it.
      ...(draft.id === spec.type
        ? []
        : [el("code", { class: "node-id" }, draft.id), el("span", { class: "meta-dot" }, "·")]),
      el("span", {}, GROUP_LABELS[spec.group] || spec.group),
      el("span", { class: "meta-dot" }, "·"),
      el(
        "span",
        {
          class: "meta-level",
          title:
            "Derived from the wiring, not a setting: feed the node scene-level " +
            "text and it runs per scene; feed it a combine block and it runs once " +
            "per media item.",
        },
        LEVEL_LABELS[level] || level || "not connected"
      )
    ),
    labelled("Name", (() => {
      const input = el("input", { type: "text", class: "w-input", value: draft.name || "", placeholder: spec.label });
      input.addEventListener("change", () => {
        setNodeField(draft, "name", input.value);
        renderSidePanel(draft.id);
      });
      return input;
    })()),
    checkbox("enabled", "w-enabled", draft.enabled !== false, (input) => {
      setNodeField(draft, "enabled", input.checked);
    }),
    portSummary(spec, draft),
  ];
  if (spec.description) parts.push(el("p", { class: "hint" }, spec.description));
  if (spec.sink) {
    parts.push(
      el(
        "p",
        { class: "hint stored-hint" },
        draft.type === "store_field"
          ? `Writes into media.${draft.field || "title"} so lists, search and the export see it.`
          : "Writes the tags into the scene_tags table so they can be filtered and joined."
      )
    );
  } else if (spec.output_kind && spec.output_kind !== "value") {
    parts.push(
      el(
        "p",
        { class: "hint stored-hint" },
        `Result is saved: one ${spec.output_kind} row per ${level || "subject"}, and reused ` +
          "from the cache until something upstream changes."
      )
    );
  } else {
    parts.push(
      el("p", { class: "hint" }, "Result is transient: it only feeds downstream nodes.")
    );
  }
  for (const widget of spec.widgets || []) {
    const input = widgetInput(widget, draft[widget.name], (value) =>
      setNodeField(draft, widget.name, value)
    );
    // A checkbox grid cannot live inside the <label> `labelled` builds: nested
    // labels make one click toggle the box twice.
    parts.push(
      widget.kind === "multi"
        ? el(
            "div",
            { class: "field-multi" },
            el("span", { class: "field-label" }, widget.label || widget.name),
            input
          )
        : labelled(widget.label || widget.name, input, {
            wide: widget.kind === "textarea" || widget.kind === "json",
          })
    );
    if (widget.help) parts.push(el("p", { class: "hint widget-help" }, widget.help));
  }
  const remove = el("button", { class: "danger", type: "button" }, "Delete node");
  remove.addEventListener("click", () => {
    state.pipelineDraft.nodes = state.pipelineDraft.nodes.filter((node) => node.id !== draft.id);
    renderGraph();
    renderSidePanel(null);
    state.graphDirty = true;
    paintDirty();
  });
  const duplicate = el("button", { type: "button" }, "Duplicate");
  duplicate.addEventListener("click", () => {
    const copy = structuredClone(draft);
    copy.id = uniqueNodeId(draft.id, state.pipelineDraft.nodes);
    copy.pos = [draft.pos?.[0] ? draft.pos[0] + 40 : 40, draft.pos?.[1] ? draft.pos[1] + 40 : 40];
    state.pipelineDraft.nodes.push(copy);
    renderGraph();
    renderSidePanel(copy.id);
    state.graphDirty = true;
    paintDirty();
  });
  parts.push(el("div", { class: "row" }, duplicate, remove));
  side.replaceChildren(...parts);
}

/* -- palette ------------------------------------------------------------ */
function viewCenter() {
  const canvas = $("#graph");
  const ds = state.lgCanvas?.ds;
  if (!canvas || !ds) return [200, 200];
  return [
    canvas.width / 2 / ds.scale - ds.offset[0],
    canvas.height / 2 / ds.scale - ds.offset[1],
  ];
}

function addGraphNode() {
  readPipelineSettings();
  const type = $("#node-palette").value || state.nodeTypeList[0].type;
  const spec = nodeSpec(type);
  const [centerX, centerY] = viewCenter();
  const draft = {
    id: uniqueNodeId(type, state.pipelineDraft.nodes),
    type,
    name: "",
    enabled: true,
    pos: [Math.round(centerX - 115), Math.round(centerY - 40)],
    ...specDefaults(spec),
  };
  state.pipelineDraft.nodes.push(draft);
  state.selectedNodeId = draft.id;
  renderGraph();
  renderSidePanel(draft.id);
  state.graphDirty = true;
  paintDirty();
}

/* -- pipeline settings -------------------------------------------------- */
function fillPipelineSettings(pipeline) {
  $("#pl-name").value = pipeline.name ?? "default";
  $("#pl-version").value = pipeline.version ?? 1;
  $("#pl-notes").value = pipeline.notes ?? "";
  $("#pl-system").value = pipeline.system_prompt ?? "";
  $("#pl-prefix").value = pipeline.reply_prefix ?? "";
  const detection = pipeline.scene_detection ?? {};
  $("#sd-enabled").checked = detection.enabled !== false;
  $("#sd-threshold").value = detection.threshold ?? 0.1;
  $("#sd-min").value = detection.min_scene_seconds ?? 1;
  $("#sd-max").value = detection.max_scene_seconds ?? "";
  $("#sd-skip-start").value = detection.skip_start_seconds ?? 0;
  $("#sd-skip-end").value = detection.skip_end_seconds ?? 0;
  $("#sd-adaptive").checked = detection.adaptive !== false;
  $("#sd-target").value = detection.target_scene_seconds ?? "";
  $("#sd-density").value = String(detection.adaptive_density ?? 1);
  $("#pl-image-model").value = pipeline.default_image_model ?? "";
  $("#pl-video-model").value = pipeline.default_video_model ?? "";
  $("#pl-text-model").value = pipeline.default_text_model ?? "";
}

function readPipelineSettings() {
  const draft = state.pipelineDraft;
  if (!draft) return;
  draft.name = $("#pl-name").value.trim() || "default";
  draft.version = Math.max(1, numberOr($("#pl-version").value, 1));
  draft.notes = $("#pl-notes").value;
  draft.system_prompt = emptyToNull($("#pl-system").value);
  draft.reply_prefix = emptyToNull($("#pl-prefix").value);
  draft.scene_detection = {
    enabled: $("#sd-enabled").checked,
    threshold: Math.min(1, Math.max(0.01, numberOr($("#sd-threshold").value, 0.1))),
    min_scene_seconds: Math.max(0, numberOr($("#sd-min").value, 0)),
    max_scene_seconds: nullableNumber($("#sd-max").value),
    skip_start_seconds: Math.max(0, numberOr($("#sd-skip-start").value, 0)),
    skip_end_seconds: Math.max(0, numberOr($("#sd-skip-end").value, 0)),
    adaptive: $("#sd-adaptive").checked,
    target_scene_seconds: nullableNumber($("#sd-target").value),
    adaptive_density: numberOr($("#sd-density").value, 1),
  };
  draft.default_image_model = emptyToNull($("#pl-image-model").value);
  draft.default_video_model = emptyToNull($("#pl-video-model").value);
  draft.default_text_model = emptyToNull($("#pl-text-model").value);
}

/* -- load / save -------------------------------------------------------- */
function renderPipelineEditor(pipeline) {
  state.pipelineDraft = structuredClone(pipeline);
  state.pendingFit = true;
  fillPipelineSettings(pipeline);
  renderGraph();
  renderSidePanel(state.selectedNodeId);
  state.graphDirty = false;
  paintDirty();
}

async function loadNodeTypes() {
  if (state.nodeTypeList) return;
  const payload = await api("/api/pipeline/node-types");
  state.nodeTypeList = payload.node_types;
  state.nodeSpecs = Object.fromEntries(payload.node_types.map((spec) => [spec.type, spec]));
  const palette = $("#node-palette");
  // The palette is driven by the API, not by a list of groups here: a new
  // group ("detect") must show up without touching this file. Unknown groups
  // keep their API order at the end.
  const known = ["source", "llm", "detect", "aggregate", "sink"];
  const present = [...new Set(payload.node_types.map((spec) => spec.group))];
  const groups = [
    ...known.filter((group) => present.includes(group)),
    ...present.filter((group) => !known.includes(group)),
  ];
  palette.replaceChildren(
    ...groups.map((group) =>
      el(
        "optgroup",
        { label: GROUP_LABELS[group] || group },
        ...payload.node_types
          .filter((spec) => spec.group === group)
          .map((spec) => el("option", { value: spec.type }, spec.label))
      )
    )
  );
}

async function loadNodeLevels() {
  try {
    const levels = await api("/api/pipeline/levels");
    state.nodeLevels = new Map(Object.entries(levels));
  } catch {
    state.nodeLevels = new Map();
  }
}

async function loadPipeline() {
  try {
    await loadNodeTypes();
    const [pipeline] = await Promise.all([api("/api/pipeline"), loadNodeLevels()]);
    state.pipeline = pipeline;
    renderPipelineEditor(pipeline);
    $("#pipeline-output").textContent = "";
    loadModelOptions({ force: true });
  } catch (error) {
    $("#pipeline-output").textContent = `error: ${error.message}`;
  }
}

function toggleRawPipeline() {
  const raw = $("#pipeline-raw-toggle").checked;
  if (raw) {
    readPipelineSettings();
    syncPositions();
    syncEdges();
    $("#pipeline-json").value = JSON.stringify(state.pipelineDraft, null, 2);
  }
  $("#pipeline-graph-wrap").hidden = raw;
  $("#pipeline-raw").hidden = !raw;
}

function applyRawPipeline() {
  try {
    const parsed = JSON.parse($("#pipeline-json").value);
    if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("pipeline must be a JSON object");
    }
    state.pipeline = parsed;
    renderPipelineEditor(parsed);
    $("#pipeline-raw-toggle").checked = false;
    toggleRawPipeline();
    $("#pipeline-output").textContent = "JSON applied to the graph";
    state.graphDirty = true;
    paintDirty();
  } catch (error) {
    $("#pipeline-output").textContent = `invalid JSON: ${error.message}`;
  }
}

async function savePipeline() {
  let payload;
  if ($("#pipeline-raw-toggle").checked) {
    try {
      payload = JSON.parse($("#pipeline-json").value);
    } catch (error) {
      $("#pipeline-output").textContent = `invalid JSON: ${error.message}`;
      return;
    }
  } else {
    readPipelineSettings();
    syncPositions();
    syncEdges();
    const drawn = (state.lgGraph?._nodes || []).some((node) =>
      (node.inputs || []).some((input) => input.link != null)
    );
    if (drawn && state.pipelineDraft.edges.length === 0) {
      // Never clobber a wired graph because the readback failed.
      $("#pipeline-output").textContent =
        "refusing to save: the canvas has connections but none could be read back";
      return;
    }
    payload = state.pipelineDraft;
  }
  try {
    const saved = await api("/api/pipeline", { method: "PUT", body: JSON.stringify(payload) });
    state.pipeline = saved;
    await loadNodeLevels();
    renderPipelineEditor(saved);
    if ($("#pipeline-raw-toggle").checked) {
      $("#pipeline-json").value = JSON.stringify(saved, null, 2);
    }
    $("#pipeline-output").textContent = "saved";
    toast("pipeline saved", "ok");
  } catch (error) {
    $("#pipeline-output").textContent = `error: ${error.message}`;
  }
}

async function resetPipeline() {
  if (!confirm("Reset the pipeline to defaults?")) return;
  try {
    const pipeline = await api("/api/pipeline/reset", { method: "POST" });
    state.pipeline = pipeline;
    renderPipelineEditor(pipeline);
    $("#pipeline-output").textContent = "reset to defaults";
    toast("pipeline reset", "ok");
  } catch (error) {
    toast(`error: ${error.message}`, "bad");
  }
}

/* ------------------------------------------------------------------ tags */
async function loadTags() {
  const query = $("#tag-filter").value.trim();
  const params = new URLSearchParams({ limit: "5000" });
  if (query) params.set("query", query);
  try {
    state.tags = await api(`/api/tags?${params.toString()}`);
  } catch (error) {
    $("#tag-list").replaceChildren(el("div", { class: "output" }, `error: ${error.message}`));
    return;
  }
  renderTagGroups();
  paintTagCategories();
}

function tagChip(tag) {
  return el(
    "span",
    { class: "tag-chip", title: tag.description || "" },
    el("span", {}, tag.name),
    el(
      "button",
      {
        title: "delete",
        onclick: async () => {
          try {
            await api(`/api/tags/${tag.id}`, { method: "DELETE" });
            loadTags();
          } catch (error) {
            toast(`error: ${error.message}`, "bad");
          }
        },
      },
      "×"
    )
  );
}

//: Group order: categories alphabetically, uncategorised last.
function tagGroups(tags) {
  const groups = new Map();
  for (const tag of tags) {
    const key = (tag.category || "").trim() || "uncategorised";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(tag);
  }
  return [...groups.entries()].sort(([a], [b]) => {
    if (a === "uncategorised") return 1;
    if (b === "uncategorised") return -1;
    return a.localeCompare(b);
  });
}

function renderTagGroups() {
  const list = $("#tag-list");
  if (!state.tags.length) {
    list.replaceChildren(el("div", { class: "output" }, "No tags match that filter."));
    return;
  }
  const groups = tagGroups(state.tags);
  list.replaceChildren(
    ...groups.map(([category, tags]) =>
      el(
        "section",
        { class: "tag-group" },
        el(
          "div",
          { class: "tag-group-head" },
          el("strong", {}, category),
          el("span", { class: "tag-count" }, String(tags.length))
        ),
        el("div", { class: "tag-chips" }, ...tags.map(tagChip))
      )
    )
  );
}

//: Suggest the categories that already exist, so new tags join a group instead
//: of silently creating a near-duplicate one.
function paintTagCategories() {
  const names = [...new Set(state.tags.map((tag) => (tag.category || "").trim()))]
    .filter(Boolean)
    .sort((a, b) => a.localeCompare(b));
  let list = $("#tag-categories");
  if (!list) {
    list = el("datalist", { id: "tag-categories" });
    $("#tag-category").after(list);
    $("#tag-category").setAttribute("list", "tag-categories");
  }
  list.replaceChildren(...names.map((name) => el("option", { value: name })));
}

async function addTag(event) {
  event.preventDefault();
  const name = $("#tag-name").value.trim();
  if (!name) return;
  try {
    await api("/api/tags/one", {
      method: "POST",
      body: JSON.stringify({
        name,
        category: $("#tag-category").value.trim() || null,
        description: $("#tag-description").value.trim() || null,
      }),
    });
    $("#tag-name").value = "";
    $("#tag-category").value = "";
    $("#tag-description").value = "";
    loadTags();
  } catch (error) {
    toast(`error: ${error.message}`, "bad");
  }
}

function exportTags() {
  const payload = state.tags.map((tag) => ({
    name: tag.name,
    category: tag.category,
    description: tag.description,
    enabled: tag.enabled,
  }));
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = el("a", { href: url, download: "oznach-tags.json" });
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

async function importTags(file) {
  const text = await file.text();
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch (error) {
    toast(`invalid JSON: ${error.message}`, "bad");
    return;
  }
  const tags = Array.isArray(parsed) ? parsed : parsed.tags || [];
  try {
    await api("/api/tags", { method: "POST", body: JSON.stringify({ tags, replace: false }) });
    toast(`imported ${tags.length} tags`, "ok");
    loadTags();
  } catch (error) {
    toast(`error: ${error.message}`, "bad");
  }
}

/* ------------------------------------------------------------------ jobs */
async function loadJobs() {
  try {
    state.jobs = await api("/api/jobs?limit=100");
  } catch (error) {
    $("#job-list").replaceChildren(el("div", { class: "output" }, `error: ${error.message}`));
    return;
  }
  renderJobs();
}

function renderJobs() {
  const list = $("#job-list");
  if (!state.jobs.length) {
    list.replaceChildren(el("div", { class: "output" }, "no jobs yet"));
    return;
  }
  list.replaceChildren(
    ...state.jobs.map((job) => {
      const total = job.total || 0;
      const progress = total ? Math.min(100, ((job.done + job.failed) / total) * 100) : 0;
      return el(
        "div",
        { class: "job-row" },
        el("span", { class: `badge ${job.status}` }, job.status),
        el(
          "span",
          { class: "meta" },
          job.kind === "caption" ? `#${job.id} caption · scene ${job.params?.scene_id ?? "?"}` : `#${job.id} ${job.kind}`
        ),
        el("div", { class: "progress" }, el("span", { style: `width:${progress}%` })),
        el("span", { class: "meta" }, `${job.done}/${total}${job.failed ? ` (${job.failed} failed)` : ""}`),
        ["queued", "running"].includes(job.status)
          ? el(
              "button",
              {
                class: "danger",
                onclick: async () => {
                  try {
                    await api(`/api/jobs/${job.id}/cancel`, { method: "POST" });
                    loadJobs();
                  } catch (error) {
                    toast(`error: ${error.message}`, "bad");
                  }
                },
              },
              "Cancel"
            )
          : null
      );
    })
  );
}

async function startRun() {
  const params = {};
  const limit = $("#job-limit").value;
  if (limit) params.limit = Number(limit);
  if ($("#job-force").checked) params.force = true;
  try {
    await api("/api/jobs", { method: "POST", body: JSON.stringify({ kind: "run", params }) });
    toast("run job queued", "ok");
    loadJobs();
  } catch (error) {
    toast(`error: ${error.message}`, "bad");
  }
}

/* ------------------------------------------------------------------ SSE */
function connectEvents() {
  const status = $("#conn-status");
  const source = new EventSource("/api/jobs/events/stream");
  source.onopen = () => {
    status.textContent = "live";
    status.className = "status ok";
  };
  source.onerror = () => {
    status.textContent = "reconnecting…";
    status.className = "status bad";
  };
  source.onmessage = (event) => {
    let payload;
    try {
      payload = JSON.parse(event.data);
    } catch (_) {
      return;
    }
    if (payload.type === "job_finished" || payload.type === "job_queued") {
      loadJobs();
    }
    if (payload.type === "media_progress") {
      loadStats();
    }
    const watched = state.captionWatch && payload.job_id === state.captionWatch.jobId;
    if (watched && payload.type === "node_done") {
      // Scene nodes repaint their card; media-level ones change the header.
      if (payload.scene_id) refreshSceneCard(payload.scene_id);
      else scheduleHeadRefresh();
    }
    if (payload.type === "job_finished" && state.detail) scheduleHeadRefresh();
  };
}

/* --------------------------------------------------------------- binding */
function bind() {
  // Navigation is plain hash links: the browser handles clicks, middle-clicks
  // and "open in new tab", and `hashchange` does the routing.
  window.addEventListener("hashchange", route);

  $("#ingest-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const path = $("#ingest-path").value.trim();
    if (!path) return;
    const extensions = $("#ingest-ext").value
      .split(",")
      .map((ext) => ext.trim())
      .filter(Boolean);
    const output = $("#ingest-output");
    output.textContent = "ingesting…";
    try {
      // The job form reports skipped files (unreadable/vanished) instead of
      // failing the whole batch.
      const job = await api("/api/ingest", {
        method: "POST",
        body: JSON.stringify({
          paths: [path],
          recursive: $("#ingest-recursive").checked,
          extensions: extensions.length ? extensions : null,
          caption: false,
        }),
      });
      const finished = await pollJob(job.id, {
        isAlive: () => true,
        onUpdate: (current) => {
          const done = (current.done || 0) + (current.failed || 0);
          if (current.total) output.textContent = `ingesting… ${done}/${current.total}`;
        },
      });
      const result = finished.result || {};
      const lines = [`ingested ${result.media ?? 0} file(s)`];
      if (finished.status !== "done" && finished.error) lines.push(`error: ${finished.error}`);
      for (const message of result.errors || []) lines.push(`skipped ${message}`);
      output.textContent = lines.join("\n");
      await loadDashboard();
    } catch (error) {
      output.textContent = `error: ${error.message}`;
    }
  });

  $("#media-refresh").addEventListener("click", () => loadMedia());
  $("#media-more").addEventListener("click", () => loadMedia({ append: true }));
  $("#media-filter").addEventListener("input", () => {
    clearTimeout(bind._timer);
    bind._timer = setTimeout(() => loadMedia(), 250);
  });
  $("#media-status").addEventListener("change", () => loadMedia());
  $("#media-captions").addEventListener("change", () => loadMedia());
  $("#media-scenes").addEventListener("change", () => loadMedia());
  $("#media-caption-query").addEventListener("input", () => {
    clearTimeout(bind._captionTimer);
    bind._captionTimer = setTimeout(() => loadMedia(), 300);
  });
  $("#media-tag").addEventListener("change", () => loadMedia());
  $("#media-tag-extra").addEventListener("change", () => loadMedia());
  $("#media-tag-mode").addEventListener("change", () => loadMedia());
  $("#media-select-all").addEventListener("change", (event) => {
    for (const item of state.media) {
      if (event.target.checked) state.selected.add(item.id);
      else state.selected.delete(item.id);
    }
    loadMedia();
  });
  $("#bulk-recaption").addEventListener("click", () => {
    const ids = [...state.selected];
    if (ids.length) startBulkRecaption("media_ids", ids, `re-captioning ${ids.length} media…`);
  });
  $("#bulk-missing").addEventListener("click", () =>
    startBulkRecaption("missing_captions", null, "captioning media without captions…")
  );
  $("#bulk-all").addEventListener("click", () =>
    startBulkRecaption("all", null, "re-captioning everything…")
  );
  $("#bulk-prepare-selected").addEventListener("click", () => {
    const ids = [...state.selected];
    if (ids.length) {
      startBulkPrepare("media_ids", {
        force: true,
        mediaIds: ids,
        label: `detecting scenes in ${ids.length} media…`,
      });
    }
  });
  $("#bulk-prepare-missing").addEventListener("click", () =>
    startBulkPrepare("missing_scenes", { label: "detecting scenes…" })
  );
  $("#bulk-prepare-all").addEventListener("click", () =>
    startBulkPrepare("all", { force: true, label: "re-detecting all scenes…" })
  );
  $("#bulk-stop").addEventListener("click", () => {
    if (state.bulkJob) cancelJob(state.bulkJob.id);
  });

  $("#media-recaption").addEventListener("click", () => {
    if (state.detail) startMediaCaption(state.detail.id);
  });
  $("#media-delete").addEventListener("click", async () => {
    if (!state.detail) return;
    const confirmed = confirm(
      `Remove media ${state.detail.id} from the library?\n\n` +
        "Captions, tags and cached frames are deleted. The file on disk is not touched."
    );
    if (!confirmed) return;
    try {
      await api(`/api/media/${state.detail.id}`, { method: "DELETE" });
      toast("removed from the library", "ok");
      location.hash = "#/dashboard";
    } catch (error) {
      toast(`error: ${error.message}`, "bad");
    }
  });
  $("#bulk-delete").addEventListener("click", async () => {
    const ids = [...state.selected];
    if (!ids.length) return;
    const confirmed = confirm(
      `Remove ${ids.length} media item(s) from the library?\n\n` +
        "Captions, tags and cached frames are deleted. The files on disk are not touched."
    );
    if (!confirmed) return;
    try {
      await api("/api/media/delete", {
        method: "POST",
        body: JSON.stringify({ media_ids: ids }),
      });
      state.selected.clear();
      paintSelection();
      toast(`removed ${ids.length} from the library`, "ok");
      loadMedia();
      loadStats();
    } catch (error) {
      toast(`error: ${error.message}`, "bad");
    }
  });
  $("#media-caption-stop").addEventListener("click", async (event) => {
    const watch = state.captionWatch;
    if (!watch) return;
    const stop = event.currentTarget;
    stop.disabled = true;
    stop.textContent = "Stopping…";
    const label = $("#media-caption-label");
    if (label) label.textContent = "stopping…";
    await cancelJob(watch.jobId);
  });
  $("#media-prepare").addEventListener("click", async () => {
    if (!state.detail) return;
    try {
      await api(`/api/media/${state.detail.id}/prepare?force=true`, { method: "POST" });
      toast("scenes re-detected", "ok");
      openMedia(state.detail.id);
    } catch (error) {
      toast(`error: ${error.message}`, "bad");
    }
  });

  $("#pipeline-reload").addEventListener("click", loadPipeline);
  $("#pipeline-save").addEventListener("click", savePipeline);
  $("#pipeline-reset").addEventListener("click", resetPipeline);
  $("#pipeline-raw-toggle").addEventListener("change", toggleRawPipeline);
  $("#pipeline-apply-json").addEventListener("click", applyRawPipeline);
  $("#node-add").addEventListener("click", addGraphNode);
  $("#graph-fit").addEventListener("click", () => fitGraphView());
  for (const id of ["#pl-name", "#pl-version", "#pl-notes", "#pl-system", "#pl-prefix",
    "#sd-enabled", "#sd-threshold", "#sd-min", "#sd-max", "#sd-skip-start", "#sd-skip-end",
    "#sd-adaptive", "#sd-target", "#sd-density",
    "#pl-image-model", "#pl-video-model", "#pl-text-model"]) {
    const input = $(id);
    input.addEventListener("change", () => {
      readPipelineSettings();
      state.graphDirty = true;
      paintDirty();
    });
  }

  $("#tag-refresh").addEventListener("click", loadTags);
  $("#tag-filter").addEventListener("input", () => {
    clearTimeout(bind._tagTimer);
    bind._tagTimer = setTimeout(loadTags, 250);
  });
  $("#tag-form").addEventListener("submit", addTag);
  $("#tag-export").addEventListener("click", exportTags);
  $("#tag-import").addEventListener("click", () => $("#tag-file").click());
  $("#tag-file").addEventListener("change", (event) => {
    const file = event.target.files[0];
    if (file) importTags(file);
    event.target.value = "";
  });

  $("#job-refresh").addEventListener("click", loadJobs);
  $("#job-run").addEventListener("click", startRun);

  $("#export-preview-btn").addEventListener("click", async () => {
    try {
      const text = await api("/api/export?format=jsonl");
      const lines = text.split("\n").filter(Boolean).slice(0, 3);
      $("#export-preview").textContent = lines
        .map((line) => JSON.stringify(JSON.parse(line), null, 2))
        .join("\n---\n");
    } catch (error) {
      $("#export-preview").textContent = `error: ${error.message}`;
    }
  });
}

bind();
route();
connectEvents();
