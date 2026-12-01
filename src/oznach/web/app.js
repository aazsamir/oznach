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
  $$("nav button").forEach((button) => {
    button.classList.toggle("active", button.dataset.view === name);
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

function mediaFilterParams() {
  const params = new URLSearchParams({ limit: "200" });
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
  const count = state.selected.size;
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
  checkbox.addEventListener("click", (event) => event.stopPropagation());
  checkbox.addEventListener("change", () => {
    if (checkbox.checked) state.selected.add(item.id);
    else state.selected.delete(item.id);
    paintSelection();
  });
  return el(
    "div",
    {
      class: `media-row${checked ? " selected" : ""}`,
      onclick: () => {
        location.hash = `#/media/${item.id}`;
      },
    },
    checkbox,
    el("img", { class: "thumb", src: mediaThumb(item), loading: "lazy", alt: "" }),
    el(
      "div",
      { class: "info" },
      el("div", { class: "path" }, item.path),
      el(
        "div",
        { class: "meta" },
        `${item.kind} · ${item.scene_count} scenes · ${item.caption_count} captions`,
        item.duration ? ` · ${fmtTime(item.duration)}` : ""
      )
    ),
    el("span", { class: `badge ${item.status}` }, item.status)
  );
}

async function loadMedia() {
  const params = mediaFilterParams();
  try {
    state.media = await api(`/api/media?${params.toString()}`);
  } catch (error) {
    $("#media-list").replaceChildren(el("div", { class: "output" }, `error: ${error.message}`));
    return;
  }
  const visible = new Set(state.media.map((item) => item.id));
  // Drop selections that the current filter no longer shows.
  for (const id of [...state.selected]) if (!visible.has(id)) state.selected.delete(id);
  const list = $("#media-list");
  if (!state.media.length) {
    list.replaceChildren(
      el("div", { class: "output" }, "no media matches — clear the filters or ingest some paths")
    );
  } else {
    list.replaceChildren(...state.media.map(mediaRow));
  }
  paintSelection();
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

function renderSceneCaptions(box, scene) {
  box.replaceChildren(
    ...(scene.captions || [])
      .filter((caption) => caption.method !== "tags")
      .map((caption) => {
        const step = el("div", { class: "step" }, caption.step_name || caption.step_id);
        if (caption.finish_reason === "length") {
          step.append(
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
        return el("div", { class: "caption" }, step, el("div", { class: "text" }, caption.text));
      })
  );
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
// "Re-caption all scenes" queues one job on the server that walks the scenes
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
    else label.textContent = `${finished}/${total} steps`;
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
    button.textContent = "Re-caption all scenes";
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
  for (const scene of detail.scenes) {
    const article = sceneArticle(scene.id);
    if (article) applySceneUpdate(article, scene);
  }
}

async function startMediaCaption(mediaId) {
  if (state.captionWatch) return;
  const button = $("#media-recaption");
  button.disabled = true;
  button.textContent = "queuing…";
  paintMediaCaption({ status: "queued", total: 0, done: 0, failed: 0 });
  try {
    const job = await api(`/api/media/${mediaId}/caption`, {
      method: "POST",
      body: JSON.stringify({ force: true }),
    });
    button.textContent = "captioning…";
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
      toast("all scenes re-captioned", "ok");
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
      // A failed job may still have captioned some steps: show what landed.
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
  $("#media-title").textContent = detail.path.split("/").pop();
  const container = $("#media-detail");
  const children = [];
  children.push(
    el(
      "div",
      { class: "row" },
      el("span", { class: `badge ${detail.status}` }, detail.status),
      el("span", { class: "meta" }, `${detail.kind} · ${detail.width || "?"}×${detail.height || "?"}`),
      detail.duration ? el("span", { class: "meta" }, fmtTime(detail.duration)) : null,
      el("a", { class: "button", href: `/api/media/${detail.id}/file`, target: "_blank" }, "Open file")
    )
  );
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
const STEP_LABELS = { image: "Image", video: "Video", tags: "Tags" };

function stepDefaults(type) {
  const base = {
    type,
    id: type === "tags" ? "tags" : "step",
    name: "",
    enabled: true,
    prompt: "",
    system_prompt: null,
    temperature: 0.2,
    top_p: null,
    max_tokens: 512,
    json_schema: null,
    include_previous_captions: false,
  };
  if (type === "image") {
    return {
      ...base,
      name: "Scene description",
      prompt: "Describe this scene in detail: the people, what they are doing, their clothing and appearance, the setting, and the lighting. Be concrete and factual.",
      frame_position: 0.5,
      max_side: null,
      max_pixels: null,
    };
  }
  if (type === "video") {
    return {
      ...base,
      name: "Video action",
      prompt: "These frames are samples from a single video scene, in chronological order. Describe what happens in the scene: the action, how the people move, and how the scene changes from the first frame to the last.",
      max_clip_seconds: 12,
      max_frames: 4,
      max_side: null,
      max_pixels: null,
    };
  }
  return {
    ...base,
    name: "Tags",
    prompt: "Pick the tags that apply to this scene from the allowed list. Use only tags from the list. Prefer specific tags over generic ones. Return at most {max_tags} tags.\n\nAllowed tags:\n{tag_list}\n\nScene captions:\n{captions}\n\nReturn JSON only, matching the given schema.",
    include_previous_captions: true,
    max_tags: 20,
    allow_new_tags: false,
    min_confidence: 0,
    scope: "scene",
  };
}

function uniqueStepId(base, steps) {
  const used = new Set(steps.map((step) => step.id));
  if (!used.has(base)) return base;
  let index = 2;
  while (used.has(`${base}_${index}`)) index += 1;
  return `${base}_${index}`;
}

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

function checkbox(label, className, checked) {
  return el(
    "label",
    { class: "check" },
    el("input", { type: "checkbox", class: className, checked }),
    label
  );
}

function renderPipelineEditor(pipeline) {
  state.pipelineDraft = structuredClone(pipeline);
  $("#pl-name").value = pipeline.name ?? "default";
  $("#pl-version").value = pipeline.version ?? 1;
  $("#pl-notes").value = pipeline.notes ?? "";
  $("#pl-system").value = pipeline.system_prompt ?? "";
  $("#pl-prefix").value = pipeline.reply_prefix ?? "";
  const detection = pipeline.scene_detection ?? {};
  $("#sd-enabled").checked = detection.enabled !== false;
  $("#sd-threshold").value = detection.threshold ?? 0.35;
  $("#sd-min").value = detection.min_scene_seconds ?? 1;
  $("#sd-max").value = detection.max_scene_seconds ?? "";
  $("#sd-skip-start").value = detection.skip_start_seconds ?? 0;
  $("#sd-skip-end").value = detection.skip_end_seconds ?? 0;
  $("#pl-image-model").value = pipeline.default_image_model ?? "";
  $("#pl-video-model").value = pipeline.default_video_model ?? "";
  $("#pl-text-model").value = pipeline.default_text_model ?? "";
  renderSteps();
}

function readPipelineMeta() {
  const draft = state.pipelineDraft;
  draft.name = $("#pl-name").value.trim() || "default";
  draft.version = Math.max(1, numberOr($("#pl-version").value, 1));
  draft.notes = $("#pl-notes").value;
  draft.system_prompt = emptyToNull($("#pl-system").value);
  draft.reply_prefix = emptyToNull($("#pl-prefix").value);
  draft.scene_detection = {
    enabled: $("#sd-enabled").checked,
    threshold: Math.min(1, Math.max(0.01, numberOr($("#sd-threshold").value, 0.35))),
    min_scene_seconds: Math.max(0, numberOr($("#sd-min").value, 0)),
    max_scene_seconds: nullableNumber($("#sd-max").value),
    skip_start_seconds: Math.max(0, numberOr($("#sd-skip-start").value, 0)),
    skip_end_seconds: Math.max(0, numberOr($("#sd-skip-end").value, 0)),
  };
  draft.default_image_model = emptyToNull($("#pl-image-model").value);
  draft.default_video_model = emptyToNull($("#pl-video-model").value);
  draft.default_text_model = emptyToNull($("#pl-text-model").value);
}

function typeFields(step) {
  if (step.type === "image") {
    return [
      labelled(
        "Frame position (0 = start, 1 = end)",
        el("input", {
          type: "number",
          class: "f-frame-position",
          step: "0.05",
          min: "0",
          max: "1",
          value: step.frame_position ?? 0.5,
        })
      ),
      labelled(
        "Max side (px, optional)",
        el("input", {
          type: "number",
          class: "f-max-side",
          min: "64",
          placeholder: "original",
          value: step.max_side ?? "",
        })
      ),
      labelled(
        "Max pixels (optional, ~0.5 MP = 512000)",
        el("input", {
          type: "number",
          class: "f-max-pixels",
          min: "4096",
          placeholder: "setting default",
          value: step.max_pixels ?? "",
        })
      ),
    ];
  }
  if (step.type === "video") {
    return [
      labelled(
        "Max clip seconds",
        el("input", {
          type: "number",
          class: "f-max-clip",
          step: "0.5",
          min: "0.1",
          value: step.max_clip_seconds ?? 12,
        })
      ),
      labelled(
        "Max frames",
        el("input", {
          type: "number",
          class: "f-max-frames",
          min: "1",
          max: "64",
          value: step.max_frames ?? 4,
        })
      ),
      labelled(
        "Max side (px, optional)",
        el("input", {
          type: "number",
          class: "f-max-side",
          min: "64",
          placeholder: "original",
          value: step.max_side ?? "",
        })
      ),
      labelled(
        "Max pixels (optional, ~0.5 MP = 512000)",
        el("input", {
          type: "number",
          class: "f-max-pixels",
          min: "4096",
          placeholder: "setting default",
          value: step.max_pixels ?? "",
        })
      ),
    ];
  }
  return [
    labelled(
      "Max tags",
      el("input", {
        type: "number",
        class: "f-max-tags",
        min: "1",
        max: "200",
        value: step.max_tags ?? 20,
      })
    ),
    labelled(
      "Min confidence",
      el("input", {
        type: "number",
        class: "f-min-confidence",
        step: "0.01",
        min: "0",
        max: "1",
        value: step.min_confidence ?? 0,
      })
    ),
    labelled(
      "Scope",
      el(
        "select",
        { class: "f-tag-scope" },
        el("option", { value: "scene", selected: (step.scope ?? "scene") === "scene" }, "per scene"),
        el("option", { value: "media", selected: step.scope === "media" }, "per media (one call)")
      )
    ),
    checkbox("Allow new tags", "f-allow-new", step.allow_new_tags === true),
  ];
}

function stepCard(step, index) {
  const card = el("article", {
    class: "step-card",
    dataset: { index: String(index), type: step.type },
  });

  const head = el(
    "header",
    { class: "step-head" },
    el("span", { class: `step-badge type-${step.type}` }, STEP_LABELS[step.type] ?? step.type),
    labelled(
      "id",
      el("input", { type: "text", class: "step-id", value: step.id, spellcheck: "false" })
    ),
    labelled(
      "name",
      el("input", { type: "text", class: "step-name", value: step.name ?? "", placeholder: "optional label" })
    ),
    checkbox("enabled", "step-enabled", step.enabled !== false),
    el(
      "div",
      { class: "step-actions" },
      el("button", { type: "button", dataset: { action: "up" }, title: "move up" }, "↑"),
      el("button", { type: "button", dataset: { action: "down" }, title: "move down" }, "↓"),
      el("button", { type: "button", dataset: { action: "duplicate" }, title: "duplicate" }, "⧉"),
      el("button", { type: "button", dataset: { action: "delete" }, class: "danger", title: "delete" }, "✕")
    )
  );

  const prompt = labelled(
    "Prompt",
    el("textarea", { class: "step-prompt", rows: "4", spellcheck: "false" }, step.prompt ?? ""),
    { wide: true }
  );

  const body = el(
    "div",
    { class: "form-grid" },
    labelled(
      "System prompt",
      el(
        "textarea",
        {
          class: "step-system",
          rows: "3",
          spellcheck: "false",
          placeholder: "override the pipeline system prompt (optional)",
        },
        step.system_prompt ?? ""
      ),
      { wide: true }
    ),
    labelled(
      "Temperature",
      el("input", {
        type: "number",
        class: "step-temperature",
        step: "0.05",
        min: "0",
        max: "2",
        value: step.temperature ?? 0.2,
      })
    ),
    labelled(
      "Top P",
      el("input", {
        type: "number",
        class: "step-top-p",
        step: "0.01",
        min: "0",
        max: "1",
        placeholder: "default",
        value: step.top_p ?? "",
      })
    ),
    labelled(
      "Max tokens",
      el("input", {
        type: "number",
        class: "step-max-tokens",
        min: "1",
        value: step.max_tokens ?? 512,
      })
    ),
    checkbox("include previous captions", "step-include-prev", step.include_previous_captions === true)
  );

  const typeBox = el("div", { class: "form-grid type-fields" }, ...typeFields(step));

  const schemaText = step.json_schema ? JSON.stringify(step.json_schema, null, 2) : "";
  const advanced = el(
    "details",
    { class: "advanced" },
    el("summary", {}, "JSON schema / advanced"),
    el("textarea", {
      class: "step-json-schema",
      rows: "5",
      spellcheck: "false",
      placeholder: "optional JSON schema for constrained decoding",
    }, schemaText)
  );

  card.append(head, prompt, body, typeBox, advanced);
  return card;
}

function renderSteps() {
  const container = $("#steps-editor");
  container.replaceChildren(
    ...state.pipelineDraft.steps.map((step, index) => stepCard(step, index))
  );
  if (!state.pipelineDraft.steps.length) {
    container.append(
      el("p", { class: "output" }, "No steps yet — add one with the buttons above.")
    );
  }
}

function findStepField(target) {
  const card = target.closest(".step-card");
  if (!card) return null;
  const index = Number(card.dataset.index);
  const step = state.pipelineDraft.steps[index];
  if (!step) return null;
  return { card, index, step };
}

function onStepInput(event) {
  const found = findStepField(event.target);
  if (!found) return;
  const { card, step } = found;
  const target = event.target;
  const classes = target.classList;

  if (classes.contains("step-id")) step.id = target.value.trim();
  else if (classes.contains("step-name")) step.name = target.value;
  else if (classes.contains("step-enabled")) step.enabled = target.checked;
  else if (classes.contains("step-prompt")) step.prompt = target.value;
  else if (classes.contains("step-system")) step.system_prompt = emptyToNull(target.value);
  else if (classes.contains("step-temperature")) step.temperature = numberOr(target.value, 0.2);
  else if (classes.contains("step-top-p")) step.top_p = nullableNumber(target.value);
  else if (classes.contains("step-max-tokens")) step.max_tokens = Math.max(1, numberOr(target.value, 512));
  else if (classes.contains("step-include-prev")) step.include_previous_captions = target.checked;
  else if (classes.contains("f-frame-position")) step.frame_position = Math.min(1, Math.max(0, numberOr(target.value, 0.5)));
  else if (classes.contains("f-max-side")) step.max_side = nullableNumber(target.value);
  else if (classes.contains("f-max-pixels")) step.max_pixels = nullableNumber(target.value);
  else if (classes.contains("f-max-clip")) step.max_clip_seconds = Math.max(0.1, numberOr(target.value, 12));
  else if (classes.contains("f-max-frames")) step.max_frames = Math.max(1, Math.min(64, numberOr(target.value, 4)));
  else if (classes.contains("f-max-tags")) step.max_tags = Math.max(1, Math.min(200, numberOr(target.value, 20)));
  else if (classes.contains("f-min-confidence")) step.min_confidence = Math.min(1, Math.max(0, numberOr(target.value, 0)));
  else if (classes.contains("f-tag-scope")) step.scope = target.value === "media" ? "media" : "scene";
  else if (classes.contains("f-allow-new")) step.allow_new_tags = target.checked;
  else if (classes.contains("step-json-schema")) {
    const text = target.value.trim();
    if (text === "") {
      step.json_schema = null;
      card.classList.remove("has-error");
      delete card.dataset.schemaError;
      return;
    }
    try {
      const parsed = JSON.parse(text);
      if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("must be a JSON object");
      }
      step.json_schema = parsed;
      card.classList.remove("has-error");
      delete card.dataset.schemaError;
    } catch (error) {
      card.classList.add("has-error");
      card.dataset.schemaError = "1";
      $("#pipeline-output").textContent = `invalid JSON schema in step ${step.id}: ${error.message}`;
    }
  }
}

function onStepAction(event) {
  const button = event.target.closest("button[data-action]");
  if (!button) return;
  const found = findStepField(button);
  if (!found) return;
  const { index } = found;
  const steps = state.pipelineDraft.steps;
  const action = button.dataset.action;

  if ($$(".step-card.has-error").length) {
    toast("fix the invalid JSON schema first", "bad");
    return;
  }

  if (action === "delete") {
    steps.splice(index, 1);
  } else if (action === "up" && index > 0) {
    [steps[index - 1], steps[index]] = [steps[index], steps[index - 1]];
  } else if (action === "down" && index < steps.length - 1) {
    [steps[index], steps[index + 1]] = [steps[index + 1], steps[index]];
  } else if (action === "duplicate") {
    const copy = structuredClone(steps[index]);
    copy.id = uniqueStepId(copy.id, steps);
    steps.splice(index + 1, 0, copy);
  } else {
    return;
  }
  renderSteps();
}

function addStep(type) {
  readPipelineMeta();
  const steps = state.pipelineDraft.steps;
  const step = stepDefaults(type);
  step.id = uniqueStepId(step.id, steps);
  steps.push(step);
  renderSteps();
  $("#steps-editor").lastElementChild?.scrollIntoView({ behavior: "smooth", block: "center" });
}

async function loadPipeline() {
  try {
    const pipeline = await api("/api/pipeline");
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
    readPipelineMeta();
    $("#pipeline-json").value = JSON.stringify(state.pipelineDraft, null, 2);
  }
  $("#pipeline-form").hidden = raw;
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
    $("#pipeline-output").textContent = "JSON applied to form";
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
    readPipelineMeta();
    if ($$(".step-card.has-error").length) {
      $("#pipeline-output").textContent = "fix the invalid JSON schema before saving";
      return;
    }
    payload = state.pipelineDraft;
  }
  try {
    const saved = await api("/api/pipeline", { method: "PUT", body: JSON.stringify(payload) });
    state.pipeline = saved;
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
  $("#tag-list").replaceChildren(
    ...state.tags.map((tag) =>
      el(
        "span",
        { class: "tag-chip" },
        el("span", {}, tag.name),
        tag.category ? el("span", { class: "cat" }, tag.category) : null,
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
      )
    )
  );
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
    if (
      state.captionWatch &&
      payload.job_id === state.captionWatch.jobId &&
      payload.type === "caption_step_done"
    ) {
      refreshSceneCard(payload.scene_id);
    }
  };
}

/* --------------------------------------------------------------- binding */
function bind() {
  $$("nav button").forEach((button) => {
    button.addEventListener("click", () => {
      location.hash = `#/${button.dataset.view}`;
    });
  });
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

  $("#media-refresh").addEventListener("click", loadMedia);
  $("#media-filter").addEventListener("input", () => {
    clearTimeout(bind._timer);
    bind._timer = setTimeout(loadMedia, 250);
  });
  $("#media-status").addEventListener("change", loadMedia);
  $("#media-captions").addEventListener("change", loadMedia);
  $("#media-scenes").addEventListener("change", loadMedia);
  $("#media-caption-query").addEventListener("input", () => {
    clearTimeout(bind._captionTimer);
    bind._captionTimer = setTimeout(loadMedia, 300);
  });
  $("#media-tag").addEventListener("change", loadMedia);
  $("#media-tag-extra").addEventListener("change", loadMedia);
  $("#media-tag-mode").addEventListener("change", loadMedia);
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

  $("#media-back").addEventListener("click", () => {
    location.hash = "#/dashboard";
  });
  $("#media-recaption").addEventListener("click", () => {
    if (state.detail) startMediaCaption(state.detail.id);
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
  $$("[data-add-step]").forEach((button) => {
    button.addEventListener("click", () => addStep(button.dataset.addStep));
  });
  $("#steps-editor").addEventListener("input", onStepInput);
  $("#steps-editor").addEventListener("change", onStepInput);
  $("#steps-editor").addEventListener("click", onStepAction);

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
