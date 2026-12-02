# oznach

Local-first AI captioning for image and video datasets. It never uploads or
stores your media: you point it at paths that already exist on your machine and
it keeps only metadata, detected scenes, captions and tags in SQLite.

Everything runs against **llama.cpp's OpenAI-compatible API** (`/v1`), so any
multimodal GGUF model served by `llama-server` works.

## Features

- **Web UI** for browsing media (paged, 200 per page), editing the pipeline,
  managing tags and jobs.
  The dashboard filters by path, status, captions (with/without, or text inside a
  caption) and tags, and re-captions a selection, everything, or only the media
  that still has no captions — one background job with a progress bar and a stop
  button.
- **JSON API** (FastAPI) and a **CLI** (`oznach`) over the same engine.
- **Scene detection** for videos with ffmpeg: an adaptive target scene length
  (30 seconds get ~12 s scenes, a minute ~16 s, an hour ~82 s) so one setting
  fits a 30-second clip and a two-hour film, with min/max overrides.
- **Graph pipeline** — connect nodes on a canvas (litegraph); a node's level
  (per run / per media / per scene) is derived from its wiring, and the
  `combine` node lets a prompt work on every scene's captions at once.
- **Pluggable captioning nodes** — image, video and tag nodes, each with its own
  prompt. One scene can be captioned by many prompts.
- **Tag extraction** from a predefined, user-editable danbooru-style vocabulary.
- **JSON output** with a stable schema, streamed as JSONL or JSON.
- **Long-running jobs** with progress, cancellation and restart recovery.
- Cached outputs keyed by a hash of the node and its inputs, so re-runs are cheap and `--force`
  is explicit.

## Install

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Requires `ffmpeg` and `ffprobe` on `PATH`.

The `nudenet` node is optional: it pulls in onnxruntime + a small ONNX model
instead of talking to llama.cpp (`.[dev,nsfw]` above, or `uv pip install nudenet`).
A graph that does not use the node works without it.

## Quick start

```bash
# 1. Point oznach at a llama.cpp server (default: http://127.0.0.1:11434/v1)
oznach models

# 2. Add media that already exists on disk
oznach ingest ~/media/clips --recursive

# 3. Detect scenes and write keyframes
oznach prepare

# 4. Caption everything
oznach run

# 5. Export the dataset
oznach export --format jsonl --out captions.jsonl
# or inspect the output schema:
oznach export --schema

# Web UI + API
oznach serve            # http://127.0.0.1:8731
```

## Configuration

Configuration is resolved in this order (later wins):

1. built-in defaults
2. a JSON config file (`$OZNACH_CONFIG`, `./oznach.json`, or
   `~/.config/oznach/config.json`)
3. a dotenv file (`$OZNACH_ENV_FILE`, default `./.env`) — `OZNACH_*` entries only
4. real `OZNACH_*` environment variables

```bash
cp .env.example .env       # every knob with a comment
oznach config init         # write a JSON config file instead
oznach config show         # show effective settings
```

`.env` sits below the real environment on purpose: a systemd unit, container or
shell export always wins, so the file can hold defaults for a machine while a
one-off `OZNACH_API_TOKEN=… oznach serve` still overrides it.

Useful settings:

| key | default | meaning |
| --- | --- | --- |
| `llm_base_url` | `http://127.0.0.1:11434/v1` | llama.cpp base URL |
| `image_model` | `image/photomodel:MEDIUM` | model id for image nodes |
| `video_model` | same as image | model id for video nodes |
| `text_model` | `unsloth/Qwen3.6-35B-A3B-GGUF:Q4_K_M` | model id for tag/prompt nodes |
| `concurrency` | `2` | parallel scene workers |
| `request_timeout` | `600` | per-request timeout in seconds |
| `disable_thinking` | `false` | opt-in: send `chat_template_kwargs={"enable_thinking": false}`; ignored by templates without that flag |
| `max_side` / `image_max_pixels` | `0` / `0` | optional downscaling of frames sent to the model (`max_side` = longer edge, `image_max_pixels` = width×height); `0` = no cap. See [Frame size](#frame-size) |
| `allowed_roots` | `[]` | if set, only paths under these roots may be ingested |
| `host` / `port` | `127.0.0.1` / `8731` | API server binding |
| `api_token` | unset | when set, every `/api/*` request needs `Authorization: Bearer …` or `X-API-Token`; health and the OpenAPI document stay open |
| `cors_origins` | `[]` | allowed browser origins; empty adds no CORS middleware (same-origin UI needs none) |
| `log_level` | `info` | `debug`/`info`/`warning`/`error`, also accepted as `oznach serve --log-level` |
| `access_log` | `true` | one log line per request, also `oznach serve --no-access-log` |
| `max_concurrent_jobs` | `1` | how many background jobs (ingest/caption) run at once; the rest wait in `queued` |

## Deployment

```bash
cp .env.example .env          # then edit
oznach serve                  # honours host/port/log_level/access_log/api_token
```

- **Single worker.** The job manager and SQLite live in the process; `oznach
  serve` always starts uvicorn with one worker. Scale by giving each instance its
  own `data_dir`, not by adding workers.
- **Health checks.** `GET /api/health` returns JSON and checks the database
  (`503` when it is not queryable); `GET /api/healthz` returns a bare `ok`.
  Neither needs a token.
- **Auth.** Set `OZNACH_API_TOKEN` to require a bearer token on `/api/*`. The
  bundled web UI asks for it once and keeps it in `localStorage`; scripts can send
  `Authorization: Bearer …` or the shorter `X-API-Token: …`. Secrets are masked
  in `GET /api/config` and never written to a config file.
- **CORS.** Off unless `cors_origins` is set, which is what you want when the UI
  is served from the same origin. Preflight requests bypass the token check.
- **Logs.** `log_level` and `access_log` control output; the CLI writes one
  `serving on …` line at startup with auth mode and job concurrency.
- **Jobs.** `max_concurrent_jobs` queues background work instead of firing every
  request at the LLM at once.

## Pipeline

The pipeline is a **graph**: nodes connected by typed wires, stored in the
database and edited in the web UI (litegraph canvas + side panel), the CLI or
the API. `oznach pipeline show` prints the default.

```jsonc
{
  "name": "default",
  "system_prompt": "You are a precise visual describer…",
  "reply_prefix": "The scene shows",
  "scene_detection": { "enabled": true, "threshold": 0.1, "min_scene_seconds": 1.0 },
  "nodes": [
    { "id": "prompt_describe", "type": "literal", "text": "Describe this scene…" },
    { "id": "describe", "type": "image", "frame_position": 0.5, "max_tokens": 1024 },
    { "id": "all_captions", "type": "template", "template": "{a}\n\n{b}\n\n{c}\n\n{d}" },
    { "id": "tags", "type": "tags", "max_tags": 20 },
    { "id": "store_tags", "type": "store_tags" }
  ],
  "edges": [
    { "from": "prompt_describe", "to": "describe", "to_port": "prompt" },
    { "from": "describe", "to": "all_captions", "to_port": "a" },
    { "from": "all_captions", "to": "tags", "to_port": "prompt" },
    { "from": "tags", "from_port": "tags", "to": "store_tags", "to_port": "tags" }
  ]
}
```

### Levels: how "per scene" and "per media" fall out of the wiring

Every value in the graph has a level — `run` (constant for the whole run),
`media` (one value per media item) or `scene` (one value per scene). A node's
level is **derived from its inputs**, so nobody declares batching by hand:

- a node fed by scene captions runs once **per scene**;
- the same node type fed only by literals runs once **per media item**;
- `combine` is the one explicit crossing: it collects every scene's value into a
  single media-level block.

That is how a title (or a whole-video tag call) works: feed `combine` the scene
captions, feed its block into a `prompt` node. Editing one caption then
invalidates only that caption, the combined block and the title — not the rest
of the pipeline.

Node types (`GET /api/pipeline/node-types` serves the same table to the UI):

| type | level | what it does |
| --- | --- | --- |
| `literal` | run | a constant string |
| `template` | derived | fills `{a}`…`{d}` from its inputs, plus subject placeholders |
| `prompt` | media/scene | one text-only model call |
| `image` | scene | caption one keyframe |
| `video` | scene | caption a scene as several frames in one request |
| `nudenet` | scene | local nudity detection, no LLM call (see below) |
| `tags` | media/scene | pick tags from the vocabulary (`{tag_list}`, `{max_tags}`) |
| `combine` | media | collapse every scene's value into one labelled block |
| `store_tags` | derived | write a tags value into `scene_tags` |
| `store_field` | media | copy a value into `media.title` / `media.description` |

Ports are typed (`text`, `tags`) and validated when the graph is saved: unknown
ports, type mismatches, scene values feeding a media-only node and cycles are all
rejected with a message naming the node. A value from a *lower* level is
broadcast, so a per-media prompt can feed a per-scene node.

### NudeNet detection

`nudenet` runs the [NudeNet](https://github.com/notAI-tech/NudeNet) detector on
the scene's frames — a local ONNX model, so it needs no llama.cpp server and
costs no tokens. It has two outputs, from one saved row:

| port | type | contents |
| --- | --- | --- |
| `tags` | tags | one tag per label that fired, with its best score — wire it to `store_tags` |
| `text` | text | `belly exposed (0.80)` lines, strongest first — wire it into a `template` and a prompt |

Widgets: `labels` (whitelist, faces are unticked by default — `FACE_MALE` says
nothing about nudity), `min_confidence` (default 0.35), `frames` (evenly spaced
samples of the scene, default 3; the best score per label wins), `max_side` /
`max_pixels` for the frame size, and `model_path` + `inference_resolution` for a
bigger weights file (`640m.onnx`, resolution 640).

The node is scene-level, so a whole-video verdict is a `combine` of its `text`
plus a media-level `prompt`, or a `store_tags` sink at media level (its tags are
applied to every scene). Tag names are lowercased (`female_breast_exposed`), so
`store_tags` needs `allow_new` unless you added them to the vocabulary; a
category like `nsfw` keeps them apart in the tag list.

### Scene detection

`scene_detection` on the pipeline controls how a video is cut:

| key | meaning |
| --- | --- |
| `threshold` | ffmpeg `scdet` score (0..1); lower finds more cuts |
| `min_scene_seconds` | cuts closer than this are ignored |
| `max_scene_seconds` | scenes longer than this are split (empty = 2× the target) |
| `adaptive` | scale the target scene length with the duration (default on) |
| `adaptive_density` | multiplier on the derived target: `2` halves the scene count, `0.5` doubles it |
| `target_scene_seconds` | pin the average length instead of deriving it (density is then ignored) |

With `adaptive` on, the target average is `16 * minutes ** 0.4` seconds, clamped
to 3–90 s: 30 s → 12 s, 1 min → 16 s, 7 min → 35 s, 30 min → 62 s, 1 h → 82 s.
`adaptive_density` multiplies that (the "scene density" select in the UI):

| duration | sparse (2) | default (1) | dense (0.5) |
| --- | --- | --- | --- |
| 1 min | 2 scenes | 4 | 8 |
| 7 min | 6 | 12 | 24 |
| 1 h | 40 | 44 | 87 |
Detected cuts are then merged shortest-first until the scene count fits that
target, and scenes longer than twice the target are split, so a long static
take still becomes several captions. In practice: a 7-minute clip lands on
~12 scenes averaging 35 s. `adaptive: false` restores the old
behaviour (only `min_scene_seconds` / `max_scene_seconds` apply).

Re-detecting scenes (`oznach prepare --force`, or the media page button)
replaces the scenes, which cascades to their captions — the cached model calls
go with them.

### Outputs and caching

`outputs` holds one row per (node, subject, node hash) and doubles as the node
cache: a run that hits the cache makes no request.

**Every model node saves its own result** — a caption node writes one row per
scene, a media-level `prompt` node one row per media item. There is no "store"
node in the middle: the row *is* the result and the cache. The two sinks exist
only for data that has to live somewhere else:

| node | why |
| --- | --- |
| `store_tags` | tags must be joinable (`WHERE tag = 'bedroom'`, tag filters, tag export), so they are mirrored into the `scene_tags` table; a JSON list inside an `outputs` row cannot be indexed |
| `store_field` | copies a media-level value into `media.title` / `media.description` so the dashboard list, the media page, search, sorting and the export read a column |

Scene-scope rows are the captions shown per scene; media-scope rows show under
"Per-media results" on the media page, and the projected `title` becomes the
page heading (the file name stays as a subtitle) and the bold line in the
dashboard list.

A node's hash covers its own config, the resolved model, the pipeline-wide
system prompt/prefix, the hashes of its inputs and the rendered text — so
`{media_name}`, `{scene_index}` and the tag vocabulary are part of the key.

Prompts support these placeholders (unknown braces are left untouched, so JSON
examples are safe): `{media_path}`, `{media_name}`, `{media_kind}`,
`{media_title}`, `{duration}`, `{width}`, `{height}`, `{count}`, `{scene_index}`,
`{scene_start}`, `{scene_end}`, `{scene_duration}`, and on tag nodes `{tag_list}`
and `{max_tags}`. `template` nodes add `{a}`…`{d}`; `combine` labels know
`{index}`, `{start}`, `{end}`, `{duration}` and `{count}`.

`combine` trims long inputs: past `max_chars` (12k by default) every scene's
block is trimmed evenly so a long video still fits the context window.

Prompts are nodes: a model call has a `prompt` input that must be wired to a
`literal` or `template`. Standing instructions (`system_prompt`) and sampling
knobs (`temperature`, `max_tokens`, `model`, …) stay on the node, so editing text
is a canvas + side-panel job while the knobs are a form.

`system_prompt` lives on the pipeline and applies to every model call; a node
can set its own to override it.

`reply_prefix` is also pipeline-wide: an assistant prefill that llama.cpp
continues instead of letting the model choose its opening tokens, so the reply is
forced to start with it (the server echoes the prefill back inside the returned
text). It pins the output format and, more importantly, stops a model from
answering "I cannot fulfill this request". With thinking disabled,
`image/photomodel:FAST` refuses explicit frames on half of the samples tried and
even false-positives on a black title card; every refusal-prone request became
compliant with a prefill. Measured with `image/photomodel:FAST`, three prompts
(describe / setting / characters) × 3 frames (2 explicit, 1 anime) × 2 repeats,
count of refusals or truncated answers out of 6:

| `reply_prefix` | describe | setting | characters | avg step |
| --- | --- | --- | --- | --- |
| *(off)* | 4/6 | 4/6 | 0/6 | 1.5 s |
| `Details:` | 0/6 | 2/6 | 0/6 | 1.8 s |
| `Scene:` | 0/6 | 1/6 | 0/6 | 2.1 s |
| `People:` | 0/6 | 0/6 | 0/6 | 2.1 s |
| `The scene shows` | 0/6 | 0/6 | 0/6 | 2.1 s |

`The scene shows` is the default because it reads as a normal sentence in both
image and video nodes and does not impose a bullet/header layout. Tag nodes and
any node with its own `json_schema` never get a prefix: llama.cpp rejects a
prefill together with a grammar (HTTP 400 "Failed to initialize samplers"), and
tag nodes always run under one.

`max_side` / `max_pixels` on `image` and `video` nodes override the settings.
Downscaling is done by ffmpeg, never upscales and keeps the aspect ratio; the
resize budget is part of the frame cache path and of the node cache key, so
changing it re-captions instead of reusing old frames.

Thinking-capable models (Gemma 4, Qwen3, …) often emit their chain of thought
as the message content, which burns the token budget and cuts the caption off.
Thinking is left enabled by default. If a model dumps its reasoning into the
caption, set `disable_thinking: true` (or `OZNACH_DISABLE_THINKING=true`) to
send `chat_template_kwargs={"enable_thinking": false}`; llama.cpp ignores that
flag on models that do not support it. Each node can also override arbitrary
request fields with `extra_body`, e.g.
`{"chat_template_kwargs": {"enable_thinking": false}}`.

If a response hits the limit (`finish_reason == "length"`), the runner retries
automatically (at most 3 times): video nodes halve `max_frames` while the prompt
is close to the context window, then every node doubles `max_tokens` up to 2048.
Outputs that remain truncated are stored with their `finish_reason` and shown
with a **truncated** badge in the web UI.

### Frame size

Frames are sent at their native resolution by default. Setting `max_side` and/or
`image_max_pixels` (globally, or per step) makes ffmpeg downscale them first; the
filter only shrinks, keeps the aspect ratio and rounds to even sizes. The budget
is part of the frame cache path and of the caption cache key, so changing it
re-captions instead of silently reusing old frames.

Measured on `gemma-4-26B-A4B` (`image/photomodel:MEDIUM`, server on an RTX 3090)
with prompt caching disabled, one scene of a 1080p clip:

| budget | frame | image tokens | prompt eval (1 frame) | prompt eval (4 frames) |
| --- | --- | --- | --- | --- |
| native | 1920×1080 | 512 | 950 ms | 2550 ms |
| 1 MP | 1332×750 | 480 | 975 ms | 2440 ms |
| 0.5 MP | 954×536 | 250 | 810 ms | 1890 ms |
| 0.25 MP | 666×374 | 140 | 740 ms | 1630 ms |

Decoding is untouched (15.9 ms/token either way), so 0.5 MP buys ~0.15 s on an
image step and ~0.65 s on a 4-frame video step, i.e. well under 5 % of a scene
that also spends its time generating text. It is not free either: at 0.5 MP the
captions stop mentioning small details (a tattoo, painted toenails) that the
native frame gets. Above ~1 MP the image encoder is already saturated at 512
tokens, so `1 MP` is pure waste — pick native or 0.5 MP.

## Export schema

```jsonc
{
  "media_id": 1,
  "path": "/media/clip.mp4",
  "kind": "video",
  "duration": 12.5,
  "width": 1920,
  "height": 1080,
  "title": "a title from a media-level node",   // null unless a store_field sink ran
  "outputs": [                                   // media-level results (kind != value)
    { "node_id": "title", "node_type": "prompt", "kind": "caption", "text": "…" }
  ],
  "scenes": [
    {
      "index": 0,
      "start": 0.0,
      "end": 4.2,
      "duration": 4.2,
      "outputs": [
        {
          "node_id": "describe",
          "node_type": "image",
          "kind": "caption",
          "text": "…",
          "model": "…",
          "finish_reason": "stop"
        }
      ],
      "tags": ["night", "1girl"]
    }
  ]
}
```

## API

| method | path | purpose |
| --- | --- | --- |
| GET | `/api/health` | liveness |
| GET | `/api/schema.json` | OpenAPI document (same as `/openapi.json`) |
| GET | `/api/stats` | counts |
| GET | `/api/models` | models from llama.cpp |
| GET/PUT | `/api/pipeline` | read / replace the graph (invalid wiring → 422) |
| POST | `/api/pipeline/reset` | restore defaults |
| GET | `/api/pipeline/node-types` | node palette for the editor: ports, levels, widgets |
| GET | `/api/pipeline/levels` | resolved level of each node (run / media / scene) |
| GET | `/api/pipeline/schema` | JSON schema of the graph document |
| GET | `/api/tags` | list tags |
| GET | `/api/tags/{id}` | read one tag |
| POST | `/api/tags` | bulk upsert |
| POST | `/api/tags/one` | upsert one tag by name |
| PUT/PATCH | `/api/tags/{id}` | update a tag (partial) |
| DELETE | `/api/tags/{id}` | delete a tag |
| GET | `/api/media` | list media; filters: `status`, `kind`, `query`, `has_scenes`, `has_captions`, `caption_query`, repeatable `tag` + `tag_mode=all\|any`; paging: `limit` (default 100, max 10000) + `offset` |
| POST | `/api/media/recaption` | queue one run over `scope=all`, `missing_captions` or `media_ids` (202) |
| POST | `/api/media/prepare` | queue scene detection only over `scope=all`, `missing_scenes` or `media_ids` (202) |
| POST | `/api/media/ingest` | ingest paths synchronously |
| POST | `/api/ingest` | ingest files/directories as a job, optionally prepare + caption (202) |
| POST | `/api/caption` | caption one file by `path` (ingests it) or by `media_id` (202) |
| GET | `/api/media/{id}` | media detail with scenes |
| DELETE | `/api/media/{id}` | delete a media row |
| POST | `/api/media/{id}/prepare` | detect scenes |
| GET | `/api/media/{id}/file` | stream the original file |
| GET | `/api/scenes/{id}` | scene detail |
| GET | `/api/scenes/{id}/keyframe` | keyframe image |
| GET | `/api/scenes/{id}/frame?position=0.5` | arbitrary frame |
| POST | `/api/scenes/{id}/caption` | queue a re-caption job for one scene (202) |
| POST | `/api/media/{id}/caption` | queue a re-caption job for every scene, one at a time (202) |
| POST | `/api/jobs` | start a background job (`run`, `prepare`, `ingest`) |
| GET | `/api/jobs` | list jobs |
| GET | `/api/jobs/{id}` | job detail |
| POST | `/api/jobs/{id}/cancel` | cancel a job |
| GET | `/api/jobs/events/stream` | SSE progress events |
| GET | `/api/export?format=jsonl\|json` | export dataset |
| GET | `/api/export/schema` | JSON schema for export rows |
| DELETE | `/api/media/{id}` | forget a media item (rows + cached frames; the file is untouched) |
| POST | `/api/media/delete` | forget several: `{"media_ids": [1, 2]}` |
| GET | `/api/media/{id}/thumbnail` | first keyframe / original image |
| GET | `/api/scenes/{id}` | one scene with its `outputs` and `tags` |

### Re-running a single node

A run can be narrowed to specific nodes with `node_ids` (CLI: `--nodes`). Only
those nodes ignore the cache — their inputs are read from it, so refreshing a
title costs one request, not the four captions under it:

```bash
curl -sX POST localhost:8731/api/media/11/caption -H 'content-type: application/json' \
  -d '{"node_ids": ["title", "description"], "force": true}'
oznach run --media-ids 11 --nodes title,description --force
```

The media page puts that behind the ↻ next to each card under *Per-media
results*.

### Removing media from the library

Media is only ever referenced by path, so deleting means *forgetting*: the
database rows (media, scenes, outputs, tags), the cached keyframes/frames and
the resized stills go, the file on disk stays where it is. Re-ingesting the same
path brings the item back — with no captions. The web UI exposes it as
*Remove from library* on the media page and on the dashboard selection; the CLI
has `oznach media delete <id>`.

### Bad files

Every batch loop — ingest, prepare, caption — treats one bad file as data, not as
a crash: the file is skipped, its media row is flagged `error`, the reason lands in
the job's `result.errors` (or `X-Oznach-Skipped` for the synchronous ingest), and
the rest of the batch continues. A batch job only reports `failed` when it could
not do any work at all.

Nodes with a `json_schema` — tag nodes — always send
`chat_template_kwargs={"enable_thinking": false}`: a grammar constrains every
generated token, so a thinking model would spend the budget on prose that the
grammar then rejects.

### Bulk re-caption

The dashboard's three buttons map to one endpoint, so the target set is resolved
on the server instead of paging through ids:

```bash
# everything
curl -sX POST localhost:8731/api/media/recaption -H 'content-type: application/json' \
  -d '{"scope": "all", "force": true}'
# only media that has no captions yet
curl -sX POST localhost:8731/api/media/recaption -H 'content-type: application/json' \
  -d '{"scope": "missing_captions"}'
# an explicit selection (the dashboard's checkboxes)
curl -sX POST localhost:8731/api/media/recaption -H 'content-type: application/json' \
  -d '{"scope": "media_ids", "media_ids": [3, 6, 7]}'
```

It returns a `run` job; `GET /api/jobs/{id}` reports `total`/`done` and, at the
end, `result` with the captioned media ids and counts.

Scene detection has its own endpoint when you want the keyframes and the scene
list but no captions:

```bash
# only the media that has no scenes yet (the dashboard default)
curl -sX POST localhost:8731/api/media/prepare -H 'content-type: application/json' \
  -d '{"scope": "missing_scenes"}'
# re-detect a selection, replacing the existing scenes
curl -sX POST localhost:8731/api/media/prepare -H 'content-type: application/json' \
  -d '{"scope": "media_ids", "media_ids": [3, 9], "force": true}'
```

It returns a `prepare` job whose `result` is `{media_ids, media, scenes}`. The
dashboard exposes the same three scopes (selected / missing / all) above the
caption buttons. The media list can be
filtered with the same criteria the UI uses:

```
GET /api/media?has_captions=false
GET /api/media?caption_query=blonde&tag=bedroom&tag_mode=all
GET /api/media?tag=oral&tag=tattoo&tag_mode=any&status=ready
```

### One-shot ingest + caption

`POST /api/ingest` and `POST /api/caption` return a job id immediately and do the
work in the background. Poll `GET /api/jobs/{id}` for `status`, `done`/`total`
and, once finished, a `result`:

```bash
curl -sX POST localhost:8731/api/caption -H 'content-type: application/json' \
  -d '{"path": "/media/clips/new.mp4"}'
# {"id": 12, "kind": "ingest", "status": "queued", ...}

curl -s localhost:8731/api/jobs/12
# {"id": 12, "status": "done", "total": 5, "done": 5,
#  "result": {"media_ids": [7], "media": 1, "scenes": 5, "captions": 5}}
```

`POST /api/ingest` bodies accept `paths` (files or directories),
`recursive`, `extensions`, `prepare` (default `true`) and `caption` (default
`false`). `POST /api/caption` takes exactly one of `path` or `media_id`; with
`path` the job ingests and prepares the file first, so a single call covers media
oznach has never seen. Outputs themselves live on the media: `GET
/api/media/{id}` returns every scene with its `outputs` and tags, plus the
media-level `outputs` and the projected `title`. Job progress events are also
available as SSE on `/api/jobs/events/stream` (one `node_done`/`node_failed` per
node evaluation).

## Development

```bash
.venv/bin/python -m pytest --cov=oznach --cov-report=term-missing
oznach serve --reload        # or --watch: restart on every .py change
```

`--reload` runs uvicorn's reloader over `src/oznach/`: the CLI flags travel to
the child process as `OZNACH_*` variables (a reloaded app is re-imported, so it
cannot be handed an object), and only `.py` files are watched — the web assets
are served from disk per request, so JS/CSS edits just need a browser refresh.
Shutdown is capped at 3 s because the job event stream is a long-lived SSE
response; otherwise Ctrl-C and the reloader would wait for an open browser tab.

Tests generate their own media with ffmpeg; no network access is required. The
llama.cpp client is exercised with `httpx.MockTransport`, and the engine with a
fake chat client (keyword-routed responses, so concurrent node evaluations do not
race).

The web UI vendors `litegraph.min.js` under `src/oznach/web/vendor/` (MIT, no
build step): the canvas draws the graph and every editable field lives in a DOM
side panel built from `/api/pipeline/node-types`.

A pipeline stored by an older version (a list of `steps`) is converted to a graph
on first load by `oznach.migrate`; the converted graph is written back so the old
JSON is not lost.
