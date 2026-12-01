# oznach

Local-first AI captioning for image and video datasets. It never uploads or
stores your media: you point it at paths that already exist on your machine and
it keeps only metadata, detected scenes, captions and tags in SQLite.

Everything runs against **llama.cpp's OpenAI-compatible API** (`/v1`), so any
multimodal GGUF model served by `llama-server` works.

## Features

- **Web UI** for browsing media, editing the pipeline, managing tags and jobs.
  The dashboard filters by path, status, captions (with/without, or text inside a
  caption) and tags, and re-captions a selection, everything, or only the media
  that still has no captions — one background job with a progress bar and a stop
  button.
- **JSON API** (FastAPI) and a **CLI** (`oznach`) over the same engine.
- **Scene detection** for videos with ffmpeg, with min/max scene length.
- **Pluggable captioning steps** — image, video and tag steps, each with its own
  prompt. One scene can be captioned by many prompts.
- **Tag extraction** from a predefined, user-editable danbooru-style vocabulary.
- **JSON output** with a stable schema, streamed as JSONL or JSON.
- **Long-running jobs** with progress, cancellation and restart recovery.
- Cached captions keyed by a hash of the step, so re-runs are cheap and `--force`
  is explicit.

## Install

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Requires `ffmpeg` and `ffprobe` on `PATH`.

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
| `image_model` | `image/photomodel:MEDIUM` | model id for image steps |
| `video_model` | same as image | model id for video steps |
| `text_model` | `unsloth/Qwen3.6-35B-A3B-GGUF:Q4_K_M` | model id for tag steps |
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

The pipeline is stored in the database and editable from the CLI, the API or
the web UI. The web UI has a form editor (scene detection, default models,
per-step prompt/temperature/model settings, drag-free reordering, add/duplicate/
delete steps) with a raw-JSON escape hatch behind the "raw JSON" toggle. See
`oznach pipeline show` for the default. Three step types exist:

```jsonc
{
  "name": "default",
  "system_prompt": "You are a precise visual describer…",  // every step, unless overridden
  "reply_prefix": "The scene shows",                       // assistant prefill, tag steps excluded
  "scene_detection": { "enabled": true, "threshold": 0.1, "min_scene_seconds": 1.0 },
  "steps": [
    {
      "type": "image",              // one keyframe per scene
      "id": "describe",
      "prompt": "Describe this scene in detail…",
      "frame_position": 0.5,        // 0 = start, 1 = end
      "temperature": 0.2,
      "max_tokens": 512
    },
    {
      "type": "video",              // sampled frames as one multi-image message
      "id": "video_action",
      "prompt": "These frames are samples from one scene…",
      "max_clip_seconds": 15.0,     // cap the captioned segment length
      "max_frames": 4,              // 4-6 keeps multi-image prompts inside a 4k context
      "max_pixels": 0               // per-frame budget, overrides the setting
    },
    {
      "type": "tags",
      "id": "tags",
      "prompt": "Pick tags from the allowed list…\n{tag_list}",
      "scope": "scene",            // or "media": one call for the whole video
      "max_tags": 20,
      "allow_new_tags": false
    }
  ]
}
```

A tag step runs per scene by default. `"scope": "media"` runs it once for the
whole media item instead: it gets every scene's captions (labelled
`Scene 3 (12.0s-24.5s): …`) in `{captions}`, makes a single request, and applies
the resulting tags to all scenes so per-scene views and exports are unchanged.
The raw reply is stored as a caption on the first scene, and the aggregated text
is part of the cache key — editing a caption re-runs it. Past 12k characters of
captions the blocks are trimmed evenly (with a log warning) to stay inside the
model's context window; a long video's tag prompt is otherwise easily larger than
a 4k context.

Image and video steps accept optional `max_side` and `max_pixels` fields, which
override `max_side` / `image_max_pixels` from the settings. Downscaling is done
by ffmpeg, never upscales and keeps the aspect ratio; the resize budget is part
of the frame cache path and of the caption cache key, so changing it re-captions
instead of reusing old frames.

Prompts support these placeholders (unknown braces are left untouched, so JSON
examples are safe):

`{media_path}`, `{media_name}`, `{media_kind}`, `{scene_index}`, `{scene_start}`,
`{scene_end}`, `{scene_duration}`, `{captions}`, `{caption}`, `{tag_list}`,
`{max_tags}`.

`system_prompt` lives on the pipeline and applies to every step; a step can set
its own to override it (the tag step in the default pipeline does).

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

`The scene shows` is the default because it reads as a normal sentence in every
step and does not impose a bullet/header layout. Tag steps and any step with its
own `json_schema` never get a prefix: llama.cpp rejects a prefill together with a
grammar (HTTP 400 "Failed to initialize samplers"), and tag steps always run under
one.

Steps run in order per scene; `{captions}` contains the outputs of earlier steps
when `include_previous_captions` is true. Captions are cached by a hash of the
step definition plus the resolved model, so editing a prompt or model
invalidates only that step.

Thinking-capable models (Gemma 4, Qwen3, …) often emit their chain of thought
as the message content, which burns the token budget and cuts the caption off.
Thinking is left enabled by default. If a model dumps its reasoning into the
caption, set `disable_thinking: true` (or `OZNACH_DISABLE_THINKING=true`) to
send `chat_template_kwargs={"enable_thinking": false}`; llama.cpp ignores that
flag on models that do not support it. Each step can also override arbitrary
request fields with `extra_body`, e.g.
`{"chat_template_kwargs": {"enable_thinking": false}}`.

If a response hits the limit (`finish_reason == "length"`), the runner retries
automatically (at most 3 times): video steps halve `max_frames` while the prompt
is close to the context window, then every step doubles `max_tokens` up to 2048.
Captions that remain truncated are stored with their `finish_reason` and shown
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
  "scenes": [
    {
      "index": 0,
      "start": 0.0,
      "end": 4.2,
      "duration": 4.2,
      "captions": [
        {
          "step_id": "describe",
          "method": "image",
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
| GET/PUT | `/api/pipeline` | read / replace the pipeline |
| POST | `/api/pipeline/reset` | restore defaults |
| GET | `/api/tags` | list tags |
| GET | `/api/tags/{id}` | read one tag |
| POST | `/api/tags` | bulk upsert |
| POST | `/api/tags/one` | upsert one tag by name |
| PUT/PATCH | `/api/tags/{id}` | update a tag (partial) |
| DELETE | `/api/tags/{id}` | delete a tag |
| GET | `/api/media` | list media; filters: `status`, `kind`, `query`, `has_scenes`, `has_captions`, `caption_query`, repeatable `tag` + `tag_mode=all\|any` |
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
| GET | `/api/media/{id}/thumbnail` | first keyframe / original image |

### Bad files

Every batch loop — ingest, prepare, caption — treats one bad file as data, not as
a crash: the file is skipped, its media row is flagged `error`, the reason lands in
the job's `result.errors` (or `X-Oznach-Skipped` for the synchronous ingest), and
the rest of the batch continues. A batch job only reports `failed` when it could
not do any work at all.

Steps with a `json_schema` — tag steps — always send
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
oznach has never seen. Captions themselves live on the media: `GET
/api/media/{id}` returns every scene with its captions and tags. Job progress
events are also available as SSE on `/api/jobs/events/stream`.

## Development

```bash
.venv/bin/python -m pytest --cov=oznach --cov-report=term-missing
```

Tests generate their own media with ffmpeg; no network access is required. The
llama.cpp client is exercised with `httpx.MockTransport`, and the engine with a
fake chat client.
