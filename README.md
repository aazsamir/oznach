# oznach

Local-first AI captioning for image and video datasets. It never uploads or
stores your media: you point it at paths that already exist on your machine and
it keeps only metadata, detected scenes, captions and tags in SQLite.

Everything runs against **llama.cpp's OpenAI-compatible API** (`/v1`), so any
multimodal GGUF model served by `llama-server` works.

## Features

- **Web UI** for browsing media, editing the pipeline, managing tags and jobs.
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
3. `OZNACH_*` environment variables

```bash
oznach config init          # write a config file
oznach config show          # show effective settings
```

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
| `allowed_roots` | `[]` | if set, only paths under these roots may be ingested |
| `host` / `port` | `127.0.0.1` / `8731` | API server binding |

## Pipeline

The pipeline is stored in the database and editable from the CLI, the API or
the web UI. The web UI has a form editor (scene detection, default models,
per-step prompt/temperature/model settings, drag-free reordering, add/duplicate/
delete steps) with a raw-JSON escape hatch behind the "raw JSON" toggle. See
`oznach pipeline show` for the default. Three step types exist:

```jsonc
{
  "name": "default",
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
      "max_frames": 4               // 4-6 keeps multi-image prompts inside a 4k context
    },
    {
      "type": "tags",
      "id": "tags",
      "prompt": "Pick tags from the allowed list…\n{tag_list}",
      "max_tags": 20,
      "allow_new_tags": false
    }
  ]
}
```

Prompts support these placeholders (unknown braces are left untouched, so JSON
examples are safe):

`{media_path}`, `{media_name}`, `{media_kind}`, `{scene_index}`, `{scene_start}`,
`{scene_end}`, `{scene_duration}`, `{captions}`, `{caption}`, `{tag_list}`,
`{max_tags}`.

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
| GET | `/api/stats` | counts |
| GET | `/api/models` | models from llama.cpp |
| GET/PUT | `/api/pipeline` | read / replace the pipeline |
| POST | `/api/pipeline/reset` | restore defaults |
| GET | `/api/tags` | list tags |
| POST | `/api/tags` | bulk upsert |
| POST | `/api/tags/one` | upsert one tag |
| DELETE | `/api/tags/{id}` | delete a tag |
| GET | `/api/media` | list media |
| POST | `/api/media/ingest` | ingest paths |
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

## Development

```bash
.venv/bin/python -m pytest --cov=oznach --cov-report=term-missing
```

Tests generate their own media with ffmpeg; no network access is required. The
llama.cpp client is exercised with `httpx.MockTransport`, and the engine with a
fake chat client.
