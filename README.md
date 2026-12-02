# oznach

Local-first AI captioning for image and video datasets. You point it at paths
that already exist on your disk — it never uploads or copies media, only
metadata, detected scenes, captions and tags go into SQLite.

All model calls use **llama.cpp's OpenAI-compatible API** (`/v1`), so any
multimodal GGUF served by `llama-server` works. Scenes are cut with ffmpeg.

- **Web UI** (`oznach serve`) — media browser, graph pipeline editor, tag
  vocabulary, background jobs with progress bar and stop button.
- **JSON API** (FastAPI) and a **CLI** (`oznach`) over the same engine.
- **Graph pipeline** — typed nodes wired on a canvas
  (`literal`, `template`, `prompt`, `image`, `video`, `tags`, `nudenet`,
  `combine`, `store_tags`, `store_field`). A node's level (*run* / *media* /
  *scene*) is derived from its wiring, so one prompt runs per scene while a
  `combine` + `prompt` pair produces a whole-video title.
- **NudeNet detection** — an optional local ONNX model (`nudenet` node) that
  flags nudity per scene, with a confidence floor and a label whitelist; its
  hits become tags you can filter on, or text a prompt can read.
- **Scene detection** with an adaptive target length, so one setting fits a
  30-second clip and a two-hour film.
- **Tag extraction** from a user-editable danbooru-style vocabulary.
- **Caching** keyed by node + inputs, so re-runs only redo what changed;
  `--force` is explicit and can be narrowed to single nodes.

## Install

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Requires `ffmpeg`/`ffprobe` on `PATH` and Python ≥ 3.11.

The `nudenet` node needs an extra (a separate ONNX model, no GPU):

```bash
uv pip install --python .venv/bin/python -e ".[dev,nsfw]"
```

## Quick start

```bash
oznach models                       # check the llama.cpp server (default :11434/v1)
oznach ingest ~/media/clips -r      # register media that is already on disk
oznach prepare                      # probe + scene detection + keyframes
oznach run                          # caption everything
oznach export --out captions.jsonl  # jsonl by default, --format json, --schema
oznach serve                        # web UI + API on http://127.0.0.1:8731
```

## CLI

| command | what it does |
| --- | --- |
| `oznach ingest <paths…>` | add local files/dirs to the library |
| `oznach prepare` | probe media, detect scenes, extract keyframes |
| `oznach run` | run the pipeline (`--media-ids`, `--nodes`, `--force`, `--limit`) |
| `oznach caption-scene <id>` | re-caption one scene |
| `oznach export` | JSONL/JSON dataset, or the output schema |
| `oznach pipeline show\|validate\|import\|export\|reset` | edit the graph |
| `oznach tags list\|add\|delete\|import\|export` | tag vocabulary |
| `oznach media list\|show\|delete` | inspect or forget media |
| `oznach jobs list\|show\|cancel` | background jobs |
| `oznach config show\|init` · `oznach stats` · `oznach models` | settings and info |
| `oznach serve` | API + web UI (`--reload` for development) |

## Configuration

Resolution order (later wins): built-in defaults → JSON config
(`$OZNACH_CONFIG`, `./oznach.json`, or `~/.config/oznach/config.json`) →
`.env` → real `OZNACH_*` environment variables.

```bash
cp .env.example .env    # every knob, commented
oznach config show      # effective settings
```

Most important keys: `llm_base_url`, `image_model`, `video_model`, `text_model`,
`concurrency`, `request_timeout`, `disable_thinking`, `max_side` /
`image_max_pixels`, `allowed_roots`, `host`/`port`, `api_token`, `cors_origins`,
`max_concurrent_jobs`.

Set `OZNACH_API_TOKEN` to require `Authorization: Bearer …` (or `X-API-Token`)
on `/api/*`; health endpoints and the OpenAPI document stay open. Single worker
only — scale by running instances with separate `data_dir`s.

## Development

```bash
.venv/bin/python -m pytest --cov=oznach --cov-report=term-missing
.venv/bin/python -m ruff check src tests
```

Tests generate their own media with ffmpeg and need no network. The frontend is
plain JS/CSS served from `src/oznach/web/` (litegraph canvas, no build step).

## Docs

Full documentation — pipeline semantics, caching, scene-detection math, frame
size benchmarks, export schema, the complete API table and operational recipes —
lives in [docs/GUIDE.md](docs/GUIDE.md).


## AI Disclaimer

This project is fully vibe-coded, use at your own risk (I'm using it to caption my own media).