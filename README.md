# album-curator

**A local, three-agent pipeline that turns a folder of raw event photos into a curated set of "hero" images — with a written reason for every pick.**

Feed it 600 photos from an engagement shoot, a wedding, or a family gathering, and it produces:

- a `curated/` folder of the keeper shots, and
- `curation_report.json`, a full audit trail explaining *why* each photo was kept or dropped.

Everything is driven by three small, focused agents: **Detective** (facts), **Critic** (scores), **Director** (curation). The core design idea is simple: *let the AI do the judging, let code do the bookkeeping.*

> Why this exists: picking 200 album-print photos out of 600 manually is exhausting. This project automates it — while keeping every decision explainable.

---

## Table of contents

1. [How it works](#how-it-works)
2. [Features](#features)
3. [Prerequisites](#prerequisites)
4. [Installation](#installation)
5. [Configuration](#configuration)
6. [How to run](#how-to-run)
7. [Seed photos (the couple)](#seed-photos-the-couple)
8. [All CLI parameters](#all-cli-parameters)
9. [Tuning knobs in config.py](#tuning-knobs-in-configpy)
10. [Outputs](#outputs)
11. [File structure](#file-structure)
12. [Data flow](#data-flow)
13. [Troubleshooting](#troubleshooting)
14. [Credits](#credits)

---

## How it works

```
Raw photos folder
        │
        ▼
┌─────────────────────┐     ┌──────────────────────┐     ┌──────────────────────────┐
│ Agent 1: Detective  │────▶│ Agent 2: Critic      │────▶│ Agent 3: Director        │
│ faces + scene facts │     │ quality scores       │     │ dedup + curate heroes    │
└─────────────────────┘     └──────────────────────┘     └────────────┬─────────────┘
                                                                      │
                                                    curated/  +  curation_report.json
```

The three agents run one after another, each enriching a per-photo `record` dict:

| Agent | Job | Sees pixels? | Model |
|-------|-----|-------------|-------|
| **1. Detective** | When it was taken, who is in it, what's happening | Yes | InsightFace + Ollama vision (`qwen3-vl:8b`) |
| **2. Critic** | Scores eyes/smile/gaze/aesthetics 0–1 | Yes | Ollama vision (`qwen3-vl:8b`) |
| **3. Director** | Picks the final album, dedups, curates | No (text only) | Gemini 2.5 Flash (default) or Ollama text (`qwen2.5vl:7b`) |

### Agent 1 — Detective (`agents/agent_detective.py`)

Per photo it records only *objective facts*:

- **EXIF timestamp** — read straight from the photo's hidden metadata (free and exact). Drives moment clustering later.
- **Faces** — InsightFace detects each face and produces a numeric embedding. Faces are matched against a running list of per-person **centroids** by **cosine similarity** (`FACE_SIMILARITY_THRESHOLD = 0.45`). A match reuses the existing stable label (`Subject_0`, `Subject_1`, …); otherwise a new person is created. Centroids update with a `0.7 / 0.3` moving average so a person's tag stays stable across the whole album even as lighting and angle change.
- **Scene** — a vision-language model writes a short `scene_description`, `activity_tags`, and any `contains_text_or_signs`.

It is explicitly told *not* to judge quality. It just takes notes.

### Agent 2 — Critic (`agents/agent_critic.py`)

A second vision pass scores each photo on a 0–1 scale:

- `eyes_closed_detected` (bool)
- `face_smile_score`
- `gaze_camera_score`
- `aesthetic_score`
- `photo_critique` (one-sentence rationale)

Responses are coerced through a strict Pydantic schema, so messy model output (out-of-range scores, single-quoted keys, string-wrapped lists) is tidied up instead of crashing the run.

### Agent 3 — Director (`agents/agent_director.py`)

The editor-in-chief. Text-only: it reads the notes from Agents 1–2 and makes the final calls. Deterministic guardrails keep its judgment honest:

1. **Burst dedup (phash)** — near-identical frames (same pose taken a second apart) are collapsed via perceptual hash + Hamming distance.
2. **Time-based moments** — photos within ~30 minutes of each other belong to the same chapter (`MOMENT_GAP_SECONDS = 1800`); oversized moments are split in half.
3. **Bounded chunks** — the AI never sees more than `DIRECTOR_MAX_CHUNK_SIZE = 25` candidates at once.
4. **Category fairness** — every photo is classified (`scene` / `group` / `candid` / `posed`) and scored on its own kind of "good".
5. **Eyes-closed hard filter** — people photos with closed eyes are dropped before the AI even sees them.
6. **Per-chunk LLM curation** — the text model picks heroes with a min-picks floor and a split-and-retry + deterministic fallback for robustness.
7. **Global hero de-dup + scene cap** — near-duplicate heroes across chunk boundaries are demoted, and faceless scenery is capped at a few frames per moment.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full pipeline breakdown.

---

## Features

- **Three-agent pipeline** — Detective → Critic → Director, one job each.
- **Album-stable face re-ID** — InsightFace + cosine similarity + running centroids, so "person 3" in photo 12 is the same person as "person 3" in photo 800.
- **Couple-aware (optional)** — register the couple with seed photos; shots containing *only* them are set aside while couple-with-guests shots stay.
- **Perceptual-hash dedup** — burst frames collapse, distinct shots survive.
- **Time-based chapters** — photos are grouped into story moments automatically.
- **Category-aware scoring** — posed / candid / group / scene judged on their own merits.
- **Deterministic guardrails** — min-picks floors, eyes-closed filter, scene cap, split-and-retry fallback.
- **Explainable output** — a plain-English reason for every pick and discard.
- **Restartable** — re-run only the Director from a saved report without re-analyzing photos.
- **Private** — the pixel-heavy stages run fully on your machine.

---

## Prerequisites

- **Python 3.10+**
- **[Ollama](https://ollama.com)** running locally (`ollama serve`) with the vision model pulled:
  ```bash
  ollama pull qwen3-vl:8b
  ```
- **(Optional) Director models:**
  - Local fallback Director: `ollama pull qwen2.5vl:7b`
  - Cloud Director (default): a `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) in the environment, and `google-genai` installed (it's in `requirements.txt`).
- InsightFace downloads its model weights (`buffalo_l`) automatically on first run.

> **Models at a glance**
>
> | Where | Model | Runs on |
> |---|---|---|
> | Face re-ID (Detective) | InsightFace `buffalo_l` | local |
> | Vision (Detective + Critic) | `qwen3-vl:8b` | local (Ollama) |
> | Director (default) | Gemini 2.5 Flash | cloud |
> | Director (fallback) | `qwen2.5vl:7b` | local (Ollama) |

---

## Installation

```bash
# 1. Clone
git clone https://github.com/kobe-14/album-curator.git
cd album-curator

# 2. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Set your Gemini key for the cloud Director
cp .env.example .env             # then edit .env and add your key
```

---

## Configuration

All tuning lives in two places:

1. **`.env`** — secrets and the Gemini API key (never committed).
2. **`config.py`** — every model, threshold, weight, and prompt template.

| Env var | Used for | Default |
|---|---|---|
| `GEMINI_API_KEY` | Cloud Director (Agent 3) | unset (must be set for Gemini) |
| `GOOGLE_API_KEY` | Alias for the above | unset |

The `.env` file is loaded automatically by `config.py` (no python-dotenv dependency needed).

---

## How to run

### Basic run (local Director fallback)

```bash
python main.py \
  --input  /path/to/raw/photos \
  --output /path/to/output
```

By default the Director runs on **Gemini**. If you haven't set a `GEMINI_API_KEY`, switch the Director to the local Ollama model:

```bash
python main.py \
  --input  /path/to/raw/photos \
  --output /path/to/output \
  --director-provider ollama
```

### Run with seed photos (couple-aware)

```bash
python main.py \
  --input  /path/to/raw/photos \
  --output /path/to/output \
  --seed   /path/to/seed1.jpg /path/to/seed2.jpg
```

See [Seed photos](#seed-photos-the-couple) for details.

### Re-run only the Director (fast iteration)

```bash
python main.py \
  --output /path/to/output \
  --from-report /path/to/output/curation_report.json
```

This skips the slow vision passes (Agents 1–2) and re-curates from the saved report. Tweaking the Director's rules or switching its model then takes minutes instead of hours.

### Find one person's photos

```bash
# Optional: build or refresh the face index ahead of time (no Ollama or Gemini).
# find and curate do this themselves; only new or changed photos are processed.
python main.py index -i /path/to/photos -o /path/to/output

# Copy every photo of a person into <output>/people/<name>/{matches,review}/
python main.py find -i /path/to/photos -o /path/to/output --ref me1.jpg me2.jpg --name Alice

# After curating: search only the picks -> people/<name>/from_curated/
python main.py find -i /path/to/photos -o /path/to/output --ref me1.jpg --curated-only

# Curate only that person's photos -> people/<name>/album/
python main.py curate -i /path/to/photos -o /path/to/output --person me1.jpg me2.jpg
```

`find`, `index` and `curate` save face embeddings (biometric data) in `<output>/index/`. Remove that folder before sharing the output folder. `curate --no-index` skips it.

Reference photos must be solo (exactly one face). `matches/` holds confident matches and `review/` holds "maybe" ones. `curate --person` uses only confident matches unless you add `--include-review`.

---

## Seed photos (the couple)

**What they are:** one or more reference photos of the couple (e.g. the bride and groom). You pass them with `--seed path/to/photo.jpg` (repeat the flag or list multiple paths).

**Why use them:** to filter out "couple-only" shots — photos that contain *only* the two of them (the couple together, or a solo portrait of either partner) and no guests. These are often the private/intimate shots you'd rather not fill the album with, or that you want to handle separately.

**How it works:**

1. On startup, the Detective runs face detection on each seed image *first*, so the couple's faces become `Subject_0`, `Subject_1`, … — the earliest, most stable subject tags.
2. Every album photo is then matched against those same centroids.
3. A photo is flagged `is_couple_only = True` when **every detected face belongs to the seed couple** (both partners together, or a solo of either partner) and there are **no guest faces**.
4. The Director deterministically drops couple-only photos (`DIRECTOR_DROP_COUPLE_ONLY = True`).

**What is NOT filtered:**

- Photos where the couple appears **with other people** (guests, family, friends) → these are keepers.
- Photos with **no faces at all** (venue, decor, food, scenery) → never couple-only, always eligible.

**Requirements and gotchas:**

- You need seeds that yield **at least 2 distinct couple faces** (both partners). If fewer than 2 faces are registered, the feature logs a warning and silently disables itself (no false positives).
- Use **clear, well-lit** seed photos where each partner's face is large and unobstructed.
- The couple must be **the only people in the seed images** — a group seed photo would register guests as "the couple".
- `--seed` is **ignored when `--from-report` is used** (the Detective is skipped; `is_couple_only` is reused from the report). To recompute couple tags, run a full pipeline with `--seed`.

---

## All CLI parameters

| Flag | Description | Default |
|---|---|---|
| `--input, -i` | Directory of raw photos. Required unless `--from-report` is given. | — |
| `--output, -o` | Output directory for `curation_report.json` and `curated/`. **Required.** | — |
| `--from-report` | Skip Agents 1–2 and re-run only the Director from an existing report. | none |
| `--seed` | One or more reference images of the couple (repeatable / space-separated). | none |
| `--person` | Solo reference photo(s); curate only that person's photos. Not with `--from-report` or `--no-index`. | none |
| `--name` | With `--person`: folder name under `people/`. | from references |
| `--include-review` | With `--person`: also curate the "maybe" matches. | off |
| `--no-index` | Detect faces live and do not build or use the face index. | off |
| `--director-provider` | Backend for the Director: `ollama` or `gemini`. | `gemini` |
| `--director-model` | Text model for the Director. Overrides the provider default. | provider default |
| `--ollama-model` | Ollama vision model for Agents 1 and 2. | `qwen3-vl:8b` |
| `--ollama-url` | Ollama chat endpoint. | `http://localhost:11434/api/chat` |
| `--log-level` | Console verbosity: `DEBUG`, `INFO`, `WARNING`, `ERROR`. | `INFO` |

---

## Tuning knobs in config.py

### Moments (Agent 3 clustering)

| Constant | Meaning | Default |
|---|---|---|
| `MOMENT_GAP_SECONDS` | Gap between consecutive photos that starts a new moment. | `1800` (30 min) |
| `MOMENT_MAX_SIZE` | Moments larger than this are split in half. | `80` |
| `MOMENT_EPS_SECONDS` | Legacy DBSCAN epsilon (kept for reference). | `3600` |

### Dedup (phash)

| Constant | Meaning | Default |
|---|---|---|
| `PHASH_DUPLICATE_THRESHOLD` | Hamming distance for true burst duplicates. | `5` |
| `PHASH_DIVERSIFY_THRESHOLD` | Collapse near-duplicate **people** shots at this distance. | `16` |
| `PHASH_DIVERSIFY_THRESHOLD_SCENE` | Collapse near-duplicate **faceless scenery** shots (looser). | `18` |

### Director / curation

| Constant | Meaning | Default |
|---|---|---|
| `DIRECTOR_MAX_CHUNK_SIZE` | Max candidates per LLM batch. | `25` |
| `DIRECTOR_SHORTLIST_SIZE` | Category-diverse shortlist size per chunk. | `4` |
| `DIRECTOR_MIN_PICKS_PER_MOMENT` | Minimum hero picks enforced per moment. | `2` |
| `DIRECTOR_PICKS_PER_MOMENT_DENOMINATOR` | Scaling factor: picks ≈ moment_size / value. | `30` |
| `DIRECTOR_MAX_SCENE_PER_MOMENT` | Max faceless scene heroes per moment (0 = disabled). | `3` |
| `DIRECTOR_DROP_COUPLE_ONLY` | Deterministically drop `is_couple_only` photos. | `True` |
| `DIRECTOR_KEEP_ALL_DISTINCT` | If True, the LLM may only rank, never discard a distinct shot. Set back to True if you use a weak local Director. | `False` |

### Scoring weights (posed photos)

| Constant | Meaning | Default |
|---|---|---|
| `DIRECTOR_WEIGHT_AESTHETIC` | Aesthetic weight. | `0.50` |
| `DIRECTOR_WEIGHT_SMILE` | Smile weight. | `0.25` |
| `DIRECTOR_WEIGHT_GAZE` | Camera-gaze weight. | `0.20` |
| `DIRECTOR_WEIGHT_EYES_OPEN` | Eyes-open bonus. | `0.05` |
| `DIRECTOR_EYES_CLOSED_MULTIPLIER` | Score penalty multiplier when eyes are closed. | `0.25` |

### Detective / face re-ID

| Constant | Meaning | Default |
|---|---|---|
| `INSIGHTFACE_MODEL` | InsightFace model. | `buffalo_l` |
| `FACE_SIMILARITY_THRESHOLD` | Cosine similarity to reuse a subject tag. | `0.45` |
| `SEED_FACE_SIMILARITY_THRESHOLD` | Same threshold used for seed registration. | `0.45` |

### Models / Ollama

| Constant | Meaning | Default |
|---|---|---|
| `OLLAMA_MODEL` | Vision model for Agents 1–2. | `qwen3-vl:8b` |
| `DIRECTOR_OLLAMA_MODEL` | Local text model for the Director. | `qwen2.5vl:7b` |
| `DIRECTOR_GEMINI_MODEL` | Cloud text model for the Director. | `gemini-2.5-flash` |
| `OLLAMA_NUM_CTX` | Context window set on every Ollama request (the 4096 default silently truncates). | `16384` |
| `VLM_MAX_EDGE` | Longest edge (px) of images sent to the VLM. | `1280` |
| `OLLAMA_TEMPERATURE` | Sampling temperature for Ollama calls. | `0.1` |

---

## Outputs

Running the pipeline writes into `<output>/`:

```
<output>/
├── curation_report.json      # full audit trail
└── curated/                  # hero photo copies
    └── IMG_0123.jpg
```

`curation_report.json` structure:

```json
{
  "generated_at": "2026-08-10T...",
  "summary": {
    "total_photos": 600,
    "moments": 16,
    "picks": 284,
    "discards": 316,
    "couple_only": 42
  },
  "moments": [
    {
      "moment_id": "Moment_0",
      "photo_count": 6,
      "hero_picks": ["IMG_0008.JPG"],
      "discarded": ["IMG_0010.JPG"],
      "curation_reasoning": "The chosen photos represent the event's setting...",
      "time_range": {"earliest": "...", "latest": "..."}
    }
  ],
  "photos": [
    {
      "filename": "IMG_0008.JPG",
      "path": "/abs/path/IMG_0008.JPG",
      "decision": "pick",
      "is_hero": true,
      "moment_id": "Moment_0",
      "reasoning": "...",
      "timestamp": "...",
      "faces_present": ["Subject_0", "Subject_1"],
      "is_couple_only": false,
      "scene": {...},
      "critique": {...}
    }
  ],
  "curated_files": ["/abs/path/curated/IMG_0008.JPG"]
}
```

---

## File structure

```
album-curator/
├── main.py                      # CLI + orchestrator (wires the 3 agents)
├── config.py                    # every model, threshold, weight, prompt
├── requirements.txt             # Python dependencies
├── .env.example                 # environment template (Gemini key)
├── .gitignore
├── ARCHITECTURE.md              # deep-dive on the pipeline design
│
├── agents/                      # the three agents
│   ├── __init__.py
│   ├── agent_detective.py       # Agent 1: EXIF + InsightFace + VLM scene
│   ├── agent_critic.py          # Agent 2: quality scoring (Pydantic-validated)
│   └── agent_director.py        # Agent 3: dedup, moments, curation, report
│
└── utils/
    ├── __init__.py
    └── image_utils.py           # image I/O, EXIF, phash, Ollama/Gemini clients
```

**Where to look first:**

| What you want | Start here |
|---|---|
| Run the pipeline | `main.py` → `run_pipeline()` |
| Change thresholds / weights / prompts | `config.py` |
| Understand face re-ID | `agents/agent_detective.py` → `_assign_subject` |
| Understand dedup + moments | `agents/agent_director.py` → `deduplicate_bursts`, `cluster_moments` |
| Understand the curation LLM call | `agents/agent_director.py` → `_call_director`, `curate_moment` |
| Understand the model clients | `utils/image_utils.py` → `OllamaClient`, `GeminiClient` |

---

## Data flow

One `record` dict per photo accumulates fields as it flows through the agents:

| Stage | Fields added |
|---|---|
| Detective | `path`, `filename`, `timestamp`, `faces`, `faces_present`, `face_count`, `scene`, `is_couple_only` |
| Critic | `critique` (eyes / smile / gaze / aesthetic) |
| Director | `phash`, `is_duplicate`, `moment_id`, `moment_chunk_id`, `photo_category`, `director_combined_score`, `is_hero`, `decision`, `reasoning` |

---

## Troubleshooting

**"GEMINI_API_KEY is not set"**
The Director defaults to Gemini. Either set a key in `.env`, or run with `--director-provider ollama`.

**Ollama context overflow / truncated prompts**
`OLLAMA_NUM_CTX = 16384` is set on every request. If you still see truncation, your `config.py` batch size (`DIRECTOR_MAX_CHUNK_SIZE`) may be too high for your hardware.

**No faces found / "Fewer than 2 couple faces registered"**
Use clearer seed photos. Face detection needs visible, unobstructed faces.

**Everything is getting flagged as duplicates**
`PHASH_DUPLICATE_THRESHOLD = 5` is deliberately tight for true bursts. If legitimately different shots are being merged, lower it.

**InsightFace model download fails**
It downloads `buffalo_l` on first use. Run with network access once, or check your proxy.

---

## Credits

Inspired by the classic problem of culling thousands of photos down to an album. Thanks to the open-source projects that make it possible: [InsightFace](https://github.com/deepinsight/insightface), [Ollama](https://ollama.com), [imagehash](https://github.com/JohannesBuchner/imagehash), and Google Gemini.
