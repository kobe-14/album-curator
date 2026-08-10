# Album Curator — Architecture

A **local-first, three-agent sequential pipeline** that ingests a folder of raw
photos and produces a curated set of "hero" images plus a JSON report. The
pixel-heavy work runs locally: face recognition via InsightFace, and all vision
reasoning via a local [Ollama](https://ollama.com) server. The final, text-only
Director stage can run on a local Ollama model or on a stronger cloud text model
(Gemini) since it never touches the photos themselves. There is no database —
state flows as a single list of per-photo `record` dicts that each agent
enriches in turn.

## High-level flow

```mermaid
flowchart LR
    A[Raw photos folder] --> B[Agent 1: Detective<br/>faces + scene]
    B --> C[Agent 2: Critic<br/>quality scores]
    C --> D[Agent 3: Director<br/>dedup + curate]
    D --> E[curated/ hero copies]
    D --> F[curation_report.json]
```

## Component diagram

```mermaid
flowchart TB
    subgraph entry[main.py — orchestrator]
        M[run_pipeline]
    end

    subgraph vlm[Ollama vision model — qwen3-vl:8b]
        V1[(chat/JSON)]
    end
    subgraph txt[Director text model]
        T1[(Gemini 2.5 Flash or qwen2.5vl:7b)]
    end

    subgraph a1[Agent 1: Detective]
        IF[InsightFace re-ID]
        EX[EXIF timestamp]
        SC[VLM scene JSON]
    end

    subgraph a2[Agent 2: Critic]
        QC[VLM quality critique]
    end

    subgraph a3[Agent 3: Director]
        D1[phash burst dedup]
        D2[time-based Moments]
        D3[bounded chunks]
        D4[category + score]
        D5[eyes-closed filter]
        D6[phash diversify]
        D7[per-chunk LLM pick]
        D8[merge + global hero de-dup]
        D9[per-Moment scene cap]
        D10[report + copy heroes]
    end

    M --> a1 --> a2 --> a3
    IF -. embeddings .- EX
    SC --> V1
    QC --> V1
    D7 --> T1
    D1 --> D2 --> D3 --> D4 --> D5 --> D6 --> D7 --> D8 --> D9 --> D10
```

## Orchestration (`main.py`)

The entry point wires the three agents together and passes one growing
`records` list down the chain. Agents 1–2 share one local Ollama **vision
model** (`qwen3-vl:8b`); the **text-only Director** (Agent 3) runs on Gemini
2.5 Flash by default, with `qwen2.5vl:7b` on local Ollama as the fallback.
CLI args: `--input`, `--output`, `--seed`, `--from-report`, `--log-level`,
`--ollama-model`, `--director-provider`, `--director-model`, `--ollama-url`.

## Agent 1 — Detective (`agents/agent_detective.py`)

**Role:** local metadata + scene understanding (vision + InsightFace).

Per image it produces:

- **EXIF timestamp** — drives Moment clustering later.
- **Face detection + album-stable identity tags** — InsightFace embeddings are
  matched against running per-subject centroids by cosine similarity
  (`FACE_SIMILARITY_THRESHOLD = 0.45`); each face gets a stable `Subject_N` tag
  reused across the whole album. Centroids update with a 0.7 / 0.3 moving
  average.
- **Scene JSON** from the VLM: `scene_description`, `activity_tags`,
  `contains_text_or_signs`.
- **Couple-only flag** — when `--seed` images are provided, photos whose only
  faces belong to the seed couple are flagged `is_couple_only` (the Director
  then drops them unless disabled).

Output record keys: `path`, `filename`, `timestamp`, `faces`, `faces_present`,
`face_count`, `scene`, `is_couple_only`.

## Agent 2 — Critic (`agents/agent_critic.py`)

**Role:** per-photo quality scoring (vision only).

Given the Detective's scene context, the VLM returns a validated `critique`:

- `eyes_closed_detected` (bool)
- `face_smile_score`, `gaze_camera_score`, `aesthetic_score` (0–1)
- `photo_critique` (one-sentence rationale)

It adds a `critique` key to each record. Pydantic validators coerce messy VLM
output into the strict schema.

## Agent 3 — Director (`agents/agent_director.py`)

**Role:** the Editor-in-Chief. All curation logic lives here. Text-only — it
reasons over the JSON from Agents 1–2, not pixels (perceptual hash is the only
pixel-level signal it uses).

Pipeline (`DirectorAgent.process`):

1. **Burst dedup** (`deduplicate_bursts`) — perceptual hash (phash); frames
   within Hamming distance `PHASH_DUPLICATE_THRESHOLD = 5` are flagged
   `is_duplicate` and excluded from the LLM payload.
2. **Moment clustering** (`cluster_moments`) — sort by capture time, start a new
   Moment on any gap > `MOMENT_GAP_SECONDS = 1800`s. Oversized Moments
   (> `MOMENT_MAX_SIZE = 80`) are recursively bisected at their temporal
   midpoint.
3. **Bounded chunking** (`split_oversized_moments`) — split each Moment so no
   LLM batch exceeds `DIRECTOR_MAX_CHUNK_SIZE = 25`.
4. **Category classification** (`_photo_category`) — each photo tagged `scene`
   (0 faces), `group` (>= 4 faces), `posed` (looking at camera), or `candid`.
   Drives category-aware scoring and dedup.
5. **Deterministic scoring** (`combined_score`) — category-specific weighting
   (e.g. `scene` = aesthetic-only; `group` relaxes gaze).
6. **Eyes-closed hard filter** (`_eligible_for_director`) — any people photo
   with closed eyes is dropped before the LLM.
7. **Diversify** (`diversify_shortlist`) — collapse near-duplicate poses by
   phash. **Category-aware:** loose threshold
   (`PHASH_DIVERSIFY_THRESHOLD_SCENE = 18`) for scene-vs-scene, tight
   (`PHASH_DIVERSIFY_THRESHOLD = 16`) for anything involving people.
8. **Per-chunk LLM curation** (`curate_moment` -> `_call_director`) — the text
   LLM picks heroes per chunk with a keep-everything-distinct prompt, a
   min-picks floor, and split-and-retry + deterministic fallback for
   robustness.
9. **Merge + global hero de-dup** (`_merge_chunk_decisions`,
   `_dedup_selected_heroes`) — union picks across chunks, then demote
   near-duplicate heroes that straddled chunk/Moment boundaries.
10. **Scene cap** (`_cap_scene_heroes_per_moment`) — the one deliberate cap: at
    most `DIRECTOR_MAX_SCENE_PER_MOMENT = 3` faceless scene heroes per Moment;
    people photos are never counted or demoted here. Set to `0` to disable.
11. **Report + copy** (`build_report`, `copy_heroes`) — write
    `curation_report.json` and copy hero files into `curated/`.

## Shared utilities (`utils/image_utils.py`)

- Image I/O, EXIF extraction, VLM resize/base64 encoding
  (`VLM_MAX_EDGE = 1280`).
- phash compute + Hamming distance (via `imagehash`).
- `OllamaClient` — thin HTTP wrapper over `/api/chat` with forced-JSON mode and
  `num_ctx = 16384` (the model default of 4096 silently truncates the
  Director's multi-candidate payload).

## Configuration (`config.py`)

All thresholds, weights, prompts, and Ollama endpoints/models live here — the
three prompt templates (Detective, Critic, Director) and every tuning knob
(Moment gaps, phash thresholds, category weights, the scene cap).

## Data flow

One `record` dict per photo accumulates fields as it flows through the agents:

| Stage     | Fields added |
|-----------|--------------|
| Detective | `path`, `filename`, `timestamp`, `faces`, `faces_present`, `face_count`, `scene` |
| Critic    | `critique` (eyes / smile / gaze / aesthetic) |
| Director  | `phash`, `is_duplicate`, `moment_id`, `moment_chunk_id`, `photo_category`, `director_combined_score`, `is_hero`, `decision`, `reasoning` |

## Design characteristics

- **Local-first** — InsightFace + Ollama for all pixel work; the text-only
  Director may use a cloud model (Gemini) for stronger reasoning without ever
  receiving the photos themselves.
- **Sequential, stateless between runs** — no cache; each run re-does the VLM
  passes (the slow part), though a saved report can re-run the Director alone.
- **Deterministic scaffolding around a non-deterministic LLM** — phash dedup,
  category scoring, min-picks floors, and fallbacks bound the LLM so a flaky
  model response cannot collapse or blow up a Moment.
- **Keep-everything-distinct philosophy** for people shots, with the per-Moment
  scene cap as the only deliberate reduction.

## Running

```bash
python main.py \
  --input  /path/to/raw/photos \
  --output /path/to/output
```

Prerequisites: Ollama running (`ollama serve`) with the vision model pulled
(`qwen3-vl:8b`); the Director defaults to Gemini (set `GEMINI_API_KEY`) or can
run on local Ollama (`qwen2.5vl:7b`) with `--director-provider ollama`.
Outputs land in `<output>/curation_report.json` and `<output>/curated/`.
