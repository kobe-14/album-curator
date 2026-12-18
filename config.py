"""Central configuration for Album Curator – endpoints, thresholds, prompts."""

import os
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no external dependency).

    Parses ``KEY=VALUE`` lines and sets them in ``os.environ`` without
    overriding variables already present in the real environment.
    """
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(Path(__file__).resolve().parent / ".env")

# ---------------------------------------------------------------------------
# Paths & I/O
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif", ".heic"}
CURATED_SUBDIR = "curated"
INDEX_SUBDIR = "index"
INDEX_CHECKPOINT_EVERY = 25
REPORT_FILENAME = "curation_report.json"

# ---------------------------------------------------------------------------
# Find-person (cosine similarity on L2-normalised embeddings). The thresholds
# are starting guesses: tune them on a folder with known ground truth.
# ---------------------------------------------------------------------------
PEOPLE_SUBDIR = "people"
MATCHES_FILENAME = "matches.json"
PERSON_ALBUM_SUBDIR = "album"  # curate --person
PERSON_FROM_CURATED_SUBDIR = "from_curated"  # find --curated-only
FIND_STRONG_THRESHOLD = 0.50  # >= -> matches/
FIND_WEAK_THRESHOLD = 0.38  # >= and < STRONG -> review/
FIND_MIN_DET_SCORE = 0.60  # ignore low-confidence detections
FIND_MIN_FACE_PX = 40  # ignore faces whose shorter bbox side is smaller

# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_CHAT_ENDPOINT = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_MODEL = "qwen3-vl:8b"
DIRECTOR_OLLAMA_MODEL = "qwen2.5vl:7b"
OLLAMA_TIMEOUT_SECONDS = 180
OLLAMA_TEMPERATURE = 0.1
VLM_MAX_EDGE = 1280

# ---------------------------------------------------------------------------
# Director provider (Agent 3 is text-only: it sees candidate JSON, not images,
# so it can safely run on a stronger cloud text model). Agents 1 & 2 always
# stay on the local Ollama VLM because they need the actual pixels.
# ---------------------------------------------------------------------------
# "ollama" -> local DIRECTOR_OLLAMA_MODEL; "gemini" -> Google Gemini.
DIRECTOR_PROVIDER = "gemini"
DIRECTOR_GEMINI_MODEL = "gemini-2.5-flash"
# Read from the environment; never hardcode secrets.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
GEMINI_TIMEOUT_SECONDS = 120
GEMINI_TEMPERATURE = 0.1
# Context window. Ollama silently truncates prompts longer than this, which
# breaks the Director's multi-candidate JSON payload under the 4096 default.
OLLAMA_NUM_CTX = 16384

# ---------------------------------------------------------------------------
# Agent 1 – Detective (local InsightFace + VLM scene analysis)
# ---------------------------------------------------------------------------
INSIGHTFACE_MODEL = "buffalo_l"
INSIGHTFACE_PROVIDERS = ["CPUExecutionProvider", "CoreMLExecutionProvider"]
INSIGHTFACE_DET_SIZE = (640, 640)
FACE_SIMILARITY_THRESHOLD = 0.45

# Seed faces: photos passed via --seed define "the couple". Faces detected in
# seed images are registered first so they receive the earliest, stable subject
# tags, and every album face is matched against them. A photo whose only faces
# belong to the couple (together or a solo of either partner) is flagged
# is_couple_only and dropped by the Director. Couple + guests remain eligible.
SEED_FACE_SIMILARITY_THRESHOLD = FACE_SIMILARITY_THRESHOLD

DETECTIVE_PROMPT_TEMPLATE = (
    "Analyze this image and describe the scene context.\n"
    "Identified individuals present: {faces_present}.\n"
    "Respond ONLY with a valid JSON object matching this schema:\n"
    "{{\n"
    '  "scene_description": "1-2 sentence description of what is happening, '
    'the environment, and context",\n'
    '  "activity_tags": ["tag1", "tag2"],\n'
    '  "contains_text_or_signs": "any text read in the image or null"\n'
    "}}"
)

# ---------------------------------------------------------------------------
# Agent 2 – Critic (VLM subject & aesthetic)
# ---------------------------------------------------------------------------
CRITIC_PROMPT_TEMPLATE = (
    "You are a professional photo editor. Evaluate this image.\n"
    "Context: {scene_description}. Identified individuals: {faces_present}.\n"
    "Analyze the subjects. Are their eyes open? Are they smiling? Is the composition strong?\n"
    "Respond ONLY with a valid JSON object matching this schema:\n"
    "{{\n"
    '  "eyes_closed_detected": true/false,\n'
    '  "face_smile_score": 0.0 to 1.0,\n'
    '  "gaze_camera_score": 0.0 to 1.0,\n'
    '  "aesthetic_score": 0.0 to 1.0,\n'
    '  "photo_critique": "1 sentence explanation of why this photo is or isn\'t a keeper"\n'
    "}}"
)

# ---------------------------------------------------------------------------
# Agent 3 – Director (text-only Editor-in-Chief)
# ---------------------------------------------------------------------------
MOMENT_EPS_SECONDS = 3600
MOMENT_MIN_SAMPLES = 1
MOMENT_GAP_SECONDS = 1800
MOMENT_MAX_SIZE = 80
PHASH_DUPLICATE_THRESHOLD = 5
# People shots: collapse pose-near-duplicates. Raised from 12 to 16 because
# genuinely redundant portraits/candids of the same pose were landing at phash
# distance 14-16 and slipping into the final picks.
PHASH_DIVERSIFY_THRESHOLD = 16
# Faceless venue/decor/detail shots carry no narrative uniqueness, so we
# collapse them more aggressively than people shots: mild angle/zoom variants
# of the same object should merge instead of each surviving as "distinct".
PHASH_DIVERSIFY_THRESHOLD_SCENE = 18

# Keep-all-distinct policy: when True, the deterministic phash de-dup is the
# sole authority on what counts as a duplicate, and the Director LLM may only
# rank/label -- it can NOT discard a distinct shot. This was needed to stop the
# small local text model (qwen2.5vl:7b) from collapsing a Moment to a few
# "peak" frames and throwing away distinct shots. It is now False by default
# because the Director runs on Gemini, which is trusted to make the keep/drop
# curation calls itself (with phash burst-dedup + eyes-closed as a safety net).
# Set back to True if you switch the Director back to a weak local model.
DIRECTOR_KEEP_ALL_DISTINCT = False
# Maximum number of faceless scene shots kept per Moment after dedup. Keeps a
# couple of representative venue/decor frames instead of every angle. Set to 0
# to disable the cap entirely.
DIRECTOR_MAX_SCENE_PER_MOMENT = 3
DIRECTOR_MAX_CHUNK_SIZE = 25
# 4 so each per-chunk shortlist can reserve a slot for every photo category
# (posed / candid / group / scene) instead of only the top-scoring portraits.
DIRECTOR_SHORTLIST_SIZE = 4
DIRECTOR_MIN_PICKS_PER_MOMENT = 2
DIRECTOR_PICKS_PER_MOMENT_DENOMINATOR = 30

# When True, deterministically drop any photo flagged is_couple_only (every
# detected face belongs to the seed couple — together or a solo of either
# partner; no guests). Requires --seed images that yield >=2 subject tags;
# no-op without them.
DIRECTOR_DROP_COUPLE_ONLY = True

# Deterministic shortlist score used before the narrative Director pass.
DIRECTOR_WEIGHT_AESTHETIC = 0.50
DIRECTOR_WEIGHT_SMILE = 0.25
DIRECTOR_WEIGHT_GAZE = 0.20
DIRECTOR_WEIGHT_EYES_OPEN = 0.05
DIRECTOR_EYES_CLOSED_MULTIPLIER = 0.25

# DIRECTOR_PROMPT_TEMPLATE = (
#     "You are the Editor-in-Chief curating a photo album. Review the following "
#     "evaluations for a batch of candidate photos taken during a single event.\n"
#     "\n"
#     'Your goal is to select the best "hero" photo(s) that capture the emotion, '
#     "narrative, and aesthetic peak of the moment. Prioritize emotional resonance "
#     "over pure technical perfection, and ensure you do not pick redundant shots.\n"
#     "\n"
#     "Candidate Data: {json_payload_of_all_candidates_in_moment}\n"
#     "\n"
#     "Respond ONLY with a valid JSON object matching this schema:\n"
#     "{{\n"
#     '  "hero_picks": ["filename_A.jpg", "filename_B.jpg"],\n'
#     '  "discarded": ["filename_C.jpg"],\n'
#     '  "curation_reasoning": "A 2-3 sentence explanation of why you chose these '
#     'specific photos to tell the story of this moment."\n'
#     "}}"
# )

DIRECTOR_PROMPT_TEMPLATE = (
    "You are the Editor-in-Chief curating a photo album. Review the following "
    "evaluations for a batch of candidate photos taken during a single event.\n"
    "\n"
    "Each candidate includes fields such as: is_duplicate, phash, face_count, "
    "faces_present, is_couple_only, photo_category, scene_description, "
    "activity_tags, and a critique object with eyes_closed_detected, "
    "face_smile_score, gaze_camera_score, aesthetic_score, and photo_critique.\n"
    "\n"
    "A complete album tells the full story of the event, so you must keep the "
    "best example of EVERY distinct kind of photo, not just posed portraits. "
    "All of the following are first-class keepers, judged on their own merits:\n"
    "- posed: people looking at the camera (high gaze_camera_score).\n"
    "- candid: genuine unposed moments \u2014 eating, laughing, dancing, hugging, "
    "reacting, ritual interactions \u2014 even with low gaze_camera_score.\n"
    "- group: photos with many people (high face_count), even if not everyone "
    "looks at the camera.\n"
    "- scene: venue, decor, stage, food/table, and detail/object shots (rings, "
    "invitations, dishes) with few or no faces (face_count may be 0).\n"
    "\n"
    "Treat two photos as redundant only if they show the same subjects, pose, "
    "and framing. Do NOT treat photos as redundant merely because they share a "
    "scene, subject, or activity tag: a couple's ritual moment, their formal "
    "portrait, a wide venue shot, and a candid of guests eating are ALL "
    "separate keepers.\n"
    "\n"
    "Your job is COMPLETE COVERAGE: keep the single best frame of EVERY "
    "distinct photo. There is no target count \u2014 if there are 40 distinct "
    "shots, keep 40. Only discard a photo for one of the specific reasons "
    "below; when in doubt, KEEP it.\n"
    "\n"
    "Discard a photo ONLY if it meets one of these:\n"
    "1. DUPLICATE: it shows the same subjects, pose, and framing as another "
    "candidate you are already keeping. Keep the single best frame of that "
    "pose/setup and discard the rest. Two genuinely different shots are NOT "
    "duplicates just because they share a scene, subject, or activity tag.\n"
    "2. BLURRED: photo_critique or scene_description indicates blur, motion "
    "blur, or soft focus (there is no numeric blur score \u2014 infer it from the "
    "text). Discard regardless of aesthetic_score.\n"
    "3. EYES CLOSED: eyes_closed_detected == true AND the photo has people "
    "(face_count >= 1). No one should appear with their eyes closed in a kept "
    "photo. (Scene/detail shots with no faces are never excluded for this.)\n"
    "4. COUPLE-ONLY: is_couple_only == true. The photo contains only the seed "
    "couple — both partners together, or a solo of either partner — and no "
    "other guests. These couple/solo portraits are handled separately and must "
    "NOT be picked here. Photos where the couple (or one partner) appear WITH "
    "other people are still keepers.\n"
    "\n"
    "Everything else is a keeper, judged on its own merits:\n"
    "- Candids (eating, laughing, dancing, hugging, ritual interactions) are "
    "fully allowed \u2014 do NOT require camera gaze. Keep them unless they are a "
    "duplicate, blurred, or eyes-closed.\n"
    "- Group photos are keepers even if not everyone looks at the camera.\n"
    "- Scene/venue/decor/food/detail shots are keepers, judged purely on "
    "composition (aesthetic_score) since they have no faces.\n"
    "Do not collapse the batch to a few peak shots; represent every distinct "
    "pose, candid, grouping, and scene once with its best frame.\n"
    "\n"
    "Candidate Data: {json_payload_of_all_candidates_in_moment}\n"
    "\n"
    "Respond ONLY with a valid JSON object matching this schema. The \"type\" "
    "field must be one of: posed, candid, group, scene.\n"
    "{{\n"
    '  "hero_picks": [\n'
    '    {{"filename": "filename_A.jpg", "type": "posed"}},\n'
    '    {{"filename": "filename_B.jpg", "type": "candid"}},\n'
    '    {{"filename": "filename_C.jpg", "type": "group"}},\n'
    '    {{"filename": "filename_D.jpg", "type": "scene"}}\n'
    "  ],\n"
    '  "discarded": ["filename_E.jpg"],\n'
    '  "curation_reasoning": "A 2-3 sentence explanation of why you chose these '
    'specific photos to tell the story of this moment across the different photo '
    'types, and why the discarded ones were redundant or blurred."\n'
    "}}"
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOG_LEVEL = "INFO"


def ensure_output_dirs(output_dir: Path) -> Path:
    """Create the output directory and curated/ subfolder; return curated path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    curated = output_dir / CURATED_SUBDIR
    curated.mkdir(parents=True, exist_ok=True)
    return curated
