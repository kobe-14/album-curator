# """Agent 3 – The Director: text-only Editor-in-Chief for moment-level curation."""

# from __future__ import annotations

# import json
# import logging
# import shutil
# from datetime import datetime, timezone
# from pathlib import Path
# from typing import Any, Optional

# import numpy as np
# from pydantic import BaseModel, Field, field_validator
# from sklearn.cluster import DBSCAN

# import config
# from utils.image_utils import (
#     OllamaClient,
#     compute_phash,
#     phash_distance,
#     timestamp_to_epoch,
# )

# logger = logging.getLogger(__name__)


# class MomentCuration(BaseModel):
#     """Validated text-LLM output from the Director for one Moment."""

#     hero_picks: list[str] = Field(default_factory=list)
#     discarded: list[str] = Field(default_factory=list)
#     curation_reasoning: str = Field(default="No reasoning provided.")

#     @field_validator("hero_picks", "discarded", mode="before")
#     @classmethod
#     def _coerce_filenames(cls, value: Any) -> list[str]:
#         if value is None:
#             return []
#         if isinstance(value, str):
#             return [value]
#         if isinstance(value, list):
#             return [str(v) for v in value]
#         return []

#     @field_validator("curation_reasoning", mode="before")
#     @classmethod
#     def _coerce_reasoning(cls, value: Any) -> str:
#         if not value:
#             return "No reasoning provided."
#         return str(value).strip()


# class DirectorAgent:
#     """
#     Text-only Editor-in-Chief.

#     Deduplicates bursts with perceptual hash, clusters Moments via DBSCAN,
#     then asks the LLM to pick hero photos per Moment from Agent 1+2 JSON.
#     """

#     def __init__(
#         self,
#         ollama: Optional[OllamaClient] = None,
#         moment_eps: float = config.MOMENT_EPS_SECONDS,
#         moment_min_samples: int = config.MOMENT_MIN_SAMPLES,
#         phash_threshold: int = config.PHASH_DUPLICATE_THRESHOLD,
#         max_chunk_size: int = config.DIRECTOR_MAX_CHUNK_SIZE,
#         shortlist_size: int = config.DIRECTOR_SHORTLIST_SIZE,
#     ) -> None:
#         if max_chunk_size < 2:
#             raise ValueError("max_chunk_size must be at least 2")
#         if shortlist_size < 1 or shortlist_size > max_chunk_size:
#             raise ValueError("shortlist_size must be between 1 and max_chunk_size")

#         self.ollama = ollama or OllamaClient(model=config.DIRECTOR_OLLAMA_MODEL)
#         self.moment_eps = moment_eps
#         self.moment_min_samples = moment_min_samples
#         self.phash_threshold = phash_threshold
#         self.max_chunk_size = max_chunk_size
#         self.shortlist_size = shortlist_size

#     # ------------------------------------------------------------------
#     # Pre-processing: phash dedup + DBSCAN moments
#     # ------------------------------------------------------------------

#     def deduplicate_bursts(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
#         """
#         Flag near-duplicates via perceptual hash.

#         Keeps the first non-duplicate as canonical; later near-matches are
#         marked ``is_duplicate`` so they are excluded from the LLM payload.
#         """
#         for record in records:
#             path = Path(record["path"])
#             record["phash"] = compute_phash(path)
#             record["is_duplicate"] = False
#             record["duplicate_of"] = None

#         n = len(records)
#         for i in range(n):
#             if records[i].get("is_duplicate"):
#                 continue
#             ha = records[i].get("phash")
#             if not ha:
#                 continue
#             for j in range(i + 1, n):
#                 if records[j].get("is_duplicate"):
#                     continue
#                 hb = records[j].get("phash")
#                 if not hb:
#                     continue
#                 if phash_distance(ha, hb) <= self.phash_threshold:
#                     records[j]["is_duplicate"] = True
#                     records[j]["duplicate_of"] = records[i]["filename"]

#         dup_count = sum(1 for r in records if r.get("is_duplicate"))
#         logger.info("Director: flagged %d burst duplicate(s)", dup_count)
#         return records

#     def cluster_moments(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
#         """Assign each record a ``moment_id`` using DBSCAN on EXIF timestamps."""
#         if not records:
#             return records

#         epochs = np.array(
#             [
#                 [timestamp_to_epoch(r.get("timestamp"), fallback=float(i))]
#                 for i, r in enumerate(records)
#             ],
#             dtype=np.float64,
#         )

#         clustering = DBSCAN(
#             eps=self.moment_eps,
#             min_samples=self.moment_min_samples,
#             metric="euclidean",
#         ).fit(epochs)

#         label_to_moment: dict[int, str] = {}
#         next_id = 0
#         for label in clustering.labels_:
#             label_int = int(label)
#             if label_int not in label_to_moment:
#                 prefix = "Moment_noise" if label_int == -1 else "Moment"
#                 label_to_moment[label_int] = f"{prefix}_{next_id}"
#                 next_id += 1

#         for record, label in zip(records, clustering.labels_):
#             record["moment_id"] = label_to_moment[int(label)]

#         unique = sorted({r["moment_id"] for r in records})
#         logger.info(
#             "Director: clustered %d photo(s) into %d Moment(s)",
#             len(records),
#             len(unique),
#         )
#         return records

#     @staticmethod
#     def _record_epoch(record: dict[str, Any], fallback: float = 0.0) -> float:
#         """Return capture time, falling back to file modification time."""
#         epoch = timestamp_to_epoch(record.get("timestamp"), fallback=float("nan"))
#         if not np.isnan(epoch):
#             return epoch
#         try:
#             return Path(record["path"]).stat().st_mtime
#         except (KeyError, OSError):
#             return fallback

#     def _bisect_by_time(
#         self,
#         moment_id: str,
#         records: list[dict[str, Any]],
#         split_path: str = "0",
#     ) -> list[list[dict[str, Any]]]:
#         """
#         Recursively bisect an oversized Moment at its temporal midpoint.

#         Equal timestamps can make a midpoint partition degenerate; in that case
#         the time-sorted list is split at its median index to guarantee progress.
#         """
#         ordered = sorted(
#             records,
#             key=lambda record: (
#                 self._record_epoch(record),
#                 record.get("filename", ""),
#             ),
#         )
#         if len(ordered) <= self.max_chunk_size:
#             return [ordered]

#         epochs = [self._record_epoch(record, float(i)) for i, record in enumerate(ordered)]
#         midpoint = (epochs[0] + epochs[-1]) / 2.0
#         left = [record for record, epoch in zip(ordered, epochs) if epoch <= midpoint]
#         right = [record for record, epoch in zip(ordered, epochs) if epoch > midpoint]

#         if not left or not right:
#             median = len(ordered) // 2
#             left, right = ordered[:median], ordered[median:]

#         logger.warning(
#             "Director: splitting oversized %s chunk %s (%d photos) at time midpoint "
#             "into %d + %d; hard cap=%d",
#             moment_id,
#             split_path,
#             len(ordered),
#             len(left),
#             len(right),
#             self.max_chunk_size,
#         )
#         return self._bisect_by_time(moment_id, left, f"{split_path}L") + self._bisect_by_time(
#             moment_id,
#             right,
#             f"{split_path}R",
#         )

#     def split_oversized_moments(
#         self,
#         records: list[dict[str, Any]],
#     ) -> dict[str, list[list[dict[str, Any]]]]:
#         """Post-process DBSCAN Moments so no Director chunk exceeds the hard cap."""
#         moments: dict[str, list[dict[str, Any]]] = {}
#         for record in records:
#             moments.setdefault(record["moment_id"], []).append(record)

#         chunks_by_moment: dict[str, list[list[dict[str, Any]]]] = {}
#         for moment_id, members in moments.items():
#             chunks = self._bisect_by_time(moment_id, members)
#             chunks_by_moment[moment_id] = chunks
#             for index, chunk in enumerate(chunks):
#                 chunk_id = f"{moment_id}_Chunk_{index}"
#                 for record in chunk:
#                     record["moment_chunk_id"] = chunk_id

#             if len(chunks) > 1:
#                 logger.warning(
#                     "Director: %s contained %d photos and was divided into %d "
#                     "bounded chunks",
#                     moment_id,
#                     len(members),
#                     len(chunks),
#                 )

#         return chunks_by_moment

#     @staticmethod
#     def _score_value(critique: dict[str, Any], key: str) -> float:
#         try:
#             return max(0.0, min(1.0, float(critique.get(key) or 0.0)))
#         except (TypeError, ValueError):
#             return 0.0

#     def combined_score(self, record: dict[str, Any]) -> float:
#         """Multi-factor deterministic score used only to build bounded shortlists."""
#         critique = record.get("critique") or {}
#         eyes_closed = bool(critique.get("eyes_closed_detected", False))
#         score = (
#             self._score_value(critique, "aesthetic_score")
#             * config.DIRECTOR_WEIGHT_AESTHETIC
#             + self._score_value(critique, "face_smile_score")
#             * config.DIRECTOR_WEIGHT_SMILE
#             + self._score_value(critique, "gaze_camera_score")
#             * config.DIRECTOR_WEIGHT_GAZE
#             + (0.0 if eyes_closed else 1.0) * config.DIRECTOR_WEIGHT_EYES_OPEN
#         )
#         if eyes_closed:
#             score *= config.DIRECTOR_EYES_CLOSED_MULTIPLIER
#         return round(score, 6)

#     def shortlist_chunk(
#         self,
#         candidates: list[dict[str, Any]],
#     ) -> list[dict[str, Any]]:
#         """Select the strongest diverse candidates from one bounded chunk."""
#         for record in candidates:
#             record["director_combined_score"] = self.combined_score(record)
#             record["shortlisted_for_director"] = False

#         ranked = sorted(
#             candidates,
#             key=lambda record: (
#                 record["director_combined_score"],
#                 self._record_epoch(record),
#                 record.get("filename", ""),
#             ),
#             reverse=True,
#         )
#         shortlist = ranked[: self.shortlist_size]
#         for record in shortlist:
#             record["shortlisted_for_director"] = True
#         return shortlist

#     # ------------------------------------------------------------------
#     # LLM evaluation per Moment
#     # ------------------------------------------------------------------

#     @staticmethod
#     def _candidate_payload(record: dict[str, Any]) -> dict[str, Any]:
#         scene = record.get("scene") or {}
#         critique = record.get("critique") or {}
#         return {
#             "filename": record["filename"],
#             "timestamp": record.get("timestamp"),
#             "faces_present": record.get("faces_present", []),
#             "face_count": record.get("face_count", 0),
#             "scene_description": scene.get("scene_description"),
#             "activity_tags": scene.get("activity_tags", []),
#             "contains_text_or_signs": scene.get("contains_text_or_signs"),
#             "eyes_closed_detected": critique.get("eyes_closed_detected"),
#             "face_smile_score": critique.get("face_smile_score"),
#             "gaze_camera_score": critique.get("gaze_camera_score"),
#             "aesthetic_score": critique.get("aesthetic_score"),
#             "photo_critique": critique.get("photo_critique"),
#             "combined_shortlist_score": record.get("director_combined_score"),
#             "moment_chunk_id": record.get("moment_chunk_id"),
#         }

#     def _build_prompt(self, candidates: list[dict[str, Any]]) -> str:
#         payload = [self._candidate_payload(c) for c in candidates]
#         json_payload = json.dumps(payload, indent=2, ensure_ascii=False)
#         return config.DIRECTOR_PROMPT_TEMPLATE.format(
#             json_payload_of_all_candidates_in_moment=json_payload,
#         )

#     def _fallback_curation(
#         self,
#         candidates: list[dict[str, Any]],
#         failure_reason: str,
#     ) -> MomentCuration:
#         """Use the multi-factor score within a bounded retry partition."""
#         if not candidates:
#             return MomentCuration(curation_reasoning="No candidates in moment.")

#         ranked = sorted(
#             candidates,
#             key=lambda record: (
#                 record.get("director_combined_score", self.combined_score(record)),
#                 record.get("filename", ""),
#             ),
#             reverse=True,
#         )
#         hero = ranked[0]["filename"]
#         discarded = [r["filename"] for r in ranked[1:]]
#         return MomentCuration(
#             hero_picks=[hero],
#             discarded=discarded,
#             curation_reasoning=(
#                 "Director retry partition could not be evaluated by Ollama "
#                 f"({failure_reason}). Selected its strongest precomputed shortlist "
#                 "candidate using the combined aesthetic, expression, gaze, and "
#                 "eyes-open score."
#             ),
#         )

#     def _reconcile_curation(
#         self,
#         curation: MomentCuration,
#         candidates: list[dict[str, Any]],
#     ) -> MomentCuration:
#         """Ensure every candidate filename appears in hero_picks or discarded."""
#         known_ordered = list(dict.fromkeys(c["filename"] for c in candidates))
#         known = set(known_ordered)
#         heroes = list(dict.fromkeys(f for f in curation.hero_picks if f in known))
#         discarded = list(
#             dict.fromkeys(
#                 f for f in curation.discarded if f in known and f not in heroes
#             )
#         )

#         assigned = set(heroes) | set(discarded)
#         for filename in known_ordered:
#             if filename not in assigned:
#                 if not heroes:
#                     heroes.append(filename)
#                 else:
#                     discarded.append(filename)

#         if not heroes and known:
#             # Never leave a moment without a hero
#             fallback = known_ordered[0]
#             heroes = [fallback]
#             discarded = [f for f in discarded if f != fallback]

#         return MomentCuration(
#             hero_picks=heroes,
#             discarded=discarded,
#             curation_reasoning=curation.curation_reasoning,
#         )

#     def _call_director(
#         self,
#         batch_id: str,
#         candidates: list[dict[str, Any]],
#     ) -> MomentCuration:
#         """Make one bounded Director call; exceptions propagate to retry logic."""
#         if not candidates:
#             return MomentCuration(curation_reasoning=f"No candidates for {batch_id}.")
#         if len(candidates) > self.max_chunk_size:
#             raise ValueError(
#                 f"Director batch {batch_id} has {len(candidates)} candidates; "
#                 f"hard cap is {self.max_chunk_size}"
#             )

#         if len(candidates) == 1:
#             only = candidates[0]["filename"]
#             return MomentCuration(
#                 hero_picks=[only],
#                 discarded=[],
#                 curation_reasoning=(
#                     f"Only one unique candidate in {batch_id}; selected automatically."
#                 ),
#             )

#         prompt = self._build_prompt(candidates)
#         raw = self.ollama.chat_json(prompt, image_b64=None)
#         curation = MomentCuration.model_validate(raw)
#         return self._reconcile_curation(curation, candidates)

#     def _split_retry_once(
#         self,
#         batch_id: str,
#         candidates: list[dict[str, Any]],
#         initial_error: Exception,
#     ) -> MomentCuration:
#         """
#         Halve a failed batch and retry each half once.

#         Failed halves fall back independently, preserving multiple temporal
#         representatives instead of collapsing an entire Moment to one score.
#         """
#         ordered = sorted(
#             candidates,
#             key=lambda record: (
#                 self._record_epoch(record),
#                 record.get("filename", ""),
#             ),
#         )
#         midpoint = len(ordered) // 2
#         partitions = [ordered[:midpoint], ordered[midpoint:]]
#         partitions = [partition for partition in partitions if partition]

#         logger.warning(
#             "Director: %s failed (%s). Splitting %d candidates into retry "
#             "partitions of %s; each partition will be retried once",
#             batch_id,
#             initial_error,
#             len(candidates),
#             [len(partition) for partition in partitions],
#         )

#         decisions: list[MomentCuration] = []
#         for index, partition in enumerate(partitions):
#             retry_id = f"{batch_id}_Retry_{index}"
#             try:
#                 decisions.append(self._call_director(retry_id, partition))
#             except Exception as retry_error:
#                 logger.error(
#                     "Director: retry failed for %s: %s; using bounded "
#                     "multi-factor fallback",
#                     retry_id,
#                     retry_error,
#                 )
#                 decisions.append(
#                     self._fallback_curation(partition, str(retry_error))
#                 )

#         heroes: list[str] = []
#         reasoning: list[str] = []
#         for decision in decisions:
#             for filename in decision.hero_picks:
#                 if filename not in heroes:
#                     heroes.append(filename)
#             reasoning.append(decision.curation_reasoning)

#         all_filenames = [record["filename"] for record in candidates]
#         discarded = [filename for filename in all_filenames if filename not in heroes]
#         combined = MomentCuration(
#             hero_picks=heroes,
#             discarded=discarded,
#             curation_reasoning=(
#                 f"The primary Director pass for {batch_id} failed and was retried "
#                 "as two smaller temporal partitions. "
#                 + " ".join(reasoning)
#             ),
#         )
#         return self._reconcile_curation(combined, candidates)

#     def curate_moment(
#         self,
#         moment_id: str,
#         finalists: list[dict[str, Any]],
#         all_candidates: Optional[list[dict[str, Any]]] = None,
#     ) -> MomentCuration:
#         """Run the final narrative pass with one split-and-retry safety layer."""
#         decision_scope = all_candidates or finalists
#         if not finalists:
#             return MomentCuration(curation_reasoning=f"No candidates for {moment_id}.")

#         try:
#             decision = self._call_director(moment_id, finalists)
#         except Exception as exc:
#             decision = self._split_retry_once(moment_id, finalists, exc)

#         return self._reconcile_curation(decision, decision_scope)

#     def _bounded_final_pool(
#         self,
#         moment_id: str,
#         shortlists: list[list[dict[str, Any]]],
#     ) -> list[dict[str, Any]]:
#         """
#         Merge per-chunk shortlists without ever exceeding the Director hard cap.

#         Round-robin selection preserves temporal representation before using
#         lower-ranked candidates from any one chunk.
#         """
#         ranked_shortlists = [
#             sorted(
#                 shortlist,
#                 key=lambda record: record.get(
#                     "director_combined_score",
#                     self.combined_score(record),
#                 ),
#                 reverse=True,
#             )
#             for shortlist in shortlists
#             if shortlist
#         ]
#         flattened_count = sum(len(shortlist) for shortlist in ranked_shortlists)
#         if flattened_count <= self.max_chunk_size:
#             return [record for shortlist in ranked_shortlists for record in shortlist]

#         logger.warning(
#             "Director: %s produced %d shortlist finalists, above hard cap %d; "
#             "reducing with temporal round-robin selection",
#             moment_id,
#             flattened_count,
#             self.max_chunk_size,
#         )

#         pool: list[dict[str, Any]] = []
#         rank = 0
#         while len(pool) < self.max_chunk_size:
#             added = False
#             for shortlist in ranked_shortlists:
#                 if rank < len(shortlist):
#                     pool.append(shortlist[rank])
#                     added = True
#                     if len(pool) == self.max_chunk_size:
#                         break
#             if not added:
#                 break
#             rank += 1
#         return pool

#     # ------------------------------------------------------------------
#     # Report + copy
#     # ------------------------------------------------------------------

#     def apply_curation(
#         self,
#         records: list[dict[str, Any]],
#         moment_decisions: dict[str, MomentCuration],
#     ) -> list[dict[str, Any]]:
#         """Stamp decision / reasoning fields onto every record."""
#         for record in records:
#             moment_id = record.get("moment_id", "unknown")
#             decision = moment_decisions.get(moment_id)

#             if record.get("is_duplicate"):
#                 record["decision"] = "discard"
#                 record["is_hero"] = False
#                 record["reasoning"] = (
#                     f"Discarded as near-duplicate of {record.get('duplicate_of')}; "
#                     "excluded from Editor-in-Chief context to avoid redundant picks."
#                 )
#                 continue

#             if decision is None:
#                 record["decision"] = "discard"
#                 record["is_hero"] = False
#                 record["reasoning"] = "No Director decision for this moment."
#                 continue

#             filename = record["filename"]
#             is_hero = filename in decision.hero_picks
#             record["is_hero"] = is_hero
#             record["decision"] = "pick" if is_hero else "discard"
#             record["reasoning"] = decision.curation_reasoning
#             record["moment_curation"] = decision.model_dump()

#         return records

#     def build_report(
#         self,
#         records: list[dict[str, Any]],
#         moment_decisions: dict[str, MomentCuration],
#     ) -> dict[str, Any]:
#         moments_summary = []
#         for moment_id in sorted(moment_decisions.keys()):
#             decision = moment_decisions[moment_id]
#             members = [r for r in records if r.get("moment_id") == moment_id]
#             timestamps = [r.get("timestamp") for r in members if r.get("timestamp")]
#             chunk_ids = {
#                 r.get("moment_chunk_id")
#                 for r in members
#                 if r.get("moment_chunk_id")
#             }
#             moments_summary.append(
#                 {
#                     "moment_id": moment_id,
#                     "photo_count": len(members),
#                     "chunk_count": len(chunk_ids),
#                     "director_finalist_count": sum(
#                         1 for r in members if r.get("sent_to_final_director")
#                     ),
#                     "hero_picks": decision.hero_picks,
#                     "discarded": decision.discarded,
#                     "curation_reasoning": decision.curation_reasoning,
#                     "time_range": {
#                         "earliest": min(timestamps) if timestamps else None,
#                         "latest": max(timestamps) if timestamps else None,
#                     },
#                 }
#             )

#         photos = []
#         for record in records:
#             scene = record.get("scene") or {}
#             critique = record.get("critique") or {}
#             photos.append(
#                 {
#                     "filename": record["filename"],
#                     "path": record["path"],
#                     "decision": record.get("decision", "discard"),
#                     "is_hero": record.get("is_hero", False),
#                     "moment_id": record.get("moment_id"),
#                     "moment_chunk_id": record.get("moment_chunk_id"),
#                     "reasoning": record.get("reasoning", ""),
#                     "timestamp": record.get("timestamp"),
#                     "phash": record.get("phash"),
#                     "is_duplicate": record.get("is_duplicate", False),
#                     "duplicate_of": record.get("duplicate_of"),
#                     "faces_present": record.get("faces_present", []),
#                     "face_count": record.get("face_count", 0),
#                     "director_combined_score": record.get("director_combined_score"),
#                     "shortlisted_for_director": record.get(
#                         "shortlisted_for_director",
#                         False,
#                     ),
#                     "sent_to_final_director": record.get(
#                         "sent_to_final_director",
#                         False,
#                     ),
#                     "scene": scene,
#                     "critique": critique,
#                 }
#             )

#         picks = [p for p in photos if p["decision"] == "pick"]
#         discards = [p for p in photos if p["decision"] == "discard"]

#         return {
#             "generated_at": datetime.now(timezone.utc).isoformat(),
#             "summary": {
#                 "total_photos": len(photos),
#                 "moments": len(moments_summary),
#                 "picks": len(picks),
#                 "discards": len(discards),
#             },
#             "moments": moments_summary,
#             "photos": photos,
#         }

#     def copy_heroes(self, records: list[dict[str, Any]], curated_dir: Path) -> list[Path]:
#         copied: list[Path] = []
#         for record in records:
#             if not record.get("is_hero"):
#                 continue
#             src = Path(record["path"])
#             dest = curated_dir / src.name
#             if dest.exists():
#                 dest = curated_dir / f"{src.stem}_{record.get('moment_id', 'hero')}{src.suffix}"
#             shutil.copy2(src, dest)
#             copied.append(dest)
#             logger.info("Copied hero → %s", dest)
#         return copied

#     def process(
#         self,
#         records: list[dict[str, Any]],
#         output_dir: Path,
#     ) -> dict[str, Any]:
#         """
#         Full Director pipeline:
#         dedup → DBSCAN → bounded chunks → shortlist → final LLM → report.
#         """
#         logger.info("Director: consolidating %d record(s)", len(records))
#         self.deduplicate_bursts(records)
#         self.cluster_moments(records)
#         chunks_by_moment = self.split_oversized_moments(records)

#         moment_decisions: dict[str, MomentCuration] = {}
#         for moment_id in sorted(chunks_by_moment.keys()):
#             chunks = chunks_by_moment[moment_id]
#             members = [record for chunk in chunks for record in chunk]
#             all_candidates = [
#                 record for record in members if not record.get("is_duplicate")
#             ]
#             if not all_candidates:
#                 all_candidates = members

#             if len(chunks) == 1 and len(all_candidates) <= self.max_chunk_size:
#                 finalists = all_candidates
#                 for record in finalists:
#                     record["director_combined_score"] = self.combined_score(record)
#                     record["shortlisted_for_director"] = True
#             else:
#                 shortlists: list[list[dict[str, Any]]] = []
#                 for chunk_index, chunk in enumerate(chunks):
#                     chunk_candidates = [
#                         record for record in chunk if not record.get("is_duplicate")
#                     ]
#                     if not chunk_candidates:
#                         continue
#                     shortlist = self.shortlist_chunk(chunk_candidates)
#                     shortlists.append(shortlist)
#                     logger.info(
#                         "Director: %s chunk %d shortlisted %d of %d candidates",
#                         moment_id,
#                         chunk_index,
#                         len(shortlist),
#                         len(chunk_candidates),
#                     )
#                 finalists = self._bounded_final_pool(moment_id, shortlists)

#             for record in members:
#                 record["sent_to_final_director"] = False
#             for record in finalists:
#                 record["sent_to_final_director"] = True

#             logger.info(
#                 "Director curating %s (%d finalists from %d unique candidates "
#                 "across %d bounded chunks)",
#                 moment_id,
#                 len(finalists),
#                 len(all_candidates),
#                 len(chunks),
#             )
#             moment_decisions[moment_id] = self.curate_moment(
#                 moment_id,
#                 finalists,
#                 all_candidates=all_candidates,
#             )

#         self.apply_curation(records, moment_decisions)

#         curated_dir = config.ensure_output_dirs(output_dir)
#         report = self.build_report(records, moment_decisions)
#         copied = self.copy_heroes(records, curated_dir)
#         report["curated_files"] = [str(p) for p in copied]

#         report_path = output_dir / config.REPORT_FILENAME
#         with report_path.open("w", encoding="utf-8") as fh:
#             json.dump(report, fh, indent=2, ensure_ascii=False)
#         logger.info("Wrote curation report → %s", report_path)

#         logger.info(
#             "Director complete: %d pick(s), %d discard(s)",
#             report["summary"]["picks"],
#             report["summary"]["discards"],
#         )
#         return report

"""Agent 3 – The Director: text-only Editor-in-Chief for moment-level curation."""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, Field, field_validator

import config
from utils.image_utils import (
    OllamaClient,
    compute_phash,
    phash_distance,
    timestamp_to_epoch,
)

logger = logging.getLogger(__name__)


class MomentCuration(BaseModel):
    """Validated text-LLM output from the Director for one Moment."""

    hero_picks: list[str] = Field(default_factory=list)
    discarded: list[str] = Field(default_factory=list)
    curation_reasoning: str = Field(default="No reasoning provided.")

    @staticmethod
    def _extract_filename(item: Any) -> str:
        """Pull a bare filename out of a string or a structured pick object.

        The Director prompt asks for hero_picks as objects like
        ``{"filename": "IMG.jpg", "type": "posed"}``. Small models comply, so
        we must unwrap the ``filename`` field instead of stringifying the whole
        dict (which would produce ``"{'filename': 'IMG.jpg', ...}"`` and break
        both the reasoning cross-check and filename reconciliation).
        """
        if isinstance(item, dict):
            for key in ("filename", "file", "name", "path"):
                candidate = item.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    return candidate.strip()
            return ""
        return str(item).strip()

    @field_validator("hero_picks", "discarded", mode="before")
    @classmethod
    def _coerce_filenames(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, (str, dict)):
            value = [value]
        if isinstance(value, list):
            names = [cls._extract_filename(v) for v in value]
            return [name for name in names if name]
        return []

    @field_validator("curation_reasoning", mode="before")
    @classmethod
    def _coerce_reasoning(cls, value: Any) -> str:
        if not value:
            return "No reasoning provided."
        return str(value).strip()

class DirectorAgent:
    """
    Text-only Editor-in-Chief.

    Deduplicates bursts with perceptual hash, clusters Moments by time-gap
    on EXIF timestamps, then asks the LLM to pick hero photos per Moment
    from Agent 1+2 JSON.
    """

    def __init__(
        self,
        ollama: Optional[OllamaClient] = None,
        moment_eps: float = config.MOMENT_EPS_SECONDS,
        moment_min_samples: int = config.MOMENT_MIN_SAMPLES,
        moment_gap_seconds: float = config.MOMENT_GAP_SECONDS,
        moment_max_size: int = config.MOMENT_MAX_SIZE,
        phash_threshold: int = config.PHASH_DUPLICATE_THRESHOLD,
        phash_diversify_threshold: int = config.PHASH_DIVERSIFY_THRESHOLD,
        phash_diversify_threshold_scene: int = config.PHASH_DIVERSIFY_THRESHOLD_SCENE,
        max_scene_per_moment: int = config.DIRECTOR_MAX_SCENE_PER_MOMENT,
        keep_all_distinct: bool = config.DIRECTOR_KEEP_ALL_DISTINCT,
        drop_couple_only: bool = config.DIRECTOR_DROP_COUPLE_ONLY,
        max_chunk_size: int = config.DIRECTOR_MAX_CHUNK_SIZE,
        shortlist_size: int = config.DIRECTOR_SHORTLIST_SIZE,
        min_picks_per_moment: int = config.DIRECTOR_MIN_PICKS_PER_MOMENT,
        picks_per_moment_denominator: int = config.DIRECTOR_PICKS_PER_MOMENT_DENOMINATOR,
    ) -> None:
        if max_chunk_size < 2:
            raise ValueError("max_chunk_size must be at least 2")
        if shortlist_size < 1 or shortlist_size > max_chunk_size:
            raise ValueError("shortlist_size must be between 1 and max_chunk_size")
        if min_picks_per_moment < 1:
            raise ValueError("min_picks_per_moment must be at least 1")
        if picks_per_moment_denominator < 1:
            raise ValueError("picks_per_moment_denominator must be at least 1")
        if max_scene_per_moment < 0:
            raise ValueError("max_scene_per_moment must be non-negative")

        self.ollama = ollama or OllamaClient(model=config.DIRECTOR_OLLAMA_MODEL)
        self.moment_eps = moment_eps
        self.moment_min_samples = moment_min_samples
        self.moment_gap_seconds = moment_gap_seconds
        self.moment_max_size = moment_max_size
        self.phash_threshold = phash_threshold
        self.phash_diversify_threshold = phash_diversify_threshold
        self.phash_diversify_threshold_scene = phash_diversify_threshold_scene
        self.max_scene_per_moment = max_scene_per_moment
        self.keep_all_distinct = keep_all_distinct
        self.drop_couple_only = drop_couple_only
        self.max_chunk_size = max_chunk_size
        self.shortlist_size = shortlist_size
        self.min_picks_per_moment = min_picks_per_moment
        self.picks_per_moment_denominator = picks_per_moment_denominator

    # ------------------------------------------------------------------
    # Pre-processing: phash dedup + time-gap moments
    # ------------------------------------------------------------------

    def deduplicate_bursts(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Flag near-duplicates via perceptual hash.

        Keeps the first non-duplicate as canonical; later near-matches are
        marked ``is_duplicate`` so they are excluded from the LLM payload.
        """
        for record in records:
            path = Path(record["path"])
            record["phash"] = compute_phash(path)
            record["is_duplicate"] = False
            record["duplicate_of"] = None

        n = len(records)
        for i in range(n):
            if records[i].get("is_duplicate"):
                continue
            ha = records[i].get("phash")
            if not ha:
                continue
            for j in range(i + 1, n):
                if records[j].get("is_duplicate"):
                    continue
                hb = records[j].get("phash")
                if not hb:
                    continue
                if phash_distance(ha, hb) <= self.phash_threshold:
                    records[j]["is_duplicate"] = True
                    records[j]["duplicate_of"] = records[i]["filename"]

        dup_count = sum(1 for r in records if r.get("is_duplicate"))
        logger.info("Director: flagged %d burst duplicate(s)", dup_count)
        return records

    def cluster_moments(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Group records into Moments using a gap-based split on EXIF timestamps.

        Records are sorted by capture time and split whenever the gap between
        consecutive records exceeds ``moment_gap_seconds``. Any resulting Moment
        that is still larger than ``moment_max_size`` is recursively split in
        half at its temporal midpoint, so the Director never sees a single
        bucket of 192 photos and never has to time-bisect on its own.

        This replaces the previous DBSCAN(eps=3600) approach which, on dense
        albums over several hours, connected everything into one giant Moment
        via density-reachability and hid the actual event structure from the
        LLM (it then saw 25 near-duplicates of the same pose and picked the
        peak, throwing away the ceremony, portraits, and dinner as "redundant").
        """
        if not records:
            return records

        ordered = sorted(
            records,
            key=lambda record: (
                self._record_epoch(record, fallback=float("inf")),
                record.get("filename", ""),
            ),
        )
        groups: list[list[dict[str, Any]]] = [[ordered[0]]]
        for prev, current in zip(ordered, ordered[1:]):
            gap = self._record_epoch(current) - self._record_epoch(prev)
            if gap > self.moment_gap_seconds:
                groups.append([current])
            else:
                groups[-1].append(current)

        groups = self._split_oversized_groups(groups)

        for index, group in enumerate(groups):
            moment_id = f"Moment_{index}"
            for record in group:
                record["moment_id"] = moment_id

        unique = sorted({r["moment_id"] for r in records})
        logger.info(
            "Director: split %d photo(s) into %d Moment(s) via gap>%.0fs "
            "(max_size=%d)",
            len(records),
            len(unique),
            self.moment_gap_seconds,
            self.moment_max_size,
        )
        return records

    def _split_oversized_groups(
        self,
        groups: list[list[dict[str, Any]]],
    ) -> list[list[dict[str, Any]]]:
        """Recursively bisect any Moment that exceeds ``moment_max_size``."""
        result: list[list[dict[str, Any]]] = []
        for group in groups:
            if len(group) <= self.moment_max_size:
                result.append(group)
                continue

            ordered = sorted(
                group,
                key=lambda record: (
                    self._record_epoch(record, fallback=float("inf")),
                    record.get("filename", ""),
                ),
            )
            mid = len(ordered) // 2
            left, right = ordered[:mid], ordered[mid:]

            logger.warning(
                "Director: pre-Director Moment of %d photos exceeds max_size=%d; "
                "splitting at index %d",
                len(ordered),
                self.moment_max_size,
                mid,
            )
            result.extend(
                self._split_oversized_groups([left, right])
            )
        return result

    def _diversify_threshold_for(
        self,
        record_a: dict[str, Any],
        record_b: dict[str, Any],
    ) -> int:
        """Pick the phash de-dup threshold for a pair of records.

        Use the looser scene threshold only when BOTH records are faceless
        scene shots; any pair involving a people photo uses the tighter
        default so group/candid/posed frames are never over-collapsed.
        """
        cat_a = record_a.get("photo_category") or self._photo_category(record_a)
        cat_b = record_b.get("photo_category") or self._photo_category(record_b)
        if cat_a == "scene" and cat_b == "scene":
            return self.phash_diversify_threshold_scene
        return self.phash_diversify_threshold

    def diversify_shortlist(
        self,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Remove pose-near-duplicates from a shortlist using phash clustering.

        Within a single Moment the top-K by combined_score often degenerates
        into K frames of the same pose (subject, framing, backdrop) taken a
        second apart.         This pass greedily picks the highest-scoring candidate
        and drops any later candidate whose phash is within the applicable
        threshold of one already kept, so the Director sees genuinely different
        compositions instead of burst variants.

        The threshold is category-aware: faceless ``scene`` shots (venue,
        decor, detail) collapse at the looser ``phash_diversify_threshold_scene``
        so mild angle/zoom variants of the same object merge, while people
        shots (posed/candid/group) keep the tighter ``phash_diversify_threshold``
        to avoid the over-collapsing that would otherwise starve group photos.
        """
        if not candidates:
            return candidates

        ordered = sorted(
            candidates,
            key=lambda record: (
                record.get(
                    "director_combined_score",
                    self.combined_score(record),
                ),
                self._record_epoch(record),
            ),
            reverse=True,
        )

        kept: list[dict[str, Any]] = []
        for record in ordered:
            phash = record.get("phash")
            if not phash:
                kept.append(record)
                continue
            is_dup = any(
                phash_distance(kept_record.get("phash"), phash)
                <= self._diversify_threshold_for(record, kept_record)
                for kept_record in kept
            )
            if not is_dup:
                kept.append(record)

        dropped = len(candidates) - len(kept)
        if dropped:
            logger.info(
                "Director: diversifier dropped %d pose-near-duplicate(s) "
                "from shortlist of %d",
                dropped,
                len(candidates),
            )
        return kept

    @staticmethod
    def _record_epoch(record: dict[str, Any], fallback: float = 0.0) -> float:
        """Return capture time, falling back to file modification time."""
        epoch = timestamp_to_epoch(record.get("timestamp"), fallback=float("nan"))
        if not np.isnan(epoch):
            return epoch
        try:
            return Path(record["path"]).stat().st_mtime
        except (KeyError, OSError):
            return fallback

    def _bisect_by_time(
        self,
        moment_id: str,
        records: list[dict[str, Any]],
        split_path: str = "0",
    ) -> list[list[dict[str, Any]]]:
        """
        Recursively bisect an oversized Moment at its temporal midpoint.

        Equal timestamps can make a midpoint partition degenerate; in that case
        the time-sorted list is split at its median index to guarantee progress.
        """
        ordered = sorted(
            records,
            key=lambda record: (
                self._record_epoch(record),
                record.get("filename", ""),
            ),
        )
        if len(ordered) <= self.max_chunk_size:
            return [ordered]

        epochs = [self._record_epoch(record, float(i)) for i, record in enumerate(ordered)]
        midpoint = (epochs[0] + epochs[-1]) / 2.0
        left = [record for record, epoch in zip(ordered, epochs) if epoch <= midpoint]
        right = [record for record, epoch in zip(ordered, epochs) if epoch > midpoint]

        if not left or not right:
            median = len(ordered) // 2
            left, right = ordered[:median], ordered[median:]

        logger.warning(
            "Director: splitting oversized %s chunk %s (%d photos) at time midpoint "
            "into %d + %d; hard cap=%d",
            moment_id,
            split_path,
            len(ordered),
            len(left),
            len(right),
            self.max_chunk_size,
        )
        return self._bisect_by_time(moment_id, left, f"{split_path}L") + self._bisect_by_time(
            moment_id,
            right,
            f"{split_path}R",
        )

    def split_oversized_moments(
        self,
        records: list[dict[str, Any]],
    ) -> dict[str, list[list[dict[str, Any]]]]:
        """Post-process Moments so no Director chunk exceeds the hard cap."""
        moments: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            moments.setdefault(record["moment_id"], []).append(record)

        chunks_by_moment: dict[str, list[list[dict[str, Any]]]] = {}
        for moment_id, members in moments.items():
            chunks = self._bisect_by_time(moment_id, members)
            chunks_by_moment[moment_id] = chunks
            for index, chunk in enumerate(chunks):
                chunk_id = f"{moment_id}_Chunk_{index}"
                for record in chunk:
                    record["moment_chunk_id"] = chunk_id

            if len(chunks) > 1:
                logger.warning(
                    "Director: %s contained %d photos and was divided into %d "
                    "bounded chunks",
                    moment_id,
                    len(members),
                    len(chunks),
                )

        return chunks_by_moment

    @staticmethod
    def _score_value(critique: dict[str, Any], key: str) -> float:
        try:
            return max(0.0, min(1.0, float(critique.get(key) or 0.0)))
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _photo_category(record: dict[str, Any]) -> str:
        """Classify a photo so scoring/shortlisting can treat each kind fairly.

        Categories: ``scene`` (no faces: venue/decor/food/detail), ``group``
        (many faces), ``candid`` (few faces, not looking at camera), ``posed``
        (few faces, looking at camera).
        """
        critique = record.get("critique") or {}
        try:
            face_count = int(record.get("face_count") or 0)
        except (TypeError, ValueError):
            face_count = 0
        if face_count == 0:
            return "scene"
        if face_count >= 4:
            return "group"
        gaze = DirectorAgent._score_value(critique, "gaze_camera_score")
        return "posed" if gaze >= 0.5 else "candid"

    def combined_score(self, record: dict[str, Any]) -> float:
        """Category-aware deterministic score used only to build shortlists.

        Portraits are judged on gaze/smile/aesthetics; candids reward emotion
        over camera gaze; group shots relax gaze; scene/detail shots (no faces)
        are judged purely on composition so they are not starved by having no
        smile or gaze to score.
        """
        critique = record.get("critique") or {}
        category = self._photo_category(record)
        aesthetic = self._score_value(critique, "aesthetic_score")
        smile = self._score_value(critique, "face_smile_score")
        gaze = self._score_value(critique, "gaze_camera_score")
        eyes_closed = bool(critique.get("eyes_closed_detected", False))

        if category == "scene":
            # No people to evaluate: composition is all that matters, and
            # eyes_closed does not apply.
            return round(aesthetic, 6)

        if category == "group":
            score = 0.60 * aesthetic + 0.25 * smile + 0.15 * gaze
        elif category == "candid":
            # Emotional value over camera gaze.
            score = 0.55 * aesthetic + 0.35 * smile + 0.10 * gaze
        else:  # posed
            score = (
                aesthetic * config.DIRECTOR_WEIGHT_AESTHETIC
                + smile * config.DIRECTOR_WEIGHT_SMILE
                + gaze * config.DIRECTOR_WEIGHT_GAZE
                + (0.0 if eyes_closed else 1.0) * config.DIRECTOR_WEIGHT_EYES_OPEN
            )

        if eyes_closed:
            score *= config.DIRECTOR_EYES_CLOSED_MULTIPLIER
        return round(score, 6)

    def shortlist_chunk(
        self,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Select the strongest diverse candidates from one bounded chunk."""
        for record in candidates:
            record["director_combined_score"] = self.combined_score(record)
            record["photo_category"] = self._photo_category(record)
            record["shortlisted_for_director"] = False

        ranked = sorted(
            candidates,
            key=lambda record: (
                record["director_combined_score"],
                self._record_epoch(record),
                record.get("filename", ""),
            ),
            reverse=True,
        )
        # Take a wider pool first (3x shortlist), then prune pose-near-dupes
        # via phash so the LLM sees genuinely different compositions rather
        # than burst variants of the same pose.
        candidate_pool = ranked[: self.shortlist_size * 3]
        pruned = self.diversify_shortlist(candidate_pool)
        shortlist = self._select_category_diverse(pruned, self.shortlist_size)
        if not shortlist and candidate_pool:
            shortlist = candidate_pool[: self.shortlist_size]
        for record in shortlist:
            record["shortlisted_for_director"] = True
        return shortlist

    def _select_category_diverse(
        self,
        ranked: list[dict[str, Any]],
        size: int,
    ) -> list[dict[str, Any]]:
        """Pick up to *size* records, reserving the top of each category first.

        *ranked* must already be sorted best-first. The first pass takes the
        highest-scoring representative of each distinct photo_category so that
        scene/candid/group shots are not crowded out by posed portraits; the
        second pass fills any remaining slots strictly by score.
        """
        if size <= 0 or not ranked:
            return []

        selected: list[dict[str, Any]] = []
        chosen_files: set[str] = set()
        seen_categories: set[str] = set()

        for record in ranked:
            category = record.get("photo_category") or self._photo_category(record)
            if category in seen_categories:
                continue
            selected.append(record)
            chosen_files.add(record.get("filename", ""))
            seen_categories.add(category)
            if len(selected) >= size:
                return selected

        for record in ranked:
            if record.get("filename", "") in chosen_files:
                continue
            selected.append(record)
            chosen_files.add(record.get("filename", ""))
            if len(selected) >= size:
                break
        return selected

    def expected_picks(self, moment_size: int) -> int:
        """Minimum number of hero picks the Director must commit to per Moment."""
        if moment_size <= 0:
            return self.min_picks_per_moment
        scale = max(
            self.min_picks_per_moment,
            moment_size // self.picks_per_moment_denominator,
        )
        return min(scale, self.max_chunk_size)

    # ------------------------------------------------------------------
    # LLM evaluation per Moment
    # ------------------------------------------------------------------

    @staticmethod
    def _candidate_payload(record: dict[str, Any]) -> dict[str, Any]:
        scene = record.get("scene") or {}
        critique = record.get("critique") or {}
        return {
            "filename": record["filename"],
            "timestamp": record.get("timestamp"),
            "faces_present": record.get("faces_present", []),
            "face_count": record.get("face_count", 0),
            "is_couple_only": bool(record.get("is_couple_only", False)),
            "photo_category": record.get("photo_category")
            or DirectorAgent._photo_category(record),
            "scene_description": scene.get("scene_description"),
            "activity_tags": scene.get("activity_tags", []),
            "contains_text_or_signs": scene.get("contains_text_or_signs"),
            "eyes_closed_detected": critique.get("eyes_closed_detected"),
            "face_smile_score": critique.get("face_smile_score"),
            "gaze_camera_score": critique.get("gaze_camera_score"),
            "aesthetic_score": critique.get("aesthetic_score"),
            "photo_critique": critique.get("photo_critique"),
            "combined_shortlist_score": record.get("director_combined_score"),
            "moment_chunk_id": record.get("moment_chunk_id"),
        }

    def _build_prompt(self, candidates: list[dict[str, Any]]) -> str:
        payload = [self._candidate_payload(c) for c in candidates]
        json_payload = json.dumps(payload, indent=2, ensure_ascii=False)
        return config.DIRECTOR_PROMPT_TEMPLATE.format(
            json_payload_of_all_candidates_in_moment=json_payload,
        )

    def _fallback_curation(
        self,
        candidates: list[dict[str, Any]],
        failure_reason: str,
    ) -> MomentCuration:
        """Use the multi-factor score within a bounded retry partition."""
        if not candidates:
            return MomentCuration(curation_reasoning="No candidates in moment.")

        ranked = sorted(
            candidates,
            key=lambda record: (
                record.get("director_combined_score", self.combined_score(record)),
                record.get("filename", ""),
            ),
            reverse=True,
        )
        hero = ranked[0]["filename"]
        discarded = [r["filename"] for r in ranked[1:]]
        return MomentCuration(
            hero_picks=[hero],
            discarded=discarded,
            curation_reasoning=(
                "Director retry partition could not be evaluated by Ollama "
                f"({failure_reason}). Selected its strongest precomputed shortlist "
                "candidate using the combined aesthetic, expression, gaze, and "
                "eyes-open score."
            ),
        )

    def _reconcile_curation(
        self,
        curation: MomentCuration,
        candidates: list[dict[str, Any]],
        min_picks: int = 1,
    ) -> MomentCuration:
        """Ensure every candidate filename appears in hero_picks or discarded.

        Also enforces ``min_picks``: if the model returned fewer heroes than
        the per-Moment floor expects, promote the next-highest-scoring
        unassigned candidates into hero_picks so a 60-photo Moment doesn't
        ship with a single peak pick.
        """
        known_ordered = list(dict.fromkeys(c["filename"] for c in candidates))
        known = set(known_ordered)
        heroes = list(dict.fromkeys(f for f in curation.hero_picks if f in known))
        discarded = list(
            dict.fromkeys(
                f for f in curation.discarded if f in known and f not in heroes
            )
        )

        assigned = set(heroes) | set(discarded)
        for filename in known_ordered:
            if filename not in assigned:
                if not heroes:
                    heroes.append(filename)
                else:
                    discarded.append(filename)

        if not heroes and known:
            fallback = known_ordered[0]
            heroes = [fallback]
            discarded = [f for f in discarded if f != fallback]

        if min_picks > 1 and len(heroes) < min_picks:
            by_score = sorted(
                candidates,
                key=lambda record: (
                    record.get(
                        "director_combined_score",
                        self.combined_score(record),
                    ),
                    self._record_epoch(record),
                ),
                reverse=True,
            )
            for record in by_score:
                name = record["filename"]
                if name in heroes:
                    continue
                heroes.append(name)
                discarded = [d for d in discarded if d != name]
                if len(heroes) >= min_picks:
                    break

        return MomentCuration(
            hero_picks=heroes,
            discarded=discarded,
            curation_reasoning=curation.curation_reasoning,
        )

    def _call_director(
        self,
        batch_id: str,
        candidates: list[dict[str, Any]],
        min_picks: int = 1,
    ) -> MomentCuration:
        """Make one bounded Director call; exceptions propagate to retry logic."""
        if not candidates:
            return MomentCuration(curation_reasoning=f"No candidates for {batch_id}.")
        if len(candidates) > self.max_chunk_size:
            raise ValueError(
                f"Director batch {batch_id} has {len(candidates)} candidates; "
                f"hard cap is {self.max_chunk_size}"
            )

        if len(candidates) == 1:
            only = candidates[0]["filename"]
            return MomentCuration(
                hero_picks=[only],
                discarded=[],
                curation_reasoning=(
                    f"Only one unique candidate in {batch_id}; selected automatically."
                ),
            )

        prompt = self._build_prompt(candidates)
        logger.info(
            "Director: awaiting Ollama decision for %s (%d candidates, "
            "~%d prompt chars, min_picks=%d); model=%s timeout=%ss",
            batch_id,
            len(candidates),
            len(prompt),
            min_picks,
            self.ollama.model,
            self.ollama.timeout,
        )
        raw = self.ollama.chat_json(prompt, image_b64=None)
        logger.debug("Director raw response for %s: %s", batch_id, raw)

        curation = MomentCuration.model_validate(raw)
        # NOTE: we intentionally do not require curation_reasoning to echo the
        # hero_picks filenames. The prompt asks for narrative prose, so small
        # models legitimately describe the picks qualitatively without quoting
        # filenames. Pick validity (every filename exists in the candidate set)
        # is enforced by _reconcile_curation below.
        return self._reconcile_curation(curation, candidates, min_picks=min_picks)

    def _split_retry_once(
        self,
        batch_id: str,
        candidates: list[dict[str, Any]],
        initial_error: Exception,
        min_picks: int = 1,
    ) -> MomentCuration:
        """
        Halve a failed batch and retry each half once.

        Failed halves fall back independently, preserving multiple temporal
        representatives instead of collapsing an entire Moment to one score.
        """
        ordered = sorted(
            candidates,
            key=lambda record: (
                self._record_epoch(record),
                record.get("filename", ""),
            ),
        )
        midpoint = len(ordered) // 2
        partitions = [ordered[:midpoint], ordered[midpoint:]]
        partitions = [partition for partition in partitions if partition]

        logger.warning(
            "Director: %s failed (%s). Splitting %d candidates into retry "
            "partitions of %s; each partition will be retried once",
            batch_id,
            initial_error,
            len(candidates),
            [len(partition) for partition in partitions],
        )

        decisions: list[MomentCuration] = []
        for index, partition in enumerate(partitions):
            retry_id = f"{batch_id}_Retry_{index}"
            try:
                decisions.append(
                    self._call_director(retry_id, partition, min_picks=min_picks)
                )
            except Exception as retry_error:
                logger.error(
                    "Director: retry failed for %s: %s; using bounded "
                    "multi-factor fallback",
                    retry_id,
                    retry_error,
                )
                decisions.append(
                    self._fallback_curation(partition, str(retry_error))
                )

        heroes: list[str] = []
        reasoning: list[str] = []
        for decision in decisions:
            for filename in decision.hero_picks:
                if filename not in heroes:
                    heroes.append(filename)
            reasoning.append(decision.curation_reasoning)

        all_filenames = [record["filename"] for record in candidates]
        discarded = [filename for filename in all_filenames if filename not in heroes]
        combined = MomentCuration(
            hero_picks=heroes,
            discarded=discarded,
            curation_reasoning=(
                f"The primary Director pass for {batch_id} failed and was retried "
                "as two smaller temporal partitions. "
                + " ".join(reasoning)
            ),
        )
        return self._reconcile_curation(combined, candidates, min_picks=min_picks)

    def curate_moment(
        self,
        moment_id: str,
        finalists: list[dict[str, Any]],
        all_candidates: Optional[list[dict[str, Any]]] = None,
        min_picks: int = 1,
    ) -> MomentCuration:
        """Run the final narrative pass with one split-and-retry safety layer."""
        decision_scope = all_candidates or finalists
        if not finalists:
            return MomentCuration(curation_reasoning=f"No candidates for {moment_id}.")

        try:
            decision = self._call_director(moment_id, finalists, min_picks=min_picks)
        except Exception as exc:
            decision = self._split_retry_once(
                moment_id, finalists, exc, min_picks=min_picks
            )

        return self._reconcile_curation(
            decision, decision_scope, min_picks=min_picks
        )

    def _bounded_final_pool(
        self,
        moment_id: str,
        shortlists: list[list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        """
        Merge per-chunk shortlists without ever exceeding the Director hard cap.

        Round-robin selection preserves temporal representation before using
        lower-ranked candidates from any one chunk.
        """
        ranked_shortlists = [
            sorted(
                shortlist,
                key=lambda record: record.get(
                    "director_combined_score",
                    self.combined_score(record),
                ),
                reverse=True,
            )
            for shortlist in shortlists
            if shortlist
        ]
        flattened_count = sum(len(shortlist) for shortlist in ranked_shortlists)
        if flattened_count <= self.max_chunk_size:
            return [record for shortlist in ranked_shortlists for record in shortlist]

        logger.warning(
            "Director: %s produced %d shortlist finalists, above hard cap %d; "
            "reducing with temporal round-robin selection",
            moment_id,
            flattened_count,
            self.max_chunk_size,
        )

        pool: list[dict[str, Any]] = []
        rank = 0
        while len(pool) < self.max_chunk_size:
            added = False
            for shortlist in ranked_shortlists:
                if rank < len(shortlist):
                    pool.append(shortlist[rank])
                    added = True
                    if len(pool) == self.max_chunk_size:
                        break
            if not added:
                break
            rank += 1
        return pool

    # ------------------------------------------------------------------
    # Report + copy
    # ------------------------------------------------------------------

    def apply_curation(
        self,
        records: list[dict[str, Any]],
        moment_decisions: dict[str, MomentCuration],
    ) -> list[dict[str, Any]]:
        """Stamp decision / reasoning fields onto every record."""
        for record in records:
            moment_id = record.get("moment_id", "unknown")
            decision = moment_decisions.get(moment_id)

            if record.get("is_duplicate"):
                record["decision"] = "discard"
                record["is_hero"] = False
                record["reasoning"] = (
                    f"Discarded as near-duplicate of {record.get('duplicate_of')}; "
                    "excluded from Editor-in-Chief context to avoid redundant picks."
                )
                continue

            if self.drop_couple_only and record.get("is_couple_only"):
                record["decision"] = "discard"
                record["is_hero"] = False
                record["reasoning"] = (
                    "Discarded as couple-only: photo contains only the seed "
                    "couple (together or a solo of either partner) and no "
                    "other guests."
                )
                continue

            if decision is None:
                record["decision"] = "discard"
                record["is_hero"] = False
                record["reasoning"] = "No Director decision for this moment."
                continue

            filename = record["filename"]
            is_hero = filename in decision.hero_picks
            record["is_hero"] = is_hero
            record["decision"] = "pick" if is_hero else "discard"
            record["reasoning"] = decision.curation_reasoning
            record["moment_curation"] = decision.model_dump()

        return records

    def build_report(
        self,
        records: list[dict[str, Any]],
        moment_decisions: dict[str, MomentCuration],
    ) -> dict[str, Any]:
        moments_summary = []
        for moment_id in sorted(moment_decisions.keys()):
            decision = moment_decisions[moment_id]
            members = [r for r in records if r.get("moment_id") == moment_id]
            timestamps = [r.get("timestamp") for r in members if r.get("timestamp")]
            chunk_ids = {
                r.get("moment_chunk_id")
                for r in members
                if r.get("moment_chunk_id")
            }
            moments_summary.append(
                {
                    "moment_id": moment_id,
                    "photo_count": len(members),
                    "chunk_count": len(chunk_ids),
                    "director_finalist_count": sum(
                        1 for r in members if r.get("sent_to_final_director")
                    ),
                    "hero_picks": decision.hero_picks,
                    "discarded": decision.discarded,
                    "curation_reasoning": decision.curation_reasoning,
                    "time_range": {
                        "earliest": min(timestamps) if timestamps else None,
                        "latest": max(timestamps) if timestamps else None,
                    },
                }
            )

        photos = []
        for record in records:
            scene = record.get("scene") or {}
            critique = record.get("critique") or {}
            photos.append(
                {
                    "filename": record["filename"],
                    "path": record["path"],
                    "decision": record.get("decision", "discard"),
                    "is_hero": record.get("is_hero", False),
                    "moment_id": record.get("moment_id"),
                    "moment_chunk_id": record.get("moment_chunk_id"),
                    "reasoning": record.get("reasoning", ""),
                    "timestamp": record.get("timestamp"),
                    "phash": record.get("phash"),
                    "is_duplicate": record.get("is_duplicate", False),
                    "duplicate_of": record.get("duplicate_of"),
                    "faces_present": record.get("faces_present", []),
                    "face_count": record.get("face_count", 0),
                    "is_couple_only": bool(record.get("is_couple_only", False)),
                    "director_combined_score": record.get("director_combined_score"),
                    "shortlisted_for_director": record.get(
                        "shortlisted_for_director",
                        False,
                    ),
                    "sent_to_final_director": record.get(
                        "sent_to_final_director",
                        False,
                    ),
                    "scene": scene,
                    "critique": critique,
                }
            )

        picks = [p for p in photos if p["decision"] == "pick"]
        discards = [p for p in photos if p["decision"] == "discard"]
        couple_only = sum(1 for p in photos if p.get("is_couple_only"))

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "summary": {
                "total_photos": len(photos),
                "moments": len(moments_summary),
                "picks": len(picks),
                "discards": len(discards),
                "couple_only": couple_only,
            },
            "moments": moments_summary,
            "photos": photos,
        }

    def copy_heroes(self, records: list[dict[str, Any]], curated_dir: Path) -> list[Path]:
        copied: list[Path] = []
        for record in records:
            if not record.get("is_hero"):
                continue
            src = Path(record["path"])
            dest = curated_dir / src.name
            if dest.exists():
                dest = curated_dir / f"{src.stem}_{record.get('moment_id', 'hero')}{src.suffix}"
            shutil.copy2(src, dest)
            copied.append(dest)
            logger.info("Copied hero → %s", dest)
        return copied

    @staticmethod
    def _has_closed_eyes(record: dict[str, Any]) -> bool:
        """True if a photo with visible people has eyes_closed_detected."""
        critique = record.get("critique") or {}
        if not critique.get("eyes_closed_detected"):
            return False
        try:
            face_count = int(record.get("face_count") or 0)
        except (TypeError, ValueError):
            face_count = 0
        return face_count >= 1

    def _eligible_for_director(
        self,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Deterministically drop eyes-closed and couple-only shots before the LLM.

        Eyes-closed people shots and (when enabled) couple-only photos — the
        seed couple together or a solo of either partner, with no guests — are
        hard-filtered here rather than trusting the model (belt-and-suspenders
        with the prompt).
        """
        eligible: list[dict[str, Any]] = []
        dropped_eyes = 0
        dropped_couple = 0
        for record in candidates:
            if self._has_closed_eyes(record):
                record["eyes_closed_excluded"] = True
                dropped_eyes += 1
                continue
            if self.drop_couple_only and record.get("is_couple_only"):
                record["couple_only_excluded"] = True
                dropped_couple += 1
                continue
            eligible.append(record)
        if dropped_eyes:
            logger.info("Director: hard-excluded %d eyes-closed photo(s)", dropped_eyes)
        if dropped_couple:
            logger.info(
                "Director: hard-excluded %d couple-only photo(s)",
                dropped_couple,
            )
        return eligible

    def _merge_chunk_decisions(
        self,
        moment_id: str,
        decisions: list[MomentCuration],
        all_candidates: list[dict[str, Any]],
    ) -> MomentCuration:
        """Union hero picks across a Moment's per-chunk Director decisions."""
        known_ordered = list(dict.fromkeys(c["filename"] for c in all_candidates))
        known = set(known_ordered)

        heroes: list[str] = []
        reasons: list[str] = []
        for decision in decisions:
            for filename in decision.hero_picks:
                if filename in known and filename not in heroes:
                    heroes.append(filename)
            if decision.curation_reasoning:
                reasons.append(decision.curation_reasoning)

        discarded = [f for f in known_ordered if f not in heroes]
        return MomentCuration(
            hero_picks=heroes,
            discarded=discarded,
            curation_reasoning=" ".join(reasons)
            or f"No distinct keepers identified in {moment_id}.",
        )

    def _dedup_selected_heroes(self, records: list[dict[str, Any]]) -> None:
        """Global pass: demote near-duplicate heroes so nothing repeats.

        Per-chunk / per-Moment decisions can independently keep the same pose
        that straddled a chunk or Moment boundary. This greedily keeps the
        highest-scoring hero and demotes any later hero whose phash is within
        ``phash_diversify_threshold`` of one already kept.
        """
        heroes = [r for r in records if r.get("is_hero")]
        heroes.sort(
            key=lambda r: r.get("director_combined_score")
            if r.get("director_combined_score") is not None
            else self.combined_score(r),
            reverse=True,
        )
        kept: list[dict[str, Any]] = []
        demoted = 0
        for record in heroes:
            phash = record.get("phash")
            duplicate_of = None
            if phash:
                for keeper in kept:
                    kp = keeper.get("phash")
                    if kp and phash_distance(kp, phash) <= self._diversify_threshold_for(
                        record, keeper
                    ):
                        duplicate_of = keeper
                        break
            if duplicate_of is not None:
                record["is_hero"] = False
                record["decision"] = "discard"
                record["reasoning"] = (
                    f"Demoted by global hero de-duplication: near-duplicate of "
                    f"selected {duplicate_of['filename']}."
                )
                demoted += 1
            else:
                kept.append(record)
        if demoted:
            logger.info(
                "Director: global hero de-dup demoted %d near-duplicate pick(s)",
                demoted,
            )

    def _cap_scene_heroes_per_moment(self, records: list[dict[str, Any]]) -> None:
        """Bound faceless scene heroes to ``max_scene_per_moment`` per Moment.

        A venue rarely needs more than a couple of hero frames, so within each
        Moment we keep only the top ``max_scene_per_moment`` scene shots by
        aesthetic (their combined_score is aesthetic-only) and demote the rest.
        People shots (posed/candid/group) are never counted or demoted here.
        """
        if self.max_scene_per_moment <= 0:
            return

        scene_heroes_by_moment: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            if not record.get("is_hero"):
                continue
            category = record.get("photo_category") or self._photo_category(record)
            if category != "scene":
                continue
            moment_id = record.get("moment_id", "unknown")
            scene_heroes_by_moment.setdefault(moment_id, []).append(record)

        demoted = 0
        for moment_id, scene_heroes in scene_heroes_by_moment.items():
            if len(scene_heroes) <= self.max_scene_per_moment:
                continue
            ranked = sorted(
                scene_heroes,
                key=lambda r: (
                    r.get("director_combined_score")
                    if r.get("director_combined_score") is not None
                    else self.combined_score(r),
                    self._record_epoch(r),
                ),
                reverse=True,
            )
            for record in ranked[self.max_scene_per_moment :]:
                record["is_hero"] = False
                record["decision"] = "discard"
                record["reasoning"] = (
                    "Scene coverage cap: kept the "
                    f"{self.max_scene_per_moment} best faceless venue/decor "
                    f"frame(s) for {moment_id} and dropped redundant angles."
                )
                demoted += 1

        if demoted:
            logger.info(
                "Director: scene cap demoted %d redundant venue/decor pick(s) "
                "(max_scene_per_moment=%d)",
                demoted,
                self.max_scene_per_moment,
            )

    def process(
        self,
        records: list[dict[str, Any]],
        output_dir: Path,
    ) -> dict[str, Any]:
        """
        Full Director pipeline (keep-all-distinct policy):
        dedup → time Moments → bounded chunks → per-chunk LLM on every distinct
        (non-duplicate, eyes-open) shot → union → global hero de-dup → report.
        """
        logger.info("Director: consolidating %d record(s)", len(records))
        self.deduplicate_bursts(records)
        self.cluster_moments(records)
        chunks_by_moment = self.split_oversized_moments(records)

        moment_decisions: dict[str, MomentCuration] = {}
        for moment_id in sorted(chunks_by_moment.keys()):
            chunks = chunks_by_moment[moment_id]
            members = [record for chunk in chunks for record in chunk]
            all_candidates = [
                record for record in members if not record.get("is_duplicate")
            ]
            if not all_candidates:
                all_candidates = members

            for record in members:
                record["sent_to_final_director"] = False

            chunk_decisions: list[MomentCuration] = []
            for chunk_index, chunk in enumerate(chunks):
                chunk_candidates = [
                    record for record in chunk if not record.get("is_duplicate")
                ]
                if not chunk_candidates:
                    continue

                for record in chunk_candidates:
                    record["director_combined_score"] = self.combined_score(record)
                    record["photo_category"] = self._photo_category(record)

                eligible = self._eligible_for_director(chunk_candidates)
                if not eligible:
                    continue

                # Keep the single best frame per distinct pose (phash), but do
                # NOT cap the count -- every distinct shot goes to the LLM.
                distinct = self.diversify_shortlist(eligible)
                for record in distinct:
                    record["sent_to_final_director"] = True

                batch_id = f"{moment_id}_Chunk_{chunk_index}"
                min_picks = min(self.min_picks_per_moment, len(distinct))
                logger.info(
                    "Director curating %s (%d distinct candidate(s) of %d in chunk; "
                    "min_picks=%d, keep_all_distinct=%s)",
                    batch_id,
                    len(distinct),
                    len(chunk_candidates),
                    min_picks,
                    self.keep_all_distinct,
                )
                decision = self.curate_moment(
                    batch_id,
                    distinct,
                    all_candidates=distinct,
                    min_picks=min_picks,
                )
                if self.keep_all_distinct:
                    # The LLM may only rank/label; it cannot drop a distinct
                    # shot. Every deduped, eyes-open candidate is kept, using
                    # the model's prose purely as narrative for the report.
                    decision = MomentCuration(
                        hero_picks=[record["filename"] for record in distinct],
                        discarded=[],
                        curation_reasoning=decision.curation_reasoning,
                    )
                chunk_decisions.append(decision)

            moment_decisions[moment_id] = self._merge_chunk_decisions(
                moment_id, chunk_decisions, all_candidates
            )

        self.apply_curation(records, moment_decisions)
        self._dedup_selected_heroes(records)
        self._cap_scene_heroes_per_moment(records)

        curated_dir = config.ensure_output_dirs(output_dir)
        report = self.build_report(records, moment_decisions)
        copied = self.copy_heroes(records, curated_dir)
        report["curated_files"] = [str(p) for p in copied]

        report_path = output_dir / config.REPORT_FILENAME
        with report_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        logger.info("Wrote curation report → %s", report_path)

        logger.info(
            "Director complete: %d pick(s), %d discard(s)",
            report["summary"]["picks"],
            report["summary"]["discards"],
        )
        return report