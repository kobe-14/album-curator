#!/usr/bin/env python3
"""
Album Curator – fully agentic photo curation pipeline.

Pipeline:
  1. Discover images
  2. Agent 1 (Detective) – InsightFace + VLM scene/context
  3. Agent 2 (Critic)    – VLM subject & aesthetic critique
  4. Agent 3 (Director)  – phash dedup, DBSCAN moments, text-only Editor-in-Chief
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import config
from agents.agent_critic import CriticAgent
from agents.agent_detective import DetectiveAgent
from agents.agent_director import DirectorAgent
from agents.face_indexer import FaceIndex, FaceIndexer
from utils.image_utils import GeminiClient, OllamaClient, discover_images


def load_records_from_report(report_path: Path) -> list[dict]:
    """Rebuild Agent 1+2 photo records from an existing curation_report.json.

    The report stores every field the Director needs (path, timestamp,
    faces_present, face_count, scene, critique), so we can re-run only Agent 3
    without repeating the slow VLM passes. Director-specific fields (phash,
    moment_id, decisions, ...) are dropped so the Director recomputes them
    cleanly from scratch.
    """
    if not report_path.is_file():
        raise FileNotFoundError(f"Report not found: {report_path}")

    with report_path.open("r", encoding="utf-8") as fh:
        report = json.load(fh)

    carry = (
        "path",
        "filename",
        "timestamp",
        "faces",
        "faces_present",
        "face_count",
        "scene",
        "critique",
        "is_couple_only",
    )
    records: list[dict] = []
    for photo in report.get("photos", []):
        record = {key: photo[key] for key in carry if key in photo}
        record.setdefault("faces", [])
        records.append(record)
    return records


def setup_logging(level: str = config.LOG_LEVEL) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=config.LOG_FORMAT,
        datefmt=config.LOG_DATE_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="album_curator",
        description=(
            "Local multi-agent photo curation pipeline "
            "(Detective VLM → Critic VLM → Director LLM)."
        ),
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        help=(
            "Path to the directory of raw photos. Required unless "
            "--from-report is given."
        ),
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        type=Path,
        help="Directory for curation_report.json and the curated/ hero copies.",
    )
    parser.add_argument(
        "--from-report",
        type=Path,
        default=None,
        help=(
            "Skip Agents 1 & 2 and re-run only the Director on the photo "
            "records loaded from an existing curation_report.json. Use this to "
            "iterate on Director/Gemini tuning without re-running the VLM passes."
        ),
    )
    parser.add_argument(
        "--seed",
        nargs="+",
        type=Path,
        default=None,
        help=(
            "One or more seed image(s) of the couple. Their faces are "
            "registered first; album photos containing only the couple "
            "(together or a solo of either partner, no guests) are flagged "
            "is_couple_only and dropped. Couple + guests remain eligible."
        ),
    )
    parser.add_argument(
        "--person",
        nargs="+",
        type=Path,
        default=None,
        metavar="REF",
        help=(
            "Solo reference photo(s): curate only photos of this person. Results "
            f"go in <output>/{config.PEOPLE_SUBDIR}/<name>/{config.PERSON_ALBUM_SUBDIR}/."
        ),
    )
    parser.add_argument(
        "--name",
        default=None,
        help="With --person: the person's folder name (default: as for find).",
    )
    parser.add_argument(
        "--include-review",
        action="store_true",
        help="With --person: also curate the 'maybe' (review band) photos.",
    )
    parser.add_argument(
        "--no-index",
        action="store_true",
        help=(
            "Do not build/use the face index; detect faces live per photo "
            "(the pre-index behaviour)."
        ),
    )
    parser.add_argument(
        "--log-level",
        default=config.LOG_LEVEL,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console logging verbosity (default: INFO).",
    )
    parser.add_argument(
        "--ollama-model",
        default=config.OLLAMA_MODEL,
        help=f"Ollama vision model for Agents 1 and 2 (default: {config.OLLAMA_MODEL}).",
    )
    parser.add_argument(
        "--director-provider",
        default=config.DIRECTOR_PROVIDER,
        choices=["ollama", "gemini"],
        help=(
            "Backend for the text-only Director (Agent 3) "
            f"(default: {config.DIRECTOR_PROVIDER})."
        ),
    )
    parser.add_argument(
        "--director-model",
        default=None,
        help=(
            "Text model for Agent 3. Defaults to the provider's configured "
            f"model ({config.DIRECTOR_OLLAMA_MODEL} for ollama, "
            f"{config.DIRECTOR_GEMINI_MODEL} for gemini)."
        ),
    )
    parser.add_argument(
        "--ollama-url",
        default=config.OLLAMA_CHAT_ENDPOINT,
        help=f"Ollama chat endpoint (default: {config.OLLAMA_CHAT_ENDPOINT}).",
    )
    args = parser.parse_args(argv)
    if args.person:
        if args.no_index:
            parser.error("--person needs the face index; remove --no-index.")
        if args.from_report:
            parser.error("--person cannot be combined with --from-report.")
    elif args.name or args.include_review:
        parser.error("--name and --include-review require --person.")
    return args


def resolve_references(paths: list[Path]) -> list[Path]:
    """Resolve reference photo paths, exiting if any is missing."""
    refs = [p.expanduser().resolve() for p in paths]
    missing = [str(p) for p in refs if not p.is_file()]
    if missing:
        logging.getLogger("orchestrator").error(
            "Reference photo(s) not found: %s", ", ".join(missing)
        )
        sys.exit(2)
    return refs


def select_person_photos(
    image_paths: list[Path],
    index: FaceIndex,
    indexer: FaceIndexer,
    refs: list[Path],
    include_review: bool,
) -> list[Path]:
    """The photos (in their original order) that contain the referenced person."""
    from agents.person_finder import STRONG, ReferenceError, reference_query, score_photos

    logger = logging.getLogger("orchestrator")
    try:
        query, _ = reference_query(indexer, refs)
    except ReferenceError as exc:
        logger.error("%s", exc)
        sys.exit(2)
    wanted = {
        m.path
        for m in score_photos(index, query)
        if include_review or m.band == STRONG
    }
    selected = [p for p in image_paths if str(p.resolve()) in wanted]
    if not selected:
        logger.error("No photos of this person found – aborting.")
        sys.exit(1)
    logger.info(
        "Curating %d of %d photo(s) containing the person",
        len(selected),
        len(image_paths),
    )
    return selected


def run_pipeline(args: argparse.Namespace) -> dict:
    """Execute Detective → Critic → Director curation pipeline."""
    logger = logging.getLogger("orchestrator")
    started = time.perf_counter()

    output_dir = args.output.expanduser().resolve()
    from_report = args.from_report.expanduser().resolve() if args.from_report else None

    default_director_model = (
        config.DIRECTOR_GEMINI_MODEL
        if args.director_provider == "gemini"
        else config.DIRECTOR_OLLAMA_MODEL
    )

    logger.info("=" * 60)
    logger.info("Album Curator starting")
    logger.info("  output: %s", output_dir)
    logger.info(
        "  director      : %s / %s",
        args.director_provider,
        args.director_model or default_director_model,
    )

    if from_report:
        logger.info("  mode  : director-only (from %s)", from_report)
        logger.info("=" * 60)
        if args.seed:
            logger.warning(
                "--seed is ignored with --from-report (Detective is skipped). "
                "is_couple_only is reused from the report; re-run a full pipeline "
                "with --seed to (re)compute couple tags."
            )
        records = load_records_from_report(from_report)
        couple_only = sum(1 for r in records if r.get("is_couple_only"))
        logger.info(
            "Loaded %d photo record(s) from report (%d couple-only); "
            "skipping Agents 1 & 2",
            len(records),
            couple_only,
        )
    else:
        if args.input is None:
            logger.error("--input is required unless --from-report is given.")
            sys.exit(2)
        input_dir = args.input.expanduser().resolve()
        logger.info("  input : %s", input_dir)
        logger.info("  vision model  : %s", args.ollama_model)
        logger.info("=" * 60)

        image_paths = discover_images(input_dir)
        if not image_paths:
            logger.error("No supported images found in %s – aborting.", input_dir)
            sys.exit(1)

        seed_paths = None
        if args.seed:
            seed_paths = [p.expanduser().resolve() for p in args.seed]
            missing = [str(p) for p in seed_paths if not p.is_file()]
            if missing:
                logger.error("Seed image(s) not found: %s", ", ".join(missing))
                sys.exit(2)
            logger.info("  seeds : %s", [p.name for p in seed_paths])

        refs = resolve_references(args.person) if args.person else None

        ollama = OllamaClient(endpoint=args.ollama_url, model=args.ollama_model)

        indexer = FaceIndexer()
        face_index = None
        if not args.no_index:
            logger.info("--- Face index (reused by the Detective) ---")
            face_index, stats = indexer.update(
                image_paths, output_dir / config.INDEX_SUBDIR
            )
            logger.info(
                "Index: %d photo(s), %d face(s) (%d new/changed, %d unchanged)",
                len(face_index.photos),
                len(face_index.faces),
                stats.processed,
                stats.unchanged,
            )

        if refs:
            from agents.person_finder import default_name, safe_name

            # Filter only after indexing the whole folder: update() prunes
            # any photo it is not given.
            image_paths = select_person_photos(
                image_paths, face_index, indexer, refs, args.include_review
            )
            name = safe_name(args.name or default_name(refs))
            output_dir = (
                output_dir / config.PEOPLE_SUBDIR / name / config.PERSON_ALBUM_SUBDIR
            )
            logger.info("Person album: %s", output_dir)

        logger.info("--- Agent 1: Detective (VLM scene & context) ---")
        detective = DetectiveAgent(
            ollama=ollama, face_index=face_index, indexer=indexer
        )
        records = detective.process(image_paths, seed_paths=seed_paths)

        logger.info("--- Agent 2: Critic (VLM subject & aesthetic) ---")
        critic = CriticAgent(ollama=ollama)
        records = critic.process(records)

    logger.info(
        "--- Agent 3: Director (text-only Editor-in-Chief, provider=%s) ---",
        args.director_provider,
    )
    if args.director_provider == "gemini":
        director_client = GeminiClient(
            model=args.director_model or config.DIRECTOR_GEMINI_MODEL,
        )
    else:
        director_client = OllamaClient(
            endpoint=args.ollama_url,
            model=args.director_model or config.DIRECTOR_OLLAMA_MODEL,
        )
    director = DirectorAgent(ollama=director_client)
    report = director.process(records, output_dir)

    elapsed = time.perf_counter() - started
    logger.info("=" * 60)
    logger.info(
        "Done in %.1fs – %d pick(s) / %d discard(s) across %d moment(s)",
        elapsed,
        report["summary"]["picks"],
        report["summary"]["discards"],
        report["summary"]["moments"],
    )
    logger.info("Report: %s", output_dir / config.REPORT_FILENAME)
    logger.info("Heroes: %s", output_dir / config.CURATED_SUBDIR)
    logger.info("=" * 60)
    return report


def run_index(argv: list[str]) -> None:
    """`index` subcommand: build/update the face index for a photo folder."""
    parser = argparse.ArgumentParser(
        prog="album_curator index",
        description="Detect faces in every photo and store embeddings (no VLM).",
    )
    parser.add_argument("--input", "-i", required=True, type=Path)
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        type=Path,
        help=f"Output directory; the index goes in <output>/{config.INDEX_SUBDIR}/.",
    )
    parser.add_argument(
        "--log-level",
        default=config.LOG_LEVEL,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)
    setup_logging(args.log_level)
    logger = logging.getLogger("orchestrator")

    started = time.perf_counter()
    input_dir = args.input.expanduser().resolve()
    index_dir = args.output.expanduser().resolve() / config.INDEX_SUBDIR
    image_paths = discover_images(input_dir)
    if not image_paths:
        logger.error("No supported images found in %s – aborting.", input_dir)
        sys.exit(1)

    index, stats = FaceIndexer().update(image_paths, index_dir)
    logger.info(
        "Index ready in %.1fs: %d photo(s), %d face(s) "
        "(added %d, changed %d, removed %d, unchanged %d) -> %s",
        time.perf_counter() - started,
        len(index.photos),
        len(index.faces),
        stats.added,
        stats.changed,
        stats.removed,
        stats.unchanged,
        index_dir,
    )


def load_picked_paths(report_path: Path) -> set[str]:
    """Resolved paths of the photos a curation report marked as picks."""
    with report_path.open("r", encoding="utf-8") as fh:
        report = json.load(fh)
    return {
        str(Path(photo["path"]).resolve())
        for photo in report.get("photos", [])
        if photo.get("decision") == "pick"
    }


def run_find(argv: list[str]) -> None:
    """`find` subcommand: copy every photo of a person into one folder."""
    from agents.person_finder import ReferenceError, default_name, find_person

    parser = argparse.ArgumentParser(
        prog="album_curator find",
        description="Find all photos containing the person in the reference photo(s).",
    )
    parser.add_argument("--input", "-i", required=True, type=Path)
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        type=Path,
        help=(
            f"Output directory; results go in <output>/{config.PEOPLE_SUBDIR}/<name>/ "
            f"and the index in <output>/{config.INDEX_SUBDIR}/."
        ),
    )
    parser.add_argument(
        "--ref",
        nargs="+",
        required=True,
        type=Path,
        help="One or more solo reference photos of the person.",
    )
    parser.add_argument("--name", default=None, help="Folder name (default: the references' folder name, else a shortened first ref name).")
    parser.add_argument(
        "--curated-only",
        action="store_true",
        help=(
            f"Search only the picks in <output>/{config.REPORT_FILENAME}; results "
            f"go in <output>/{config.PEOPLE_SUBDIR}/<name>/{config.PERSON_FROM_CURATED_SUBDIR}/."
        ),
    )
    parser.add_argument(
        "--strong",
        type=float,
        default=config.FIND_STRONG_THRESHOLD,
        help=f"Score for matches/ (default: {config.FIND_STRONG_THRESHOLD}).",
    )
    parser.add_argument(
        "--weak",
        type=float,
        default=config.FIND_WEAK_THRESHOLD,
        help=f"Score for review/ (default: {config.FIND_WEAK_THRESHOLD}).",
    )
    parser.add_argument(
        "--log-level",
        default=config.LOG_LEVEL,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)
    setup_logging(args.log_level)
    logger = logging.getLogger("orchestrator")

    if args.weak > args.strong:
        logger.error("--weak (%s) must not exceed --strong (%s).", args.weak, args.strong)
        sys.exit(2)
    refs = resolve_references(args.ref)

    started = time.perf_counter()
    input_dir = args.input.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    image_paths = discover_images(input_dir)
    if not image_paths:
        logger.error("No supported images found in %s – aborting.", input_dir)
        sys.exit(1)

    picked = None
    if args.curated_only:
        report_path = output_dir / config.REPORT_FILENAME
        if not report_path.is_file():
            logger.error("No curation report at %s; run curate first.", report_path)
            sys.exit(2)
        picked = load_picked_paths(report_path)
        outside = picked - {str(p.resolve()) for p in image_paths}
        if outside:
            logger.warning(
                "%d curated pick(s) are not in %s and will not be searched.",
                len(outside),
                input_dir,
            )

    indexer = FaceIndexer()
    index, _ = indexer.update(image_paths, output_dir / config.INDEX_SUBDIR)
    name = args.name or default_name(refs)
    try:
        matches, person_dir = find_person(
            index,
            indexer,
            refs,
            output_dir,
            name,
            strong=args.strong,
            weak=args.weak,
            allowed_paths=picked,
            subdir=config.PERSON_FROM_CURATED_SUBDIR if args.curated_only else None,
        )
    except ReferenceError as exc:
        logger.error("%s", exc)
        sys.exit(2)

    strong_n = sum(1 for m in matches if m.band == "strong")
    logger.info(
        "Found %d match(es) and %d to review among %d photo(s) in %.1fs -> %s",
        strong_n,
        len(matches) - strong_n,
        len(index.photos) if picked is None else len(picked - outside),
        time.perf_counter() - started,
        person_dir,
    )


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "index":
        run_index(argv[1:])
        return
    if argv and argv[0] == "find":
        run_find(argv[1:])
        return
    if argv and argv[0] == "curate":
        argv = argv[1:]
    args = parse_args(argv)
    setup_logging(args.log_level)
    run_pipeline(args)


if __name__ == "__main__":
    main()
