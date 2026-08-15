import argparse
import logging
import os
import shutil
import sys
import time

from catalog.catalog_sqlite import (
    catalog_json_path,
    ensure_catalog_database_from_json,
    load_catalog_json,
    log_catalog_resource_counts,
    ordered_catalog_resource_types,
    summarize_catalog_json_by_resource_type,
)
from catalog.corpus_catalog_scanner import ensure_catalog_json_from_corpus
from model_registry import (
    EMBEDDING_PROFILES,
    EXTRACT_TRACKER_PROFILE,
    chroma_index_ready,
    chroma_persist_directory,
    ingest_profiles_to_run,
    normalize_embedding_profile,
)
from corpus.resources_layout import embedding_tracker_filename, list_pending_ingest_files

from agent import UnifiedDataAgent
from server import _RESOURCES_ROOT, _load_resources_incrementally

ingest_logger = logging.getLogger("vera.ingest")

_INGEST_SLOT_JOB_ENV = "INGEST_SLOT_JOB_ID"
_INGEST_SLOT_OWNED_ENV = "INGEST_SLOT_OWNED"


def _occupy_ingest_slot(message: str) -> str:
    """Claim the single global ingest slot unless this process already owns it."""
    existing = (os.getenv(_INGEST_SLOT_JOB_ENV) or "").strip()
    if existing:
        return existing
    from ingest_jobs.ingest_job_store import claim_ingest_job

    job_id = f"cli-{os.getpid()}-{int(time.time())}"
    busy = claim_ingest_job(
        job_id,
        status="running",
        message=message,
        pid=os.getpid(),
        pending_files=list_pending_ingest_files(),
    )
    if busy:
        raise RuntimeError(
            f"Ingest already in progress (job {busy.get('id')}). "
            "Wait for it to finish before starting another — ingest is global, "
            "not per resource type or category."
        )
    os.environ[_INGEST_SLOT_OWNED_ENV] = job_id
    os.environ[_INGEST_SLOT_JOB_ENV] = job_id
    return job_id


def _release_owned_ingest_slot(job_id: str, *, status: str, message: str) -> None:
    if (os.getenv(_INGEST_SLOT_OWNED_ENV) or "") != job_id:
        return
    from ingest_jobs.ingest_job_store import write_job

    write_job(job_id, status=status, message=message, finished_at=time.time())  # type: ignore[arg-type]
    os.environ.pop(_INGEST_SLOT_OWNED_ENV, None)


def _ensure_stdout_logging() -> None:
    """Route ingest + server ingest logs to stdout (default logging uses stderr)."""
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    log = logging.getLogger("vera.ingest")
    log.setLevel(level)
    # Avoid duplicate records via root handlers.
    log.propagate = False
    has_stdout = any(
        isinstance(h, logging.StreamHandler)
        and getattr(h, "stream", None) is sys.stdout
        for h in log.handlers
    )
    if not has_stdout:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(fmt)
        log.addHandler(handler)


def _provider_group_label(profile: str, prof_meta: dict) -> str:
    if profile == EXTRACT_TRACKER_PROFILE or prof_meta.get("provider") == "huggingface":
        return "Anthropic (vector index)"
    if prof_meta.get("provider") == "openai":
        return "OpenAI (vector index)"
    return str(prof_meta.get("provider", profile))


def _log_profile_banner(profile: str, prof_meta: dict) -> None:
    """Highly visible start banner per embedding profile."""
    provider = prof_meta.get("provider", "?")
    model = prof_meta.get("embedding_model", "?")
    chroma = chroma_persist_directory(profile, for_write=True)
    group = _provider_group_label(profile, prof_meta)
    trackers = (
        f"extract trackers: {EXTRACT_TRACKER_PROFILE} | "
        f"embed trackers: {profile}"
    )
    lines = [
        "",
        "=" * 72,
        f"INGEST PROFILE: {profile}  [{group}]",
        f"  provider: {provider}",
        f"  embedding model: {model}",
        f"  chroma path: {chroma}",
        f"  {trackers}",
        "=" * 72,
    ]
    block = "\n".join(lines)
    print(block, flush=True)
    ingest_logger.info(
        "Starting profile %s (%s / %s) → %s",
        profile,
        provider,
        model,
        chroma,
    )


def _env_bool(name: str, default: str = "true") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def _startup_ingest_force() -> bool:
    return os.getenv("STARTUP_INGEST_FORCE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _startup_ingest_skip_if_ready(profiles: list[str]) -> bool:
    """Skip entrypoint ingest when every requested Chroma index already exists."""
    if _startup_ingest_force():
        return False
    if os.getenv("STARTUP_INGEST_SKIP_IF_READY", "").strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return False
    return bool(profiles) and all(
        chroma_index_ready(normalize_embedding_profile(p)) for p in profiles
    )


def _ingest_profile_recoverable_error(exc: BaseException) -> bool:
    """OpenAI quota / rate-limit errors should not crash the whole ingest run."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if "ratelimit" in name or "rate limit" in msg or "429" in msg:
        return True
    if "insufficient_quota" in msg or "quota" in msg:
        return True
    return False


def _build_ingest_agent() -> UnifiedDataAgent:
    api_key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
    openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    completed_profiles: list[str] = []
    skipped_profiles: list[str] = []
    if not api_key and not openai_key:
        raise RuntimeError("ANTHROPIC_API_KEY or OPENAI_API_KEY required for ingest.")

    model_name = os.getenv("MODEL_NAME", "claude-haiku-4-5-20251001")
    temperature = float(os.getenv("MODEL_TEMPERATURE", "0.0"))
    retriever_k = int(os.getenv("RETRIEVER_K", 15))
    score_threshold = float(os.getenv("SCORE_THRESHOLD", 0.5))
    max_context_chars = int(os.getenv("MAX_CONTEXT_CHARS", 80000))
    keyword_k = int(os.getenv("KEYWORD_K", 64))
    chunk_size = int(os.getenv("CHUNK_SIZE", 1000))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", 200))
    high_recall_mode = _env_bool("HIGH_RECALL_MODE", "true")
    high_recall_scan_k = int(os.getenv("HIGH_RECALL_SCAN_K", 200))

    from llm_models import max_tokens_for_model

    return UnifiedDataAgent(
        db_uri=None,
        anthropic_api_key=api_key or None,
        openai_api_key=openai_key or None,
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens_for_model(model_name),
        retriever_k=retriever_k,
        score_threshold=score_threshold,
        max_context_chars=max_context_chars,
        keyword_k=keyword_k,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        high_recall_mode=high_recall_mode,
        high_recall_scan_k=high_recall_scan_k,
        ingest_only=True,
    )


def run_ingest(
    embedding_profile: str | None = None,
    *,
    agent: UnifiedDataAgent | None = None,
) -> list[str]:
    """
    Run corpus ingest for one or more embedding profiles (use 'all' for every profile).
    Callable from CLI or API server startup.
    """
    _ensure_stdout_logging()
    if embedding_profile:
        profile_arg = embedding_profile
    else:
        profile_arg = os.getenv("STARTUP_INGEST_PROFILES") or "all"
    profiles = ingest_profiles_to_run(profile_arg)
    if _startup_ingest_skip_if_ready(profiles):
        msg = (
            f"Ingest skipped — Chroma index already ready for profile(s): "
            f"{', '.join(profiles)} (set STARTUP_INGEST_FORCE=true to re-run)"
        )
        print(msg, flush=True)
        ingest_logger.info(msg)
        return profiles
    slot_id = _occupy_ingest_slot("CLI ingest running…")
    try:
        result = _run_ingest_body(profiles, agent=agent)
        _release_owned_ingest_slot(
            slot_id,
            status="completed",
            message=f"Ingest completed for profile(s): {', '.join(result)}",
        )
        return result
    except Exception as exc:
        _release_owned_ingest_slot(slot_id, status="failed", message=str(exc))
        raise


def _run_ingest_body(
    profiles: list[str],
    *,
    agent: UnifiedDataAgent | None = None,
) -> list[str]:
    ingest_logger.info(
        "Ingest started — profile(s): %s (resources=%s)",
        ", ".join(profiles),
        _RESOURCES_ROOT,
    )

    catalog_json = catalog_json_path()
    catalog_missing = not os.path.isfile(catalog_json)
    has_resources = os.path.isdir(_RESOURCES_ROOT)

    api_key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
    openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    completed_profiles: list[str] = []
    skipped_profiles: list[str] = []
    corpus_changed = False

    if has_resources:
        ingest_agent = agent or _build_ingest_agent()
        for profile in profiles:
            prof_meta = EMBEDDING_PROFILES[profile]
            if prof_meta["provider"] == "openai" and not openai_key:
                msg = f"SKIP profile {profile} — OPENAI_API_KEY not set."
                print(msg, flush=True)
                ingest_logger.warning(msg)
                skipped_profiles.append(profile)
                continue
            _log_profile_banner(profile, prof_meta)
            if profile != EXTRACT_TRACKER_PROFILE:
                ingest_logger.info(
                    "Phase 1 extract: trackers %s (e.g. %s)",
                    EXTRACT_TRACKER_PROFILE,
                    embedding_tracker_filename(
                        "Poster", "pdf", embedding_profile=EXTRACT_TRACKER_PROFILE
                    ),
                )
                ingest_logger.info(
                    "Phase 2 embed [%s]: trackers e.g. %s",
                    profile,
                    embedding_tracker_filename("Poster", "pdf", embedding_profile=profile),
                )
            else:
                ingest_logger.info(
                    "Phase 1+2 extract+embed [%s]: trackers e.g. %s",
                    profile,
                    embedding_tracker_filename("Poster", "pdf", embedding_profile=profile),
                )
            ingest_logger.info("[%s] Starting corpus scan + embedding...", profile)
            try:
                stats = _load_resources_incrementally(ingest_agent, embedding_profile=profile)
            except Exception as exc:
                if _ingest_profile_recoverable_error(exc):
                    msg = (
                        f"SKIP profile {profile} after embed API error "
                        f"(existing Chroma index kept): {exc}"
                    )
                    print(msg, flush=True)
                    ingest_logger.warning(msg)
                    skipped_profiles.append(profile)
                    continue
                raise
            if int(stats.get("processed") or 0) > 0 or int(
                stats.get("purged_older_versions") or 0
            ) > 0:
                corpus_changed = True
            ingest_logger.info("[%s] Profile finished.", profile)
            completed_profiles.append(profile)
            if chroma_index_ready(profile):
                ingest_logger.info("[%s] Chroma index ready.", profile)
            else:
                ingest_logger.warning(
                    "[%s] Chroma index still missing at %s",
                    profile,
                    chroma_persist_directory(profile, for_write=True),
                )
            print(f"--- DONE profile: {profile} ---\n", flush=True)
    elif not has_resources:
        ingest_logger.warning(
            "Resources directory missing at %s — skipping Chroma ingest.", _RESOURCES_ROOT
        )

    if catalog_missing:
        if api_key and has_resources:
            ingest_logger.info(
                "catalog.json missing — building with LLM from extracted_text.md (and classifier prefill)..."
            )
            ensure_catalog_json_from_corpus(catalog_json, quiet=False)
            corpus_changed = True
        else:
            ingest_logger.warning(
                "catalog.json missing at %s — run ingest with ANTHROPIC_API_KEY or "
                "python -m catalog.corpus_catalog_scanner after extracted_text.md exists.",
                catalog_json,
            )
    elif has_resources:
        ingest_logger.info("catalog.json present — refreshing from classifier.json...")
        ensure_catalog_json_from_corpus(catalog_json, quiet=False)

    if os.path.isfile(catalog_json):
        counts = summarize_catalog_json_by_resource_type(load_catalog_json(catalog_json))
        ordered = ordered_catalog_resource_types(
            {rt: {"total": counts.get(rt, 0)} for rt in counts}
        )
        parts = ", ".join(f"{rt}={counts.get(rt, 0)}" for rt in ordered)
        ingest_logger.info("catalog.json counts: %s", parts)

    ingest_logger.info("Building catalog.sqlite from catalog.json...")
    rebuilt = ensure_catalog_database_from_json(force=True)
    if rebuilt:
        ingest_logger.info("catalog.sqlite rebuilt from catalog.json.")
    else:
        ingest_logger.warning("catalog.sqlite was not rebuilt (missing catalog.json?).")
    log_catalog_resource_counts()

    if corpus_changed:
        from corpus.corpus_purge import clear_llm_cache

        cleared = clear_llm_cache()
        ingest_logger.info(
            "Cleared %s LLM cache row(s) after corpus ingest change", cleared
        )

    ingest_logger.info("Ingestion completed for profile(s): %s", ", ".join(profiles))
    ingest_logger.info(
        "FINAL SUMMARY — requested=[%s] completed=[%s] skipped=[%s]",
        " -> ".join(profiles) or "-",
        " -> ".join(completed_profiles) or "-",
        " -> ".join(skipped_profiles) or "-",
    )
    for profile in profiles:
        path = chroma_persist_directory(profile, for_write=True)
        ready = chroma_index_ready(profile)
        ingest_logger.info(
            "INDEX %s — profile=%s path=%s",
            "READY" if ready else "MISSING",
            profile,
            path,
        )
    print(f"INGEST COMPLETE — profiles: {', '.join(profiles)}", flush=True)
    print(
        "  anthropic index: "
        f"{chroma_persist_directory('huggingface', for_write=True)} "
        f"({'ready' if chroma_index_ready('huggingface') else 'missing'})",
        flush=True,
    )
    oid = "openai-small"
    print(
        f"  {oid} index: {chroma_persist_directory(oid, for_write=True)} "
        f"({'ready' if chroma_index_ready(oid) else 'missing'})",
        flush=True,
    )
    return profiles


def _resolve_resources_pdf(pdf_arg: str) -> str:
    """Resolve a PDF path under RESOURCES_ROOT (absolute or relative)."""
    raw = (pdf_arg or "").strip()
    if not raw:
        raise ValueError("Empty PDF path")
    if os.path.isabs(raw) and os.path.isfile(raw):
        return os.path.abspath(raw)
    root = os.path.abspath(_RESOURCES_ROOT)
    candidate = os.path.abspath(os.path.join(root, raw.lstrip("/")))
    if os.path.isfile(candidate):
        return candidate
    raise FileNotFoundError(
        f"PDF not found: {raw} (looked under {root})"
    )


def reextract_one_pdf(
    pdf_path: str,
    *,
    ocr_zoom: int,
    embedding_profile: str | None = "huggingface",
    extract_only: bool = False,
    agent: UnifiedDataAgent | None = None,
) -> None:
    """
    Re-run OCR/extract (and optionally embed) for a single resources-layout PDF.

    Uses the same poster_pipeline paths as bulk ingest. Escalation to higher zoom
    still applies when INGEST_PDF_OCR_ZOOM_ESCALATE=true (thin extract quality).
    """
    _ensure_stdout_logging()
    from corpus.resources_layout import (
        discover_resources,
        embedding_tracker_filename,
        media_tracker_bucket,
    )
    from poster_pipeline import (
        _build_documents,
        _corpus_tracker_key,
        _extract_corpus_pdf_for_ingest,
        _file_stamp,
        _load_embedding_tracker,
        _make_tracker_entry,
        _prune_extraction_sidecars,
        _save_embedding_tracker,
        _tracker_version_for,
        _write_catalog_classifier_json,
        _write_extracted_text_md,
        resolve_ingest_pdf_ocr_zoom,
    )
    from server import _delete_chroma_chunks_for_document, _embed_poster_documents

    abs_pdf = _resolve_resources_pdf(pdf_path)
    zoom = resolve_ingest_pdf_ocr_zoom(ocr_zoom)
    inputs = discover_resources(_RESOURCES_ROOT)
    inp = next((i for i in inputs if os.path.abspath(str(i.abs_path)) == abs_pdf), None)
    if inp is None:
        raise FileNotFoundError(
            f"PDF is not under resources layout: {abs_pdf}\n"
            f"Expected under {_RESOURCES_ROOT}/{{Poster|Publication|Flyer}}/…/pdf/"
        )

    out_dir = str(inp.out_dir)
    basename = os.path.basename(abs_pdf)
    ingest_logger.info(
        "Re-extract %s → %s (start_zoom=%s, resource_type=%s)",
        basename,
        out_dir,
        zoom,
        inp.resource_type,
    )
    print(
        f"Re-extract: {inp.resource_type}/{inp.category}/{basename}\n"
        f"  out: {out_dir}\n"
        f"  OCR start zoom: {zoom} (max via INGEST_PDF_OCR_ZOOM_MAX, escalate="
        f"{os.getenv('INGEST_PDF_OCR_ZOOM_ESCALATE', 'true')})",
        flush=True,
    )

    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    page_texts = _extract_corpus_pdf_for_ingest(
        abs_pdf,
        out_dir,
        zoom=zoom,
        resource_type=inp.resource_type,
    )
    if not os.path.isfile(os.path.join(out_dir, "extracted_text.md")):
        _write_extracted_text_md(out_dir, page_texts or [])
    catalog_item = _write_catalog_classifier_json(out_dir, inp)
    md_path = os.path.join(out_dir, "extracted_text.md")
    md_len = os.path.getsize(md_path) if os.path.isfile(md_path) else 0
    print(
        f"  extracted_text.md: {md_len} bytes",
        flush=True,
    )
    # OCR/AI write page PNGs under images/; corpus ingest keeps only text + classifier.json.
    _prune_extraction_sidecars(out_dir)

    if extract_only:
        print("Extract-only — skipped Chroma embed. Update catalog with ingest or scanner if needed.", flush=True)
        return

    prof_arg = (embedding_profile or "huggingface").strip()
    if prof_arg.lower() == "all":
        prof_arg = "huggingface"
    profile = normalize_embedding_profile(prof_arg)
    poster_id = os.path.splitext(basename)[0]
    ingest_agent = agent or _build_ingest_agent()
    docs = _build_documents(
        source_path=inp.app_source_path,
        poster_id=poster_id,
        page_texts=page_texts,
        page_image_urls={},
        chunk_size=ingest_agent.chunk_size,
        chunk_overlap=ingest_agent.chunk_overlap,
        content_type=inp.content_type,
        classifier_metadata=catalog_item,
    )
    chroma_dir = chroma_persist_directory(profile, for_write=True)
    n_chunks = len(docs)
    replace_index = os.getenv("INGEST_REPLACE_CHROMA_ON_REEXTRACT", "true").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if replace_index:
        _delete_chroma_chunks_for_document(
            ingest_agent,
            profile,
            poster_id=poster_id,
            source_path=inp.app_source_path,
        )
    _embed_poster_documents(ingest_agent, docs, chroma_dir, profile)
    print(f"  embedded {n_chunks} chunks → {chroma_dir} (profile={profile})", flush=True)
    if not replace_index:
        print(
            "  Warning: INGEST_REPLACE_CHROMA_ON_REEXTRACT=false — old chunks may still be in Chroma.",
            flush=True,
        )

    stamp = _file_stamp(abs_pdf)
    tracker_key = _corpus_tracker_key(inp.resource_type, inp.category, abs_pdf)
    bucket = media_tracker_bucket(inp.media_format)
    index_version = _tracker_version_for(inp.resource_type, bucket)
    entry = _make_tracker_entry(stamp, inp=inp)

    for prof in {EXTRACT_TRACKER_PROFILE, profile}:
        tracker_name = embedding_tracker_filename(
            inp.resource_type, bucket, embedding_profile=prof
        )
        tracker_file = os.path.join(_RESOURCES_ROOT, tracker_name)
        tracker = _load_embedding_tracker(tracker_file)
        tracked = dict(tracker.get("files") or {})
        tracked[tracker_key] = entry
        _save_embedding_tracker(tracker_file, index_version, tracked)
        ingest_logger.info("Updated tracker %s for %s", tracker_name, tracker_key)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest corpus into Chroma by embedding profile.")
    parser.add_argument(
        "--embedding-profile",
        default=(os.getenv("STARTUP_INGEST_PROFILES") or "all"),
        choices=("huggingface", "openai-small", "all"),
        help=(
            "huggingface | openai-small | all "
            "(default: STARTUP_INGEST_PROFILES, else all)"
        ),
    )
    parser.add_argument(
        "--pdf",
        metavar="PATH",
        help=(
            "Re-ingest one PDF under resources/ (path or basename). "
            "Use with --ocr-zoom; add --extract-only to skip Chroma embed."
        ),
    )
    parser.add_argument(
        "--ocr-zoom",
        type=int,
        choices=(1, 2, 3, 4),
        metavar="N",
        help="Starting OCR raster zoom for --pdf (1–4). Also set INGEST_PDF_OCR_ZOOM.",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="With --pdf: rewrite extracted_text.md only, do not embed.",
    )
    args = parser.parse_args()

    if args.pdf:
        from poster_pipeline import resolve_ingest_pdf_ocr_zoom

        if args.ocr_zoom is not None:
            os.environ["INGEST_PDF_OCR_ZOOM"] = str(args.ocr_zoom)
            os.environ["POSTER_PDF_ZOOM"] = str(args.ocr_zoom)
        zoom = args.ocr_zoom if args.ocr_zoom is not None else resolve_ingest_pdf_ocr_zoom()
        profile = None if args.extract_only else args.embedding_profile
        try:
            slot_id = _occupy_ingest_slot("CLI PDF re-extract running…")
        except RuntimeError as exc:
            if "already in progress" in str(exc).lower():
                print(str(exc), file=sys.stderr)
                raise SystemExit(1) from exc
            raise
        try:
            reextract_one_pdf(
                args.pdf,
                ocr_zoom=zoom,
                embedding_profile=profile,
                extract_only=args.extract_only,
            )
            _release_owned_ingest_slot(
                slot_id,
                status="completed",
                message="PDF re-extract completed",
            )
        except Exception as exc:
            _release_owned_ingest_slot(slot_id, status="failed", message=str(exc))
            raise
        return

    try:
        run_ingest(args.embedding_profile)
    except RuntimeError as exc:
        if "already in progress" in str(exc).lower():
            print(str(exc), file=sys.stderr)
            raise SystemExit(1) from exc
        raise


if __name__ == "__main__":
    main()
