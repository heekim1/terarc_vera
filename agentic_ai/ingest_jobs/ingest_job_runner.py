"""Subprocess entrypoint for admin-triggered corpus ingest."""

from __future__ import annotations

import argparse
import os
import sys
import time


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run corpus ingest for an admin job.")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--embedding-profile", default="all")
    args = parser.parse_args(argv)

    from corpus.corpus_reload import mark_corpus_reload
    from .ingest_job_store import write_job

    job_id = args.job_id
    profile_arg = args.embedding_profile
    os.environ["INGEST_SLOT_JOB_ID"] = job_id
    write_job(job_id, status="running", message="Ingest running…", pid=os.getpid())
    try:
        from ingest import run_ingest

        profiles = run_ingest(profile_arg)
        names = ", ".join(profiles) if profiles else profile_arg
        write_job(
            job_id,
            status="completed",
            message=f"Ingest completed for profile(s): {names}",
            profiles=list(profiles or []),
            finished_at=time.time(),
        )
        mark_corpus_reload()
        return 0
    except Exception as exc:
        write_job(
            job_id,
            status="failed",
            message=str(exc),
            finished_at=time.time(),
        )
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
