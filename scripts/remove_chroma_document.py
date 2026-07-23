#!/usr/bin/env python3
"""
Manually remove all Chroma chunks for one ingested document (e.g. duplicate Publications vs Flyers).

Ingest stores on each chunk (see poster_pipeline ``_build_documents``):

- ``poster_id`` — sanitized stem of the **input** PDF/PNG (same as folder name under ``out/pdf/<poster_id>/``).
- ``content_type`` — ``poster_pdf`` / ``poster_png`` (Publications) or ``flyer_pdf`` / ``flyer_png`` (Flyers).
- ``source`` — absolute path to that input file at embed time (host vs Docker paths can differ).

**Example (drop only the Publications copy, keep Flyers):**

  python scripts/remove_chroma_document.py \\
    --chroma-dir /Users/users/Desktop/terarc_vera_data/chroma_db \\
    --poster-id 2021_ASCO_Predicine \\
    --content-type poster_pdf

**Example (dry-run, count matches):**

  python scripts/remove_chroma_document.py \\
    --chroma-dir .../chroma_db \\
    --poster-id 2021_ASCO_Predicine \\
    --content-type poster_pdf \\
    --dry-run

**After Chroma:** remove the matching line from ``.publications_pdf_embedded_files.json`` (or Flyers tracker)
if you do not want the next ingest to skip; delete or move the **input** PDF under ``Publications/pdf/`` or
``Flyers/pdf/``; optionally delete ``.../out/pdf/<poster_id>/`` (output dir is not stored in Chroma).

Requires the same Python env as the API (``langchain-chroma``, ``langchain-huggingface``).
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    p = argparse.ArgumentParser(
        description="Delete Chroma chunks by poster_id + content_type (manual duplicate cleanup)."
    )
    p.add_argument(
        "--chroma-dir",
        required=True,
        help="Chroma persist directory (e.g. terarc_vera_data/chroma_db, or /app/chroma_db in Docker)",
    )
    p.add_argument(
        "--poster-id",
        required=True,
        help="Chunk metadata poster_id (sanitized basename without .pdf), e.g. 2021_ASCO_Predicine",
    )
    p.add_argument(
        "--content-type",
        default="poster_pdf",
        help="Chunk metadata content_type: poster_pdf | poster_png | flyer_pdf | flyer_png (default: poster_pdf)",
    )
    p.add_argument("--dry-run", action="store_true", help="Only print how many chunks match; do not delete")
    p.add_argument(
        "--show-sources",
        action="store_true",
        help="Print unique metadata['source'] values for matching chunks (debug path mismatches)",
    )
    args = p.parse_args()

    chroma_dir = os.path.abspath(args.chroma_dir)
    if not os.path.isdir(chroma_dir):
        print(f"Not a directory: {chroma_dir}", file=sys.stderr)
        return 1

    try:
        from langchain_chroma import Chroma
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as e:
        print(f"Import error: {e}. Run from the project venv where agentic_ai deps are installed.", file=sys.stderr)
        return 1

    emb = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vs = Chroma(persist_directory=chroma_dir, embedding_function=emb)
    col = vs._collection

    where = {
        "$and": [
            {"poster_id": args.poster_id},
            {"content_type": args.content_type},
        ]
    }

    got = col.get(where=where, include=["metadatas"])
    ids = got.get("ids") or []
    metas = got.get("metadatas") or []
    n = len(ids)

    print(f"chroma_dir={chroma_dir}")
    print(f"poster_id={args.poster_id!r} content_type={args.content_type!r} -> {n} chunk(s)")

    if args.show_sources and metas:
        sources = sorted({str(m.get("source", "")) for m in metas if m})
        for s in sources:
            print(f"  source: {s}")

    if args.dry_run or n == 0:
        return 0

    col.delete(where=where)
    print(f"Deleted {n} chunk(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
