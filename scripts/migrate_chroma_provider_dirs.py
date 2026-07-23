#!/usr/bin/env python3
"""
Reorganize chroma_db into provider directories:

    chroma_db/
      anthropic/     # HuggingFace MiniLM index (Anthropic chat stacks)
      openai/
        text-embedding-3-small/

Moves legacy flat files (chroma.sqlite3 at root) and empty huggingface/ into anthropic/.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

RESERVED = frozenset({"anthropic", "huggingface", "openai"})


def _dir_has_index(path: Path) -> bool:
    if not path.is_dir():
        return False
    try:
        return any(path.iterdir())
    except OSError:
        return False


def migrate_chroma(base: Path, *, dry_run: bool = False) -> None:
    base = base.resolve()
    if not base.is_dir():
        raise SystemExit(f"Chroma base not found: {base}")

    anthropic = base / "anthropic"
    openai = base / "openai"
    legacy_hf = base / "huggingface"

    print(f"Chroma base: {base}")
    print(f"  target anthropic: {anthropic}")
    print(f"  target openai:    {openai}")

    if not dry_run:
        anthropic.mkdir(parents=True, exist_ok=True)
        openai.mkdir(parents=True, exist_ok=True)

    # Root-level legacy index (pre-provider layout)
    for entry in sorted(base.iterdir()):
        if entry.name in RESERVED or entry.name.startswith("."):
            continue
        dest = anthropic / entry.name
        print(f"  move root -> anthropic: {entry.name}")
        if not dry_run:
            if dest.exists():
                raise SystemExit(f"Refusing to overwrite existing {dest}")
            shutil.move(str(entry), str(dest))

    # Old huggingface/ name -> anthropic/
    if legacy_hf.is_dir() and _dir_has_index(legacy_hf):
        print("  merge huggingface/ -> anthropic/")
        for entry in legacy_hf.iterdir():
            dest = anthropic / entry.name
            print(f"    {entry.name}")
            if not dry_run:
                if dest.exists():
                    raise SystemExit(f"Refusing to overwrite existing {dest}")
                shutil.move(str(entry), str(dest))
        if not dry_run and not any(legacy_hf.iterdir()):
            legacy_hf.rmdir()

    print()
    print("After migration:")
    for label, path in (("anthropic", anthropic), ("openai", openai)):
        ready = _dir_has_index(path)
        print(f"  {label}: {'ready' if ready else 'empty'} ({path})")
        if label == "openai" and path.is_dir():
            for sub in sorted(path.iterdir()):
                if sub.is_dir():
                    sub_ready = _dir_has_index(sub)
                    print(f"    - {sub.name}: {'ready' if sub_ready else 'empty'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate chroma_db to anthropic/ + openai/ layout.")
    parser.add_argument(
        "chroma_dir",
        nargs="?",
        default=str(Path.home() / "Desktop" / "terarc_vera_data" / "chroma_db"),
        help="Path to chroma_db (default: ~/Desktop/terarc_vera_data/chroma_db)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print actions without moving files")
    args = parser.parse_args()
    migrate_chroma(Path(args.chroma_dir), dry_run=args.dry_run)
    if args.dry_run:
        print("\n(dry run — no files moved)")
    else:
        print("\nDone. Re-run ingest if anthropic/ or openai/ subdirs need rebuilding:")
        print("  python ingest.py --embedding-profile all")


if __name__ == "__main__":
    main()
