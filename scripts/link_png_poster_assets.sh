#!/usr/bin/env bash
# Replace out/png/<poster_id>/images/page_001_img_01.png with a symlink to the
# canonical file under Publications/png/. Handles:
#   - .png / .jpg / .jpeg / .webp sources
#   - poster dirs ending in ._2, ._3, … (duplicate disambiguation) vs source without suffix
#   - relative symlink targets so the tree stays portable
#
# Usage:
#   PUB=/path/to/Publications ./scripts/link_png_poster_assets.sh
#   # or edit default below

set -euo pipefail

PUB="/Users/users/Desktop/terarc_vera_data/Publications"
OUT="$PUB/out/png"
SRC_DIR="$PUB/png"
OUT_NAME="page_001_img_01.png"

# Relative path from directory $1 to absolute file $2 (pure bash; for ln -s targets).
relpath_from_dir_to_file() {
  local start="$1"
  local target="$2"
  start="$(cd "$start" && pwd)" || return 1
  local tdir tbase
  tdir="$(cd "$(dirname "$target")" && pwd)" || return 1
  tbase="$(basename "$target")"

  local IFS=/
  local -a SP TP
  read -r -a SP <<< "${start#/}"
  read -r -a TP <<< "${tdir#/}"
  unset IFS

  local n_s=${#SP[@]}
  local n_t=${#TP[@]}
  local i=0
  while [[ $i -lt $n_s && $i -lt $n_t && "${SP[i]}" == "${TP[i]}" ]]; do
    i=$((i + 1))
  done

  local up=""
  local j=$i
  while [[ $j -lt $n_s ]]; do
    up="${up}../"
    j=$((j + 1))
  done

  local down=""
  while [[ $i -lt $n_t ]]; do
    down="${down}${TP[i]}/"
    i=$((i + 1))
  done

  printf '%s%s%s\n' "$up" "$down" "$tbase"
}

resolve_source() {
  local id="$1"
  local ext cand stripped

  for ext in png jpg jpeg webp; do
    cand="$SRC_DIR/${id}.${ext}"
    if [[ -f "$cand" ]]; then
      echo "$cand"
      return 0
    fi
  done

  # Strip trailing ._N (e.g. ...oligonucleotides._2) and retry
  stripped="$id"
  if [[ "$stripped" =~ \._[0-9]+$ ]]; then
    stripped="${stripped%._*}"
    for ext in png jpg jpeg webp; do
      cand="$SRC_DIR/${stripped}.${ext}"
      if [[ -f "$cand" ]]; then
        echo "$cand"
        return 0
      fi
    done
  fi

  # Strip trailing _N only when preceded by non-digit (avoid breaking real stems)
  stripped="$id"
  if [[ "$stripped" =~ [^0-9]_[0-9]+$ ]]; then
    stripped="${stripped%_[0-9]*}"
    if [[ "$stripped" != "$id" ]]; then
      for ext in png jpg jpeg webp; do
        cand="$SRC_DIR/${stripped}.${ext}"
        if [[ -f "$cand" ]]; then
          echo "$cand"
          return 0
        fi
      done
    fi
  fi

  # Unique prefix match: source basename starts with poster id (truncation cases)
  local matches=()
  shopt -s nullglob
  for cand in "$SRC_DIR/${id}"*.{png,jpg,jpeg,webp}; do
    [[ -f "$cand" ]] || continue
    matches+=("$cand")
  done
  shopt -u nullglob
  if [[ ${#matches[@]} -eq 1 ]]; then
    echo "${matches[0]}"
    return 0
  fi

  return 1
}

main() {
  if [[ ! -d "$OUT" ]]; then
    echo "error: missing out dir: $OUT" >&2
    exit 1
  fi
  if [[ ! -d "$SRC_DIR" ]]; then
    echo "error: missing png dir: $SRC_DIR" >&2
    exit 1
  fi

  for d in "$OUT"/*/; do
    [[ -d "$d" ]] || continue
    id="$(basename "${d%/}")"
    imgdir="${d}images"
    o="${imgdir}/${OUT_NAME}"

    [[ -f "$o" ]] || continue

    s="$(resolve_source "$id" || true)"
    if [[ -z "${s:-}" ]]; then
      echo "skip (no source for id): $id"
      continue
    fi

    imgdir_abs="$(cd "$imgdir" && pwd)"
    s_abs="$(cd "$(dirname "$s")" && pwd)/$(basename "$s")"
    rel="$(relpath_from_dir_to_file "$imgdir_abs" "$s_abs")"

    rm -f "$o"
    ( cd "$imgdir" && ln -s "$rel" "$OUT_NAME" )
    echo "linked: $o -> $rel  ($s_abs)"
  done
}

main "$@"
