#!/usr/bin/env bash
# Snapshot one tools/final/analyze.py output directory into papers/lumen_v1/data/<basename>/ and record provenance.
#   papers/lumen_v1/scripts/snapshot.sh <results_final_dir>
# Copies analysis.json, tables.md, fig_*.csv, missing_rows.csv and any RESULTS.md (no raw-row CSVs, no traces);
# writes papers/lumen_v1/data/SNAPSHOT.md (source, copy time, study git commit + tags, sha256 per file).
set -euo pipefail
src="${1:?usage: snapshot.sh <results_final_dir>}"
src="$(cd "$src" && pwd)"
paper="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
study="${LUMEN_REPO:-$HOME/lumen}"
name="$(basename "$src")"
dst="$paper/data/$name"
[ -f "$src/analysis.json" ] || { echo "ERROR: $src/analysis.json not found" >&2; exit 1; }
rm -rf "$dst"; mkdir -p "$dst"
shopt -s nullglob
files=()
for f in "$src"/analysis.json "$src"/tables.md "$src"/missing_rows.csv "$src"/RESULTS.md "$src"/fig_*.csv; do
  [ -f "$f" ] && { cp -p "$f" "$dst/"; files+=("$(basename "$f")"); }
done
commit="$(git -C "$study" rev-parse HEAD 2>/dev/null || echo unknown)"
tags="$(git -C "$study" tag --points-at HEAD 2>/dev/null | paste -sd, - || true)"
tagtxt="(no tag at HEAD)"; [ -n "$tags" ] && tagtxt="tags: \`$tags\`"
dirty="$(git -C "$study" status --porcelain --untracked-files=no 2>/dev/null | wc -l)"
{
  echo "# Data snapshot"
  echo
  echo "- source: \`$src\`"
  echo "- copied (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "- study repo: \`$study\` commit \`$commit\` $tagtxt"
  echo "- tracked files modified in the study repo at copy time: $dirty"
  echo "- snapshot dir: \`data/$name/\`"
  echo
  echo "| file | sha256 |"
  echo "|---|---|"
  for f in "${files[@]}"; do echo "| $f | \`$(sha256sum "$dst/$f" | cut -d' ' -f1)\` |"; done
} > "$paper/data/SNAPSHOT.md"
echo "copied ${#files[@]} files to $dst; wrote $paper/data/SNAPSHOT.md"
