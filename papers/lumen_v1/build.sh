#!/bin/bash
# Build papers/lumen_v1: results pipeline (macros, tables, figures) then the PDF.
#   bash papers/lumen_v1/build.sh [make_results.py args, e.g. --method_tag <tag>]
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR=${TMPDIR:-.tmp}
PY=../../.venv/bin/python; [ -x "$PY" ] || PY=.venv/bin/python
nice -n 15 "$PY" make_results.py "$@"
tectonic main.tex                       # runs bibtex and reruns as needed
pdfinfo main.pdf 2>/dev/null | grep Pages || true
