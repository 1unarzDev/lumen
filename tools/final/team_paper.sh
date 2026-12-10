#!/bin/bash
# Paper team runs (fixed uneven teams x coordination mode x channel), one command on a rented GPU box:
#   SEEDS=7000:7096 TT=mt1 bash tools/final/team_paper.sh
# Cells run in priority order (ROV indep / share / best coordination first, then ASV), dealt round-robin to
# LANES parallel lanes (default 4 per GPU, lane i on GPU i mod n_gpu); each lane runs its cells one after another.
# Every cell is paired with indep on the same seeds. Results: results/team_paper_{rov,asv}.csv, traces
# results/tr/team_paper_*.npz, logs .tmp/logs/team_paper_lane*.log ("LANE_k_DONE" at the end).
# Env: SEEDS (default 7000:7096), TT tuned tag for results/tuned_<domain>_<TT>.json (default mt1; empty = untuned),
#      LANES (default 4 x n_gpu), CHUNK (envs per batch; 4 fits 4 lanes on a 16 GB GPU, 8 on >= 24 GB), PY.
set -u
cd "$(dirname "$0")/../.."
SEEDS=${SEEDS:-7000:7096}; TT=${TT-mt1}; PY=${PY:-.venv/bin/python}
NG=$(nvidia-smi -L 2>/dev/null | wc -l); [ "$NG" -ge 1 ] || NG=1
LANES=${LANES:-$((4 * NG))}; CHUNK=${CHUNK:-4}
FRAC=$(python3 -c "print(round(0.92 * $NG / $LANES, 3))")
export TMPDIR=$PWD/.tmp XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=$FRAC
export JAX_COMPILATION_CACHE_DIR=$PWD/.tmp/jaxcache LUMEN_PROGRESS=1
mkdir -p .tmp/logs results
TU=$([ -n "$TT" ] && echo "--tuned --tuned_tag $TT" || echo "")
S2=evologics_s2cr_18_34
CELLS=(
  "rov_uneven indep wl_m64"   "rov_uneven share $S2"      "rov_uneven share wl_m64"   "rov_uneven voi $S2"
  "asv_uneven indep rfd900x"  "asv_uneven share rfd900x"  "asv_uneven voi rfd900x"    "rov_uneven voi wl_m64"
  "rov_uneven joint $S2"      "rov_uneven sector $S2"     "asv_uneven joint rfd900x"  "asv_uneven sector rfd900x"
  "rov_uneven sector wl_m64"  "rov_uneven joint wl_m64"
)
# ONLY="roster mode chan;roster mode chan;..." replaces the list (e.g. the 3-arm ROV block)
if [ -n "${ONLY:-}" ]; then IFS=';' read -ra CELLS <<< "$ONLY"; fi
for ((l = 0; l < LANES; l++)); do
  cmds=""
  for ((c = l; c < ${#CELLS[@]}; c += LANES)); do
    set -- ${CELLS[$c]}
    T=$([ "${1%%_*}" = asv ] && echo 300 || echo 1200)
    SE=$([ "$3" = perfect ] && echo "--share_every 4" || echo "")
    cmds+="$PY -u -m lumen.run.team_compare --roster $1 --modes $2 --chan $3 $SE --seeds $SEEDS --t $T --tag paper_${1%%_*} --chunk $CHUNK --plots 0 --fresh $TU; "
  done
  [ -z "$cmds" ] && continue
  echo "lane $l (GPU $((l % NG))): $cmds"
  CUDA_VISIBLE_DEVICES=$((l % NG)) nohup bash -c "$cmds echo LANE_${l}_DONE" > .tmp/logs/team_paper_lane$l.log 2>&1 < /dev/null &
done
wait
echo ALL_TEAM_PAPER_DONE
