#!/bin/bash
# Run final-window jobs on a rented box, one process per job, each pinned to its own 24-core slice
# (XLA sizes its pools from the affinity mask; containers have pids.max 7680).
#   bash tools/final/run_jobs.sh "tune asv lumen 0:3" "tune asv lumen 3:6" "cmp rov 1000" ...
# Job kinds:
#   tune <domain> <method> <i:j>   equal-budget tuning slice: default + 8 configs per method, seeds 100:132, mix objective
#   cmp <domain> <method> <key> [a:b]  final paired run of one method; seeds a:b (default: the plan block, ASV
#                                  5000:5128, ROV 5000:5160); the seed range is in the tag, so split or rerun seeds never overwrite
#   stress <domain> <seeds>        adversary suite, all families, all 5 methods, tuned tag $TT
#   dev <domain> <methods> <key>   D2/D3 dev check on seeds 0:32 (no --fresh), tuned tag $TT
# At most $MAXP jobs run at once (default 3: a 32 GB V100 runs out of memory at 4+ ROV jobs); CHUNK sets seeds per batch.
set -u
cd "$(dirname "$0")/../.."
export TMPDIR=$PWD/.tmp XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_force_compilation_parallelism=8
export JAX_COMPILATION_CACHE_DIR=$PWD/.tmp/jaxcache
mkdir -p .tmp/logs results
TT=${TT:-mt1}; M=lumen,hernandez,stack,frontier,lawn; MAXP=${MAXP:-3}; CH=${CHUNK:-16}
NC=$(nproc); k=0
for job in "$@"; do
  set -- $job
  lo=$(( (k * 24) % NC )); hi=$(( lo + 23 ))
  case $1 in
    tune) T=$([ "$2" = asv ] && echo 300 || echo 1200)
          cmd="python -u -m lumen.run.tune --domain $2 --seeds 100:132 --t $T --methods $3 --cfg $4 --chunk $CH --objective mix --warm results/retune_early_pw1/tuned_$2_pw1.json,results/retune_early_pw1/tuned_$2_pw1_stack.json,results/tuned_$2.json --tag ${TT}_$3_${4/:/-}"
          log=.tmp/logs/tune_$2_$3_${4/:/-}.log ;;
    cmp)  T=$([ "$2" = asv ] && echo 300 || echo 1200)
          SD=${5:-$([ "$2" = asv ] && echo 5000:5128 || echo 5000:5160)}    # default = analyze.PLAN single block
          cmd="python -u -m lumen.run.compare --domain $2 --seeds $SD --t $T --methods $3 --tuned --tuned_tag $TT --key_offset $4 --chunk $CH --phys real --fresh --tag paper_$2_$3_k$4_s${SD/:/-}"
          log=.tmp/logs/cmp_$2_$3_k$4_s${SD/:/-}.log ;;
    dev)  T=$([ "$2" = asv ] && echo 300 || echo 1200)
          cmd="python -u -m lumen.run.compare --domain $2 --seeds 0:32 --t $T --methods $3 --tuned --tuned_tag $TT --key_offset $4 --chunk $CH --phys real --tag dev_${TT}_$2_${3//,/-}_k$4"
          log=.tmp/logs/dev_$2_${3//,/-}_k$4.log ;;
    stress) T=$([ "$2" = asv ] && echo 300 || echo 1200)
          cmd="python -u -m lumen.run.stress --domain $2 --families all --seeds $3 --methods $M --t $T --tuned_tag $TT --chunk $CH --fresh --out results/stress_paper_$2_${3/:/-}.csv"
          log=.tmp/logs/stress_$2_${3/:/-}.log ;;
    *) echo "unknown job $job"; exit 1 ;;
  esac
  while [ $(jobs -rp | wc -l) -ge $MAXP ]; do sleep 20; done
  echo "$(date -u +%H:%M) [$lo-$hi] $cmd"
  nohup taskset -c $lo-$hi .venv/bin/$cmd > $log 2>&1 &
  k=$((k + 1))
done
wait
