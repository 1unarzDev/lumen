#!/bin/sh
# Paired comparisons of the cue-identify confirmation (cuetrace summaries in results/cf, made by tools/cueid/mkconfirm.py
# on 0cad704, seeds 300:332 x streams 1000/2000): lumen base vs stack / hernandez, each mechanism vs base and stack.
#     sh tools/cueid/ab_cf.sh
cd "$(dirname "$0")/../.."
P=${PYTHON:-python}
M=auc,auc_e,HOTA,IDF1,energy_wh,n_tracked_ever,n_id_end,e_per_id,lat_det_id
pr() { [ -n "$(ls results/cf/cuetrace_$1_k*_$5_sum.csv 2>/dev/null)" ] && [ -n "$(ls results/cf/cuetrace_$2_k*_$5_sum.csv 2>/dev/null)" ] && \
  $P -m lumen.run.paired --a "cf/cuetrace_$1_k*_$5_sum.csv:$3" --b "cf/cuetrace_$2_k*_$5_sum.csv:$4" --metrics $M 2>/dev/null; }
for d in asv rov; do
  echo "######## $d"
  pr CF_lbase CF_stack lumen stack $d
  pr CF_lbase CF_hern lumen hernandez $d
  pr CF_stack CF_hern stack hernandez $d
  for v in CF_lview CF_lxgv CF_lxgvp CF_ltl CF_lvt CF_laltP CF_lrv; do
    pr $v CF_lbase lumen lumen $d
    pr $v CF_stack lumen stack $d
  done
  pr CF_lxgvp CF_lxgv lumen lumen $d
  pr CF_lxgv CF_lview lumen lumen $d
  pr CF_lvt CF_ltl lumen lumen $d
done
