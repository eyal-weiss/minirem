#!/bin/bash
# Final campaign of protocol.md, host B, second launcher (protocol.md, Section 12, item 3): the same queue as
# final_host_b.sh run through jobs/sched.sh, with EM capped at 100 iterations for seeds 5-9. Resumable.
BASE=$HOME/gmm-em
OUT=$BASE/runs/final
cd "$BASE/code_frozen3"
export GMM_DATA=$BASE/data OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8
export PY=$HOME/miniforge3/envs/emeans/bin/python
echo "start2 $(date '+%F %T') $(uptime)" >> "$OUT/host.log"
bash jobs/sched.sh jobs/final2_host_b.jobs 4 >> "$OUT/sched.log" 2>&1
echo "done $(date '+%F %T') $(uptime)" >> "$OUT/host.log"
