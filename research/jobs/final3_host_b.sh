#!/bin/bash
# Final campaign of protocol.md, host B, third launcher (protocol.md, Section 12, item 7): the light development cells of
# seeds 5-9; the heavy ones moved to host A (final3_host_a.sh). Resumable.
BASE=$HOME/gmm-em
OUT=$BASE/runs/final
cd "$BASE/code_frozen3"
export GMM_DATA=$BASE/data OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8
export PY=$HOME/miniforge3/envs/emeans/bin/python
echo "start3 $(date '+%F %T') $(uptime)" >> "$OUT/host.log"
bash jobs/sched.sh jobs/final3_host_b.jobs 4 >> "$OUT/sched.log" 2>&1
echo "done $(date '+%F %T') $(uptime)" >> "$OUT/host.log"
