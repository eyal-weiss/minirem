#!/bin/bash
# Final campaign of protocol.md, host A, third launcher (protocol.md, Section 12, item 7): development cells of
# seeds 5-9 taken over from host B (KDD, Census, MSD), after the ablation runs; then the clean timing run.
BASE=$HOME/gmm-em
OUT=$BASE/runs/final
cd "$BASE/code_frozen3"
export GMM_DATA=$BASE/data OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8
export PY=$HOME/miniforge3/envs/emeans/bin/python
while pgrep -u "$USER" -f 'jobs/final_ablate_host_a.sh' > /dev/null; do sleep 60; done
echo "start3 $(date '+%F %T') $(uptime)" >> "$OUT/host.log"
bash jobs/sched.sh jobs/final3_host_a.jobs 4 >> "$OUT/sched.log" 2>&1
echo "done3 $(date '+%F %T') $(uptime)" >> "$OUT/host.log"
sleep 30
bash jobs/timing6_host_a.sh
