#!/bin/bash
# Clean wall-clock comparison with the frozen code (protocol.md, Section 9), host A: one process at a time,
# 8 threads, nice 10. Start only when nothing else of ours runs on the host; the host load is logged per run.
BASE=$HOME/gmm-em
OUT=$BASE/runs/timing6
mkdir -p "$OUT"
cd "$BASE/code_frozen3"
export GMM_DATA=$BASE/data OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8
PY=$HOME/miniforge3/envs/emeans/bin/python
ARMS="eem:T=2+eem:T=5+eem:T=10+eem:T=5,rev=1+eem:T=10,rev=1+oem:T=5,bf=30,kappa=0.6+A:ep=2,max=5+em_km:max=100"
if pgrep -u "$USER" -f 'run.py' > /dev/null; then echo "other runs of ours are active; not starting" >> "$OUT/host.log"; exit 1; fi
R() { echo "start $1 K$2 s$3 $(date '+%F %T') $(uptime)" >> "$OUT/host.log"; f=${1//:/-}; nice -n 10 "$PY" -u run.py --stage timing --dataset "$1" --K "$2" --seed "$3" --threads 8 --out "$OUT/$f.K$2.s$3.jsonl" --arms "$ARMS" >> "$OUT/$f.K$2.s$3.log" 2>&1; }
for s in 0 1 2; do
  R corel_z 64 $s
  R msd_z 256 $s
  R covtype_z 256 $s
  R sift950k:dq:pca16 1024 $s
  R sift950k:dq 1024 $s
  R deep950k 1024 $s
  R glove1m 1024 $s
done
echo "done $(date '+%F %T') $(uptime)" >> "$OUT/host.log"
