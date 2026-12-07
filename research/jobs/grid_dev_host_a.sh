#!/bin/bash
# Grid of protocol.md, host A, development cells part. 4 processes x 8 threads at nice 10. Resumable: a rerun skips finished arms.
BASE=$HOME/gmm-em
OUT=$BASE/runs/grid
mkdir -p "$OUT"
cd "$BASE/code_frozen"
export GMM_DATA=$BASE/data OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8
PY=$HOME/miniforge3/envs/emeans/bin/python
FULL="eem:T=1+eem:T=2+eem:T=3+eem:T=5+eem:T=10+eem:T=20+em_km:max=300+A:ep=2,max=5+B+eem:T=2,rev=1+eem:T=3,rev=1+eem:T=5,rev=1+eem:T=10,rev=1+eem:T=2,rev=0+eem:T=5,rev=0+eem:T=10,rev=0+oem:T=2,bf=30,kappa=0.6+oem:T=3,bf=30,kappa=0.6+oem:T=5,bf=30,kappa=0.6+oem:T=10,bf=30,kappa=0.6+oem:T=2,bf=10,kappa=0.6+oem:T=5,bf=10,kappa=0.6+oem:T=10,bf=10,kappa=0.6+iem:T=2,M=30+iem:T=5,M=30+semvr:T=4,bf=100,rho=0.1+oem:T=2,bf=100,kappa=0.6,tau=0.1+oem:T=5,bf=100,kappa=0.6,tau=0.1+oem:T=10,bf=100,kappa=0.6,tau=0.1+eem:T=15"
RED="eem:T=2+eem:T=5+eem:T=10+eem:T=2,rev=1+eem:T=5,rev=1+eem:T=10,rev=1+A:ep=2,max=5+em_km:max=100"
echo "start $(date +%T) $(uptime)" >> "$OUT/host.log"
# cell = dataset:K:number of seeds:arm set
for cell in sift950k:dq:1024:5:FULL sift950k:dq:256:5:FULL kdd_z:256:5:FULL census_z:256:5:FULL covtype_z:256:5:FULL msd_z:256:5:FULL zipf32:256:5:FULL zipf32b:256:5:FULL shuttle_z:64:5:FULL corel_z:64:5:FULL; do
  ns=${cell##*:}; rest=${cell%:*}; set=${ns}; ns=${rest##*:}; rest=${rest%:*}; k=${rest##*:}; d=${rest%:*}; f=${d//:/-}
  if [ "$set" = RED ]; then arms="$RED"; else arms="$FULL"; fi
  for s in $(seq 0 $((ns - 1))); do
    echo "nice -n 10 $PY -u run.py --stage ${STAGE:-grid} --dataset $d --K $k --seed $s --threads 8 --out $OUT/$f.K$k.s$s.jsonl --arms '$arms' >> $OUT/$f.K$k.s$s.log 2>&1"
  done
done | xargs -P 4 -I{} bash -c "{}"
echo "done $(date +%T) $(uptime)" >> "$OUT/host.log"
