#!/bin/bash
# Final campaign of protocol.md (frozen), host A. 4 processes x 8 threads at nice 10.
# Resumable: a rerun skips finished arms. Queue lines: dataset|K|first seed-last seed|arm set|stage.
BASE=$HOME/gmm-em
OUT=$BASE/runs/final
mkdir -p "$OUT"
cd "$BASE/code_frozen3"
export GMM_DATA=$BASE/data OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8
PY=$HOME/miniforge3/envs/emeans/bin/python
FULL="eem:T=1+eem:T=2+eem:T=3+eem:T=5+eem:T=10+eem:T=15+eem:T=20+eem:T=2,closing=0+eem:T=5,closing=0+eem:T=10,closing=0+eem:T=2,rev=1+eem:T=3,rev=1+eem:T=5,rev=1+eem:T=10,rev=1+eem:T=2,rev=0+eem:T=5,rev=0+eem:T=10,rev=0+A:ep=2,max=5+B+oem:T=2,bf=30,kappa=0.6+oem:T=3,bf=30,kappa=0.6+oem:T=5,bf=30,kappa=0.6+oem:T=10,bf=30,kappa=0.6+oem:T=2,bf=10,kappa=0.6+oem:T=5,bf=10,kappa=0.6+oem:T=10,bf=10,kappa=0.6+iem:T=2,M=30+iem:T=5,M=30+semvr:T=4,bf=100,rho=0.1+oem:T=2,bf=100,kappa=0.6,tau=0.1+oem:T=5,bf=100,kappa=0.6,tau=0.1+oem:T=10,bf=100,kappa=0.6,tau=0.1+em_km:max=300+em_km:max=300,pp=1"
RED="eem:T=2+eem:T=5+eem:T=10+eem:T=2,rev=1+eem:T=5,rev=1+eem:T=10,rev=1+A:ep=2,max=5+em_km:max=100"
BIG="eem:T=1+eem:T=2+eem:T=3+eem:T=5+eem:T=10+A:ep=2,max=5+oem:T=2,bf=30,kappa=0.6+oem:T=5,bf=30,kappa=0.6+oem:T=10,bf=30,kappa=0.6+eem:T=2,rev=1+eem:T=5,rev=1+eem:T=10,rev=1+em_km:max=100+em_km:max=100,pp=1"
MAIN="eem:T=1+eem:T=2+eem:T=3+eem:T=5+eem:T=10+eem:T=15+eem:T=20+eem:T=2,rev=1+eem:T=5,rev=1+eem:T=10,rev=1+A:ep=2,max=5+oem:T=2,bf=30,kappa=0.6+oem:T=5,bf=30,kappa=0.6+oem:T=10,bf=30,kappa=0.6+em_km:max=300+em_km:max=300,pp=1"
echo "start $(date '+%F %T') $(uptime)" >> "$OUT/host.log"
while IFS='|' read -r d k sr set stage; do
  [ -z "$d" ] && continue
  arms="${!set}"; f=${d//:/-}
  for s in $(seq ${sr%-*} ${sr#*-}); do
    echo "nice -n 10 $PY -u run.py --stage $stage --dataset $d --K $k --seed $s --threads 8 --out $OUT/$f.K$k.s$s.jsonl --arms '$arms' >> $OUT/$f.K$k.s$s.log 2>&1"
  done
done <<'EOF' | xargs -P 4 -I{} bash -c "{}"
glove1m|1024|0-4|FULL|heldout
deep950k|1024|0-4|FULL|heldout
glove1m|256|0-4|FULL|heldout
deep950k|256|0-4|FULL|heldout
mnist_255:pca50|100|0-4|FULL|heldout
msd_z:pca25|50|0-4|FULL|heldout
higgs_z|150|0-4|FULL|heldout
sensit_z|100|0-4|FULL|heldout
power_z|256|0-4|FULL|heldout
deep950k|4096|0-2|RED|heldout
sift950k:dq|1024|0-4|FULL|dev
sift950k:dq|256|0-4|FULL|dev
sift950k:dq:pca16|1024|0-4|FULL|dev
msd_z|256|0-4|FULL|dev
kdd_z|256|0-4|FULL|dev
census_z|256|0-4|FULL|dev
covtype_z|256|0-4|FULL|dev
zipf32|256|0-4|FULL|dev
zipf32b|256|0-4|FULL|dev
shuttle_z|64|0-4|FULL|dev
corel_z|64|0-4|FULL|dev
sift950k:dq|4096|0-2|RED|dev
glove1m|1024|5-9|MAIN|heldout
deep950k|1024|5-9|MAIN|heldout
glove1m|256|5-9|MAIN|heldout
deep950k|256|5-9|MAIN|heldout
mnist_255:pca50|100|5-9|MAIN|heldout
msd_z:pca25|50|5-9|MAIN|heldout
higgs_z|150|5-9|MAIN|heldout
sensit_z|100|5-9|MAIN|heldout
power_z|256|5-9|MAIN|heldout
covtype_z|256|5-9|MAIN|dev
EOF
echo "done $(date '+%F %T') $(uptime)" >> "$OUT/host.log"
