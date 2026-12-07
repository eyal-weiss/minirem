#!/bin/bash
# The method's arms of the development grid, rerun with version 3 of the rule (warm-up correction, moves allowed
# in the last pass with shared closing sums; code_v9). The baseline arms are unchanged and stay in runs/grid.
BASE=${BASE:-$HOME/gmm-em}
OUT=$BASE/runs/grid3
mkdir -p "$OUT"
cd "$BASE/code_v9"
export GMM_DATA=$BASE/data OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8
PY=$HOME/miniforge3/envs/emeans/bin/python
ARMS="eem:T=1+eem:T=2+eem:T=3+eem:T=5+eem:T=10+eem:T=15+eem:T=20"
echo "start $(date +%T) $(uptime)" >> "$OUT/host.log"
for s in 0 1 2 3 4; do
  for dk in sift950k:dq:1024 sift950k:dq:256 sift950k:dq:pca16:1024 kdd_z:256 census_z:256 covtype_z:256 msd_z:256 zipf32:256 zipf32b:256 shuttle_z:64 corel_z:64; do
    d=${dk%:*}; k=${dk##*:}; f=${d//:/-}
    echo "nice -n 10 $PY -u run.py --stage devgrid3 --dataset $d --K $k --seed $s --threads 8 --out $OUT/$f.K$k.s$s.jsonl --arms '$ARMS' >> $OUT/$f.K$k.s$s.log 2>&1"
  done
done | xargs -P 4 -I{} bash -c "{}"
echo "done $(date +%T) $(uptime)" >> "$OUT/host.log"
