#!/bin/bash
# sched.sh JOBFILE MAXPROCS: runs the commands of JOBFILE (one per line) so that at most MAXPROCS of our run.py
# processes are on the host, counting ones started by an earlier launcher. A command whose --out file is being
# written by a running process is skipped (that process finishes it).
JOBS=$1; MAX=${2:-4}
count() { ps -u "$USER" -o comm=,args= | awk '$1 ~ /^python/ && /run\.py/' | wc -l; }
while IFS= read -r cmd <&3; do
  [ -z "$cmd" ] && continue
  out=$(echo "$cmd" | sed -n 's/.*--out \([^ ]*\) .*/\1/p'); out=$(eval echo "$out")
  if ps -u "$USER" -o comm=,args= | awk '$1 ~ /^python/' | grep -qF -- "--out $out "; then echo "skip (running): $out"; continue; fi
  while [ "$(count)" -ge "$MAX" ]; do sleep 10; done
  if [ -n "$DRY" ]; then echo "would run: ${cmd:0:160}"; else bash -c "$cmd" & sleep 5; fi
done 3< "$JOBS"
wait
