#!/bin/bash
# Fix-check run (protocol.md, Section 12, item 8): the method at T = 2, 5, 10 with the corrected engine, on the host
# that produced the frozen record of the same cell and seed.
#   bash fixcheck.sh host_a 4      or      bash fixcheck.sh host_b 3        (host, processes; 8 threads each, nice 10)
# Before: copy the frozen engine directory to code_fix1KP, apply variants/fix1_kernel.patch and
# variants/fix1_pairing.patch there, and run build.sh. Output: runs/fixcheck_KP.
HOST=$1; PROCS=${2:-4}
HERE=$(cd "$(dirname "$0")" && pwd)
bash "$HERE/sched.sh" "$HERE/fixcheck_$HOST.jobs" "$PROCS"
