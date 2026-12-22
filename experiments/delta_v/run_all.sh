#!/bin/bash
# All timed delta-V runs, in one GPU job step on one node:
#   srun --jobid=<id> -n 1 -c 32 -G 1 ./run_all.sh
# Results: $OUT/*.json (default $SCRATCH/popcorn-bench/deltav/final); redirect the output to $OUT/run_all.log
cd "$(dirname "$0")"
source env.sh
export OMP_NUM_THREADS=32
OUT=${OUT:-$SCRATCH/popcorn-bench/deltav/final}
mkdir -p $OUT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# one throw-away process first (cold GPU)
$PY bench_delta.py mnist -k 10 --iters 3 --reps 1 > /dev/null
for cfg in "acoustic 10" "acoustic 100" "synth:100000:64:50 10" "synth:100000:64:50 100" "mnist 10" "mnist 100" "cifar10 10" "cifar10 100"; do
  set -- $cfg
  tag=$(echo $1 | tr ':' '_')_k$2
  $PY bench_delta.py $1 -k $2 --iters 100 --reps 3 --json $OUT/bench_$tag.json
done
# float64 reference check (5000-point subsets)
$PY check_ref.py mnist -k 10 --n 5000 --iters 30
$PY check_ref.py acoustic -k 100 --n 5000 --iters 30
# stacked runs: counts only
for cfg in "mnist 100" "acoustic 100" "mnist 10"; do
  set -- $cfg
  $PY stacked_check.py $1 -k $2 -s 10 --iters 100 --json $OUT/stacked_$1_k$2.json
done
