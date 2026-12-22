#!/bin/bash
# All timed stacked delta-V runs, in one GPU job step on one node:
#   OUT=<dir> srun --jobid=<id> -n 1 -c 32 -G 1 ./run_stacked.sh > <dir>/run_stacked.log
cd "$(dirname "$0")"
source env.sh
export OMP_NUM_THREADS=32
OUT=${OUT:-$SCRATCH/popcorn-bench/deltav/stacked_final}
mkdir -p $OUT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# one throw-away process first (cold GPU)
$PY bench_delta.py mnist -k 10 --iters 3 --reps 1 > /dev/null
for cfg in "acoustic 100" "synth:100000:64:50 100" "mnist 100" "mnist 10" "cifar10 100"; do
  set -- $cfg
  tag=$(echo $1 | tr ':' '_')_k$2
  $PY bench_stacked_delta.py $1 -k $2 -s 10 --iters 100 --reps 3 --json $OUT/stacked_bench_$tag.json
done
# float64 reference check (5000-point subsets, 4 runs)
$PY check_stacked.py mnist -k 10 -s 4 --n 5000 --iters 30
$PY check_stacked.py acoustic -k 100 -s 4 --n 5000 --iters 30
