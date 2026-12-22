# Environment of the delta-V experiments on Perlmutter (build: see README in this directory)
export PYTHONPATH=${POPCORN_PY:-$SCRATCH/popcorn-build/deltav_py/python}
export LD_LIBRARY_PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/math_libs/12.9/lib64:/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9/lib64:$LD_LIBRARY_PATH
PY=${PY:-$SCRATCH/conda/popcorn/bin/python}
