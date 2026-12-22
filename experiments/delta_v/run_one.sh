#!/bin/bash
# usage: run_one.sh <script.py> <args...>   (inside a GPU job)
cd "$(dirname "$0")"
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec $PY "$@"
