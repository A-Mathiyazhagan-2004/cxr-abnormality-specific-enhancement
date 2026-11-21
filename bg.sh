#!/usr/bin/env bash
# usage: bash bg.sh <logname> <python script> [args...]
# Runs a python script of this project detached (survives the launching shell) inside llmenv.
cd "$(dirname "$0")"
mkdir -p logs
source ~/.miniconda3/bin/activate llmenv
name="$1"; shift
setsid nohup python -u "$@" > "logs/${name}.log" 2>&1 < /dev/null &
echo "started $name pid $!"
