#!/usr/bin/env bash
# Server 47. Start one side-view training: run_surround.sh <config name> <log name>. The pid is kept in runs/<log>.pid.
set -euo pipefail
cd "$(dirname "$0")/../surrounding_diffusion"; mkdir -p ../runs
nohup ../.env/bin/python run.py -c "config/$1.json" -p train > "../runs/$2.log" 2>&1 < /dev/null &
echo $! > "../runs/$2.pid"; echo "started $1 pid $(cat ../runs/$2.pid)"
