#!/usr/bin/env bash
# Server 47. Side-view training in the foreground: run_surround_wait.sh <config>. With --attach <pid> it follows a run that already exists.
cd "$(dirname "$0")/../surrounding_diffusion"; c=$1
if [ "${2:-}" = --attach ]; then p=$3; else ../.env/bin/python run.py -c "config/$c.json" -p train > "../runs/$c.log" 2>&1 < /dev/null & p=$!; echo $p > "../runs/$c.pid"; sleep 60; fi
# run.py sometimes stays alive after its last line, holding the GPU
while kill -0 $p 2>/dev/null; do sleep 10; D=$(ls -td ../runs/surround/train_"$c"_*/ | head -1); grep -q "reached the limit, End" "$D/train.log" && { sleep 15; pkill -9 -P $p; kill -9 $p 2>/dev/null; }; done; true
