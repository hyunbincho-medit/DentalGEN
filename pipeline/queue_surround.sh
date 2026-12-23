#!/usr/bin/env bash
# Server 47. Runs the configs listed in runs/queue.txt one after another, re-reading the file so jobs can be appended.
cd "$(dirname "$0")/../surrounding_diffusion"; Q=../runs/queue.txt; touch $Q; echo $$ > ../runs/queue.pid
if [ -n "${1:-}" ]; then while kill -0 "$1" 2>/dev/null; do sleep 10; done; fi
while true; do
  c=$(head -n 1 $Q); if [ -z "$c" ]; then sleep 20; continue; fi
  sed -i 1d $Q; echo "$(date +%F_%T) start $c" >> ../runs/queue.log
  timeout 24h ../.env/bin/python run.py -c "config/$c.json" -p train > "../runs/$c.log" 2>&1 < /dev/null & p=$!; echo "$p" > "../runs/$c.pid"
  # run.py sometimes stays alive after its last line, holding the GPU
  while kill -0 $p 2>/dev/null; do sleep 10; D=$(ls -td ../runs/surround/train_"$c"_*/ 2>/dev/null | head -1); [ -n "$D" ] && grep -q "reached the limit, End" "$D/train.log" && { sleep 15; pkill -9 -P $p; kill -9 $p 2>/dev/null; }; done
  echo "$(date +%F_%T) end $c" >> ../runs/queue.log; sleep 5
done
