#!/usr/bin/env bash
# Server 235 (host side). Runs the shell commands in runs/queue.txt one after another once no training is active. Append lines at any time.
cd "$(dirname "$0")/.."; Q=runs/queue.txt; touch $Q; echo $$ > runs/queue.pid
busy() { docker exec dentalgen ps -eo args | grep -q "^/opt/conda/bin/python.*train_occlusal.py"; }
while true; do
  while busy; do sleep 20; done
  c=$(head -n 1 $Q); if [ -z "$c" ]; then sleep 20; continue; fi
  sed -i 1d $Q; echo "$(date +%F_%T) start $c" >> runs/queue.log; FG=1 bash -c "$c" >> runs/queue_out.log 2>&1 < /dev/null; echo "$(date +%F_%T) end($?) ${c:0:60}" >> runs/queue.log; sleep 5
done
