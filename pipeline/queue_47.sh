#!/usr/bin/env bash
# Server 47. Runs the shell commands in runs/queue47.txt one after another. Append lines at any time.
cd "$(dirname "$0")/.."; Q=runs/queue47.txt; touch $Q; echo $$ > runs/queue.pid
while true; do
  c=$(head -n 1 $Q); if [ -z "$c" ]; then sleep 20; continue; fi
  sed -i 1d $Q; echo "$(date +%F_%T) start $c" >> runs/queue.log; bash -c "$c" >> runs/queue_out.log 2>&1 < /dev/null; r=$?; echo "$(date +%F_%T) end($r) ${c:0:70}" >> runs/queue.log; sleep 5
done
