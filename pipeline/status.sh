#!/usr/bin/env bash
# HOST. One-look status of server 47 (read-only). Server 235 is no longer used (2026-12-24 09:00).
date '+%F %T'
ssh -o BatchMode=yes -o ConnectTimeout=10 hbcho@10.100.16.47 'cd /data1/hbcho/DentalGEN/runs; echo "== CrownFusion"; tail -n 3 crownfusion_47.log
echo "== queue (pid $(cat queue.pid) $(kill -0 $(cat queue.pid) && echo alive))"; tail -n 3 queue.log | cut -c1-150; echo "waiting:"; cut -c1-110 queue47.txt
echo "== occlusal"; L=$(ls -t occ_*.log | head -1); echo $L; tr "\r" "\n" < $L | grep -aE "surface_mm|Traceback|OutOfMemory" | tail -4 | cut -c1-160; tr "\r" "\n" < $L | grep -a Steps | tail -1 | cut -c1-110
echo "== side"; for d in $(ls -td surround/train_sur_* | head -3); do echo "$(basename $d) $(grep -h "epoch:" $d/train.log | tail -1 | cut -c1-60) | mae $(grep -h "val/mae" $d/train.log | awk "{print \$NF}" | cut -c1-7 | tr "\n" " ")"; done
echo "== GPU"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; df -h /data1 | tail -1 | awk "{print \"free \"\$4}"'
