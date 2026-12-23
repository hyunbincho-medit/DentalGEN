#!/usr/bin/env bash
# HOST. One-look status of both servers (read-only).
date '+%F %T'; echo "== 235"
ssh -o BatchMode=yes -o ConnectTimeout=10 hbcho@10.100.16.235 'cd ~/repo/DentalGEN/runs; L=$(ls -t occ_*.log | head -1); echo $L; tr "\r" "\n" < $L | grep -aE "surface_mm|Traceback|OutOfMemory" | tail -4 | cut -c1-160; tr "\r" "\n" < $L | grep -a Steps | tail -1 | cut -c1-110; cat queue.log 2>/dev/null | tail -3; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; df -h ~ | tail -1 | awk "{print \"free \"\$4}"'
echo "== 47"
ssh -o BatchMode=yes -o ConnectTimeout=10 hbcho@10.100.16.47 'cd /data1/hbcho/DentalGEN/runs; tail -n 3 queue.log; echo "queued: $(tr "\n" " " < queue.txt)"; for d in $(ls -td surround/train_sur_* | head -3); do echo "$(basename $d) $(grep -h "epoch:" $d/train.log | tail -1 | cut -c1-60) | mae $(grep -h "val/mae" $d/train.log | awk "{print \$NF}" | cut -c1-7 | tr "\n" " ")"; done; [ -f vae_dental.log ] && grep -aE "^step|^done|Error" vae_dental.log | tail -2; ls -t *.log | head -3 | xargs grep -la "OutOfMemory" ; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; df -h /data1 | tail -1 | awk "{print \"free \"\$4}"'
echo "== host"; ps -eo pid,etime,args | grep "[p]ipeline/0" | cut -c1-100; free -g | sed -n 2p
