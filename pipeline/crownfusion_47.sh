#!/usr/bin/env bash
# Server 47, CPU only. Finishes the CrownFusion renders copied from 235, then builds the training images and the mixed occlusal list.
set -euo pipefail
cd "$(dirname "$0")/.."; F=data/crownfusion; W=${W:-8}; P="nice -n 10 .env/bin/python"; echo $$ > runs/crownfusion.pid; say() { echo "$(date +%F_%T) $*"; }
say render; $P render/raycast_rgbd.py --scenes $F/scene --out $F/render --workers $W
say images; $P pipeline/04_build_dataset.py --render $F/render --scenes $F/scene --out "$PWD/$F/train" --split train --workers $W
say list; $P pipeline/mix_jsonl.py 4
say done; du -sh $F/*; df -h . | tail -1
