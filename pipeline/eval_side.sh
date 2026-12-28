#!/usr/bin/env bash
# Server 47. Mesh evaluation of side checkpoints on val: eval_side.sh <run pattern> <tag> <epochs...>. With the true occlusal view (gtocc) and end to end (full).
cd "$(dirname "$0")/.."; r=$(ls -td runs/surround/train_$1_*/ | head -1); t=$2; shift 2; U=${UNET:-runs/occ_rot15/best/unet_ema}; V=${VAE:-runs/from235/weights/vae_dental}; P=.env/bin/python
for e in "$@"; do f=$r/checkpoint/${e}_Network_ema.pth; [ -e $f ] || { echo "missing $f"; continue; }
  for m in gtocc full; do o=runs/eval/${t}${e}_${m}_val; x=; [ $m = full ] && x="--unet $U --vae $V"
    [ -e $o/metrics.json ] || $P pipeline/06_infer.py --mode $m --split val --sur $f $x --out $o --workers 8 > $o.log 2>&1; echo "$t$e $(grep -E "^$m |^failed|Error" $o.log | tr '\n' ' ')"; done; done
