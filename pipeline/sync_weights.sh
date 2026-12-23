#!/usr/bin/env bash
# HOST. Copy the fine-tuned decoder and one side-view checkpoint from 47 to 235: sync_weights.sh <run folder> <epoch>
set -euo pipefail
T=$(mktemp -d); A=hbcho@10.100.16.47:/data1/hbcho/DentalGEN; B=hbcho@10.100.16.235:repo/DentalGEN/weights; o=(-q -o BatchMode=yes)
scp "${o[@]}" "$A/runs/surround/$1/checkpoint/$2_Network_ema.pth" "$T/sur_best.pth"; scp "${o[@]}" -r "$A/weights/vae_dental" "$T/"
scp "${o[@]}" "$T/sur_best.pth" "$B/"; scp "${o[@]}" -r "$T/vae_dental" "$B/"; V="$(date '+%F %T') | side view: $1 epoch $2 | decoder: $(cat $T/vae_dental/metrics.json)"
echo "$V" > "$T/VERSION"; scp "${o[@]}" "$T/VERSION" "$B/"   # stored next to every evaluation
l=$(cd $T; md5sum sur_best.pth vae_dental/*.safetensors | cut -c1-32 | tr '\n' ' '); r=$(ssh -o BatchMode=yes hbcho@10.100.16.235 "cd repo/DentalGEN/weights; md5sum sur_best.pth vae_dental/*.safetensors | cut -c1-32 | tr '\n' ' '")
[ "$l" = "$r" ] && echo "checksums match | $V" || { echo "CHECKSUM MISMATCH"; exit 1; }; rm -r "$T"
