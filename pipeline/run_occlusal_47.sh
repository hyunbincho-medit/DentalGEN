#!/usr/bin/env bash
# Server 47. Occlusal training in the foreground: run_occlusal_47.sh <name> [extra options]. Same defaults as run_occlusal.sh.
# NEED=<file> waits for that file first (data copied from 235).
cd "$(dirname "$0")/../occlusal_diffusion"; n=$1; shift
while [ -n "${NEED:-}" ] && [ ! -e "../$NEED" ]; do sleep 30; done
../.env/bin/python -m accelerate.commands.launch --num_processes 1 --num_machines 1 --mixed_precision fp16 --dynamo_backend no train_occlusal.py \
  --pretrained_model_name_or_path ../weights/ldm3d-4c --train_data_dir ../data/train/occlusal_train.jsonl --validation_jsonl ../data/train/occlusal_val.jsonl \
  --max_validation_items 80 --validation_batch_size 8 --output_dir ../runs/$n --train_batch_size 24 --gradient_checkpointing --use_8bit_adam --use_ema --allow_tf32 \
  --learning_rate 4e-5 --lr_warmup_steps 500 --zero_snr --conv_in_lr_mult 10 --cache_latents --max_train_steps 30000 --validation_epochs 10 \
  --checkpointing_steps 5000 --checkpoints_total_limit 1 --resume_from_checkpoint latest --dataloader_num_workers 6 --seed 1 "$@" >> ../runs/$n.log 2>&1
