#!/usr/bin/env bash
# Build and start the dedicated container on server 235. Touches no other container.
set -euo pipefail
cd "$(dirname "$0")"
docker build --build-arg UID="$(id -u)" --build-arg GID="$(id -g)" -t dentalgen:cu118 .
docker ps -a --format '{{.Names}}' | grep -qx dentalgen && { echo "container dentalgen already exists"; exit 0; }
docker run -d --name dentalgen --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all --shm-size 16g \
  -v "$HOME/repo/DentalGEN:/workspace" dentalgen:cu118
