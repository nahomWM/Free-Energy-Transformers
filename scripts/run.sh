#!/usr/bin/env bash
set -euo pipefail

make -j"$(nproc)"
./build/test_fet
./build/fet prepare --data_dir data/tiny_shakespear --vocab_size 1024
./build/fet train --epochs 1 --max_batches 20
./build/fet eval --max_batches 10
./build/fet generate --prompt "First Citizen" --max_tokens 20 --temperature 0.8

