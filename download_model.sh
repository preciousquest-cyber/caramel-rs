#!/usr/bin/env bash
# Download the Caramel-2 model files (about 2.4 GB). Safe to re-run: finished files are skipped.
set -euo pipefail
dir="${1:-weights}"
base="https://huggingface.co/naklecha/caramel-2/resolve/main"
mkdir -p "$dir"
for f in config.json tokenizer.json voices.safetensors vocoder.safetensors model.safetensors; do
    [ -f "$dir/$f" ] && { echo "have $f"; continue; }
    echo "downloading $f"
    curl -fL --retry 3 -C - -o "$dir/$f.part" "$base/$f"
    mv "$dir/$f.part" "$dir/$f"
done
