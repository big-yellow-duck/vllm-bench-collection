#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
for mode in dp tp; do
  label="${mode^^}2 + EP2"
  python ../../../../plotting/plot_compare_multiturn.py \
    --report "$label Triton=${mode}base.json" \
    --report "$label FlyDSL=${mode}fly.json" \
    --metrics tps ttft e2e --output-dir "$mode"
done
