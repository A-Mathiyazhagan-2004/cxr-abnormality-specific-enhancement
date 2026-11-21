#!/bin/bash
# Control experiment: full fine-tuning (no frozen layers) for RAW, E2, E3.
set -e
cd "$(dirname "$0")"
source ~/.miniconda3/bin/activate llmenv
mkdir -p logs
for m in resnet50 densenet121 efficientnet_b0 mobilenet_v2 convnext_tiny; do
  python finetune.py --model $m --conds RAW E2 E3 --full 2>&1 | grep -v Warning | tee -a logs/finetune_full.log
done
