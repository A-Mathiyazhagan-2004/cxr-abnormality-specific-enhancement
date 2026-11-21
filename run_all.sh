#!/usr/bin/env bash
# Full experiment: caches -> 5 base models -> 5 x 8 conditions x 3 seeds fine-tuning -> analysis.
set -e
cd "$(dirname "$0")"
source ~/.miniconda3/bin/activate llmenv
mkdir -p logs
[ -f cache/base_256.u8 ] || python -u prepare_base_cache.py > logs/prepare_base_cache.log 2>&1
[ -f cache/subset_E7_256.u8 ] || python -u prepare_subset_cache.py > logs/prepare_subset_cache.log 2>&1
for m in resnet50 densenet121 efficientnet_b0 mobilenet_v2 convnext_tiny; do
  [ -f checkpoints/base/$m.pt ] && [ -f results/base/${m}_summary.json ] || python -u train_base.py --model $m > logs/base_$m.log 2>&1
  python -u finetune.py --model $m >> logs/finetune_$m.log 2>&1
done
python -u analyze.py > logs/analyze.log 2>&1
echo ALL DONE
