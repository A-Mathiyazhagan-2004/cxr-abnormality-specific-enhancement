#!/bin/bash
# Phase 2 (pre-specified before any phase-2 result was seen):
#   0  re-run every E3 experiment with the corrected E3 (v2) pipeline (old runs: results/archive_E3_v1)
#   B  TB vs normal (Shenzhen + Montgomery), RAW, E1-E7 and F1-F7, 5-fold CV
#   C  Indiana single-abnormality tasks, RAW + the task's own pipeline(s) as replacement (E) and fusion (F)
#   A  NIH multi-label fusion F1-F7 vs RAW (all layers fine-tuned), external test on Indiana
# B and C use DenseNet-121, EfficientNet-B0 and ConvNeXt-Tiny (compute budget); A uses all five architectures.
# caches: python prepare_external_cache.py tb indiana ; python rebuild_condition_cache.py E3  (run once beforehand)
source ~/.miniconda3/bin/activate llmenv
cd "$(dirname "$0")"
ALL5="resnet50 densenet121 efficientnet_b0 mobilenet_v2 convnext_tiny"
for m in $ALL5; do
  python finetune.py --model $m --conds E3
  python finetune.py --model $m --conds E3 --full
done 2>&1 | tee -a logs/phase2_e3_rerun.log
BIN_MODELS="densenet121 efficientnet_b0 convnext_tiny"
ALL="RAW E1 E2 E3 E4 E5 E6 E7 F1 F2 F3 F4 F5 F6 F7"
for m in $BIN_MODELS; do
  python binary_tasks.py --dataset tb --model $m --conds $ALL
done 2>&1 | tee -a logs/phase2_tb.log
declare -A TASK=( [cardiomegaly]="RAW E1 F1" [airspace_opacity]="RAW E2 E3 F2 F3" [effusion]="RAW E4 F4"
                  [nodule_mass]="RAW E5 F5" [emphysema]="RAW E6 F6" [atelectasis]="RAW E7 F7" )
for m in $BIN_MODELS; do
  for t in cardiomegaly airspace_opacity effusion nodule_mass emphysema atelectasis; do
    python binary_tasks.py --dataset indiana --task $t --model $m --conds ${TASK[$t]}
  done
done 2>&1 | tee -a logs/phase2_indiana.log
for m in densenet121 efficientnet_b0 convnext_tiny resnet50 mobilenet_v2; do
  python fusion.py --model $m
done 2>&1 | tee -a logs/phase2_fusion.log
# refresh every analysis that involves E3, then phase-2 analysis
python image_quality.py > logs/image_quality.log 2>&1
python make_example_figure.py > /dev/null 2>&1
python analyze.py > logs/analyze.log 2>&1
python analyze_full.py > logs/analyze_full.log 2>&1
python analyze_phase2.py > logs/analyze_phase2.log 2>&1
echo PHASE2_DONE
