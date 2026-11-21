#!/bin/bash
# Phase 3 (specified on 2026-11-19, after the phase-2 Indiana results and BEFORE any phase-3 result was seen).
# Rationale fixed in advance: E5 (nodule / cavity) and E7 (tracheal and fine vertical edges) target small structures
# whose parameters are defined at 512 px; at the default 224 px network input a 1 cm nodule spans only 5 to 6 px,
# so the designed detail may be removed by downsampling. Hypothesis: at the native enhancement resolution
# (512 px cache, 448 px input) E5/F5 and E7/F7 improve on RAW at the SAME resolution.
#   R1  Indiana nodule_mass and atelectasis at 512 px: RAW, E_k, F_k (the 224 px results stay reported as well)
#   R2  JSRT (154 nodule / 93 no-nodule, 2048 px originals): RAW, E5, F5 at 224 px and at 448 px
# Caches: python prepare_external_cache.py jsrt ; python prepare_external_cache.py hr indiana RAW E5 E7 ;
#         python prepare_external_cache.py hr jsrt RAW E5 E7
source ~/.miniconda3/bin/activate llmenv
cd "$(dirname "$0")"
while pgrep -f run_phase2.sh > /dev/null; do sleep 120; done   # wait for phase 2 to finish
M="densenet121 efficientnet_b0 convnext_tiny"
for m in $M; do
  python binary_tasks.py --dataset jsrt --task nodule --model $m --conds RAW E5 F5
  python binary_tasks.py --dataset jsrt --task nodule --model $m --conds RAW E5 F5 --size 512
done 2>&1 | tee -a logs/phase3_jsrt.log
for m in $M; do
  python binary_tasks.py --dataset indiana --task nodule_mass --model $m --conds RAW E5 F5 --size 512
  python binary_tasks.py --dataset indiana --task atelectasis --model $m --conds RAW E7 F7 --size 512
done 2>&1 | tee -a logs/phase3_hr.log
python analyze_phase2.py > logs/analyze_phase2.log 2>&1
echo PHASE3_DONE
