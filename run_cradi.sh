#!/bin/bash
# 8G and 8H: the single CRADI run (docs/phase8_plan.md). Called by run_phase8.sh after the four architectures are trained.
source ~/.miniconda3/bin/activate llmenv; cd "$(dirname "$0")"; L=logs/phase8.log
for s in bm3d predict combo_predict analyze combo_analyze; do
  for try in 1 2 3; do python phase8_external.py $s > logs/phase8g_$s.log 2>&1 && break; echo "RETRY cradi $s" | tee -a $L; sleep 60; [ $try = 3 ] && { echo "CRADI_PROBLEM $s" | tee -a $L; exit 0; }; done; done
echo CRADI_FINISHED | tee -a $L
