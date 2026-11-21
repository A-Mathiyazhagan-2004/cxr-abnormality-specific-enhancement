#!/bin/bash
# Phase 7 (docs/phase6_plan.md): inference-only analyses, queued after phase 5 and the phase-6 cross-dataset run.
source ~/.miniconda3/bin/activate llmenv
cd "$(dirname "$0")"
while pgrep -f "run_phase5.sh|run_phase6_cross.sh" > /dev/null; do sleep 60; done
rm -rf results/phase7/R_prob
python phase7.py E 2>&1 | grep -v Warning | tee logs/phase7_E.log
python phase7.py R 2>&1 | grep -v Warning | tee logs/phase7_R.log
python phase7.py G 2>&1 | grep -v Warning | tee logs/phase7_G.log
echo PHASE7_DONE | tee -a logs/phase7_G.log
