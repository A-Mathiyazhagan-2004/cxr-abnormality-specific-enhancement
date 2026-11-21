#!/bin/bash
# Phase 5 (docs/phase5_plan.md). The large NIH base caches (4.4 GB per condition) are stored on F: and copied into
# the WSL disk one condition at a time, because the WSL disk lives on the nearly full C: drive.
source ~/.miniconda3/bin/activate llmenv
cd "$(dirname "$0")"
CONDS="P E1v3 E2v3 E3v3 E4v3 E5v3 E6v3 E7v3"
[ -f cache/ext_tb_E7v3_256.u8 ] || python calibrate_v3.py cache_ext >> logs/phase5_cache.log 2>&1
for c in $CONDS; do python calibrate_v3.py cache_base $c >> logs/phase5_cache.log 2>&1; done
while pgrep -f "run_phase3.sh|run_phase4.sh" > /dev/null; do sleep 120; done
M="efficientnet_b0 densenet121"
for m in $M; do python train_base.py --model $m --cond RAW; done 2>&1 | grep -E "==|skip|Error" | tee -a logs/phase5_base.log
for c in $CONDS; do
  python calibrate_v3.py stage $c
  for m in $M; do python train_base.py --model $m --cond $c; done 2>&1 | grep -E "==|skip|Error" | tee -a logs/phase5_base.log
  python calibrate_v3.py unstage $c
done
python eval_p5_nih.py efficientnet_b0,densenet121 RAW,P,E1v3,E2v3,E3v3,E4v3,E5v3,E6v3,E7v3 2>&1 | tee -a logs/phase5_nih.log
for m in $M; do
  python binary_tasks.py --phase5 --repeats 3 --dataset indiana --task cardiomegaly --model $m --conds RAW P E1v3
  python binary_tasks.py --phase5 --repeats 3 --dataset indiana --task airspace_opacity --model $m --conds RAW P E2v3 E3v3
  python binary_tasks.py --phase5 --repeats 3 --dataset indiana --task effusion --model $m --conds RAW P E4v3
  python binary_tasks.py --phase5 --repeats 3 --dataset indiana --task nodule_mass --model $m --conds RAW P E5v3
  python binary_tasks.py --phase5 --repeats 3 --dataset indiana --task emphysema --model $m --conds RAW P E6v3
  python binary_tasks.py --phase5 --repeats 3 --dataset indiana --task atelectasis --model $m --conds RAW P E7v3
  python binary_tasks.py --phase5 --repeats 3 --dataset jsrt --task nodule --model $m --conds RAW P E5v3
done 2>&1 | grep -E "P5|skip|Error" | tee -a logs/phase5_tasks.log
echo PHASE5_DONE
