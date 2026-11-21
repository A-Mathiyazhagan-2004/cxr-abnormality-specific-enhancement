#!/bin/bash
# Phase 4 (docs/phase4_plan.md): select improved E1/E4/E5 variants on NIH base-validation, then test once.
source ~/.miniconda3/bin/activate llmenv
cd "$(dirname "$0")"
[ -f cache/ext_nihval_E5d_256.u8 ] || python tune_variants.py cache > logs/phase4_cache.log 2>&1
while pgrep -f run_phase3.sh > /dev/null; do sleep 120; done
for t in "cardiomegaly E1" "effusion E4" "nodule_mass E5"; do
  set -- $t; v="$2a $2b $2c $2d"; f=$(for x in a b c d; do echo -n "F${2:1}$x "; done)
  python binary_tasks.py --dataset nihval --task $1 --model efficientnet_b0 --conds RAW $v $f
done 2>&1 | tee -a logs/phase4_tune.log
python tune_variants.py select | tee -a logs/phase4_tune.log
python tune_variants.py ext >> logs/phase4_cache.log 2>&1
S=$(python -c "import json;s=json.load(open(\"results/analysis/phase4_selection.json\"));print(\" \".join(s[k][\"task\"]+\":\"+s[k][\"selected\"] for k in s))")
for m in densenet121 efficientnet_b0 convnext_tiny; do
  for p in $S; do
    task=${p%%:*}; e=${p##*:}; f="F${e:1}"
    python binary_tasks.py --dataset indiana --task $task --model $m --conds $e $f
    [ "$task" = nodule_mass ] && python binary_tasks.py --dataset jsrt --task nodule --model $m --conds $e $f
  done
done 2>&1 | tee -a logs/phase4_test.log
echo PHASE4_DONE
