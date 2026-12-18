#!/bin/bash
# Phase 8 (docs/phase8_plan.md). Every step skips finished work, so the script can be started again after an interruption.
source ~/.miniconda3/bin/activate llmenv
cd "$(dirname "$0")"
exec 9>/tmp/phase8.lock; flock -n 9 || { echo "already running"; exit 1; }
V="E1v3 E2v3 E3v3 E4v3 E5v3 E6v3 E7v3"; L=logs/phase8.log
flt() { grep -E --line-buffered "==|skip|resume|Error|Traceback|dncnn|built|predicted|DONE" | tee -a $L; }
run() { python "$@" 2>&1 | flt; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "FAILED $*" | tee -a $L; exit 1; }; }
tr2() { for m in $1; do for try in 1 2 3 4; do [ -f "results/base/${m}__$2$3_summary.json" ] && break; python train_p8.py $m $2 ${3:+--aug} 2>&1 | flt; [ -f "results/base/${m}__$2$3_summary.json" ] || { echo "RETRY $try $m $2 $3" | tee -a $L; sleep 60; }; done
  [ -f "results/base/${m}__$2$3_summary.json" ] || { echo "FAILED $m $2 $3" | tee -a $L; exit 1; }; done; }
need() { for m in $1; do [ -f "results/base/${m}__$2$3_summary.json" ] || return 0; done; return 1; }
A="efficientnet_b0 densenet121"; Z="resnet50 convnext_tiny"
nice -n 10 python phase8.py bm3d > logs/phase8_bm3d.log 2>&1 &
BP=$!
run phase8.py dncnn
for c in N B CLAHE; do run phase8.py cache $c; done
for c in N B CLAHE; do if need "$A" $c ""; then run phase8.py stage base_${c}_256.u8; tr2 "$A" $c ""; run phase8.py unstage base_${c}_256.u8; fi; done
wait $BP || { echo "FAILED bm3d"; exit 1; }
run phase8.py predict; python phase8_analyze.py round1 > logs/phase8_round1a.log 2>&1 || { echo "FAILED round1a"; exit 1; }; echo ROUND1A_DONE | tee -a $L
for c in RAW P N B $V; do if need "$Z" $c ""; then [ $c = RAW ] || run phase8.py stage base_${c}_256.u8; tr2 "$Z" $c ""; [ $c = RAW ] || run phase8.py unstage base_${c}_256.u8; fi; done
run phase8.py predict; run phase8.py transfer; echo NETWORKS_DONE | tee -a $L
[ -f run_cradi.sh ] && bash run_cradi.sh
for c in RAW N E5v3 E7v3 P E2v3 E3v3 E1v3 E4v3 E6v3; do if need "$A" $c __aug; then
  run phase8.py noisy $c; [ $c = RAW ] || run phase8.py stage base_${c}_256.u8; run phase8.py stage base_${c}_noisy_256.u8
  tr2 "$A" $c __aug; run phase8.py unstage base_${c}_noisy_256.u8; [ $c = RAW ] || run phase8.py unstage base_${c}_256.u8; fi; done
run phase8.py predict; python phase8_analyze.py round1 > logs/phase8_round1.log 2>&1 || { echo "FAILED round1"; exit 1; }; echo ROUND1_DONE | tee -a $L
run phase8.py predict; run phase8.py transfer; python phase8_analyze.py final > logs/phase8_final.log 2>&1 || { echo "FAILED final"; exit 1; }; echo PHASE8_DONE | tee -a $L
