#!/bin/bash
# waits for phase 5 to finish, then runs the pre-registered cross-dataset test
cd "/home/mathi/enhancement techniques"
source ~/.miniconda3/bin/activate llmenv
while pgrep -f run_phase5.sh > /dev/null; do sleep 60; done
echo "start $(date -u)" > logs/phase6_cross.log
python phase6_cross.py >> logs/phase6_cross.log 2>&1
echo "done $(date -u)" >> logs/phase6_cross.log
