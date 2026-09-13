#!/usr/bin/env bash
# vhf_master.sh — PI_1 joint (KD+res, no lambda_c) posterior: mini h probe -> freeze
# -> 4 parallel chains (1 GPU each, 1200 proposals, burn 200, thin 2) -> eval.
set -u
cd /home/wutong/Multioperator-sgHMC-run/student_unified
PY=/home/wutong/.conda/envs/myjax/bin/python
TS=$(date '+%Y%m%d_%H%M%S')
log=vhf_pi1.log
[ -f "$log" ] && mv "$log" "${log}.${TS}.prev" || true
echo "=== PI_1 joint (KD+res, no lambda_c) start $(date '+%F %T') ===" > "$log"

echo "--- mini h probe ---" >> "$log"
CUDA_VISIBLE_DEVICES=1 "$PY" -u vhf_pi1.py probe >> "$log" 2>&1
if [ ! -f vhf_h.txt ]; then
  echo "### PROBE FAILED - no stable h; halting (scene preserved)" >> "$log"
  touch vhf_abort
  exit 9
fi
echo "FROZEN: $(cat vhf_h.txt)" >> "$log"

rm -f vhf_fail_c*.flag
for c in 0 1 2 3; do
  lf=pi1_vhf_chain${c}.log
  [ -f "$lf" ] && mv "$lf" "${lf}.${TS}.prev" || true
  CUDA_VISIBLE_DEVICES=$c nohup "$PY" -u vhf_pi1.py chain $c > "$lf" 2>&1 &
done
wait
echo "=== chains done $(date '+%F %T') ===" >> "$log"
if ls vhf_fail_c*.flag >/dev/null 2>&1; then
  echo "### FAILURE FLAGS - halting, scene preserved:" >> "$log"
  for f in vhf_fail_c*.flag; do echo "-- $f: $(cat $f)" >> "$log"; done
  for c in 0 1 2 3; do echo "--- pi1_vhf_chain${c}.log tail ---" >> "$log"; tail -n 8 pi1_vhf_chain${c}.log >> "$log" 2>/dev/null; done
  touch vhf_abort
  exit 9
fi
"$PY" -u vhf_eval.py >> "$log" 2>&1
touch vhf_pi1.done
