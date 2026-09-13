#!/usr/bin/env bash
# vh_full_master.sh — B1: three families sequentially, 4 chains in parallel per family.
# Cache-resume: chain npz present -> skipped. Log rotation with timestamp suffix.
# Abort-on-flag: any vh_fail_fam<F>_c*.flag stops the whole run (keeps scene).
set -u
cd /home/wutong/Multioperator-sgHMC-run/student_unified
PY=/home/wutong/.conda/envs/myjax/bin/python
TS=$(date '+%Y%m%d_%H%M%S')

for fam in 1 2 3; do
  log=vh_full_pi${fam}.log
  [ -f "$log" ] && mv "$log" "${log}.${TS}.prev" || true
  echo "=== FAM ${fam} start $(date '+%F %T') ===" > "$log"
  rm -f vh_fail_fam${fam}_c*.flag
  for c in 0 1 2 3; do
    lf=fam${fam}_chain${c}.log
    [ -f "$lf" ] && mv "$lf" "${lf}.${TS}.prev" || true
    CUDA_VISIBLE_DEVICES=$c nohup "$PY" -u vh_full_chain.py $fam $c > "$lf" 2>&1 &
  done
  wait
  echo "=== chains done $(date '+%F %T') ===" >> "$log"
  if ls vh_fail_fam${fam}_c*.flag >/dev/null 2>&1; then
    echo "### FAILURE FLAGS DETECTED (family ${fam}) - halting, scene preserved:" >> "$log"
    for fl in vh_fail_fam${fam}_c*.flag; do echo "-- $fl: $(cat $fl)" >> "$log"; done
    for c in 0 1 2 3; do echo "--- fam${fam}_chain${c}.log tail ---" >> "$log"; tail -n 8 fam${fam}_chain${c}.log >> "$log" 2>/dev/null; done
    touch vh_full_abort
    exit 9
  fi
  "$PY" -u vh_full_eval.py $fam >> "$log" 2>&1
  touch vh_full_pi${fam}.done
done
touch vh_full_all.done
