#!/bin/bash
# sub_queue_2gpu.sh — sequential chain queue restricted to TWO GPUs and at most 2 concurrent chains.
#
# usage: sub_queue_2gpu.sh <gpuA> <gpuB> <tasks-file> [log_file]
#   e.g. sub_queue_2gpu.sh 0 1 sub_queue_tasks.example sub_v2.log
#
# tasks file: one task per line, blank lines and '#' comments ignored:
#     <sampler> <tag> <k> <sigma> <nprop> <chain> [fam]
#   sampler = ess     -> python sub_ess.py     chain <tag> <k> <chain> <nprop> <sigma>          (PI_1)
#   sampler = famess  -> python sub_fam.py     ess   <fam> <tag> <k> <chain> <nprop> <sigma>   (PI_2/PI_3)
#   sampler = hmc     -> python sub_hmc_sig.py chain <tag> <k> <chain> <nprop> <sigma>
#   (hmc requires a prior stability scan: sub_hmc_sig.py scan <tag> <k> 0 20 <sigma>)
#
# Guarantees:
#   * CUDA_VISIBLE_DEVICES is set to gpuA or gpuB only - no other card is ever touched;
#   * at most 2 chains run at any moment (one per slot); the next task starts only when a slot frees;
#   * all four chains of a 4-chain tag keep the identical configuration, so R-hat over 4 chains holds,
#     at the cost of ~2x wall clock relative to a 4-GPU run;
#   * STOP_ON_FLAG=1 (default) -> if any chain writes sub_fail_<tag>_c<n>.flag the queue stops and the
#     scene is preserved (no further task is started).
# NOTE: sub_ess.py / sub_hmc_sig.py write their npz only when a chain finishes; killing a chain
# mid-flight loses that chain's progress (no per-iteration checkpoint).
set -u
PY=/home/wutong/.conda/envs/myjax/bin/python
cd /home/wutong/Multioperator-sgHMC-run/student_unified || exit 1
GA=$1; GB=$2; TASKS=$3
LOG=${4:-sub_v2.log}
STOP_ON_FLAG=${STOP_ON_FLAG:-1}
GPUS=("$GA" "$GB")
declare -a SLOT_PID=("" "")

log () { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }
free_slot () {
  local i
  for i in 0 1; do
    local p=${SLOT_PID[$i]:-}
    if [ -z "$p" ] || ! kill -0 "$p" 2>/dev/null; then echo "$i"; return 0; fi
  done
  echo ""; return 1
}
any_flag () {
  # only flags belonging to the tags of THIS task list (stale flags from earlier campaigns are
  # preserved as evidence and must not stop the queue)
  local t
  for t in $TAGS; do
    ls sub_fail_${t}_c*.flag >/dev/null 2>&1 && return 0
  done
  return 1
}

TAGS=$(awk '$0 !~ /^#/ && NF>=2 {print $2}' "$TASKS" | sort -u)
log "QUEUE start: gpus=$GA,$GB tasks=$TASKS stop_on_flag=$STOP_ON_FLAG tags=$TAGS"
log "QUEUE pre-existing flags (ignored, kept as evidence): $(ls sub_fail_*.flag 2>/dev/null | tr '\n' ' ')"
while read -r sampler tag k sigma nprop chain fam; do
  case "$sampler" in ''|'#'*) continue ;; esac
  fam=${fam:-1}
  if [ "$STOP_ON_FLAG" = "1" ] && any_flag; then
    log "QUEUE stopped: anomaly flag present before starting $tag chain $chain"; break
  fi
  while :; do
    slot=$(free_slot)
    [ -n "$slot" ] && break
    sleep 20
  done
  case "$sampler" in
    ess)    CUDA_VISIBLE_DEVICES=${GPUS[$slot]} nohup $PY sub_ess.py     chain "$tag" "$k" "$chain" "$nprop" "$sigma" > "sub_${tag}_c${chain}.out" 2>&1 & ;;
    famess) CUDA_VISIBLE_DEVICES=${GPUS[$slot]} nohup $PY sub_fam.py     ess   "$fam" "$tag" "$k" "$chain" "$nprop" "$sigma" > "sub_${tag}_c${chain}.out" 2>&1 & ;;
    hmc)    CUDA_VISIBLE_DEVICES=${GPUS[$slot]} nohup $PY sub_hmc_sig.py chain "$tag" "$k" "$chain" "$nprop" "$sigma" > "sub_${tag}_c${chain}.out" 2>&1 & ;;
    *)      log "QUEUE: unknown sampler '$sampler' for $tag -> skipped"; continue 2 ;;
  esac
  SLOT_PID[$slot]=$!
  log "QUEUE started $sampler fam=$fam $tag k=$k sigma=$sigma nprop=$nprop chain=$chain on GPU ${GPUS[$slot]} (pid ${SLOT_PID[$slot]})"
  # HARD GUARD: verify the CUDA_VISIBLE_DEVICES pin actually took effect (CUDA_VISIBLE_DEVICES is not
  # visible in the cmdline, so read /proc/<pid>/environ); abort the queue if it did not.
  sleep 3
  pinchk=$(tr '\0' '\n' < /proc/${SLOT_PID[$slot]}/environ 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p')
  if [ "${pinchk}" != "${GPUS[$slot]}" ]; then
    log "GUARD FAILURE: pid ${SLOT_PID[$slot]} has CUDA_VISIBLE_DEVICES='${pinchk}' but slot ${slot} requires ${GPUS[$slot]} -> killing and aborting"
    kill -9 ${SLOT_PID[$slot]} 2>/dev/null
    exit 5
  fi
  log "GUARD ok: pid ${SLOT_PID[$slot]} pinned to GPU ${pinchk}"
done < "$TASKS"

for p in "${SLOT_PID[@]}"; do [ -n "$p" ] && wait "$p" 2>/dev/null; done
log "QUEUE drained: all tasks finished"
for t in $(awk '$0 !~ /^#/ && NF>=2 {print $2}' "$TASKS" | sort -u); do
  kk=$(awk -v T="$t" '$2==T {print $3; exit}' "$TASKS")
  ff=$(awk -v T="$t" '$2==T {print ($7==""?1:$7); exit}' "$TASKS")
  sm=$(awk -v T="$t" '$2==T {print $1; exit}' "$TASKS")
  log "QUEUE eval tag=$t k=$kk fam=$ff sampler=$sm"
  if [ "$sm" = "famess" ]; then
    $PY sub_fam.py eval "$ff" "$t" "$kk" >> "$LOG" 2>&1
  else
    $PY sub_eval2.py "$t" "$kk" >> "$LOG" 2>&1
  fi
done
log "SUB-QUEUE-DONE"
