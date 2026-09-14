#!/bin/bash
# sub_gpu_audit.sh — full audit: which processes occupy which GPU, and does ANY wutong process
# carry CUDA_VISIBLE_DEVICES=2 or 3? (CUDA_VISIBLE_DEVICES is only visible via /proc/PID/environ)
OWNER=${1:-wutong}
echo "=== $(date '+%F %T')  host=$(hostname)  auditor=$OWNER ==="
echo "--- GPU -> UUID / memory / util"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader
echo "--- compute apps: pid, gpu uuid, mem, owner, elapsed, cmd"
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
  uuid=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F, -v P="$p" '$1+0==P {print $2}')
  idx=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F, -v U="$uuid" '$2 ~ U {print $1}')
  ps -o user=,pid=,etime=,cmd= -p "$p" 2>/dev/null | sed "s/^/  gpu=${idx:-?} /" | cut -c1-160
done
echo "--- ALL $OWNER processes and their CUDA_VISIBLE_DEVICES"
for d in /proc/[0-9]*; do
  p=${d#/proc/}
  own=$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ')
  [ "$own" = "$OWNER" ] || continue
  env_gpu=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p')
  cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-100)
  case "$cmd" in
    *python*|*sub_*|*chain*) echo "  pid=$p cuda_visible_devices='${env_gpu:-<unset>}' cmd=$cmd" ;;
  esac
done
echo "--- wutong chain-like processes (any GPU)"
ps -u "$OWNER" -o pid,etime,cmd | grep -E "sub_(ess|hmc|snap|prior|eval|master)|chain" | grep -v grep || echo "  (none)"
echo "--- done"
