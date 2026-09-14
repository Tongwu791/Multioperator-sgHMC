#!/bin/bash
# sub_kill_gpu.sh — kill ONLY our own chain processes pinned to a given GPU.
#
# Why a script: CUDA_VISIBLE_DEVICES is NOT part of a process command line, so `ps`/`pgrep` cannot
# match it. The only exact match is the process environment: /proc/<pid>/environ (NUL-separated).
#
# usage: sub_kill_gpu.sh <gpu_id> [cmdline_pattern]
#   e.g. sub_kill_gpu.sh 2 'sub_ess.py chain'      # only chains that had CUDA_VISIBLE_DEVICES=2
#        sub_kill_gpu.sh 3                          # default pattern: sub_ess.py chain sub_hmc_sig.py chain
#
# The script prints, for every matching PID: pid, GPU id, start time and command line (evidence log),
# then kills exactly those PIDs. Processes of other users and processes on other GPUs are never touched.
set -u
GPU=$1
PAT=${2:-"sub_ess.py chain|sub_hmc_sig.py chain"}
OWNER=${OWNER:-$(id -un)}
echo "[$(date +%H:%M:%S)] sub_kill_gpu.sh gpu=$GPU owner=$OWNER pattern=$PAT"

pids=$(pgrep -u "$OWNER" -f "$PAT" || true)
matched=""
for p in $pids; do
  env_gpu=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p')
  cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
  if [ "$env_gpu" = "$GPU" ]; then
    echo "  MATCH pid=$p gpu=$env_gpu start=$(ps -o lstart= -p $p 2>/dev/null) cmd=$cmd"
    matched="$matched $p"
  else
    echo "  skip  pid=$p gpu=${env_gpu:-<unset>} (not gpu $GPU)"
  fi
done

if [ -z "$matched" ]; then
  echo "  nothing to kill on gpu $GPU"
  exit 0
fi
echo "  killing:$matched"
kill $matched
sleep 5
for p in $matched; do
  if kill -0 $p 2>/dev/null; then
    echo "  pid $p still alive -> SIGKILL"
    kill -9 $p
  fi
done
echo "  after: $(pgrep -u "$OWNER" -f "$PAT" | wc -l) of our chain processes remain (all GPUs)"
echo "  nvidia-smi:"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
