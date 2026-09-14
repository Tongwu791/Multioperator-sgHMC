#!/bin/bash
# sub_ess_2gpu.sh — run a 4-chain ESS wave using EXACTLY TWO GPUs, in two sequential waves of 2 chains.
#
# usage: sub_ess_2gpu.sh <tag> <k> <sigma> <nprop> <gpuA> <gpuB> [log_file]
#   e.g. sub_ess_2gpu.sh ess_k10_s05 10 0.5 20000 1 2
#
# Waves: wave1 = chains 0,1 on gpuA,gpuB -> wait -> wave2 = chains 2,3 on gpuA,gpuB -> wait -> eval.
# All four chains keep the identical configuration (same tag/k/sigma/nprop), so R-hat/Gelman-Rubin
# over 4 chains remains valid; only the wall-clock doubles relative to a 4-GPU run.
#
# IMPORTANT (checkpoint limitation, honest record): sub_ess.py writes its npz ONLY when a chain
# finishes. Killing a chain mid-flight loses that chain's progress entirely (no per-iteration
# checkpoint exists in the current version). If a wave must be interrupted, kill the whole wave and
# restart that wave; partial waves must not be mixed with completed ones under the same tag.
set -u
PY=/home/wutong/.conda/envs/myjax/bin/python
cd /home/wutong/Multioperator-sgHMC-run/student_unified || exit 1
TAG=$1; K=$2; SIGMA=$3; NPROP=$4; GA=$5; GB=$6
LOG=${7:-sub_v2.log}

{
echo "[$(date +%H:%M:%S)] 2-GPU / 2-WAVE ESS: tag=$TAG k=$K sigma=$SIGMA nprop=$NPROP gpus=$GA,$GB"
echo "  wave 1: chains 0,1 on GPU$GA,GPU$GB ; wave 2: chains 2,3 on GPU$GA,GPU$GB ; then eval"
} >> $LOG

run_pair () {
  local c0=$1 c1=$2
  CUDA_VISIBLE_DEVICES=$GA nohup $PY sub_ess.py chain $TAG $K $c0 $NPROP $SIGMA > sub_${TAG}_c${c0}.out 2>&1 &
  CUDA_VISIBLE_DEVICES=$GB nohup $PY sub_ess.py chain $TAG $K $c1 $NPROP $SIGMA > sub_${TAG}_c${c1}.out 2>&1 &
  wait
  echo "[$(date +%H:%M:%S)] pair ($c0,$c1) finished" >> $LOG
}

run_pair 0 1
run_pair 2 3

nf=0
for c in 0 1 2 3; do [ -f sub_fail_${TAG}_c${c}.flag ] && nf=$((nf+1)); done
echo "[$(date +%H:%M:%S)] 2-GPU wave $TAG finished; anomaly flags=$nf" >> $LOG
$PY sub_eval2.py $TAG $K >> $LOG 2>&1
echo "[$(date +%H:%M:%S)] SUB-ESS-2GPU-WAVE-DONE $TAG" >> $LOG
exit $nf
