#!/bin/bash
# sub_ess_master.sh — one ESS wave: 4 chains (one GPU each) + tagged evaluation.
# usage: sub_ess_master.sh <tag> <k> <sigma> <nprop> [append_log_file]
set -u
PY=/home/wutong/.conda/envs/myjax/bin/python
cd /home/wutong/Multioperator-sgHMC-run/student_unified || exit 1
TAG=$1; K=$2; SIGMA=$3; NPROP=$4
LOG=${5:-sub.log}
{
echo "[$(date +%H:%M:%S)] ESS WAVE tag=$TAG k=$K sigma=$SIGMA nprop=$NPROP (elliptical slice sampling, no step size)"
echo "  prior: z ~ N(0, sigma^2 I_$K); target data terms identical to the HMC runs (sigma_k=0.1, sigma_r=10, w_res=0.1)"
echo "  criteria unchanged: (1) Rhat<1.1 both spaces (2) ESS>200/chain z-space binding"
echo "                     (3) relL2 <= 0.013/0.016/0.025 (MAP wr=.1 limits) (4) MPIWn <= 0.20/0.51/0.81"
} >> $LOG
for c in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$c nohup $PY sub_ess.py chain $TAG $K $c $NPROP $SIGMA > sub_${TAG}_c${c}.out 2>&1 &
  sleep 1
done
wait
nf=0
for c in 0 1 2 3; do [ -f sub_fail_${TAG}_c${c}.flag ] && nf=$((nf+1)); done
echo "[$(date +%H:%M:%S)] ESS WAVE $TAG finished; anomaly flags=$nf" >> $LOG
$PY sub_eval2.py $TAG $K >> $LOG 2>&1
echo "[$(date +%H:%M:%S)] SUB-ESS-WAVE-DONE $TAG" >> $LOG
exit $nf
