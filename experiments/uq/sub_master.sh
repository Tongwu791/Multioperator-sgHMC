#!/bin/bash
# sub_master.sh — PI_1 subspace HMC (pre-registered protocol). Run from student_unified/.
# env: SUB_K (primary rank, default 10)  SUB_NPROP (proposals/chain, default 2000)
#      SUB_K2 (secondary rank, 0 = skip, default 0)  SUB_EXT (1 = allow one resume extension)
#      SUB_EXTRA (extension proposals, default 1500)
set -u
PY=/home/wutong/.conda/envs/myjax/bin/python
cd /home/wutong/Multioperator-sgHMC-run/student_unified || exit 1
K=${SUB_K:-10}; NPROP=${SUB_NPROP:-2000}; K2=${SUB_K2:-0}; EXT=${SUB_EXT:-1}; EXTRA=${SUB_EXTRA:-1500}
LOG=sub.log

if ! grep -q "PRE-REGISTRATION" $LOG 2>/dev/null; then
{
echo "=========== PRE-REGISTRATION (frozen before any run) $(date) ==========="
cat <<'EOF'
Project: PI_1 subspace HMC (subspace-restricted exact HMC); pre-registration discipline as for kr.
Subspace: theta = theta_MAP + P_w z, P_w = V_k * sqrt(lambda_k) from PCA of 106 snapshots
  (100 Adam snapshots every 50 steps of a 5000-step aligned w_res=0.1 run + MAP + 5 cached ens5
  finals), centered at theta_MAP = fam1_wr01_map.npz; z whitened, i.e. z ~ N(0, I_k).
Target: U(z) = E_kd(theta)/(2 sigma_k^2) + 0.1*E_res(theta)/(2 sigma_r^2) + 0.5*||z||^2,
  sigma_k = 0.1, sigma_r = 10, full-batch exact (chunked) gradient, no lambda_c penalty to MAP.
  The 0.5*||z||^2 term is the documented subspace prior (drbayes/SWAG convention:
  theta - theta_MAP ~ N(0, P Lambda P^T) restricted to the snapshot subspace). It is the ONLY term
  added relative to the vhf target and is fixed before the run.
Sampler: leapfrog L=50, identity mass, dt adaptive from 0.1 (dual averaging, target accept 0.75)
  during burn-in 2k, then frozen; thinning 5; 4 chains (one GPU each); rank k=10 primary,
  k=25 secondary/backup.
Criteria (binding):
  (1) Rhat < 1.1 in BOTH spaces: z space (k dims) and prediction space (3528 eval rows)
  (2) ESS > 200 per chain: z space min over dims is binding; prediction-space ESS on a 200-row
      subset is reported as extra
  (3) posterior-mean relL2 <= MAP(w_res=0.1): pre-registered limits in/bound/ext =
      0.013 / 0.016 / 0.025  (ens5 reference 0.008 / 0.011 / 0.018 reported, not required)
  (4) MPIWn <= 5 x ens5: fixed limits 0.20 / 0.51 / 0.81
  Extra reported: PICP90/95, ECE, sigma(t)@x=1 growth into the extrapolation band, |z| and xnorm.
Cost (measured before the run, sub_hmc.py probe): one full-batch grad_z = 36.9 ms; one proposal
  (L=50 -> 51 grads) = 1.88 s; therefore NPROP=2000 -> ~63 min per chain, 4 chains in parallel
  (one GPU each) = ~63 min wall. Chosen so that samples/chain = (2000-2k)/5 >= ~380, i.e. the
  ESS>200 criterion is not structurally unreachable (it is at NPROP<=1000).
Extension policy (frozen before the run): if after the first block criterion (1) or (2) fails, ONE
  automatic extension of +1500 proposals per chain continues the SAME chains (state carried over,
  dt frozen, no re-adaptation) with NPROP_total=3500 (~110 min wall); the verdict is graded on the
  final evaluation. (3) and (4) are graded on the final evaluation only.
Anomaly: non-finite state, |dH| > 1e3, or catastrophic acceptance (<0.10) -> auto stop, flag file
  written, scene preserved, no further phases started.
Scope note (fixed before the run): the 0.5||z||^2 term makes this the *snapshot-prior-restricted*
  aposteriori, which is far narrower in parameter space than the unrestricted vhf posterior (the
  snapshot cloud has |theta-theta_MAP| <= 2.01). A PASS therefore certifies "a well-mixed,
  MAP-accurate, subspace-restricted posterior", it does NOT certify the unrestricted joint posterior.
VERDICT = PASS only if (1) AND (2) AND (3) AND (4).
EOF
echo "========================================================================="
} > $LOG
fi

{
echo "=========== RUN 2 (re-frozen after the RUN 1 anomaly) $(date) ==========="
cat <<'EOF'
RUN 1 (started 12:21:31, same criteria) aborted under the pre-registered anomaly rule: chain 1 went
  non-finite at proposal 67 while dt had saturated at the implementation clip 1.0 - dual averaging
  kept raising dt because acceptance exceeded the 0.75 target, and a hard clip (not a stability
  analysis) was the only upper bound. Chains 0/2/3 were still alive at dt=1.0 with acc ~0.77.
Diagnosis: dt=1.0 with L=50 in whitened coordinates is at/beyond the leapfrog stability edge; rare
  large accumulated energy errors eventually produce a non-finite state. This is a defect of the
  step-size bound, not a change of scientific question, and it is fixed as follows (frozen now):
  (a) fixed-dt stability scan from z=0, dt in {0.05,0.1,0.2,0.3,0.5,0.75}, 20 proposals each;
      DT_MAX = largest dt with no non-finite state, max|dH| < 5 and acceptance >= 0.5
      (written to pi1_sub_dtmax.txt by `sub_hmc.py scan`);
  (b) the dual-averaging clip becomes [1e-5, DT_MAX], with dt0 = min(0.1, DT_MAX);
  (c) the per-proposal anomaly threshold tightens from |dH| > 1e3 to |dH| > 50 (the scan certifies
      max|dH| < 5 at DT_MAX, i.e. a 10x margin).
Unchanged: target and prior, L=50, identity mass, burn-in 2k, thinning 5, NPROP=2000, the extension
  policy, and all four binding criteria. RUN 1 evidence is preserved as sub_run1_chain{0..3}.out,
  sub_fail_run1_c1_k10.flag and pi1_sub_run1_c1_k10.npz.
EOF
echo "========================================================================="
} >> $LOG

# archive RUN 1 evidence, free the canonical filenames for RUN 2
for c in 0 1 2 3; do [ -f sub_chain${c}_k${K}.out ] && mv -f sub_chain${c}_k${K}.out sub_run1_chain${c}_k${K}.out; done
[ -f sub_fail_c1_k10.flag ] && mv -f sub_fail_c1_k10.flag sub_fail_run1_c1_k10.flag
[ -f pi1_sub_chain1_k10.npz ] && mv -f pi1_sub_chain1_k10.npz pi1_sub_run1_c1_k10.npz

echo "[$(date +%H:%M:%S)] STEP 0: fixed-dt stability scan -> DT_MAX" >> $LOG
$PY sub_hmc.py scan $K 0 20 >> $LOG 2>&1 || { echo "SCAN FAILED (exit 4)" >> $LOG; exit 4; }

run_phase () {
  local k=$1 nprop=$2 nf=0 c
  echo "[$(date +%H:%M:%S)] PHASE k=$k: 4 chains x $nprop proposals (L=50, burn=2k=$((2*k)), thin=5)" >> $LOG
  for c in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$c nohup $PY sub_hmc.py chain $k $c $nprop > sub_chain${c}_k${k}.out 2>&1 &
    sleep 1
  done
  wait
  for c in 0 1 2 3; do [ -f sub_fail_c${c}_k${k}.flag ] && nf=$((nf+1)); done
  echo "[$(date +%H:%M:%S)] PHASE k=$k finished; anomaly flags=$nf" >> $LOG
  $PY sub_eval.py $k >> $LOG 2>&1
  return $nf
}

run_phase $K $NPROP; NF=$?
if [ "$NF" -ne 0 ]; then
  echo "[$(date +%H:%M:%S)] ANOMALY in phase k=$K -> auto stop, scene preserved (no extension, no k=25)" >> $LOG
  echo "SUBMASTER-DONE-with-anomaly" >> $LOG
  exit 3
fi

if [ "$EXT" = "1" ]; then
  if grep -q "PREREG1 Rhat<1.1 both spaces: True" $LOG && grep -q "PREREG2 ESS>200/chain: True" $LOG; then
    echo "[$(date +%H:%M:%S)] diagnostics (1)(2) already pass -> no extension block" >> $LOG
  else
    echo "[$(date +%H:%M:%S)] criteria (1)/(2) not met -> ONE extension block of +$EXTRA proposals/chain (resume, dt frozen)" >> $LOG
    for c in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$c nohup $PY sub_hmc.py chain $K $c $EXTRA resume > sub_chain${c}_k${K}_ext.out 2>&1 &
      sleep 1
    done
    wait
    for c in 0 1 2 3; do
      [ -f sub_fail_c${c}_k${K}.flag ] && echo "  WARNING: flag after extension for chain $c" >> $LOG
    done
    $PY sub_eval.py $K >> $LOG 2>&1
  fi
fi

if [ "$K2" != "0" ]; then
  run_phase $K2 $NPROP; NF2=$?
  echo "[$(date +%H:%M:%S)] secondary phase k=$K2 finished (flags=$NF2)" >> $LOG
fi

echo "[$(date +%H:%M:%S)] SUBMASTER-DONE" >> $LOG
