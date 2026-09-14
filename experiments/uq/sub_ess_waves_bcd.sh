#!/bin/bash
# sub_ess_waves_bcd.sh — run the remaining ESS waves sequentially after wave A finishes.
# Wave B: k=10, sigma=0.5 (calibrated prior scale)
# Wave C: k=5,  sigma=0.5 (rank sensitivity)
# Wave D: k=20, sigma=0.5 (rank sensitivity)
set -u
cd /home/wutong/Multioperator-sgHMC-run/student_unified || exit 1
while pgrep -f "ess.py chain" > /dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] wave A finished -> starting waves B/C/D" >> sub.log
bash sub_ess_master.sh ess_k10_s05 10 0.5 20000 >> sub_ess_waves.out 2>&1
bash sub_ess_master.sh ess_k5_s05   5 0.5 20000 >> sub_ess_waves.out 2>&1
bash sub_ess_master.sh ess_k20_s05 20 0.5 20000 >> sub_ess_waves.out 2>&1
echo "[$(date +%H:%M:%S)] SUB-ESS-ALLWAVES-DONE (B/C/D)" >> sub.log
