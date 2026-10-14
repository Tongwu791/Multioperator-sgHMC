#!/usr/bin/env bash
# Ablation suite: 5 arms x 3 families x 3 seeds.
# Run from the repo root on the server (needs diffusion.mat, data_Ex.mat,
# teacher_model_params.pkl in cwd, conda env myjax).
# Usage:  bash experiments/ablation/run_ablation.sh [GPU_LIST] [SEEDS]
set -euo pipefail

PY=${PY:-python}
GPU_LIST=${1:-"0 1 2"}          # one family per GPU
SEEDS=${2:-"0 1 2"}
SCRIPT="experiments/ablation/ablation_student.py"
OUT="results/ablation"

mkdir -p "$OUT"

i=0
for fam in 1 2 3; do
  gpu=$(echo $GPU_LIST | cut -d' ' -f$((i+1)))
  (
    for arm in 1 2 3 4 5; do
      for seed in $SEEDS; do
        tag="fam${fam}_arm${arm}_seed${seed}"
        if [ -f "$OUT/ablation_${tag}.json" ]; then
          echo "[skip] $tag already done"
          continue
        fi
        echo "[run ] family=$fam arm=$arm seed=$seed gpu=$gpu"
        $PY "$SCRIPT" --family "$fam" --arm "$arm" --seed "$seed" \
            --gpu "$gpu" --out-dir "$OUT" 2>&1 | tee "$OUT/run_${tag}.log"
      done
    done
  ) &
  i=$((i+1))
done
wait

echo "=== summary ==="
$PY - "$OUT" <<'EOF'
import json, glob, sys, collections
rows = collections.defaultdict(list)
for p in sorted(glob.glob(sys.argv[1] + '/ablation_fam*_arm*_seed*.json')):
    r = json.load(open(p))
    rows[(r['family'], r['arm'])].append(r)
print(f"{'fam':>3} {'arm':>3} {'n':>1} {'err_in':>16} {'err_out':>16} {'err_full':>16} {'zero_shot_full':>16}")
import statistics as st
for (fam, arm), rs in sorted(rows.items()):
    def ms(key, sub=None):
        vals = [(r[sub] if sub else r)[key] for r in rs if (sub is None or r.get(sub))]
        return f"{st.mean(vals):.4f}±{st.pstdev(vals):.4f}" if len(vals) > 1 else (f"{vals[0]:.4f}" if vals else "-")
    zs = [r['zero_shot']['full'] for r in rs if r.get('zero_shot')]
    print(f"{fam:>3} {arm:>3} {len(rs):>1} {ms('in_domain','student'):>16} {ms('extrapolation','student'):>16} "
          f"{ms('full','student'):>16} {(f'{st.mean(zs):.4f}' if zs else '-'):>16}")
EOF
