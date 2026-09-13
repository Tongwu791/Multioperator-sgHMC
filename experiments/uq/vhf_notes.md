# vhf：联合后验 vanilla HMC 尝试（失败模式记录）+ 补救探针

状态：**失败模式归档（不作为 UQ 交付）**。本目录保留证据，供后续复核。源文件（notebook / pkl / .mat）
零改动；全部计算在服务器 scratch `/home/wutong/Multioperator-sgHMC-run/student_unified/` 完成。

---

## 1. 目标与配置（PI_1 族，联合 KD+res，无 λ_c 先验）

```
U(x) = E_kd(x) / (2 σ_k²) + w_res · E_res(x) / (2 σ_r²)
σ_k = 0.1   (SIGK2 = 1e-2)
σ_r = 10    (SIGR2 = 1e2)
w_res = 0.1
先验：无 λ_c 先验（纯似然/蒸馏目标）
```

- 参数向量：45500 维（KMeans 100→50 压缩后的学生网络，含 feature gate）。
- 积分器：leapfrog，`L = 300`，恒等质量矩阵（对角质量两个方向都试过，都会爆）。
- 梯度：full-batch 分块（`CHUNK = 2000`），先 KD 行再 res 行；`jit(grad(U))`。
- 单条链成本：**~22 s/proposal**（单进程独占 1× RTX 4090；4 路并行时因争用升到 ~22–23 s/proposal）。
- 脚本：`vhf_pi1.py`（mode = `probe` / `chain`）、`vhf_master.sh`（探针 → 4 链 → eval）、`vhf_eval.py`（判据 ③/④ 评估）。

---

## 2. 迷你 h 探针（5 proposals，选择了错误的冻结步长）

| h | 接受 | dH | xnorm 终值 | 成本 |
|---|---|---|---|---|
| 3e-4 | 5/5 | +0.004 | 55.14 | 22.7 s/prop |
| 5e-4 | 5/5 | −0.004 | 79.24 | 22.0 s/prop |
| 1e-3 | 5/5 | −0.150 | 146.53 | 21.4 s/prop |

三条全部 5/5 接受、|ΔH| ≤ 0.15 → 脚本按"接受率 + 能量误差"选了 **h = 1e-3 冻结**
（写入 `vhf_h.txt` = `0.001`）。事后看，5 步窗口内 xnorm 已经从 55 → 147（h 越大漂移越快），
这个信号被忽略了。

## 3. 冻结 h = 1e-3 的 4 条长链：4/4 全部失稳

| 链 | 墙钟 | 结局 | 接受率 | 已存样本 | 关键中间量 |
|---|---|---|---|---|---|
| c0 | 1919 s | `non-finite at prop 79` | 0.190 | 0（仅占位） | prop0 dH=+0.278, xnorm 72.55 |
| c1 | 12075 s | `acceptance collapse at prop 551` | 0.034 | 176 | prop200 dH=**+964.253**, xnorm 273.4→280.8 |
| c2 | 3161 s | `non-finite at prop 142` | 0.120 | 0（仅占位） | prop0 dH=+0.412, xnorm 72.42 |
| c3 | 10070 s | `non-finite at prop 463` | 0.035 | 132 | prop200 dH=+47.049, xnorm 258.5 |

- 主控在检测到 `vhf_fail_c*.flag`（4 个）后写出 `vhf_abort` 并退出（exit 9），**未执行 `vhf_eval.py`**，
  因此不存在 `pi1_vhf_uq.npz`（判据 ③/④ 无从计算）。
- 原始链文件（32 MB / 24 MB）留在服务器 scratch；仓库只归档诊断量与每链 ≤32 个等间隔样本
  （`vhf_chains_subset.npz`，11.15 MB），完整链路径见本文件末。
- 三条可查链的共同模式：**xnorm 单调抬升 + 能量误差量级爆炸**（|ΔH| 从 1e-1 抬到 1e2–1e3），
  随后要么非有限，要么接受率崩塌。

## 4. 补救探针：h = 3e-4（漂移最小档）、40 proposals、能量监控

配置：目标/质量/积分器不变，`h = 3e-4`，`L = 300`，恒等质量，40 proposals，单进程 GPU1；
监控规则 `|ΔH| > 50` 或 `xnorm > 1e5` 或出现非有限 → h 减半并从 MAP 重起，事件记入 log 与 npz。
脚本 `vhf_probe40.py`，输出 `vhf40.log` / `vhf_probe40.npz` / `vhf40_h_final.txt`。

| 指标 | 结果 |
|---|---|
| proposals / 接受 | 40 / 38 → **0.950** |
| 非有限 | **无** |
| 减半事件 | **0**（`|ΔH|>50`、`xnorm>1e5` 均未触发；h 终值 3.0e-4） |
| ΔH | mean +0.046，sd 0.227，min −0.563，max +0.679，`|ΔH|>1` 计数 0 |
| xnorm | 39.70 → **123.73**（×3.12），**全程单调（除 2 次拒绝步）** |
| xnorm 增量（10 步一段） | 3.35 → 2.10 → 1.70 → 1.59 每步（**递减但未归零**） |
| 墙钟 | 1162 s（~22 s/proposal，与冻结档一致） |

**判读**：h 减半后安全指标全面达标（无非有限、接受 0.95、能量误差 <1，而 h=1e-3 档 |ΔH| 达 9.6e2 且
3/4 条链非有限），说明**步长确实贡献了一部分失稳**。但 40 步窗口内 xnorm 没有出现平台：
增量只从 3.35 衰减到 1.59/步，线性外推到 prop 200 仍约 470（对比冻结档同窗口 273，且随后爆掉）。
因此**"xnorm 有界/已平衡"这一条判据不成立**：既不能说稳定（未平衡），也不能说已失稳（无非有限）。
按预定分支规则 → **不启动长链，转入收口归档**。

## 5. 结论：HMC 三模式收口（失败模式记录）

- **模式 1（`kr`，KD-warmup 后仅 res 目标）— 目标错误。**
  warmup 只提供初始化，采样目标仍是 res-only 残差目标，那不是要推断的后验：Rhat max **4.366**、
  ESS/chain min **2.5**、相对 KD-MAP relL2 0.21 / 0.42 / 0.73、MPIWn 8.8 / 20.5 / 31.2 → **FALSIFIED**。
- **模式 2（`vh-B1`，500 samples/chain，全批联合目标）— 混合健康但目标弥散。**
  收敛诊断通过（PI_1 Rhat 1.008 / ESS 212.1，PI_2 1.007 / 213.5，PI_3 1.008 / 212.1），
  接受率 0.985–0.993，xnorm 终值 46.0–50.0；但后验本身过宽（σ(t)@x=1 到 2τ 时 PI_1 2.03 / PI_2 3.09 /
  PI_3 2.80；MPIWn 远超校准上限 0.20 / 0.51 / 0.81）→ 判据 ③④ 三族全 FAIL。**不是采样器错，是目标无信息量。**
- **模式 3（`vhf`，冻结 h 的全批联合长链 + 补救探针）— 真后验数值不可行。**
  冻结 h=1e-3 即 4/4 链失稳（2 条非有限、1 条接受率崩塌到 0.034、1 条非有限）；把 h 减到漂移最小的
  3e-4 后，40 proposals 虽全程有限（接受 0.95、|ΔH| ≤ 0.68、零减半事件），但 xnorm 单调 39.70→123.73
  且未见平台。**结论：在当前目标缩放与恒等质量下，全批联合后验 HMC 在可接受算力内无法给出可信样本。**

**探针教训（需要写进后续规范）**：5 步迷你探针（acc 5/5、|ΔH| ≤ 0.15）完全不能暴露失稳——它"通过"了，
而同一 h 在 79–551 步内就把链打崩。补救探针说明即使扩到 40 步也只能给出"数值有限但未平衡"的中间态，
判据必须看**漂移率与其趋势**（Δxnorm per proposal 是否衰减到 0、是否出现零均值徘徊），而不能只看
接受率与 |ΔH|。以短探针"通过"为依据启动长链是不可靠的——这正是 `vhf` 冻结 h=1e-3 的直接教训。

**交付决策不变**：UQ 交付 = 对齐 ensemble-5（`w_res = 0.1`）+ 域内温度缩放（PI_1 3.97 / PI_2 6.57 /
PI_3 4.89）；sgHMC 与三模式 HMC 全部标记为 **research-open / 负面结果**，不进入预测区间流程。

## 6. 归档清单与完整链路径

仓库内（`experiments/uq/`）：
`vhf_pi1.py`、`vhf_eval.py`、`vhf_master.sh`、`vhf_probe40.py`、`vhf_chains_subset.py`、
`vhf.log`（主控日志）、`vhf_chain0.log`–`vhf_chain3.log`、`vhf40.log`、`vhf_fail_c0.flag`–`vhf_fail_c3.flag`、
`vhf_abort`、`vhf_h.txt`、`vhf40_h_final.txt`、`vhf_probe40.npz`、`vhf_chains_subset.npz`、`vhf_notes.md`。

服务器 scratch（未入库，体积原因）：
`/home/wutong/Multioperator-sgHMC-run/student_unified/pi1_vhf_chain0.npz`（0.18 MB，1 样本占位）
`.../pi1_vhf_chain1.npz`（32.0 MB，176 样本）
`.../pi1_vhf_chain2.npz`（0.18 MB，1 样本占位）
`.../pi1_vhf_chain3.npz`（24.0 MB，132 样本）
