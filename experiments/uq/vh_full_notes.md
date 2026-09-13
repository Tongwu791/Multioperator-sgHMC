# vh_full（vanilla HMC 全判据，B1 配置）产物索引与结果摘要

## 配置（三族一致，冻结不调参）
- 目标：`U(x) = 0.1·res_energy(x) + 0.5·λc·‖x − x_KD‖²`，`λc = 50`，`x_KD = fam{F}_kd_map.npz`（PI_1 为 `pi1_kd_map.npz` 别名）
- 采样：vanilla HMC（**identity mass**；对角质量 `fam{F}_mass.npz` 仅存档，实测预条件两向均不稳）、leapfrog `L=300`、`h=1e-3`
- 链：4 链并行（各占 1 GPU），**1200 proposals**（burn 200 + 1000，thinning 2 → **500 样本/链**）
- 判据（预注册）：① R-hat<1.1 ② ESS>200/链 ③ 后验均值 relL2 ≤ KD-MAP 同带 ④ MPIWn ≤ 5×ens5 同带
- 运行：`vh_full_master.sh`（顺序 PI_1→PI_2→PI_3，日志轮换 `.prev`、缓存续跑、异常写 `vh_fail_fam*_flag` 即停族）；运行时延：fam1 c0 17167 s、fam2 16122 s、fam3 17932 s

## 结果（判定：三族 **部分过（① ② PASS；③ ④ FAIL）→ VERDICT FAIL**）
| 族 | 接受率 | xnorm 终值 | R-hat max | ESS/链 min | relL2 in/bound/ext（post vs KD-MAP） | MPIWn in/bound/ext（limit=5×ens5） |
|---|---|---|---|---|---|---|
| PI_1 | 0.993 | 46.0–46.5 | 1.008 | 212.1 | 0.186/0.363/0.658 vs 0.020/0.051/0.359 | 3.12/7.09/10.57 (limit .21/.51/.81) |
| PI_2 | 0.987 | 49.2–50.0 | 1.007 | 213.5 | 0.245/0.479/0.791 vs 0.361/0.145/0.501 | 4.20/9.62/14.44 (limit .34/.78/1.25) |
| PI_3 | 0.990 | 49.2–49.8 | 1.008 | 212.1 | 0.182/0.361/0.672 vs 0.396/0.263/0.661 | 4.08/9.34/14.00 (limit .32/.71/1.11) |

- σ(t)@x=1（后验，单调增长）：PI_1 0→1.02(τ)→2.03(2τ)；PI_2 0→1.56→3.09；PI_3 0→1.41→2.80（PICP90 0.90–0.99，ECE 0.11–0.22）

## 文件
- 日志：`vh_full_pi{1,2,3}.log`（含 DIAG/判据/σ(t)/VERDICT）、`fam{F}_chain{0..3}.log`
- 脚本：`vh_full_chain.py`（单链）、`vh_full_master.sh`（主控）、`vh_full_eval.py`（诊断/指标）
- 入库数据：`fam{1,2,3}_vh_uq.npz`（3.4 MB/族：`chains_sub` 4×500×~400 + `rhat`/`ess_per_chain` + `mu_kd`/`mu_post`/`sd_post`/`tprof`/`rows`/`truth`）
- **全链未入库**（每链 npz 91 MB ×12）：服务器 `/home/wutong/Multioperator-sgHMC-run/student_unified/fam{F}_vh_chain{0..3}.npz`（合计 ~1.09 GB；单文件 <100 MB 但在库会严重膨胀）
