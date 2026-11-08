# experiments/demo — 展示级 demo（student_PI_1 与 poly 两个口径的贝叶斯 UQ）

两组自包含、逐段中文注释的最小演示：

## A 组 · poly 新口径（基于 `poly_operator/RESULTS_5K_LR4.md`，2026-10-27）

| 脚本 | 方法 | 一句话 |
|---|---|---|
| `sgld_demo_poly.py` | pSGLD | 在 teacher_poly 学生（feature 输入 = (α,β)∈R²）的 45,500 维参数空间采样 |
| `subspace_hmc_demo_poly.py` | 子空间 HMC | 快照→PCA 白化基→k=10 子空间精确 HMC→UQ |

**与旧版（B 组）的关键差异**：
1. **Feature 网输入**：41 维函数采样 → **(α,β) 二元组**（PDE：u_t−u_xx+αu²+βu=sin x，残差目标 eˣ→**sin x**）；
2. **教师**：`teacher_poly_params.pkl`（9 参数网格训练；demo 固定 seen 参数 (−1,−1)）；
3. **数据集**：`data_test_poly.mat`（评估用 part1 块 0 的 50 个新初值，273×161 网格）；
4. **学习率**：MAP 预热与快照统一 **lr=1e-4**——RESULTS_5K_LR4 §3 的结论（聚类初始化臂在 1e-4 最优；从零臂才需 1e-3，而 demo 学生正是 KMeans 聚类初始化）；
5. **σ_k²/σ_r² 噪声底**：旧版写死（1e-2/1e²，旧族尺度）→ **MAP 处运行时标定**（phase2_pi1 做法，自动适配新数据）。

**实测结果（服务器 RTX 4090）**：

| 方法 | relL2（后验均值） | in/bound/extrap PICP90 | mean_sd in→extrap | 结论 |
|---|---|---|---|---|
| pSGLD（全参数空间） | 4.79 | 0.912/0.857/0.774 | 1.67 → 5.41 | 严重过度扩散：区间宽到覆盖一切但均值失真（σ_r² 标定高达 9.9e3 → 物理似然极弱） |
| **子空间 HMC（k=10）** | **0.23** | 0.586/0.937/0.859 | 0.09 → 0.32 | 受控：不确定性随外推增长；扫描在 dt=0.50 捕获 |dH|=3.3e11 的近发散 → 取 0.30 |

运行（需 `teacher_poly_params.pkl` 与 `data_test_poly.mat` 于运行目录）：

```bash
python experiments/demo/sgld_demo_poly.py --gpu 0          # ~1 min
python experiments/demo/subspace_hmc_demo_poly.py --gpu 1  # ~2 min
```

## B 组 · 旧 student_PI_1 口径（历史对照，2026-10-27 首版）

| 脚本 | 方法 | 对应生产实现 |
|---|---|---|
| `sgld_demo_pi1.py` | pSGLD（预条件随机梯度朗之万） | phase2_pi1.py（sgHMC 家族） |
| `subspace_hmc_demo_pi1.py` | 子空间 HMC | sub_snap.py + sub_hmc.py |

运行（需 `teacher_model_params.pkl` 与 `data_Ex.mat`）：

```bash
python experiments/demo/sgld_demo_pi1.py --gpu 0            # ~2 min
python experiments/demo/subspace_hmc_demo_pi1.py --gpu 1    # ~3 min
```

| 方法（PI_1 口径实测） | in PICP90 | bound PICP90 | extrap PICP90 | mean_sd in→extrap |
|---|---|---|---|---|
| pSGLD | 0.053 | 0.053 | 0.044 | 0.0036 → 0.0183 |
| **子空间 HMC（k=10）** | **0.836** | **0.943** | **0.956** | 0.0518 → 0.1093 |

**独立运行目录最小文件集**（任一口径均自包含；poly 版已在服务器全新目录验证）：

```
<run_dir>/
├── teacher_poly_params.pkl / teacher_model_params.pkl   # 对应口径的教师权重
├── data_test_poly.mat / data_Ex.mat                     # 对应口径的测试数据（只读复制，不入 git）
└── experiments/demo/{对应 py 文件} + out/
```

输出到 `experiments/demo/out/`：分带 PICP90/95（in/boundary/extrap）、后验均值 relL2、
σ(t)@x=1 剖面图与 npz 产物。

**方法学细节（脚本注释有完整解释）**：
- 稳定性扫描的作用在两个口径下均被实测验证：PI_1 版 dt=0.20 即崩（max|dH|=54）；
  poly 版 dt≤0.30 稳定、dt=0.50 出现 |dH|=3.3e11 的近发散——扫描按设计兜底。
- pSGLD 在两个口径下都失败但形态不同：PI_1 版**欠覆盖**（sd≈0，噪声注入不足）、
  poly 版**过度扩散**（σ_r² 标定到 9.9e3 → 物理似然极弱，链漂进平坦区，relL2=4.79）
  ——两种失败共同印证全参数空间朗之万不可控（README R-hat>3 实证），子空间是正解。
  **漂移归因的对照实验**（`verify_sgld_control.py`）：去掉且仅去掉朗之万噪声项
  √(2εM)·η（保留小批量随机性、预条件器、ε 调度、同一小批量序列），轨迹停留在
  MAP 水平（末态 relL2=0.2616 / 迭代均值 0.2614 / 域内 sd=0.0012），而加噪臂为
  5.23 / 4.79 / 1.67——即漂移**由注入噪声导致**而非能量重加权或 SGD 噪声；
  机理：注入步长 ~1e-3/坐标/步，1600 步随机游走 ≈0.04/坐标（与压缩网络权重同量级），
  而平坦方向的恢复力 ~εMg≈1e-6，相差三个量级——demo 的固定 ε 远离 ε→0 的渐近区，
  正是"全参数朗之万在深网络上不可标度"的微观表现。
- 共同能量：U = E_kd/(2σ_k²) + 0.1·E_res/(2σ_r²) + 先验；SGLD 用收缩先验
  （λ_c‖θ−θ_MAP‖²），子空间版用白化先验 z~N(0,I)（角色等价）。
- pSGLD：x ← x − ε·(M⊙g) + √(2εM)·η（RMSProp 对角预条件 M=1/(√v+ε)，GCAP=300 裁剪）。
- 子空间 HMC：θ = θ_MAP + P_w z，P_w = V_k√λ_k；leapfrog + Metropolis；dt 由扫描确定。

### pSGLD-poly 判定的后续修正（2026-10-27，`verify_sgld_full.py`）

修复三处 demo 缺陷后（σ 标定改**逐行平方误差中位数**：σ_r² 9.85e3→36.1，物理权重 ×272、
σ_k²→2e-4；warmup 1200→**5000 步** ens5 形式，MAP relL2 0.26→**0.045**；链 2400→**12000 步**，
450 样本），温度扫描结论需更新：

| T | 均值 relL2（MAP≈0.045） | PICP90 in/bound/ext | MPIW95n in/bound/ext |
|---|---|---|---|
| 1.0 | 2.07（漂移，‖θ−MAP‖→66） | 0.94/1.00/0.97（平凡覆盖） | 10.5/23.9/37.6 |
| 0.3 | 0.96 | 0.744/0.872/0.798 | 2.0/4.5/7.6 |
| 0.1 | 0.44 | 0.699/0.809/0.761 | 0.9/2.0/3.4 |
| 0.03 | 0.158 | 0.720/0.842/0.797 | 0.33/0.69/1.3 |
| **0.01** | **0.067** | **0.692/0.846/0.855** | **0.15/0.31/0.59** |

**修正后的结论**：此前“无温度甜点”主要是 σ 失配的伪影——似然修好后，回火运行点
（T≈0.01–0.03）给出接近 MAP 的均值 + 锐利且随外推增长的区间 + 覆盖率 0.7–0.86，
综合质量与子空间 HMC 相当甚至更优（均值 0.067 vs 0.23；域内 PICP 0.69 vs 0.59）。
T=1（真后验温度）在 45,500 维 + 本预算下仍不可驯服（该结论不变，与仓库 R-hat>3 实证一致）；
实用推荐 = 修复似然标定 + 温度回火，cold-posterior 的代价（偏离真后验）应以 T 扫描存档。
