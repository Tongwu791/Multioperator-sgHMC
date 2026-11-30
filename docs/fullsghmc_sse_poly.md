# 全参数空间 sgHMC（poly 口径）—— 参数与算法设计

> 对应 notebook：`notebooks/full_sghmc_sse_poly.ipynb`（无需命令行参数，Run All 即可）
> 对应命令行版：`experiments/demo/full_sghmc_demo_poly.py`
> 切片展示：`experiments/demo/fig_fullsghmc_slices_poly.py`

## 1. 问题设定

- **PDE（poly 反应族）**：$u_t = u_{xx} - (\alpha u^2 + \beta u) + \sin x$，$x\in[0,2]$，$t\in[0,0.02]$；
- **初边值**：$u(x,0)=\sum_k w_k\sin(\nu_k\pi x)+1$（$\nu_k\in\{1,2,4,6\}$），$u(0,t)=u(2,t)=1$（由硬约束 ansatz 精确满足）；
- **seen 参数**：$(\alpha,\beta)=(-1,-1)$（训练网格 $\{-1,0,1\}^2$ 的块 0）；
- **学生网络**：teacher_poly（feature 输入 = $(\alpha,\beta)$ 二元组）经 KMeans(100→50) 压缩得 45,500 参数学生；
- **评估**：`data_test_poly.mat` part1 块 0 的 50 个新初值（取前 8 个），33×33 的 (t,x) 评估网格，
  按 $t$ 分三带：in $[0,0.009]$ / bound $(0.009,0.011]$ / extrap $(0.011,0.02]$（teacher 数据只到 $t=0.01$）。

## 2. 算法总览

```
KMeans 压缩初始化
      │
      ▼
Step 0  MAP 预热：小批量 Adam(lr=1e-4)，损失 = 10·MSE_kd + 1·MSE_res（流水线 E2 配方）
      │        → θ_MAP（relL2 ≈ 0.020），作为采样起点与收缩先验中心
      ▼
Step 1  sgHMC 采样（SSE + T=0.01，单链无 replica）：
      │    U(θ) = 184500·(10·MSE_kd + 1·MSE_res) + 0.5·λ_c·‖θ−θ_MAP‖²
      │    v ← 0.9·v − η·∇ĤU + σ√T·ξ ;  θ ← θ + v
      ▼
Step 2  后验预测：160 个后验样本的均值/标准差 → PICP 校准 + 时间切片 95% CI 展示
```

## 3. 采样公式（sgHMC，对应 reSGMCMC 仓库 `sgmcmc.py` 的 Sampler，去掉 replica）

$$
\begin{aligned}
v_{k+1} &= m\,v_k - \eta\,\hat\nabla U(\theta_k) + \sigma\sqrt{T}\,\xi_k,\qquad \xi_k\sim\mathcal N(0,I)\\
\theta_{k+1} &= \theta_k + v_{k+1}
\end{aligned}
$$

$$
\alpha = 1-m,\qquad \beta = \tfrac12\eta V,\qquad \sigma=\sqrt{2\eta(\alpha-\beta)}
$$

- $\hat\nabla U = \text{SSE}_N\cdot\nabla U_{\rm lik}$（GCAP=300 **绝对**范数裁剪）+ $\lambda_c(\theta-\theta_{MAP})$（先验梯度**精确不裁剪**）；
- $\beta$ 项修正小批量梯度噪声（数据自带的 $2\eta\beta$ 扩散从注入噪声中扣除）；
- 无 leapfrog、无 Metropolis：小批量梯度噪声由 $\beta$ 修正吸收进扩散系数，目标是回火后验 $e^{-U/T}$。

**平稳分布的 Fokker–Planck 来源**：连续极限为 Kramers（欠阻尼朗之万）方程
$d\theta=v\,dt,\; dv=-\gamma v\,dt-\nabla U\,dt+\sqrt{2\gamma T}dW$，
其 FP 算符 = Hamilton 流（保体积，$e^{-H/T}$ 不变）+ 动量 OU（平稳 $\mathcal N(0,TI)$），
故 $\rho_\infty\propto e^{-(U+\|v\|^2/2)/T}$，边缘化得 $\pi(\theta)\propto e^{-U(\theta)/T}$。

## 4. 参数设定（固定最优配置）

| 参数 | 值 | 说明/出处 |
|---|---|---|
| NKD_SEEDS / N_RES | 250 / 100,000 | 完整数据集（流水线规模）；KD 行数 184,500 |
| BATCH_KD / BATCH_RES | 20,000 / 20,000 | 小批量 |
| MAP：损失 | `10·MSE_kd + 1·MSE_res` | 流水线 E2 配方；物理项权重 1/10 |
| MAP：优化器/步数/lr | Adam / 5,000 / 1e-4 | 聚类初始化臂最优 lr（RESULTS_5K_LR4） |
| σ_k² / σ_r² | 0.05 / 0.05（固定） | 使似然 = 10·kd + 1·res，与训练配方曲率对齐 |
| 似然缩放 SSE_N | 184,500 | reSGMCMC 的 `loss*total` 做法（求和形式，后验宽度∝1/√N） |
| 温度 T | 0.01 | reSGMCMC 同款；目标 $e^{-U/T}$ |
| 收缩先验 λ_c | 500，中心 θ_MAP | 全空间稳定器 |
| 动量 m / 步长 η | 0.9 / 2e-6 | α=0.1，β=1e-7≪α（V=0.1 固定） |
| 梯度噪声方差 V | 0.1（人工固定） | 仓库做法；实测值在 SSE 缩放下无意义（2e12） |
| GCAP | 300（绝对值） | 只裁似然梯度，不随 SSE 缩放 |
| 采样步数 / burn / thin | 2400 / 800 / 10 | → 160 个后验样本 |

## 5. 实测结果

| 配置 | relL2 | PICP90 in/bound/extrap | mean_sd in→extrap |
|---|---|---|---|
| MAP-only（对照） | 0.0201 | — | — |
| **sgHMC（SSE + T=0.01）** | **0.0211** | 0.911/0.999/0.973 | 0.026 → 0.067 |
| sgHMC（MSE 能量，σ²=1/1） | 0.337 | 0.819/0.985/0.902 | 0.208 → 0.695 |
| sgHMC（MSE，λ_c=1e5 强拧） | 0.044 | 0.960/1.00/0.983 | 0.17 → 0.56 |
| FT-only（KD 标签微调，无物理项） | 0.288 | — | — |
| sgHMC（wd 先验版，λ_wd=T/mean(θ²)） | 0.101 | 0.567/0.682/0.673 | 0.03 → 0.07 |

## 6. 关键设计决策与踩坑（全部有实验佐证）

1. **MAP 必须用训练配方预热**：用采样能量预热出的 MAP 残差 E_res≈2.9e3、relL2≈0.3；换成流水线配方后 E_res≈67、relL2=0.020。
2. **先行/先验尺度错配**：训练用陡损失、采样用平能量（20×）会让后验均值被采样散布毁掉（0.02→0.31）。
   对齐必须**连先验一起**（λ_c 同步放大 20 倍 → ‖Δ‖ 从 9.5 缩到 2.1，relL2 0.31→0.115）。
3. **MSE vs SSE 是本质区别**：MSE 形式下目标分布与数据量 N 无关（只有梯度噪声 V 随 N 变化），
   加大数据量对均值无影响；SSE（×N）才让后验宽度由数据决定——sgHMC 的 relL2 从 0.044（强拧 λ_c）
   变为 0.021 且 PICP 首次贴近名义 0.9。
4. **V 不能实测**：SSE 缩放后实测 V≈2e12，β<α 检查把 η 压到 3e-14、链冻死（PICP≈0.2）。
   采用仓库做法人工固定 V=0.1。
5. **GCAP 不能随 SSE 缩放**：上限 ×184500=5.5e7 时单步位移百级，残差梯度 inf、链爆炸（relL2=6527）。
   保持绝对上限 300。
6. **先验梯度严禁裁剪**：只裁似然梯度；裁掉先验回复力会让链匀速逃逸（早期 PI1 版 ‖θ−θ_MAP‖→108）。
7. **wd 先验（reSGMCMC 原设定）在本问题部分失效**：λ_wd=1/mean(θ²) 时先验力 1276≫裁剪似然 300，
   链坍塌（‖θ‖ 35→10）；按温度匹配 λ_wd=T/mean(θ²)=0.36 后才稳定，但仍欠锚定（|x−θ_ft| 单调漂移、
   PICP≈0.6）——单靠 wd 先验不能替代 MAP 锚定/温度退火/replica 机制。

## 7. 复现

```bash
# 依赖：teacher_poly_params.pkl、data_test_poly.mat 于运行目录
# （data_test_poly.mat ≈296MB，不入库，需外部提供）

# notebook（推荐）
jupyter nbconvert --to notebook --execute notebooks/full_sghmc_sse_poly.ipynb

# 命令行等价
python experiments/demo/full_sghmc_demo_poly.py --gpu 0 --maploss train --sigk2 0.05 --sigr2 0.05 \
    --nkd 250 --nres 100000 --warm 5000 --bkd 20000 --bres 20000 \
    --sse 184500 --T 0.01 --eta 2e-6 --vfix 0.1 --gcap 300

# 时间切片展示图
python experiments/demo/fig_fullsghmc_slices_poly.py --gpu 0
```

## 8. 文件地图

| 文件 | 内容 |
|---|---|
| `notebooks/full_sghmc_sse_poly.ipynb` | 固定参数完整方案（自包含，含图/产物保存） |
| `experiments/demo/full_sghmc_demo_poly.py` | 命令行版（支持全部超参扫描：`--sse/--T/--eta/--vfix/--gcap/--lamc/--maploss/--sigk2/--sigr2/--nkd/--nres/--warm/--bkd/--bres`） |
| `experiments/demo/fig_fullsghmc_slices_poly.py` | 时间切片 95% CI 展示图（`--samples` 可换任意 npz） |
| `experiments/demo/full_sghmc_wd_demo_poly.py` | weight-decay 先验对照版（无 MAP） |
| `assets/teacher_poly_params.pkl` | teacher_poly 教师权重（供复现，~750KB） |
