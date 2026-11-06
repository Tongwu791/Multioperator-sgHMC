# experiments/demo — 展示级 demo（student_PI_1 的贝叶斯 UQ）

两个自包含、逐段中文注释的最小演示（模型/数据/KMeans 压缩与主流水线
`student_model_PI_1.ipynb` 逐字一致；能量函数与 `experiments/uq/` 同族）：

| 脚本 | 方法 | 一句话 | 对应生产实现 |
|---|---|---|---|
| `sgld_demo_pi1.py` | pSGLD（预条件随机梯度朗之万） | 小批量梯度 + RMSProp 预条件 + 注入噪声，直接在 45,500 维参数空间采样后验 | phase2_pi1.py（sgHMC 家族） |
| `subspace_hmc_demo_pi1.py` | 子空间 HMC | SGD 轨迹快照 → PCA 白化基 → 10 维子空间内精确 HMC → UQ | sub_snap.py + sub_hmc.py |

运行（服务器仓库根目录，需 `teacher_model_params.pkl` 与 `data_Ex.mat`）：

```bash
python experiments/demo/sgld_demo_pi1.py --gpu 0            # ~2 min
python experiments/demo/subspace_hmc_demo_pi1.py --gpu 1    # ~3 min
```

**独立运行目录最小文件集**（两个 demo 完全自包含，无需仓库其余代码；2026-10-27 已在
服务器 `~/sgHMC-demo-run/` 全新目录验证跑通，SGLD 92s / SubHMC 160s，结果与仓库内运行一致）：

```
<run_dir>/
├── teacher_model_params.pkl        # 教师权重（764KB，随仓库分发）
├── data_Ex.mat                     # 测试数据（296MB，只读复制自源目录，不入 git）
└── experiments/demo/
    ├── sgld_demo_pi1.py
    ├── subspace_hmc_demo_pi1.py
    └── out/                        # 输出目录（自动创建）
```

输出到 `experiments/demo/out/`：分带 PICP90/95（in/boundary/extrap）、后验均值 relL2、
σ(t)@x=1 剖面图与 npz 产物。

## 实测 demo 结果（2026-10-27 运行，RTX 4090）

| 方法 | in PICP90 | bound PICP90 | extrap PICP90 | mean_sd (in→extrap) | 结论 |
|---|---|---|---|---|---|
| pSGLD（全参数空间） | 0.053 | 0.053 | 0.044 | 0.0036 → 0.0183 | 严重欠覆盖（区间太窄） |
| **子空间 HMC（k=10）** | **0.836** | **0.943** | **0.956** | 0.0518 → 0.1093 | 校准良好，不确定性随外推增长 |

两条方法学细节在 demo 输出里可见（脚本注释有完整解释）：
- 子空间 HMC 的**稳定性扫描**实测：dt=0.05/0.10 稳定（接受 1.00/0.95），dt=0.20 崩
  （max|dH|=54）→ 取 DT_MAX=0.10；链零发散、接受率 1.00——这正是生产版 sub_hmc.py
  在 RUN-1 丢链后加扫描的原因。
- pSGLD 即使带 RMSProp 预条件与梯度裁剪（GCAP=300，对齐 phase2），45,500 维上仍难以
  在 demo 预算内覆盖后验宽度——与 README 记载的全参数空间深采样不混合（R-hat>3）一致，
  是仓库转向 deep ensemble / 子空间方法的动因。

**方法要点（论文/展示口径）**：
- 共同的能量（负对数后验）：U = E_kd/(2σ_k²) + 0.1·E_res/(2σ_r²) + 先验；
  σ_k²=1e-2、σ_r²=1e2 为仓库实测噪声底。SGLD 用收缩先验（λ_c‖θ−θ_MAP‖²），
  子空间版用白化坐标下的 z~N(0,I)（二者角色相同）。
- pSGLD：x ← x − ε·(M⊙g) + √(2εM)·η，M=1/(√v+ε) 为 RMSProp 对角预条件；ε 多项式衰减。
- 子空间 HMC：θ = θ_MAP + P_w z，P_w = V_k√λ_k（快照 PCA 白化基）；
  leapfrog 辛积分 + Metropolis 接受；dt 由稳定性扫描确定（生产版另加 dual-averaging
  与异常防护）；全批精确梯度，每次提议 L+1 次梯度。
- 仓库实证背景：全参数空间深采样不混合（R-hat>3，README），子空间把维度 45500→10
  后链诊断通过（experiments/uq/ 的 PASS 记录）——demo 保留了这一对照的完整代码路径。
