# Multioperator-sgHMC

> **命名说明（重要）**：仓库名中的 “sgHMC” 反映项目**原始研究意图**——用随机梯度哈密顿蒙特卡洛（sgHMC，Chen-Fox-Guestrin 2014 思路）对算子网络参数做贝叶斯后验采样。经本仓库实证（见 `experiments/` 与日志），**参数空间 sgHMC 在深度过参网络上混合不可行**：即使对角质量预条件 + 收缩先验（λc=500、σ_k=0.055）也仅将 R-hat max 从 ~5 降到 ~3.3（超 1.1 维度占比 ~53%），后验均值显著偏离 MAP。因此**当前交付的 UQ 方法为 aligned（w_res=0.1）deep ensemble-5**（三族 σ(t) 越界增长一致、点精度不劣于 MAP），sgHMC 标记为 research-open（不作为主采样方法）。可复现路径：`experiments/uq/`（脚本 + npz + 图 + 日志）+ 下方权威环境与运行工作流。

基于 JAX 的多算子 DeepONet（feature 门控 + 硬约束 ansatz）教师-学生蒸馏实验代码：
`teacher_model.ipynb` 训练宽教师（50000 步 MSE）并保存 `teacher_model_params.pkl`；
`student_model_PI_{1,2,3}.ipynb` 分别对三个方程族做 KMeans(100→50) 压缩 + KD/物理残差微调 +
t∈[0,0.02] 时间外推评估（含已知旧签名报错单元，见下）。
**基准修订（2026-09）**：三本学生 notebook 已统一为审查后口径（见「基准修订记录」一节），
本仓库当前版本为基线代码态（输出已清空），需在服务器重新执行刷新结果。

## 权威运行环境（与 notebook `language_info` 一致，勿用旧文档的 3.10.12）

服务器 fchpc（10.181.9.80，用户 wutong），conda 环境 **myjax**：

- Python **3.9.19**（系统 python3.10.12 无 jax，不是运行环境）
- jax **0.4.30** / jaxlib（GPU），torch 2.6.0+cu124，numpy 2.0.2，scipy 1.13.1
- sklearn 1.6.1、tqdm 4.67.1、matplotlib 3.9.4、jupyter / nbconvert / ipykernel
- 硬件：4× RTX 4090。notebook 内硬编码 `CUDA_VISIBLE_DEVICES`：teacher=1，PI_1=3，PI_2/3=2；
  跑之前用 `nvidia-smi` 确认所需卡可用显存 ≥20GB，否则不要开跑。

本地：Windows + Git。推送若报 Git-for-Windows 的 msys ssh/sh 管道错误
（`couldn't create signal pipe, Win32 error 5`），改用：
`$env:GIT_SSH = "C:\Windows\System32\OpenSSH\ssh.exe"` 后 `git push`。

## 运行工作流（独立运行目录 + 数据只读复制）

**数据/源码分离原则**：两份 `.mat` 数据只存服务器、不入 git；源数据目录
（如 `~/ML/HBC-diffusion-reaction/`）与 scaffold 仓库一律**只读**，运行时只复制到独立运行目录。

```bash
# 1) 本地改代码 → 提交推送
git add <改动的文件> && git commit -m "msg" && git push

# 2) 服务器：clone 到独立运行目录（不要直接在 scaffold/旧目录里跑）
ssh myserver
mkdir -p ~/Multioperator-sgHMC-run
git clone git@github.com:Tongwu791/Multioperator-sgHMC.git ~/Multioperator-sgHMC-run
cd ~/Multioperator-sgHMC-run

# 3) 数据只读复制到仓库根（与 notebook 同目录，相对路径读取）
cp ~/ML/HBC-diffusion-reaction/diffusion.mat ./
cp ~/ML/HBC-diffusion-reaction/data_Ex.mat ./    # ≈296MB，注意磁盘
# ⚠️ .mat 严禁 git add（data_Ex.mat 超 GitHub 100MB 上限）；复制后 sha256sum 核对，源目录保持只读

# 4) 运行（权威环境 myjax）
conda activate myjax   # 或直接用 /home/wutong/.conda/envs/myjax/bin/python
```

## 执行顺序与 teacher 严格门禁（防"假完成"覆盖 pkl）

```bash
PY=/home/wutong/.conda/envs/myjax/bin/python

# teacher 必须最先，且【不加 --allow-errors】：
#   训练失败（如 GPU OOM）会响亮失败退出，杜绝"几十秒假完成"、
#   杜绝用未训练参数覆盖 teacher_model_params.pkl
$PY -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=myjax teacher_model.ipynb

# teacher 成功（50000 步，RTX 4090 约 2m45s）后再依次跑学生（可 --allow-errors 容忍已知无害报错单元）
for nb in student_model_PI_1.ipynb student_model_PI_2.ipynb student_model_PI_3.ipynb; do
  $PY -m jupyter nbconvert --to notebook --execute --inplace \
      --ExecutePreprocessor.kernel_name=myjax --allow-errors "$nb"
done
```

- 任何一步失败即停并保留日志；典型全流程约 7 分钟（teacher ~2m45s + 学生各 ~1m30s）。
- teacher 训练成功会重写 `teacher_model_params.pkl`（完全确定性，与提交版逐字节一致；
  黄金哈希 `0e97e5de132340f8d0ea26f32b4dd9c3a4e28f4d2951871543a9331aba08cbf7`）。
- 若怀疑 pkl 被污染：先备份 `cp teacher_model_params.pkl teacher_model_params.orig.pkl`（运行前做一次），
  出错时从 `.orig.pkl` 还原。

## 已知无害报错单元（旧签名遗留，不影响训练与误差输出）

- teacher：cell 14/15 —— `TypeError: operator_net() missing 2 required positional arguments: 'x' and 'w'`
- 各 student：cell 14 —— `AttributeError: 'Student_model' object has no attribute 'w'`；
  cell 17 —— `AttributeError: ... has no attribute 'mean_grad_log'`
- 教师域内 [0,0.01] 相对误差（同口径，可由独立脚本复算）：u_1 ≈ 0.44%、
  u_2 ≈ 1.20%、u_3 ≈ 0.59%；时间外推 [0,0.02] 下学生远优于教师（结果见各 notebook cell 12 输出，
  **基准修订后需重新执行**）。

## 基准修订记录（2026-09，代码审查结论落地）

三本学生 notebook 统一做以下修正，作为后续消融/评估的**基准模型**：

1. **统一混合损失**：PI_1 的 `loss_mix` 此前被注释为 res-only（`return loss_res_value`），
   现与 PI_2/PI_3 统一为 `return 10*loss_kd_value + loss_res_value`。
2. **去除 MLP 尾激活包装污染**：学生 notebook 内的 `MLP` 末层多一个 `activation(outputs)`，
   使重建教师（KD 标签生成、cell12 教师 err2）与真实教师架构不一致（该包装使教师 [0,0.02]
   误差虚高约 3 倍，见 `experiments/README.md` §2）。现已删除尾激活，`MLP` 与
   `teacher_model.ipynb` 逐字一致：KD 标签与教师评估均来自教师真实架构，
   且 KMeans 压缩后的学生零样本输出与压缩教师严格一致（同一 apply 语义）。
3. **PI_3 符号修正**（同 `experiments/student_model_PI_3_signfix.ipynb`，3 处）：
   KD 数据生成、残差数据生成、外推评估中的 `f = +u0(1-u0)` 全部改为教师族-3 训练符号
   `f = -u0(1-u0)`。

影响：三本学生 notebook 的 cell12 结果将与历史执行输出不同（历史值：PI_1 0.0181 /
PI_2 0.0480 / PI_3 0.0281→signfix 0.0225，系旧口径产出，保留于 `results/run_all.*` 与
`experiments/README.md` 供对照）。重新执行后请以新输出为准并回写本节。
配套消融实验（clustering 初始化 × data × physics × KD 五臂）见 `experiments/ablation/`。

## 结果拉回与提交

- 从服务器运行目录拉回**已执行态 notebook**（含图输出）与 `results/` 制品；**不要拉取 `.mat`**。
- 本仓库 `.gitignore` 忽略 `*.log`；如需提交 `results/run_all.log` 请用 `git add -f`。
- 图表/日志等运行制品建议放 `results/` 并入库（供复现/汇报）。

## 全参数空间 sgHMC（poly 口径）· SSE 最优方案（新增）

| 文件 | 说明 |
|---|---|
| `notebooks/full_sghmc_sse_poly.ipynb` | 固定参数完整方案，无需 argparse，Run All 即可（约 2 分钟，需 GPU） |
| `experiments/demo/full_sghmc_demo_poly.py` | 命令行版（支持全部超参扫描） |
| `experiments/demo/fig_fullsghmc_slices_poly.py` | 时间切片 95% CI 展示图 |
| `experiments/demo/full_sghmc_wd_demo_poly.py` | weight-decay 先验对照版（无 MAP） |
| `docs/fullsghmc_sse_poly.md` | **参数与算法设计总结**（公式、Fokker–Planck 平稳分布、全部实测对照与踩坑记录） |
| `assets/teacher_poly_params.pkl` | teacher_poly 教师权重 |

方法要点：KMeans 压缩初始化 → MAP 预热（流水线 E2 配方 `10·MSE_kd+1·MSE_res`，lr=1e-4×5000 步）
→ 全参数空间 sgHMC（SSE 求和似然 ×N=184500、T=0.01、m=0.9、η=2e-6、V=0.1 固定、GCAP=300、
λ_c=500 收缩先验锚定 MAP）→ 后验预测 UQ。

实测（RTX 4090，完整数据集 250 KD 种子 / 100k 配点）：MAP relL2=0.0201 →
sgHMC 后验均值 relL2=0.0211，PICP90 = in 0.911 / bound 0.999 / extrap 0.973。

运行前置：`data_test_poly.mat`（≈296MB，不入库，从 `~/ML/HBC-diffusion-reaction/` 只读复制）与
`teacher_poly_params.pkl`（仓库 `assets/` 提供）。

### 全参数 sgHMC 的配对消融与独立复核

[实验记录与复现入口](experiments/poly_sghmc_review/README.md) 汇总了似然缩放、裁剪精度、移除似然梯度的对照，以及五种方法的时间外推误差和计算代价。该组实验使用独立生成的 50 组新初值，和上面的原始测试集分开报告。
