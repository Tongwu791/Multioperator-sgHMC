# experiments/ — 评审驱动的对照实验（廉价项）

本目录内容均为**对照/复核产物**，不属于主流水线（主流水线 = teacher_model.ipynb + student_model_PI_{1,2,3}.ipynb）。
服务器 scratch 产物保留在 `/home/wutong/Multioperator-sgHMC-run/`，原 notebook / pkl / .mat / 源目录均未改动。

> **状态更新（2026-09 基准修订）**：本目录 §1（PI_3 符号修正）与 §2（教师真实架构 err2）的结论
> 已合并进主流水线 notebook（见仓库根 README「基准修订记录」）：三本学生的 `loss_mix` 统一为
> `10*kd+res`、MLP 尾激活包装删除（KD 标签/教师评估用真实架构）、PI_3 三处符号修正。
> 本目录保留为历史对照记录；`student_model_PI_3_signfix.ipynb` 与 `eval_teacher_err2.py`
> 不再需要单独执行。配套五臂消融见 `experiments/ablation/`。

## 1) PI_3 符号修正对照（student_model_PI_3_signfix.ipynb）

- **背景**：事实核验发现 PI_3 学生侧 KD / 残差数据 / 测试喂给教师的特征符号
  `f = +u0·(1−u0)` 与教师族-3 训练/测试特征 `f = −u0·(1−u0)` 相反。
- **改动**：由 `student_model_PI_3.ipynb` 复制，仅改 **3 处 f 符号**（`+u0(1−u0)` → `−u0(1−u0)`）：
  - cell5 KD 数据生成 `generate_one_kd_training_data`
  - cell5 残差数据生成 `generate_one_res_training_data`
  - cell12 外推测试 `f = -u_test[i, ::4, 0] * (1 - u_test[i, ::4, 0])`
  其余（KMeans 100→50、`10·kd + res`、5000 步、评估 [0,0.02] 161×273、后 50 样本、随机种子）与原 notebook 完全一致。
- **结果**（执行输出见 notebook cell12；教师侧为该 notebook 内"学生 MLP 尾 tanh 包装"口径）：

  | 指标 | 原 PI_3（f=+） | signfix（f=−） |
  |---|---|---|
  | 学生 err1（[0,0.02]，50 样本，相对 Frobenius） | 0.028128074 | **0.022491416**（↓~20%） |
  | 教师 err2（同口径，尾 tanh 包装版） | 0.3611811 | 0.35684523（≈不变） |
  | mix 末端 kd / res | 0.1744 / 9.90 | 0.1755 / 10.85 |

- **结论**：符号翻转真实存在、方向可观察；修正后学生外推误差改善 ~20%。教师误差几乎不变，
  因其 [0,0.02] 误差由时间外推主导。KD 标签失真效应存在但被 res 主导的混合损失稀释，未造成数量级破坏。

## 2) 教师真实架构 err2（eval_teacher_err2.py + eval_teacher_err2.out）

- **背景**：学生 notebook 内重建的 "teacher" 使用学生 MLP（输出层多一层 tanh）包装教师权重，
  使此前教师 err2（0.354/0.372/0.361/0.357）被污染。本脚本改用**教师原始架构**
  （teacher notebook cell1 `MLP.apply`：末层 `np.dot+b` 后无激活）加载同一 `teacher_model_params.pkl`。
- **口径**：与各学生 notebook cell12 完全一致：`data_Ex.mat` 后 50 个测试样本、
  [0,0.02] 网格 161×273、`u_test[i,::4,0]` 把 161 空间点降采样到 41 传感器、逐族用各 PI 的 f 公式。
- **结果**（真实教师 err2，50 样本平均相对 Frobenius；括号内为原污染值）：

  | 族（数据键/口径） | 真实教师 err2 | 原（尾 tanh 包装）err2 |
  |---|---|---|
  | u_1_test（f=−u0） | **0.11803** | 0.35408 |
  | u_2_test（f=−5u0²） | **0.11752** | 0.37239 |
  | u_3_test（f=+u0(1−u0)，原 PI_3 口径） | **0.18380** | 0.36118 |
  | u_3_test（f=−u0(1−u0)，教师训练符号，bonus） | **0.12230** | 0.35685（signfix 内口径） |

- **结论**：学生 notebook 内"尾 tanh 包装"把教师 [0,0.02] 外推误差**高估约 3 倍**
  （0.35–0.37 → 真实 0.12–0.18）。修正后真实教师仍明显差于各学生（学生 0.018–0.048），
  但差距由 ~10–20 倍收窄到 ~2.5–5 倍；族-3 用教师训练符号（−）优于原 + 号（0.122 vs 0.184）。

## 复现命令（服务器）

```bash
cd /home/wutong/Multioperator-sgHMC-run
conda activate myjax   # 或 /home/wutong/.conda/envs/myjax/bin/python

# signfix 已执行（结果在 notebook 内）；重新执行：
python -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=myjax --allow-errors student_model_PI_3_signfix.ipynb

# 教师真实架构 err2：
python eval_teacher_err2.py
```
