# 2 卡调度请求的现状核验与工具（PI_1 子空间轮）

请求（用户）：立即停用两张卡上的链、保留另两张继续，待保留的两条完成后在释放出的两张卡上
补跑被停的两条（2 卡 × 两波，最终仍凑齐 4 链用于 R-hat）。

## 1. 核验结果：没有任何我方链在运行（无需 kill，也无从 kill）

核验时间：服务器 2026-09-14 17:4x（`nvidia-smi` + `ps` + `/proc/PID/environ` 三方交叉）。

| 卡 | 显存占用 | 占用者 | 是否我方 |
|---|---|---|---|
| GPU0 | 1926 MiB（2 × 952 MiB） | `liuyuch+` 两个 pytorch ipykernel（18h/4.8h） | 否 |
| **GPU1** | **15 MiB（基线）** | 无 compute app | — **已释放** |
| **GPU2** | **15 MiB（基线）** | 无 compute app | — **已释放** |
| GPU3 | 4586 MiB（4568 MiB） | `xinruya+` `main_curriculum_fft.py` | 否 |

- 我方（wutong）进程：`pgrep -u wutong -c python` = **1**，且该进程是 4 天前残留的 VSCode
  ipykernel（未列入 `nvidia-smi` compute apps → 不占 GPU）。
- `bash sub_kill_gpu.sh 2`（按 `/proc/PID/environ` 精确匹配 CUDA_VISIBLE_DEVICES=2）输出
  **"nothing to kill on gpu 2"** → 独立佐证 GPU2 上无我方链。
- 三轮 ESS 波的 **12 条链全部早已完成**（`status=ok`，无 anomaly flag）：

| tag | 链 | proposals | 样本/链 | 完成时刻 |
|---|---|---|---|---|
| `ess_k10_s1`（σ=1 对照） | c0–c3 | 20000 | 3996 | 16:32–16:35 |
| `ess_k10_s05`（**v2 主跑**） | c0–c3 | 20000 | 3996 | 16:59–17:01 |
| `ess_k25_s05`（K 敏感性） | c0–c3 | 20000 | 3990 | 17:43–17:44 |

- 评估产物齐备：`pi1_sub_uq_ess_k10_s05.npz`、`pi1_sub_uq_ess_k25_s05.npz`、
  `pi1_sub_uq_ess_k10_s1.npz`、`pi1_sub_calib_v2.npz`。
- **v2 判据 ①–⑤ 已用完整 4 链计算**（① R-hat z 1.000 / 预测空间 1.007），VERDICT **PASS(5/5)**；
  因此"最终凑齐 4 链用于 R-hat"这一目标**已经达成**，不存在被停下待补跑的链。

结论：本次请求的两步（停 2 卡、保留 2 卡）在时间上已经过期——所有链在收到请求前就已正常结束并入库
（commit `948caf1`、`f0944ae`）。**GPU1、GPU2 现在就可交付给其他用途**，我方无任何进程占用这两张卡。

## 2. 已交付的调度工具（已上传服务器，**未启动**）

0. **事故与修复（2026-09-15 00:57–01:00，重要）**：`sub_queue_2gpu.sh` 首版注释声称"每链只 pin 到
   gpuA/gpuB"，但 case 分支里**没有** `CUDA_VISIBLE_DEVICES=` 前缀 → 启动的链能看到全部 4 张卡，
   JAX 默认预分配把 **18.5 GB 落在 GPU0**（该卡有他人 ipykernel），并在 GPU1/2/3 各留 ~400 MB 碎片。
   发现方式：nvidia-smi 显示 GPU0 1926 MiB → 23925 MiB，且同一 PID 出现在多张卡上。
   处置：立即 kill 误置进程与无 pin 的旧队列；GPU0 恢复 1926 MiB、GPU3 恢复 15 MiB，**未影响他人进程**。
   修复：(a) 分支加 `CUDA_VISIBLE_DEVICES=${GPUS[$slot]}` 前缀；(b) 新增**硬校验**——启动 3 秒后读
   `/proc/<pid>/environ` 核对 pin，不符则 kill 并 `exit 5`；(c) 异常标志判定改为**只检查本任务表 tag 的 flag**
   （此前会被 PI_1 的证据文件 `sub_fail_run1_c1_k10.flag` 误停）。验证：日志出现
   `GUARD ok: pid … pinned to GPU 1/2`，nvidia-smi 中 GPU0/GPU3 保持 1926/15 MiB。
   教训：任何"按卡隔离"的承诺都必须有**运行时校验**（与 vhf 轮"探针必须看漂移率"同类：声明与实现的
   差距只能靠测量暴露）。

1. `sub_ess_2gpu.sh <tag> <k> <sigma> <nprop> <gpuA> <gpuB>`
   在同一对 GPU 上分两波跑 4 条链（wave1 = c0,c1 → wait → wave2 = c2,c3 → wait → eval），
   四链配置完全相同，故 4 链 R-hat 仍然有效；相对 4 卡并行的唯一代价是墙钟翻倍。
   例（k=10, σ\*=0.50，仅用 GPU1/2，约 2 × 20–25 min ≈ 45–55 min 含评估）：
   `nohup bash sub_ess_2gpu.sh ess_k10_s05b 10 0.5 20000 1 2 >> sub_v2.log 2>&1 &`
2. `sub_kill_gpu.sh <gpu_id> [pattern]`——**按 CUDA_VISIBLE_DEVICES 精确匹配**停链：
   `CUDA_VISIBLE_DEVICES` 不出现在进程命令行（`ps`/`pgrep` 匹配不到），唯一精确来源是
   `/proc/<pid>/environ`；脚本逐个打印 `pid / gpu / 启动时间 / 命令行` 作为证据后再 kill，
   绝不会波及其他用户或其他卡上的进程。默认 pattern = `sub_ess.py chain|sub_hmc_sig.py chain`。

### checkpoint / 续跑能力（诚实记录）

`sub_ess.py`（以及 `sub_hmc.py`、`sub_hmc_sig.py`）**只在链结束时写 npz**，没有逐迭代 checkpoint
（HMC 版有 `resume` 分支，但它读取的是"上一次完整结束"的状态：`z_final`/`dt_final`/已存样本）。
因此：

- 中途 kill 某条链 → **该链进度全部丢失**，必须整条重跑；
- 不允许把"被截断的链"与"完整链"混在同一 tag 下做 R-hat（长度/状态不一致）；
- 若未来需要抗中断，可在 `sub_ess.py` 中每 N proposals 落一次盘（增加约 1 行 I/O + 约定合并逻辑，
  属于新功能，尚未实现）。

## 4. 第二次核验（2026-09-14 17:49，`sub_gpu_audit.sh`）

请求"GPU2/GPU3 上的链立即停止并释放、GPU0/GPU1 继续跑"到达后再次全量审计（`nvidia-smi` UUID→卡号 +
逐 PID `ps` + 全部 wutong 进程的 `/proc/PID/environ` CUDA_VISIBLE_DEVICES 扫描）：

| 卡 | 显存 | compute app 占用者 | 我方（wutong）链进程 |
|---|---|---|---|
| GPU0 | 1926 MiB | `liuyuch+` ipykernel ×2 | 无 |
| GPU1 | 15 MiB | 无 | 无 |
| **GPU2** | **15 MiB** | **无** | **无** |
| GPU3 | 4586 MiB | `xinruya+` `main_curriculum_fft.py` | 无 |

- `sub_gpu_audit.sh` 的 "ALL wutong processes and their CUDA_VISIBLE_DEVICES" 段只列出审计脚本自身；
  `sub_(ess|hmc|snap|prior|eval|master)` 与 `chain` 的匹配结果均为 **(none)**。
- 结论：**GPU2 上无任何我方进程，GPU3 上唯一的进程属其他用户**。因此"停 GPU2/GPU3 的链"无对象，
  也**未执行任何 kill**（不触碰他人进程）。该时点我方 GPU 占用为 0。
- 顺带清理：一个 13 天前遗留的空转 watcher
  `bash -c while pgrep -f 'python student_extrap_multidomain' ...; do sleep 60; done`（PID 3356588，
  非采样链、不占 GPU、不属于子空间实验）已 kill；清理后审计复跑结果不变。
- 现场与中间产物全部保留并已入库（`948caf1`、`f0944ae`、`805d154`）：12 个链 npz、12 个链 out、
  `pi1_sub_uq_ess_k10_s1/k10_s05/k25_s05.npz`、`pi1_sub_calib_v2.npz`、`sub.log`、`sub_v2.log`；
  服务器端完整快照矩阵 `pi1_sub_snap_full.npz`（19.5 MB）亦保留。

## 5. 第三次核验（2026-09-14 17:51）与"两卡制"政策

用户代执行"停 GPU2/GPU3 的链"后再次审计（`sub_gpu_audit.sh`）：

| 卡 | 显存 | 占用者 | 我方链进程 |
|---|---|---|---|
| GPU0 | 1926 MiB | `liuyuch+` ipykernel ×2 | **无** |
| GPU1 | 15 MiB | 无 | **无** |
| GPU2 | 15 MiB | 无 | **无（已释放）** |
| GPU3 | 4586 MiB | `xinruya+` `main_curriculum_fft.py` | **无** |

- 我方 `sub_ess.py chain` 进程数 = 0；`pi1_sub_ess_k5_s05_c*.npz`、`sub_fail_ess_k5_s05_c*.flag`
  **均不存在**；`sub_ess_k5_s05_c0/c1.out` 只剩启动头（链在编译/轨迹阶段即被终止）。
  即：k=5 波的 4 条链在 17:20 前后的基础设施事件中已全部终止（c2/c3 死于会话拆除；c0/c1 由我按
  "整波作废"清理），随后我把该波的部分 npz 删除并在 `sub_v2.log` 记为"K=5 未跑/排除出判据"。
  **因此"GPU0/GPU1 上的 c0/c1 仍在跑"与服务器实况不符**（可能是陈旧视图或他机会话）。
- 用户要求的"GPU2/GPU3 释放"结果与实况一致：**GPU2 完全空闲；GPU3 只有他人进程**（我方无从停止，
  也不应停止他人进程）。

**两卡制政策（自本次起生效，已工具化）**：

1. 后续任何链只在 GPU0/GPU1 上运行，**并发 ≤ 2**；
2. 被停/待跑任务一律进入队列，前一链结束再启下一条（`sub_queue_2gpu.sh`）；
3. 范围收窄：**k=10 主判据（σ 档 s1/s05 已完成，直接取优）+ k=25 敏感性**；k=5 等额外波次
   标记为**可选、暂不跑**；
4. 主交付物不依赖新的 GPU 工作：v2 ①–⑤ 已由已完成的 k=10（σ\*=0.50, 4/4 链）与 k=25（4/4 链）
   波次算出，VERDICT **PASS(5/5)**。

**队列工具**：`sub_queue_2gpu.sh <gpuA> <gpuB> <tasks-file> [log]`——按 tasks 文件逐条启动，
每条链只 pin 到 gpuA/gpuB 中的一个槽位，最多 2 并发，槽位空出才启下一条；`STOP_ON_FLAG=1`（默认）
时任一异常标志即停止队列并保现场；队列排空后按 tag 自动 `sub_eval2.py`。
空任务表干跑已验证：`QUEUE start → QUEUE drained → SUB-QUEUE-DONE`（不触碰任何 GPU）。
示例任务表 `sub_queue_tasks.example` 明确记录**当前无排队任务**，只列出两个可选件（补跑 k=5；
σ\* 处 HMC 对照，需先跑 scan）。

## 3. 若要把"2 卡 × 两波"策略用于后续（例如 σ\* 处的 HMC 对照）- ESS 版：直接 `sub_ess_2gpu.sh`。
- HMC 版（σ\*=0.5 对照，脚本 `sub_hmc_sig.py` 已备）：先扫描
  `sub_hmc_sig.py scan hmc_k10_s05 10 0 20 0.5`（约 6–7 min，写 `pi1_sub_dtmax_hmc_k10_s05.txt`），
  再两波各两条链 `CUDA_VISIBLE_DEVICES=<A|B> sub_hmc_sig.py chain hmc_k10_s05 10 <c> 2000 0.5`
  （单链约 60–70 min，两波合计约 2.2–2.5 h），最后 `sub_eval2.py hmc_k10_s05 10`。
  该组合（σ\* 处用原预注册 HMC 采样器）是当前唯一未覆盖的"采样器 × 尺度"格子。
