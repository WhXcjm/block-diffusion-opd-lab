# 训练与推理后端

## 运行环境

主机通过 Docker 启动单机任务。`scripts/run_experiment.py` 先取得调度锁并检查 NPU 是否空闲，再为应用容器保留 HCCL 端口 `60000–60031`。它将冻结代码挂载到 `/workspace`，将模型和数据以只读方式挂载到项目根下的 `assets/`。运行日志、检查点和临时交接文件使用可写目录。

运行前需准备以下依赖。

| 位置 | 内容 |
|---|---|
| 训练镜像 | Python、PyTorch、torch_npu、Transformers、verl、Ray、vLLM 和 vLLM Ascend。训练子进程使用 `/opt/dopd-env/bin/python` |
| `code/` | MindSpeed-MM、MindSpeed、Megatron-LM、lm-eval-harness、MindSpeed-LLM-AR-Diffusion 的版本库 |
| `env/versions.lock.json` | `repositories` 将各仓库目录名映射到含 `commit` 的版本记录。`runtime_processes` 记录运行环境身份 |
| `env/harness/` | 由 `prepare_harness_env.py` 创建的 CPU 评测环境，基础环境需提供 math-verify 0.9.0 |

冻结版本时，主机核对仓库提交，复制依赖源码，解析环境变量并生成 `resolved-config.json`。镜像中的 Python 校验配置与指纹，训练、推理和评分进程读取同一份配置。镜像、源码、依赖和配置共同决定运行身份。

## 常驻训练与权重同步

每个训练段由 `PersistentOPDTrainer` 管理 16 个 verl worker。每个 worker 先初始化单卡推理引擎，再启动独立的 MindSpeed-MM 子进程。训练将 16 张卡划分为 8 个数据并行副本，每个副本使用 2 张卡做张量并行。每轮处理 128 个样本，每次更新处理 8 个样本。

学生参数、原始梯度和 AdamW 状态使用 FP32。模型前向、反向和梯度归约使用 BF16，损失归一化与梯度范数使用 FP32。张量并行组对 Q/K 归一化参数的局部梯度求和，再按全局范数裁剪。

`sft` 使用教师采样的标签。其余四种方法由学生生成轨迹，冻结的因果教师计算监督信号。`visopd` 在教师侧复用前缀 KV，每条分支只能读取原始前缀和自身已采样的 token。教师构造目标时关闭梯度，学生以监督位置数为分母计算交叉熵。

更新完成后，训练进程将权重写入带写保护的共享内存。推理引擎先排空请求并清理缓存，再核对共享内存、张量布局和版本号。全部 worker 确认后，控制器才提交新版本。训练段内的下一轮直接使用常驻权重。

## 块扩散生成

`OPDScheduler` 使用 vLLM 的请求队列和 KVCacheManager 分配页面。预填充按块处理提示词，响应从提示词末尾重新对齐，每块最多 4 个 token。`OPDNPUModelRunner` 在每一步根据掩码位置的分数选择揭示位置，最多执行 4 步。静态与动态策略的差异见[评测协议](EVALUATION.md)。

相邻响应块使用独立的查询范围。引擎可将上一块最终状态的 KV 写入与下一块首次去噪合并执行，上一块看不到下一块。生成记录保留原始块和首次揭示步，面向评测的 token 序列在首个 EOS 处结束。模型权重、激活和 KV 缓存均按未量化 BF16 校验。

## 评测与恢复

控制器调用 `scripts/harness_service.py` 准备题目和评分。固定的 lm-eval-harness 版本需包含 `scripts/dopd_eval.py`，提交标识见 `src/opd/evaluation/harness.py`。d-OPD 的答案验证由主机启动独立 CPU 容器，验证器来自 `MindSpeed-LLM-AR-Diffusion/mindspeed_llm/experimental/dopd/opdlm_verifier.py`。`src/opd/verification.py` 指定所需提交和文件摘要。验证器在读取请求前核对父任务和执行授权。

控制器每 10 轮保存完整训练状态，每 50 轮发布可独立加载的模型，第 483 轮保留永久完整检查点及其推理模型。恢复时核对检查点、数据进度和运行身份。未完成的评测先从已保存的逐题结果恢复，完整结果发布后才进入下一训练段。
