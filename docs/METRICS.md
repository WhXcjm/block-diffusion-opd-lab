# 效果与性能记录

控制器为 `opdlm-top16`、`dopd-top16`、`sft`、`eopdlm` 和 `visopd` 分别保存 `metrics.jsonl`。每轮的 `resident_round` 事件记录生成、更新、权重同步、保存与整轮耗时。`initialization` 单列首次加载和恢复时间。

推理端在每个权重版本的首次执行时检查各层输入和输出的 dtype。`modules_observed` 统计已观测模块数。根模块钩子统计完整的模型调用次数及参与请求数。

`scripts/collect_status.py` 读取队列、控制器进度和各方法的最后一条完整事件。采集状态过期表示缺少近期快照，训练状态由控制器日志判断。

worker 返回测量值，verl 控制器补齐方法、轮次、权重、任务和代码身份，并按顺序写入日志。


## 记录身份

| 字段 | 内容 |
|---|---|
| `schema_version` | 当前为 1 |
| `run_id`、`event_id` | 运行与事件的唯一标识；恢复后同一已提交事件沿用原标识 |
| `method`、`round`、`optimizer_step` | 方法、累计外层轮次和累计优化器更新次数；不适用的进度写 null |
| `weight_version` | 实际计算权重版本：发布模型为内容摘要，驻留更新为已确认同步的更新身份 |
| `kind`、`phase`、`task` | 训练、评测、生成或阶段事件，以及具体阶段和题集 |
| `status` | completed、partial、failed、cancelled 或 reused |
| `diagnostic` | 子集评测等非正式事件为 true，正式分析默认排除 |
| `identity` | 相关代码、后端、权重、数据、tokenizer、prompt、解码和 scorer 身份；worker 记录 rank |
| `metrics` | 有单位的有限数值；未测量或不适用写 null，禁止把缺测写成 0 |
| `recorded_at_utc` | controller 写入时间；计时使用单调时钟 |
| `evidence` | 题单和逐题评分文件的运行内相对路径及 SHA256 |

轮次和更新次数分开使用，例如第 50 轮对应累计 800 次更新。图表按累计进度排序，保留 run ID 与权重身份，避免把热启动、共同初始化重训和完整续训接成同一曲线。

## 指标与口径

| 分析目标 | 记录与计算方式 |
|---|---|
| 准确率 | `eval/correct / eval/doc_count`，按方法、运行 ID、任务、轮次和协议分组 |
| 六项终评 | 每个解码模式分别对六项准确率取等权平均 |
| 模型前向 | `forward_attempts`、`model_forward_calls`、`forward_exceptions` |
| 请求前向 | `request_forward_passes`，每次合批调用按参与请求数累计 |
| 去噪步数 | `native_diffusion/denoise` 的请求参与次数 |
| 计算量 | `input_token_positions`、`kv_context_positions` |
| 资源成本 | 卡时等于 NPU 秒数除以 3,600 |
| 训练更新 | 损失、学习率、裁剪前梯度范数、监督位置数和样本位置 |

`model_forward_calls` 统计完整 decoder 的实际调用，单独的输出头 `compute_logits` 不在该计数内。一次含 3 条请求的调用记为 1 次模型前向、3 次请求参与。TP>1 时各 rank 的调用表示分片计算，不能直接相加作为逻辑调用数；当前推理为 TP=1，各 DP worker 持完整模型。

扩散 `token_ids` 在自然 EOS 处截断并包含 EOS，`raw_tokens` 保留该块全部位置。`generation/tokens` 和 token/s 使用前者，`generation/raw_block_tokens` 保存后者。每请求去噪次数使用去噪请求参与计数除以请求数；`model_calls_per_output_token` 单独表示每输出 token 的模型调用次数。

训练事件保留 `forward/logical_model_forward_calls` 和 `forward/all_rank_model_forward_calls`：前者在同一 TP 组只取一次，再对 DP 组求和；后者统计所有 rank 的分片调用。`q_projection_calls_including_recompute` 是每层 q_proj 的实际调用次数，包含反向重算，独立于完整模型前向。TP ranks 的逻辑计数、全局样本集合或损失不一致时拒绝生成完成事件。

各训练分量记录 `_sum`、`_count`、`_token_mean` 和 `_sample_mean`。训练损失按样本平均，零监督样本计入样本分母。按 token 平均时只计入监督位置。EOPDLM 用 `entropy_gate_sum` 记录触发数，`entropy_gate_count` 记录监督位置数。

`visopd` 记录 `visopd_branches`、`visopd_holes`、`visopd_invalid` 和 `visopd_target_mass`，分别统计采样分支数、含右侧可见证据的分支块数、证据总权重为零的块数和目标分布总质量。各项的 `_count` 均取监督位置数。

`teacher/*_all_ranks` 统计教师在全部进程上的物理调用和输入量。`teacher/*_unique_inputs` 在张量并行组内对相同输入去重。d-OPD 的候选分支由不同进程分担，计入全部分支。`visopd` 的各进程按相同种子采样，重复分支只计一次。`timing_s/teacher_scoring_rank_max` 已包含在更新耗时中。

d-OPD 另保存原任务验证器的输出、原始数据与生成身份、正确答案门控、块内 eligible positions、候选集合、参考 token 及分支分数。`future_eligible_positions_sum/count` 的分母是监督位置数；`future_candidate_evaluations_sum` 表示候选及独立 reference 的评分数量，不等于模型前向调用次数。验证器由主调度入口启动独立 CPU 容器，任务回执记录其耗时、UID、未放宽的进程上限及零 NPU 配额；这部分 CPU 耗时不并入教师 NPU 前向次数。

`timing_s/update_rank_max` 是各进程更新耗时的最大值，`resource/update_npu_seconds` 是各进程耗时之和。MindSpeed-MM 另记录前向、反向、优化器和梯度裁剪等阶段的耗时，其中存在包含关系。

整机吞吐使用总有效输出 token 数除以该阶段外层墙钟时长。各 worker 秒数的总和表示并行资源成本，不能作为整机墙钟；各卡 token/s 的简单平均也不是整机吞吐。资源租用和整机独占包括加载、对照及释放开销，分析时选择对应成本口径，避免重复相加。

`allocated_prefill_seconds` 和 `allocated_generation_seconds` 将批次耗时均分给参与请求。`request_latency_seconds` 记录单条请求从开始执行到结束的时间。并行请求的延迟会重叠。

## 完整性与恢复

完整评测事件必须引用题单和逐题评分文件。写入与导出均重算 SHA256，检查 doc_id 唯一且与题单集合完全一致，核对数据、协议、scorer 与权重身份，并从逐题 `correct` 重算正确数。正式题数还需匹配六项固定数量。评分器变化时新建事件与结果，原事件保持不变。

正式评测适配器发布前，将题单、tokenizer、prompt、预算、scorer 与权重绑定到独立冻结的任务清单，核验每题原始生成与评分来源，再从逐题产物复算 `summary.json`。该发布门槛由评测适配器实现；事件内部检查用于防止整理或复制时混入错误结果。

controller 每次写入后 flush/fsync。导出按 `(run_id,event_id)` 去重：内容相同只计一次，内容冲突报错。partial、failed、cancelled 和 reused 保留在完整事件表；正式结果表只收 completed。JSONL 末行因中断缺失时，清单记录忽略位置；中间行损坏报错。读取运行中的文件时，先取得一致快照再导出。

持久控制器将每轮训练事件先写入带 round／attempt 的日志缓冲，检查点和推理权重成功提交该轮后再追加到 `metrics.jsonl`。发布日志中断时重放相同的、已带时间戳的事件，由同一去重规则保证不重复计数。中断造成的不完整末行先保留原始字节，再修复尾部后追加。生成与资源阶段按实际发生记录，attempt 用于区分重放成本；未提交更新的原始回执保留在 logs，但不进入已提交训练曲线。

阶段序号在 `controller.json` 中先持久预留，再创建 worker。进程退出可以留下空号，但新进程不复用旧号；同一 attempt 恢复模型导出时，新的训练阶段与此前生成阶段使用不同事件 ID。阶段相关回执文件也包含该序号，避免覆盖同一次 attempt 中此前进程留下的初始化或恢复记录。


## 导出

```bash
PYTHONPATH=src python scripts/export_metrics.py \
  "$OPD_PROJECT_ROOT/runs/example-run/visopd/metrics.jsonl" \
  --output "$OPD_PROJECT_ROOT/runs/example-run/visopd/analysis"
```

命令可接受多份日志。源文件路径和 SHA256 写入 `export.json`。CSV 使用 UTF-8 BOM，可直接用 Excel 打开。

| 文件 | 用途 |
|---|---|
| `events.csv` | 所有状态及诊断事件的原始指标 |
| `training.csv` | 完成的训练更新；画损失与参数曲线 |
| `evaluation.csv` | 完整评测；画准确率曲线，比较各方法 |
| `performance.csv` | 完成的生成和阶段指标；比较前向次数、速度、资源成本 |
| `export.json` | 源哈希、筛选方式、去重后数量、表行数与中断警告 |

默认后三张表排除诊断事件。复核短测时显式加 `--include-diagnostics`，该选择随清单保存。每个数值字段独立成列，完整身份保存在 `identity_json`。原始日志和逐题产物继续保留，后续图表从中提取。
