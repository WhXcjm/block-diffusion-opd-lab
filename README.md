# OPD

OPD 在 Qwen3-1.7B 上训练块扩散语言模型。学生按四个 token 一块生成，教师用因果注意力提供监督。五种方法共用样本顺序、更新预算、检查点策略和评测协议。

| 方法 | 监督信号 |
|---|---|
| `opdlm-top16` | 用教师概率最高的 16 个词计算前向 KL 项，保留它们在完整词表中的概率质量 |
| `dopd-top16` | 验证学生答案后，按块内后续证据修正候选词概率 |
| `sft` | 对冻结教师采样的标签计算交叉熵 |
| `eopdlm` | 前向 KL 加上由前缀完整度和教师熵控制的反向项 |
| `visopd` | 根据块内已揭示位置估计条件边际分布，对完整学生词表计算交叉熵 |

## 本地检查

在仓库根目录使用 Python 3.10 或以上版本。配置检查和队列规划只需要 PyYAML。测试会按可用的 PyTorch、Transformers、操作系统和数据环境运行相应的用例。

```bash
python -m pip install 'PyYAML>=6,<7'
export PYTHONPATH=src
python -m opd validate-config --config configs/experiment.example.yaml
python -m opd queue-plan --config configs/experiment.example.yaml
python -m unittest discover -s tests -v
```

默认队列共 56 项。冻结的自回归教师先评测 GSM8K。每种方法从第 50 轮到第 450 轮每隔 50 轮评测一次 GSM8K，第 483 轮对六项任务分别执行静态和动态贪心解码。其余五项教师基线排在训练任务之后。

## 配置运行环境

将仓库放在 `$OPD_PROJECT_ROOT/code/opd`。训练主机需要 Linux、Docker、Ascend 驱动和 16 个可独占的 NPU。根目录下的 `assets/` 保存模型和数据，`code/` 保存依赖仓库和冻结版本，`env/` 保存版本锁和评测环境，`runs/` 保存队列及实验结果。

```bash
cp .env.example .env.local
cp configs/experiment.example.yaml configs/experiment.yaml
```

在 `.env.local` 中填写下列设置。脚本优先读取进程环境变量，其次读取本地文件。配置加载器会展开 YAML 字符串中的 `${OPD_PROJECT_ROOT}`。若没有本地实验配置，加载器使用同目录下的 `experiment.example.yaml`。

| 设置 | 用途与默认值 |
|---|---|
| `OPD_PROJECT_ROOT` | 主机上的绝对路径，默认为 `/srv/opd` |
| `OPD_DOCKER_IMAGE` | 冻结时使用的本机镜像 ID 或标签，需自行配置 |
| `OPD_CONTAINER_USER` | 应用容器中的用户名，默认沿用当前用户。Docker 以宿主进程的 UID 和 GID 启动 |
| `OPD_NPU_DEVICES` | 逗号分隔的 16 个不同设备编号，默认从 0 到 15 |
| `OPD_PIP_INDEX_URL` | 安装评测依赖的 Python 包索引，默认为 `https://pypi.org/simple` |

`configs/methods/visopd.yaml` 的 `arm` 默认取 `visible`。它在块内存在右侧可见证据时使用四条采样路径。`suffix` 只对未揭示位置形成连续后缀的块分支，`dense` 直接使用原轨迹上的教师分布。三种配置都保留 `right_paths: 4`。更改方法或配置后重新冻结版本并使用新的实验身份。

## 准备模型、数据和依赖

- 将教师与学生初始权重分别放在 `assets/models/Qwen3-1.7B` 和 `assets/models/Qwen3-1.7B-a2d-init`。容器只读挂载项目自己的 `assets/`。
- 在 `assets/data/opdlm/` 提供含 `source_id` 和 `prompt_ids` 的 `prompts.jsonl` 及匹配的原始 `source.json`。每轮使用 128 个样本，有效批量为 8。全部 483 轮共更新 7,728 次，按原顺序读取 61,740 条提示词后从头复用 84 条。
- 按 `configs/tasks/` 中的版本与文件名准备评测数据。GPQA 需要自行取得访问权限。GSM8K 直接读取 `assets/data/gsm8k/test.raw.jsonl` 及配套清单，其余五项由 `prepare_benchmarks.py` 规范化。
- 按[后端说明](docs/BACKENDS.md)准备镜像、依赖源码、`env/versions.lock.json` 和 `env/harness/`。评测环境准备脚本在与训练镜像匹配的 Python 环境中运行。以下命令使用已导出的 `OPD_PROJECT_ROOT`，以便 shell 也能解析路径。

```bash
export PYTHONPATH=src
python scripts/prepare_harness_env.py
python scripts/prepare_benchmarks.py --config configs/experiment.yaml \
  --data-root "$OPD_PROJECT_ROOT/assets/data" --tasks mmlu mmlu_pro gpqa_diamond math500 aime25
python scripts/freeze_training_data.py --config configs/experiment.yaml
```

## 运行与查看结果

`freeze` 从干净的 Git 工作树创建不可变版本，在容器内复核配置指纹并打印版本目录。将该目录设为 `RELEASE`，再提交训练或评测任务。

```bash
python scripts/run_experiment.py freeze
python scripts/run_experiment.py train --release "$RELEASE" --run-id example-run
python scripts/collect_status.py --project-root "$OPD_PROJECT_ROOT" --run-id example-run
python scripts/export_metrics.py "$OPD_PROJECT_ROOT/runs/example-run/visopd/metrics.jsonl" \
  --output "$OPD_PROJECT_ROOT/runs/example-run/visopd/analysis"
```

恢复训练时沿用原来的版本、运行 ID 和参数，并加上 `--resume`。独立评测使用 `eval-only --selection original-ar` 或指定已发布的检查点路径。`rescore --source` 可重用已保存的逐题输出。各命令的参数见 `python scripts/run_experiment.py --help`。

[后端说明](docs/BACKENDS.md)介绍模型执行和权重同步。[评测协议](docs/EVALUATION.md)定义提示词、解码和计分方式。[指标说明](docs/METRICS.md)列出指标口径和导出格式。
