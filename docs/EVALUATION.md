# 扩散语言模型统一评测技术规范（v2）

## 1. 目标与对齐基准

`opdlm-top16`、`dopd-top16`、`sft`、`eopdlm` 和 `visopd` 使用相同的提示词、生成预算和评分器。冻结的自回归教师 `Qwen3-1.7B` 提供对照结果。

协议参考 d-OPD（arXiv:2609.35362v1 附录 C.4）、OPDLM（arXiv:2606.06712 附录 B.2）及其公开实现 `divelab/OPDLM@3bb8bf60a882131aedccf43575f896be95eda0f0`。论文未规定的细节遵循对应数据集的标准。
数据清单、模型权重、提示词、解码参数和评分器版本共同标识每次评测。

---

## 2. 评测范围与调度策略

| 评测阶段 | 目标检查点 | 评测任务 | 解码模式 | 汇总口径 |
| :--- | :--- | :--- | :--- | :--- |
| **主评测** | 五种方法的第 483 轮检查点 | 全部 6 项（28,121 题） | `static_greedy` 和 `dynamic_greedy` | 各任务准确率与六项等权平均 |
| **周期评测** | 第 50、100、…、450 轮检查点 | `gsm8k`（1,319 题） | `dynamic_greedy` | 训练曲线 |
| **自回归基线** | 冻结教师 `Qwen3-1.7B` | 全部 6 项（28,121 题） | `ar_greedy` | 准确率和生成效率 |

---

## 3. 评测数据

全部任务采用 **0-shot**、全量测试集、每题生成 1 条（`generations_per_doc = 1`）。

| 任务名 | 题数 | 题型 | 允许选项字母 | 输入路径 |
| :--- | ---: | :--- | :--- | :--- |
| `mmlu` | 14,042 | 选择题 | `ABCD` | `assets/data/mmlu/manifest.json` |
| `mmlu_pro` | 12,032 | 选择题 | `ABCDEFGHIJ` | `assets/data/mmlu_pro/manifest.json` |
| `gpqa_diamond` | 198 | 选择题 | `ABCD` | `assets/data/gpqa_diamond/manifest.json`，`choice_seed=0` |
| `gsm8k` | 1,319 | 数学题 | — | `assets/data/gsm8k/test.raw.jsonl` |
| `math500` | 500 | 数学题 | — | `assets/data/math500/manifest.json` |
| `aime25` | 30 | 数学题 | — | `assets/data/aime25/manifest.json` |

生成前逐题检查 `len(prompt_ids) + 4096 <= 8192`，超限时报告错误，保留完整的生成预算。

## 4. 提示词与模板规范

### 4.1 Chat Template
- 统一使用 `Qwen3-1.7B` 官方 tokenizer 的 `apply_chat_template`：
  - 消息结构：单轮 `[{"role": "user", "content": <body_text>}]`
  - 参数：`add_generation_prompt=True`，`tokenize=False`（随后编码为 `prompt_ids`），`enable_thinking=False`（注入空 `<think></think>` 块，非思考模式）
  - `num_fewshot = 0`

### 4.2 数学题提示词（`gsm8k` / `math500` / `aime25`）
与 OPDLM 附录 B.2、公开 `eval_utils.py`（第 311/318/332 行）及现有框架一致：
```text
{question}
Please reason step by step, and put your final answer within \boxed{}.
```

### 4.3 选择题提示词（`mmlu` / `mmlu_pro` / `gpqa_diamond`）
严格对齐 OPDLM 附录 B.2、d-OPD 附录 C.4 及公开 `eval_utils.py`（第 422/461/493 行）+ `reformat_choices`（将 `(A)` 转为 `A.`）：
- **公共后缀**（逐字一致，引号为提示示例写法，非强制 JSON 解析）：
  ```text
  Please show your choice in the answer field with only the choice letter, e.g., "answer": "C".
  ```
- **各任务完整 `user` 文本模板**：
  - `mmlu` / `mmlu_pro`：
    ```text
    {question}
    A. {choice_0}
    B. {choice_1}
    ...
    Please show your choice in the answer field with only the choice letter, e.g., "answer": "C".
    ```
  - `gpqa_diamond`：
    ```text
    Question: {question}

    Choices:
    A. {choice_0}
    B. {choice_1}
    C. {choice_2}
    D. {choice_3}
    Please show your choice in the answer field with only the choice letter, e.g., "answer": "C".
    ```

---

## 5. 生成预算、停止条件与解码模式

### 5.1 公共生成参数（扩散与 AR 共享）
- `max_new_tokens = 4096`（不含 prompt，全 6 项统一，对齐 d-OPD 附录 C.4）
- `max_model_len = 8192`（硬校验：`len(prompt_ids) + max_new_tokens <= max_model_len`）
- 停止条件：仅自然 EOS（`<|im_end|>`，token ID `151645`）或达到 `max_new_tokens`；`ignore_eos = False`，`stop = []`（禁止见 `boxed` 或 `answer` 提前截停）
- 精度约束：权重、计算、KV Cache 均为 `bfloat16`，禁止量化
- 确定性采样参数：`do_sample = False`，`temperature = 0.0`（greedy argmax；与 d-OPD 论文 `top_k = 1` 确定性选 token 等价），`top_p = 1.0`，`n = 1`

### 5.2 三种评测解码模式
扩散模式公共超参：`block_size = 4`，`denoising_steps_per_block = 4`，`mask_token_id = 151669`，`eos_token_id = 151645`。每步屏蔽 `mask_token_id`（logit 置 `-inf`），`confidence` 为 softmax 后被选 token 的概率。

在当前 block 的第 $s \in \{1, 2, 3, 4\}$ 步，设剩余 MASK 数为 $r$，保底揭示数 $m = \lceil r / (5 - s) \rceil$：

| `decoding_mode` | 适用模型 | `remasking_strategy` | `dynamic_threshold` | 每步提交/解码规则 |
| :--- | :--- | :--- | :--- | :--- |
| **`static_greedy`** | 扩散模型 | `"low_confidence_static"` | `null`（不生效） | 仅提交置信度最高的 $m$ 个 MASK 位置（`block_size=4, steps=4` 下恒为每步 1 个位置，满 4 步） |
| **`dynamic_greedy`** | 扩散模型 | `"low_confidence_dynamic"` | `0.9` | 提交全部满足 `confidence > 0.9` 的 MASK 位置；若数量 $< m$，则补足取置信度最高的 $m$ 个位置；block 内无 MASK 即跳过剩余步 |
| **`ar_greedy`** | AR 基线 | `null` | `null` | 标准自回归 greedy 解码（`temperature=0.0, top_p=1.0, top_k=-1`） |

> 注：`remasking_strategy` 及其取值 `"low_confidence_static"` / `"low_confidence_dynamic"` 沿用 OPDLM（`configs/rl_bd3lm.yaml`、`pure_inference/eval.py`）与 d-OPD（附录 C.4）官方原名，表示“提交高置信位置、对其余低置信位置重新掩码”的扩散调度策略。

**框架代码改动点**：
- `src/opd/backends/vllm_ascend/sampling.py` 中的 `reveal` 和 `reveal_batch` 默认使用动态策略，阈值为 0.9。静态策略仅按 `topk(minimum)` 选取位置。
- `workers.py` 将解码策略传入 `engine.py` 和 `runner.py`。评测记录保留 `actual_request` 及对应的 `identity`。

---

## 6. 答案提取与判分规范（严格对齐公开实现）

经核查 `divelab/OPDLM@3bb8bf60` 完整执行链路（`pure_inference/eval.py` → `sample/bd3lm_rl_rollout.py:1346` → `reward/domain_reward.py` → `reward/rl_reward.py:142,257,281`）：
- 六项任务均无自定义 `extract`/`check` 覆盖，统一由 `domain` 分发：`mmlu` / `mmlu_pro` / `gpqa_diamond` 走 `mc` 域，`gsm8k` / `math500` / `aime25` 走 `math` 域（默认 `scorer="math_verify"`）。
- 官方主表准确率 `acc` 严格由 `check_answer(extract_answer(output_text))` 计算，**不施加**近上限长度惩罚（`rl_reward.py:184-188` 的长度惩罚仅改写 RL 训练 `rewards`，不影响 `results-*.txt` 汇报的 `correctness_list` 与 `acc`）。
- 评分前解码：对 `token_ids`（截断至首个 EOS）去除特殊 token 解码得到 `output_text`。

### 6.1 选择题（严格对齐 `reward/domain_reward.py:296-385` `extract_mc` & `check_mc`）
合法字母集合 `letters`：`mmlu`、`gpqa_diamond` 为 `"ABCD"`；`mmlu_pro` 为 `"ABCDEFGHIJ"`。

令 `letters = letters.upper()`，`L = f"[{letters}{letters.lower()}]"`，对 `text = (output_text or "").strip()` 按以下 4 级顺序依次尝试，`re.findall` 命中非空即取**最后一项**并 `.upper()` 返回：

```python
# 1. boxed
re.findall(rf"\\boxed\{{\s*(?:\\text(?:bf|rm|sf|tt|it)?\s*\{{)?\s*({L})", text)

# 2. answer_kv（兼容 "answer": "C" / Answer: C / **Answer:** 'C'）
re.findall(rf"(?i)\banswer\b[\s\*\"'\)\]]*[:=][\s\*\"'\$\(]*({L})", text)

# 3. answer_is（兼容 answer is C / the correct answer is option C）
re.findall(
    rf"(?i)\banswer\b[\s\*\"']*\bis\b[\s\*\"'\$\(\:\.]*"
    rf"(?:option|choice|letter)?[\s\*\"'\$\(\:\.]*({L})\b",
    text,
)

# 4. bare_letter（末尾独立大写字母回退）
re.findall(rf"\b([{letters}])\b", text)
```

- 全部未命中：`extracted_answer = "[invalid]"`，`valid_final_answer = False`，`correct = False`。
- 判分（严格对齐 `check_mc`）：`str(extracted_answer).strip().strip("()").upper() == str(gold).strip().strip("()").upper()`。
- 诊断字段（不改变主得分）：记录 `extraction_branch ∈ {"boxed", "answer_kv", "answer_is", "bare_letter", "invalid"}`。

### 6.2 数学题（严格对齐 `reward/domain_reward.py:29-65` `extract_math` & `check_math`）
依赖：`math_verify`（`parse as mv_parse, verify as mv_verify, LatexExtractionConfig, ExprExtractionConfig`）。

- **提取（`extract_math`）**：
  ```python
  result = mv_parse(
      output_text,
      extraction_config=[ExprExtractionConfig(), LatexExtractionConfig()],
  )
  # 非空时：len(result) > 1 取 str(result[1])，否则取 str(result[0])
  # 异常或空结果：返回 "Can not extract the answer!"
  ```
  - `valid_final_answer = (extracted_answer != "Can not extract the answer!")`。
- **校验（`check_math`）**：
  ```python
  gold_parsed = mv_parse("\\boxed{" + str(gold) + "}", extraction_config=[LatexExtractionConfig()])
  pred_parsed = mv_parse("\\boxed{" + str(extracted_answer) + "}", extraction_config=[LatexExtractionConfig()])
  correct = bool(mv_verify(gold_parsed, pred_parsed))  # 异常时返回 False
  ```
- 诊断字段（不改变主得分）：`extraction_branch = "math_verify"`（成功）或 `"invalid"`（失败）；可选保留 `last_box` 供离线交叉核对。

---

## 7. 性能指标采集与存储规范（扩散 + AR 统一强制保留）

`vllm_ascend/worker.py` 的 `opd_forward_snapshot` 记录每批生成前后的计数。评测器将差值写入逐题记录，并在 `summary.json` 中汇总。

### 7.1 单题级产物（`doc-{doc_id:05d}.json`）必存性能字段

| 字段名 | 类型 | 扩散模式（`static_greedy` / `dynamic_greedy`） | AR 模式（`ar_greedy`） |
| :--- | :--- | :--- | :--- |
| `prompt_tokens` | `int` | `len(prompt_ids)` | `len(prompt_ids)` |
| `generated_tokens` | `int` | `len(token_ids)`（含首个 EOS 截断后长度） | `len(token_ids)` |
| `raw_generated_tokens` | `int` | `len(raw_token_ids)`（实际生成的完整 block token 数） | 与 `generated_tokens` 相同 |
| `denoise_steps_total` | `int \| null` | 各 4-token block 实际去噪步数总和：`sum(max(block) for block in blocks)`（由 `first_reveal` 计算） | `null`（不适用） |
| `tokens_per_step` | `float \| null` | `raw_generated_tokens / denoise_steps_total`（静态恒为 `1.0`，动态 $\in [1.0, 4.0]$） | `null`（不适用） |
| `forward_calls` | `dict` | 来源于 `opd_forward_snapshot` 增量：`prefill`、`denoise`、`commit`、`total`（均为 `model_forward_calls`），并保留 `input_token_positions` | 来源于 `opd_forward_snapshot` 增量：`prefill`、`decode`、`mixed`、`other`、`total`（均为 `model_forward_calls`），并保留 `input_token_positions` |
| `elapsed_seconds` | `float` | 该请求端到端墙钟耗时（秒） | 该请求端到端墙钟耗时（秒） |
| `allocated_prefill_seconds` | `float \| null` | 引擎内分摊 prefill 耗时（秒） | 若引擎未单拆可记 `null`（由 `elapsed_seconds` 覆盖） |
| `allocated_generation_seconds` | `float \| null` | 引擎内分摊去噪生成耗时（秒） | 若引擎未单拆可记 `null`（由 `elapsed_seconds` 覆盖） |
| `extraction_branch` | `str` | 命中提取分支名 | 命中提取分支名 |

> 注：当多请求在单卡并发（batch > 1）时，`forward_calls` 记录真实模型前向增量，`denoise_steps_total` 记录请求级逻辑去噪步数（NFE）；单请求串行评测时 `forward_calls["denoise"] == denoise_steps_total`。

### 7.2 任务汇总级产物（`summary.json`）必存字段

| 分组 | 字段名 | 扩散模式 | AR 模式 |
| :--- | :--- | :--- | :--- |
| **协议标识** | `decoding_mode`, `remasking_strategy`, `dynamic_threshold`, `max_new_tokens`, `prompt_version`, `scorer_version` | 完整填充 | `remasking_strategy=null`, `dynamic_threshold=null` |
| **精度指标** | `doc_count`, `correct`, `accuracy`, `valid_answers`, `valid_rate`, `stop_counts`（`eos`/`length`） | 必填 | 必填 |
| **长度统计** | `total_prompt_tokens`, `total_generated_tokens`, `avg_generated_tokens`, `total_raw_generated_tokens` | 必填 | 必填 |
| **扩散步效** | `total_denoise_steps`, `avg_denoise_steps`, `avg_tokens_per_step_micro`（总 raw tokens / 总去噪步数）, `avg_tokens_per_step_macro` | 必填 | `null`（不适用） |
| **前向次数（NFE）** | `total_forward_calls`（按阶段拆分 + `total`）, `avg_forward_calls_per_doc`, `total_input_token_positions` | 必填（`prefill`/`denoise`/`commit`/`total`） | 必填（`prefill`/`decode`/`mixed`/`total`） |
| **时间与吞吐** | `generation_seconds`（任务总墙钟）, `allocated_npu_seconds`, `card_hours`, `system_tokens_per_second`（`total_generated_tokens / generation_seconds`）, `per_npu_tokens_per_second`（`total_generated_tokens / allocated_npu_seconds`）, `latency_seconds`（`mean`/`p50`/`p95`） | 必填 | 必填 |

### 7.3 最终对照表（`final_summary.json` 自动聚合）
对每个方法的第 483 轮检查点与 AR 基线自动计算并汇总：
- **单任务对照**：`acc_static`、`acc_dynamic`、`acc_ar`、`delta_acc_dyn_vs_stat = acc_dynamic - acc_static`、`tokens_per_step_dynamic`、`nfe_ratio_stat_over_dyn`、`wall_speedup_dyn_vs_stat`、`tps_speedup_dyn_vs_stat`、`tps_ratio_dyn_vs_ar`。
- **六项总表**：6 项等权宏平均准确率（Static / Dynamic / AR）、总 NFE 对比、平均 `tokens_per_step`、总 `card_hours` 与等效单卡吞吐对比。

---

## 8. 结果复用与复核

每个任务的结果目录为 `eval/<task>-<mode>-<checkpoint_id 前 12 位>-opdlm_v2/`。题目清单和逐题输出按 `doc_id` 对齐。评测器先核对权重、数据、分词器、解码策略和提示词，再决定是否复用已有答案。仅评分器变化时可以直接重评。

`tests/test_evaluation_v2.py` 提供两项可选检查。设置 `OPD_TEST_FROZEN_ASSETS=1` 可校验全部提示词的上下文长度和六项模板。设置 `OPD_OFFICIAL_REWARD` 指向 OPDLM 的 `reward/domain_reward.py` 可对照答案提取器。
