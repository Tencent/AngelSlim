# 数据集清单 / Dataset inventory

本目录包含示例、少量样本和数据准备脚本，不是完整评测套件。使用前核对原始来源、
许可、版本和 split；不要把题库、私有样本、模型答卷或转换结果提交到仓库。

## 仓库附带的样本与工具

- 文本与对话：[ShareGPT 样本](sharegpt_gpt4/sharegpt_gpt4_256.jsonl)、
  [Qwen 教师输出](sharegpt_gpt4_qwen/sharegpt_gpt4-qwen3_a22B_output.jsonl)、
  [Qwen3-4B rollout 构建说明](qwen3_4b_rollout_10k/README.md)（不含生成的 10K 文件）。
- 问答、摘要与指令：[QA](qa/question.jsonl)、[SUM](sum/question.jsonl)、
  [Alpaca](alpaca/question.jsonl)、[MT-Bench](mt_bench/question.jsonl)。
- 数学和代码：[GSM8K](gsm8k/question.jsonl)、[HumanEval](humaneval/question.jsonl)。
  这些是题目样例，不是内置判分器；AutoQuant 不运行生成代码。
- 多模态格式：[图文](multimodal_fake_data/fake_data.json)、
  [OpenAI 格式图文](multimodal_fake_data/fake_data_openai_formate.json)、
  [Omni](omni_fake_data/fake_data.json)、[文生图](text2image_data/text2image_example_data.jsonl)。
- 语音格式：[音频](audio_fake_data/fake_data.json)、[TTS](tts_fake_data/train.jsonl)、
  [LibriSpeech 片段](librispeech_test/librispeech_eval_10_test.jsonl)。
  音频、视频等文件不能直接当作文本 KL 输入。

## AutoQuant 能用哪些数据

1. **校准**：使用获准的训练语料或 rollout。按领域另存 `text`、`messages` 或
   `input` + `output` JSONL，用 [prepare.py](../tools/autoquant/quant/prepare.py) 渲染，
   再用 [mix_calib_quota.py](../tools/autoquant/quant/mix_calib_quota.py) 按成品行配额交错。
   本目录的原始样本可能需要字段转换。图文校准须有匹配模板和本地图片。
2. **KL**：另取同领域的独立文本或对话轨迹，用
   [build_val_set.py](../tools/autoquant/judger/build_val_set.py) 固定 `(source,id,input_ids)`。
   不要从最终评测的题目、答案或推理轨迹构造 KL。
3. **下游验证**：可使用本地 `prompt` / `answer`、缓存好的 lm-eval 叶子任务或专用适配器。
   例如在 ARC-Easy 的开发样本上比较配方；固定模板的单字母准确率不等于榜单成绩。
4. **最终复核**：提前保留独立数据，选型锁定后使用一次。专用适配器覆盖
   ARC-Challenge、MMLU-Pro、MathArena Apex 2025、Pencil Puzzle Bench、OpenAI MRCR、
   AA-LCR 和 CritPt。后两项仅生成待判答卷。上述公开套件需要另行取得，详见
   [数据来源、子命令及评分边界](../tools/autoquant/benchmarks/README.md#dataset-inventory)。

四份数据按来源、题号和规范化题干排重。多个任务如来自同一数据集，必须明确各自的切分和用途。
只有最终测试 split 的数据集不用于自动调参。

## Copyright of Dataset

The copyright of this dataset belongs to the original creators or platforms of [sharegpt_gpt4](https://huggingface.co/datasets/shibing624/sharegpt_gpt4). It is provided solely for academic research purposes and non-commercial use. If there are any copyright infringements, please contact us for removal.

（数据版权归原数据集[sharegpt_gpt4](https://huggingface.co/datasets/shibing624/sharegpt_gpt4)创作者或平台所有，仅供学术研究使用，非商业用途，如有侵权，请联系我们进行删除。）