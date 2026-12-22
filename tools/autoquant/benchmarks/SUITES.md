# Choosing non-agent tasks for quantization

Pick tasks for the intended workload **before** searching. This is a sample of released
model cards, not a leaderboard or an estimate of industry-wide frequency. The examples
below are the authors' results in their original units, not AngelSlim measurements.

- [NVIDIA Llama 3.1 8B FP8](https://huggingface.co/nvidia/Llama-3.1-8B-Instruct-FP8):
  MMLU 69.4 → 68.7, GSM8K CoT 84.5 → 83.1, ARC-Challenge and IFEval. The quoted ~1.3×
  throughput is for TensorRT-LLM on eight H100s at batch 1024, not a latency prediction.
- [Red Hat AI Llama 3.3 70B W4A16](https://huggingface.co/RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16):
  MMLU 5-shot 81.60 → 80.62; also ARC-Challenge, GSM8K, HellaSwag, WinoGrande,
  TruthfulQA and HumanEval+. MMLU 0-shot CoT is a separate measurement.
- [Intel Qwen3 8B AutoRound INT4](https://huggingface.co/Intel/Qwen3-8B-int4-AutoRound):
  MMLU / MMLU-Pro, IFEval, GSM8K, ARC, BoolQ, HellaSwag and Chinese tasks. CMMLU
  0.7702 → 0.7588 uses their “best” INT4 column, not the default one.
- [Qwen3 8B AWQ](https://huggingface.co/Qwen/Qwen3-8B-AWQ): LiveBench, GPQA,
  MMLU-Redux and AIME24. With thinking enabled, AIME24 is 76.0 → 71.3.
- [Red Hat AI DeepSeek-R1-Distill-Qwen 32B W4A16](https://huggingface.co/RedHatAI/DeepSeek-R1-Distill-Qwen-32B-quantized.w4a16):
  pass@1 on AIME24 69.75 → 68.83, MATH-500 95.09 → 95.01 and GPQA Diamond 64.05 → 63.79.
- [NVIDIA DeepSeek-R1-0528 NVFP4](https://huggingface.co/nvidia/DeepSeek-R1-0528-NVFP4):
  MMLU-Pro 85 → 84.2, GPQA Diamond, LiveCodeBench, SciCode, MATH-500 and AIME24.
  Their starting point is an external **FP8** reference, not a local BF16 control.
- [AMD Llama 3.3 70B FP8-KV](https://huggingface.co/amd/Llama-3.3-70B-Instruct-FP8-KV):
  WikiText-2 perplexity under pseudo-quantization. Lower is better. An exported
  checkpoint still needs to be reloaded and measured on the target backend.

## A practical shortlist

1. **General text:** ARC-Challenge, MMLU or MMLU-Pro, GSM8K and IFEval. Add
   CMMLU / C-Eval when Chinese quality matters. Report a strict instruction score
   separately from knowledge accuracy. Use an inexpensive, disjoint development
   split for iteration. A one-letter greedy smoke test is not lm-eval's ARC score.
2. **Reasoning:** GPQA Diamond, MATH-500 and a fixed AIME year. Record thinking mode,
   output budget, number of attempts, seeds, pass@k definition and extraction rules.
   Do not choose the best of several attempts and label it pass@1.
3. **Long prompts:** pair MRCR (retrieval and ordering) with AA-LCR (multi-document
   reasoning). Record the tokenizer, context extension, bucket boundaries, prefix
   checks and truncation policy. A mean across a few short buckets says nothing about 1M.
4. **Specialists:** add Apex, Pencil or CritPt after lock where licensing and judging
   permit. For code benchmarks use a separately approved, sandboxed harness;
   AutoQuant does not enable execution of generated code.

These are suggested suites, not a list of bundled datasets. Use the
[offline adapters and task format](README.md) for local tasks. For named lm-eval tasks
verify the actual split, **leaf task**, filter, metric, shot count and data permissions
against the pinned harness version. Keep calibration corpora (e.g. CNN/DailyMail, Pile,
or a compression calibration mix) separate from KL inputs, development and final tests.
Record per-task deltas with a same-runtime baseline. Do not infer a budget from another
model card, average away a failing task, or compare throughput across different protocols.
