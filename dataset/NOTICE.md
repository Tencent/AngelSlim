# Dataset sources and terms

The code license does not replace the license of each data source.

## ShareGPT

The copyright of this dataset belongs to the original creators or platforms of [sharegpt_gpt4](https://huggingface.co/datasets/shibing624/sharegpt_gpt4). It is provided solely for academic research purposes and non-commercial use. If there are any copyright infringements, please contact us for removal.

（数据版权归原数据集[sharegpt_gpt4](https://huggingface.co/datasets/shibing624/sharegpt_gpt4)创作者或平台所有，仅供学术研究使用，非商业用途，如有侵权，请联系我们进行删除。）

## Evaluation datasets

In the bundled evaluation files, `question_id` is the zero-based row number.
The JSONL conversion puts the user input in `turns` and any reference answer
in a separate `reference` list. No model predictions are included.

### ARC-Challenge

[ARC-Challenge](arc_challenge/question.jsonl) is adapted from the first 80 rows of
[AI2 ARC, ARC-Challenge validation](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge).
Credit: Allen Institute for AI, Peter Clark et al.,
[Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge](https://arxiv.org/abs/1803.05457).
The source and this adaptation are licensed under
[Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/).
Option order and source IDs are preserved. Options are displayed with consecutive
letters and the reference is mapped by position. This is not the ARC-Easy split.

### MIT-licensed data

- [MMLU-Pro](mmlu_pro/question.jsonl), TIGER-Lab, Yubo Wang et al.,
  [MMLU-Pro](https://arxiv.org/abs/2406.01574).
  All 70 [validation questions](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be/data)
  with the original subject, ID, option order and correct letter. Explanations are omitted.
- [Pencil Puzzle Bench](pencil/question.jsonl), Copyright (c) 2026 Justin Waugh / Approximate Labs.
  All 30 entries in [golden_30.jsonl](https://huggingface.co/datasets/bluecoconut/pencil-puzzle-bench/blob/3ac6add0754f1458bf51aab160ca039667a67b38/golden_30.jsonl).
  `ppbench` 0.1.0 renders the rules and initial board. Puzzle identifiers and URLs
  are retained for replay; neither solution traces nor encoded solutions are included.
- [MRCR](mrcr/question.jsonl), OpenAI,
  [Multi-round co-reference resolution](https://huggingface.co/datasets/openai/mrcr/tree/f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d).
  To keep the examples small, select the shortest complete record by `n_chars` in
  each `<n>needle/<n>needle_1.parquet` shard for `n = 2, 4, 8` (zero-based rows
  58, 92, 74 respectively). The original JSON conversation, answer and prefix
  are preserved. These three examples do not measure the full context range.

The following MIT terms apply to the three datasets above, whose respective
authors and sources are credited above.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### Apache-2.0 question sets

- [AA-LCR](aa_lcr/question.jsonl), Artificial Analysis Team, 2025.
  All 100 questions from [AA-LCR v1.1](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/tree/9a77ef56b717057ade24ceab4d273712a0b4f19e).
  Converted from CSV, preserving the official question ID, answer and ordered document
  filenames. No source documents are included. Their rights remain with the original
  publishers, not covered by the question-set license.
- [CritPt](critpt/question.jsonl), Minhui Zhu et al.,
  [Probing the Critical Point of AI Reasoning](https://arxiv.org/abs/2509.26574).
  All 70 [test challenges](https://huggingface.co/datasets/CritPt-Benchmark/CritPt/tree/37ecba7e9d00eda858d7be1adba19a38ba50e7a6)
  with problem IDs, types, statements and code templates only. No solution code or
  private tests. The publisher designates these as test-only despite the split
  name `train`: do not train on them or publish solutions.

See the [Apache License, Version 2.0](../LICENSE).

### Local-only data

[MathArena Apex 2025](apex_2025/README.md) is **not distributed** here. The local
import is intended only for uses permitted by its CC BY-NC-SA 4.0 license.
