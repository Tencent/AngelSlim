# MathArena Apex 2025

The [12 official problems](https://huggingface.co/datasets/MathArena/apex_2025/tree/ac8a641db12cc87be39e61ea89f2e04c80c5f2e7)
are licensed by MathArena under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
They are not part of the Apache-licensed code. Keep the questions and derived evaluation
files local. Do not force-add `question.jsonl` to Git.

For authorized non-commercial evaluation, run **one** of the following from the
repository root. The first command reads the original local file. The second opts
into downloading the same revision using the optional `datasets` package.

```bash
python3 dataset/apex_2025/prepare_apex.py --as-questions \
  --input /path/to/data/train-00000-of-00001.parquet \
  --output dataset/apex_2025/question.jsonl
```

```bash
python3 dataset/apex_2025/prepare_apex.py --as-questions --allow-downloads \
  --output dataset/apex_2025/question.jsonl
```

The export preserves the problem text, reference, source and original problem index.
The upstream split is named `train`, but these are evaluation questions. They must
not be used as calibration examples.

```bash
python3 dataset/apex_2025/prepare_apex.py --input dataset/apex_2025/question.jsonl \
  --output runs/demo/inputs/apex_2025.jsonl
```

Use `grader: math_boxed` for a local arithmetic check. This is not an official
[MathArena](https://matharena.ai/) score.
