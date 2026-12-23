# OpenAI MRCR

## Files

- [question.jsonl](question.jsonl): three complete conversations, one each for 2, 4 and 8 needles.
- [prepare_mrcr.py](prepare_mrcr.py): render the conversations and record token counts and length bins.

These [samples](../NOTICE.md#mit-licensed-data) do not cover the full context range.
For a full evaluation, use the original [MRCR](https://huggingface.co/datasets/openai/mrcr)
Parquet shards from the same revision. Reading Parquet requires PyArrow.

## Prepare the data

Run from the repository root with a local tokenizer. The template must preserve every turn,
including consecutive user messages.

```bash
MODEL="$PWD/local-data/bf16"
HOLD="$PWD/runs/demo/inputs"
python3 dataset/mrcr/prepare_mrcr.py --input dataset/mrcr/question.jsonl --output "$HOLD/mrcr.jsonl" \
  --hf "$MODEL" --max-model-len 32768 --max-gen-toks 4096 --no-thinking
```

`--input` accepts multiple files. Select a subset with, for example, `--needles 2 --length-bin 32k`.
`--limit` applies after filtering. The script rejects inputs that would truncate the
prompt or answer. Use the same tokenizer and length limits for [scoring](../../evaluation/README.md#local-scoring).
The prompt already includes the chat template.

## Length bins

The first bin, `8k`, covers 4,096 through 8,192 tokens. Each following bin excludes the
previous upper limit and doubles it, up to `1m`. Shorter and longer samples use `lt4k` and `gt1m`.

- `hf_chat` (default): count the rendered prompt and answer with the model tokenizer.
- `o200k_base`: pass `--o200k-base /path/to/o200k_base.tiktoken` with `tiktoken` installed.
  Count message contents and the answer without chat wrappers.

Report the tokenizer convention, needle count, bin and sample count together.
