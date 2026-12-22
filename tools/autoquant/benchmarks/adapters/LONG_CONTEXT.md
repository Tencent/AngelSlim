# Offline long-context holdouts

Use trusted local exports of the revisions below. No Hub IDs, downloads, remote code,
agents or judge calls. Keep source data, converted files and completions out of git.
`--input` takes one or more `.jsonl`, `.parquet` (PyArrow), `.csv` or `.json` files in order.
Prefer JSONL or Parquet for large inputs: the adapter reads rows incrementally, whereas
JSON arrays (also `{"data": [...]}`) are loaded in memory. PyArrow may still decode
large dictionary pages. `--limit N` selects the first N rows after filters. An empty
selection or duplicate ID fails before publication.

```bash
HOLD=/path/to/local/holdouts
MODEL=/path/to/local/checkpoint
PREP=(python3 tools/autoquant/benchmarks/adapters/prepare.py)
```

## AA-LCR: generation only

[ArtificialAnalysis/AA-LCR v1.1](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/blob/9a77ef56b717057ade24ceab4d273712a0b4f19e/README.md)
([test schema](https://datasets-server.huggingface.co/info?dataset=ArtificialAnalysis%2FAA-LCR)):
100 questions. Use the original `AA-LCR_Dataset.csv` without modifying strings. Unpack
`extracted_text/AA-LCR_extracted-text.zip` separately. Point `--documents` at the
directory containing the category folders, not the ZIP or the parent of `lcr`.

```bash
"${PREP[@]}" aa-lcr --input /data/aa/AA-LCR_Dataset.csv --documents /data/aa/lcr \
  --output "$HOLD/aa_lcr"
```

The adapter reads UTF-8 `document_category/document_set_id/<filename>` in
`data_source_filenames` order (semicolon-separated or an ordered list). The archive
has unflagged UTF-8 names; if an exact filename is absent, only a unique NFC/NFD or
ZIP CP437 decoding variant is accepted. `data_source_urls` is never fetched.
The **new** output directory is published by one rename:

- `prompts.jsonl`: `id` = stringified `question_id`, `benchmark: "aa_lcr"`,
  `generation_only: true` and the card's complete `prompt` (documents then question).
  Send this as **one user message**. Check the final templated length plus generation
  allowance at inference; the index's `input_tokens` uses `cl100k_base`, not your model.
- `gold.jsonl`: `id`, `question`, `answer` (parsed lists rejoined with `;`). Keep it
  out of inference. Join by ID to the complete final responses for external grading.

The v1.1 equality checker uses the card's system and user prompts, GPT-5.6 Luna
(medium), and a JSON `CORRECT` / `INCORRECT` verdict. There is no local score.
v1.1 corrected 16 answer keys; don't compare scores with v1.0.0 (`bdae010`).
The question set is Apache-2.0; that license does not cover the original documents.

For an unscaled [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B#processing-long-texts)
the checkpoint limit is 40,960, even if the tokenizer advertises 131,072. The following
example **explicitly** enables the model card's static 4× YaRN for this run only. This
changes the inference protocol; don't use the override for short contexts. For a model
that already supports the required context, omit `--qwen3-yarn`. `--no-thinking` passes
`reasoning_effort="no_think"` to HY V4 VL and `enable_thinking=False` to other templates.
Check that the model implements this setting. Do not combine Qwen3 YaRN with HY V4 VL.
The override sets the effective position limit to 131,072 while keeping the original
window at 32,768 in the YaRN parameters. vLLM 0.35.0 expects the scaled limit explicitly.
Do not bypass the engine's context checks or change the source checkpoint.

```bash
gen=(python3 tools/autoquant/benchmarks/generate.py --model "$MODEL" \
     --prompts "$HOLD/aa_lcr/prompts.jsonl" --max-model-len 131072 --max-gen-toks 4096 \
     --max-num-batched-tokens 8192 --qwen3-yarn --no-thinking)
"${gen[@]}" --preflight
"${gen[@]}" --output "$HOLD/aa_lcr/responses.jsonl"
```

Preflight checks the full rendered input plus output allowance. It does **not** prove
that the GPU's KV cache fits, that the backend loads, or that the generated answer is
complete. Inspect `finish_reason` before any external evaluation.

## OpenAI MRCR

[openai/mrcr](https://huggingface.co/datasets/openai/mrcr/blob/f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d/README.md)
([train schema](https://datasets-server.huggingface.co/info?dataset=openai%2Fmrcr), MIT):
2,400 rows across two shards each for 2, 4 and 8 needles. Use the December 2025
fix for excess needles and incorrect references; keep the revision with your results.

```bash
"${PREP[@]}" mrcr --input /data/mrcr/2needle/*.parquet --output "$HOLD/mrcr.jsonl" \
  --hf "$MODEL" --max-model-len 40960 --max-gen-toks 4096 --needles 2 \
  --length-bin 32k --no-thinking
```

`prompt` is a JSON-encoded chat (a decoded list also works). The local Transformers
template must preserve all turns, including consecutive user messages. Output JSONL
is atomically replaced. It retains `answer`, `n_needles`, `desired_msg_index`,
`total_messages`, `n_chars`, `date_added` and other metadata, adds `benchmark: "mrcr"`
and `prefix` from `random_string_to_prepend`, and defaults `id` to the prefix.
`prompt` is rendered with `add_generation_prompt=True`. **Do not template again**,
add special tokens, truncate, or stop at a newline. Use the same tokenizer and limits.
Each selected row must fit `prompt_tokens + max_gen_toks` within `--max-model-len`,
the checkpoint and tokenizer limits, and `answer_tokens` within `--max-gen-toks`.
The [runner](../README.md#aa-lcr-and-mrcr) verifies `token_hash` against the scoring
tokenizer and lm-eval's tokenizer and rejects any second chat template or text mutation.

`--needles` and `--length-bin` accept multiple values. The recorded `length_bin`
uses `bin_tokens`: `[4096, 8192]` (`8k`), then open-left, closed-right intervals
doubling through `1m` (1,048,576); `lt4k` and `gt1m` mark out-of-range rows.

- With `--o200k-base /data/tokenizers/o200k_base.tiktoken`, the original local
  vocabulary is hash-checked. `length_source`
  is `o200k_base`: sum the card's per-message content token counts and the answer
  count, without HF wrappers. The release has **no bin column**. Recomputed counts
  need not give exactly 100 rows per bin after the fix ([upstream discussion](https://huggingface.co/datasets/openai/mrcr/discussions/6)).
- Without it, `length_source` is `hf_chat`: rendered local prompt plus answer tokens.
  These are model-specific buckets, not OpenAI bins. Never infer tokens from `n_chars`.

`mrcr_score(prediction, answer, prefix)` follows the published Python `grade` function:
zero unless the raw completion starts with the prefix, then remove that prefix once
from both strings and use `SequenceMatcher(None, prediction, answer).ratio()` in that
order, with default `autojunk` and no whitespace trimming. Average the 0–1 scores over
the declared selection; report its needle counts, bins, length source and sample count.
