# AA-LCR v1.1

## Files

- [question.jsonl](question.jsonl): 100 questions, references and ordered document lists.
- [prepare_aa_lcr.py](prepare_aa_lcr.py): assemble prompts and save references separately.

The [question set](../NOTICE.md#apache-20-question-sets) does not include the source documents.
The license for the questions does not cover the documents.

## Prepare the data

Obtain the [AA-LCR v1.1 documents](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR)
separately. Extract `extracted_text/AA-LCR_extracted-text.zip` and point `--documents` at
the folder containing the category directories. For example, the script expects
`local-data/aa/lcr/<document_category>/<document_set_id>/<filename>` when run as follows
from the repository root:

```bash
DATA="$PWD/local-data"
HOLD="$PWD/runs/demo/inputs"
python3 dataset/aa_lcr/prepare_aa_lcr.py --input dataset/aa_lcr/question.jsonl \
  --documents "$DATA/aa/lcr" --output "$HOLD/aa_lcr"
```

Use a new output directory. The script also accepts the original `AA-LCR_Dataset.csv`.
It reads local UTF-8 documents in `data_source_filenames` order and never fetches URLs.
Missing or ambiguous filenames stop conversion.

## Output

- `prompts.jsonl`: the documents followed by the question, sent as one user message.
- `gold.jsonl`: questions and reference answers for external grading. Keep this file out of inference.

Use [answer generation](../../evaluation/README.md#answer-generation) with `prompts.jsonl`.
Check the rendered length with the target tokenizer, then match responses to references
by `id`. Do not mix references from different AA-LCR releases.
