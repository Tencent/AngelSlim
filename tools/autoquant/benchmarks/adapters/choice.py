# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline zero-shot, one-token ARC-Challenge and MMLU-Pro comparisons."""

if __package__:
    from . import long_context
else:
    import long_context


LETTERS = "ABCDEFGHIJ"
SUFFIX = "The correct answer is ("
TASKS = {"arc-challenge": "arc_challenge", "mmlu-pro": "mmlu_pro"}


def _question(row, task):
    """Only the question and ordered options go into the chat template."""
    if task == "arc_challenge":
        uid = row["id"]
        choices = row["choices"]
        if not isinstance(choices, dict):
            raise ValueError("expected ARC choices with label and text lists")
        labels, options = choices["label"], choices["text"]
        if (
            not isinstance(options, list)
            or not isinstance(labels, list)
            or not all(isinstance(label, str) and label.strip() for label in labels)
            or len(labels) != len(options)
            or len(set(labels)) != len(labels)
            or row["answerKey"] not in labels
        ):
            raise ValueError("invalid ARC labels or answerKey")
        index = labels.index(row["answerKey"])
        subject = "science"
    else:
        uid = row["question_id"]
        options = row["options"]
        index = row["answer_index"]
        subject = row["category"]
    if (
        not isinstance(options, list)
        or not 3 <= len(options) <= len(LETTERS)
        or not all(isinstance(o, str) and o.strip() for o in options)
        or type(index) is not int
        or not 0 <= index < len(options)
    ):
        raise ValueError("invalid options or answer index")
    if task == "mmlu_pro" and row["answer"] != LETTERS[index]:
        raise ValueError("MMLU-Pro answer disagrees with answer_index")
    question = long_context._text(row["question"], "question")
    choices = "\n".join(f"{LETTERS[i]}. {text}" for i, text in enumerate(options))
    return {
        "id": long_context._id(uid),
        "subject": long_context._text(subject, "category"),
        "benchmark": task,
        "option_count": len(options),
        "answer": LETTERS[index],
        "prompt": f"Choose the correct option.\n{question}\n{choices}",
    }


def validate_letters(tokenizer, count):
    prefix = tokenizer.encode(SUFFIX, add_special_tokens=False)
    for letter in LETTERS[:count]:
        ids = tokenizer.encode(SUFFIX + letter, add_special_tokens=False)
        if ids[:-1] != prefix or tokenizer.decode(ids[-1:]) != letter:
            raise ValueError(f"{letter} is not one token after the answer prefix")


def prepare(args):
    tokenizer = long_context._tokenizer(args.hf)
    options = long_context.chat_options(args.hf, args.no_thinking)
    task = TASKS[args.command]
    checked = 0

    def convert(row):
        nonlocal checked
        item = _question(row, task)
        if item["option_count"] > checked:
            validate_letters(tokenizer, item["option_count"])
            checked = item["option_count"]
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            add_generation_prompt=True,
            tokenize=False,
            **options,
        )
        if item["prompt"] not in prompt:
            raise ValueError("chat template modified or removed the question")
        item["prompt"] = prompt + SUFFIX
        ids = tokenizer.encode(item["prompt"], add_special_tokens=False, truncation=False)
        item.update(prompt_tokens=len(ids), token_hash=long_context.token_hash(ids))
        return (item,)

    with (
        long_context.staged_output(args.output) as tmp,
        tmp.open("w", encoding="utf-8") as stream,
    ):
        count = long_context._write(args, convert, stream)
    print(f"{args.output}: {count} {task} items; use grader: choice_letter, max_gen_toks: 1")
    return args.output
