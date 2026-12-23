# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Assemble AA-LCR prompts from local documents and save references separately."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from unicodedata import normalize

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import data_utils as common  # noqa: E402

AA_PROMPT = """BEGIN INPUT DOCUMENTS

{documents}

END INPUT DOCUMENTS

Answer the following question using the input documents provided above.

START QUESTION

{question}

END QUESTION
"""


def _component(value):
    name = common.text(value, "document path component")
    if name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError("expected a single document path component")
    return name


def _document(root, folder, name):
    path = folder / _component(name)
    if not path.is_file():
        # The upstream ZIP has unflagged UTF-8 names (ZIP readers may use CP437)
        # and decomposed accents. Never guess between multiple matching files.
        variants = {normalize(form, name) for form in ("NFC", "NFD")}
        variants |= {s.encode().decode("cp437") for s in variants}
        matches = [folder / s for s in variants if (folder / s).is_file()]
        if len(matches) != 1:
            raise ValueError(f"missing or ambiguous document: {path}")
        path = matches[0]
    path = path.resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("document escapes --documents")
    return common.text(path.read_text(encoding="utf-8"), name)


def _aa_lcr(row, root):
    if "turns" in row:
        question, answer = common.question_fields(row, "aa_lcr")
        uid = common.sample_id(row.get("source_id", row["question_id"]))
    else:
        uid = common.sample_id(row["question_id"])
        question = common.text(row["question"], "question")
        answer = row["answer"]
    if isinstance(answer, list):
        answer = ";".join(common.text(part, "answer criterion") for part in answer)
    gold = {"id": uid, "question": question, "answer": common.text(answer, "answer")}

    folder = root / _component(row["document_category"]) / _component(row["document_set_id"])
    names = row["data_source_filenames"]
    if isinstance(names, str):
        names = names.split(";")
    if not isinstance(names, list) or not names:
        raise ValueError("missing data_source_filenames")
    docs = []
    for i, name in enumerate(names, 1):
        text = _document(root, folder, name)
        docs.append(f"BEGIN DOCUMENT {i}:\n{text}\nEND DOCUMENT {i}")
    prompt = AA_PROMPT.format(documents="\n\n".join(docs), question=question)
    item = {"id": uid, "prompt": prompt, "benchmark": "aa_lcr", "generation_only": True}
    return item, gold


def prepare_aa_lcr(args: argparse.Namespace) -> Path:
    root = args.documents.resolve(strict=True)
    if not root.is_dir() or args.output.exists():
        raise ValueError("aa-lcr needs a document directory and a new output directory")
    with common.staged_output(args.output) as pack:
        pack.mkdir(mode=0o700)
        with (
            (pack / "prompts.jsonl").open("w", encoding="utf-8") as prompts,
            (pack / "gold.jsonl").open("w", encoding="utf-8") as gold,
        ):
            count = common.write_rows(args, lambda row: _aa_lcr(row, root), prompts, gold)
    print(f"{args.output}: {count} AA-LCR prompts (generation only; external judge)")
    return args.output


def add_arguments(parser):
    parser.add_argument("--input", type=Path, required=True, nargs="+", help="local exports")
    parser.add_argument("--limit", type=common.positive_int, help="first N selected records")
    parser.add_argument("--documents", type=Path, required=True, help="parent of category folders")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.set_defaults(handler=prepare_aa_lcr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    return common.run_preparation(parser, argv)


if __name__ == "__main__":
    main()
