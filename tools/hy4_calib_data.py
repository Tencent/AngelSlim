#!/usr/bin/env python3
# Copyright 2025 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for existing HY4 calibration commands and imports."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.autoquant.quant.prepare import (  # noqa: E402
    chunks,
    inputs,
    jsonl,
    load_tokenizer,
    main,
    pack,
    prepare,
    render,
    safe_piece,
    sample,
    save_image,
    write_jsonl,
)

__all__ = [
    "chunks",
    "inputs",
    "jsonl",
    "load_tokenizer",
    "main",
    "pack",
    "prepare",
    "render",
    "safe_piece",
    "sample",
    "save_image",
    "write_jsonl",
]

if __name__ == "__main__":
    main()
