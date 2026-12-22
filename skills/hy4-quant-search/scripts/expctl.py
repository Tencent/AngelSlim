#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Backward-compatible entry point for existing HY4 runs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.autoquant.expctl import main  # noqa: E402

if __name__ == "__main__":
    main()
