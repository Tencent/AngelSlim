#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for the shared AutoQuant sensitivity report."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.autoquant.judger.gen_sensitivity import main, sensitivity  # noqa: E402

__all__ = ["main", "sensitivity"]

if __name__ == "__main__":
    main()
