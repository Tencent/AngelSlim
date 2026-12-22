#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for the model-neutral AutoQuant journal."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.autoquant.expctl import (  # noqa: E402
    STAGES,
    main,
    model_card,
    record,
    variant_dir,
)

__all__ = ["STAGES", "main", "model_card", "record", "variant_dir"]

if __name__ == "__main__":
    main()
