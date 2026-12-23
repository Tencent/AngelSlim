#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# After ref and score --bf16: RUN_DIR=runs/demo bash score.sh v1 v2 -- --tp 2 --k 64
set -euo pipefail

: "${RUN_DIR:?set RUN_DIR to the experiment group directory}"
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=${VARIANT_ROOT:-"$RUN_DIR/checkpoints"}
val=${VAL:-"$RUN_DIR/val.jsonl"}
skip_done=${SKIP_DONE:-1}
[[ $skip_done == 0 || $skip_done == 1 ]] || { echo "SKIP_DONE must be 0 or 1" >&2; exit 2; }
variants=()
while (($#)); do
    if [[ $1 == -- ]]; then shift; break; fi
    [[ $1 =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*(@(act|re_w|re_wa))?$ ]] || {
        echo "Invalid variant: $1" >&2; exit 2;
    }
    variants+=("$1")
    shift
done
((${#variants[@]})) || { echo "Usage: bash score.sh VARIANT... [-- OPTIONS...]" >&2; exit 2; }
for arg in "$@"; do
    case "${arg%%=*}" in
        --name|--variant|--model|--bf16|--run-dir)
            echo "The queue owns $arg; use kl_score.py for a single custom run" >&2
            exit 2 ;;
    esac
done

# Run one foreground process at a time on CUDA_VISIBLE_DEVICES. Never dispatch
# to other machines or stop workers that this command does not own.
for item in "${variants[@]}"; do
    v=${item%@*}
    name=$v
    model="$root/$v/out"
    extra=()
    if [[ $skip_done == 1 ]]; then extra+=(--skip-done); fi
    routed=${ROUTED_EXPERT_MXFP8:-off}
    linear=${LINEAR_MXFP8_ACT_QDQ:-0}
    [[ $linear == 0 || $linear == 1 ]] || { echo "Expected 0 or 1 for Linear QDQ" >&2; exit 2; }
    case "$item" in
        *@act) linear=1 ;;
        *@re_w) routed=w ;;
        *@re_wa) routed=wa ;;
    esac
    if [[ $linear == 1 ]]; then
        extra+=(--linear-act-probe)
        name+=_act
    fi
    if [[ $routed != off ]]; then
        extra+=(--routed-expert-mxfp8 "$routed")
        name+="_re_$routed"
    fi
    if [[ -n ${MOE_ABLATE_PROJ:-} ]]; then
        model=${KL_MODEL:?set KL_MODEL to the BF16 reference for projection probes}
        extra+=(--moe-ablate-proj "$MOE_ABLATE_PROJ")
        name+="_${MOE_ABLATE_PROJ//,/_}"
    fi
    case "${NVFP4_EMULATION_SKIP_ACT:-0}:${MXFP8_EMULATION_WEIGHT_ONLY:-0}" in
        1:1) skip=all ;;
        1:0) skip=nvfp4 ;;
        0:1) skip=mxfp8 ;;
        0:0) skip= ;;
        *) echo "Expected 0 or 1 for expert activation switches" >&2; exit 2 ;;
    esac
    if [[ -n $skip ]]; then
        extra+=(--moe-backend "${KL_BACKEND:-emulation}" --moe-weight-only "$skip")
        name+="_${skip}_w"
    elif [[ -n ${KL_BACKEND:-} ]]; then
        extra+=(--moe-backend "$KL_BACKEND")
    fi
    if [[ -n ${OUT:-} ]]; then
        extra+=(--out "$OUT")
    elif [[ $name != "$v" ]]; then
        extra+=(--out "$RUN_DIR/diagnostics/$v")
    fi
    python3 "$here/kl_score.py" score --run-dir "$RUN_DIR" --val "$val" \
        --model "$model" --name "$name" "${extra[@]}" "$@"
done
