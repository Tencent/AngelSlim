# Copyright 2025 Tencent Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import csv
import io
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.distributed as dist

__all__ = [
    "DEFAULT_COS_SIM_WARN_THRESHOLD",
    "DEFAULT_REPORT_FILENAME",
    "DEFAULT_SCALE_OUTLIER_THRESHOLD",
    "DEFAULT_SCALE_RATIO_THRESHOLD",
    "DEFAULT_TOP_K_IGNORE",
    "QuantDiagnosticReporter",
    "SCHEMA_VERSION",
    "StreamingErrorAccumulator",
    "capture_ref_weight",
    "compute_scale_stats",
    "effective_scale_dicts",
    "merge_distributed_reports",
    "reconstruct_qdq_weight",
    "record_qdq_weight_error",
]

SCHEMA_VERSION = 1
DEFAULT_REPORT_FILENAME = "quant_error_report.json"
# Matches fp8_analyse_tools.py and PTQ.save() scale clipping threshold.
DEFAULT_SCALE_OUTLIER_THRESHOLD = 1.5
DEFAULT_SCALE_RATIO_THRESHOLD = 1e4
# Matches DeepSeekV3PTQSaveMulti._update_fp8_weights cosine-similarity threshold.
DEFAULT_COS_SIM_WARN_THRESHOLD = 0.95
DEFAULT_TOP_K_IGNORE = 10

_MAX_SQNR_DB = 120.0
_MIN_SQNR_DB = -120.0
_ZERO_SIGNAL_EPS = 1e-12
_CHUNK_ELEMS = 1_048_576


def _finite_or(value: float, fallback: Optional[float] = None) -> Optional[float]:
    val = float(value)
    return val if math.isfinite(val) else fallback


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert non-finite floats to None for strict RFC 8259 JSON."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, int) and not isinstance(obj, bool):
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _to_fp64_chunk(tensor: torch.Tensor) -> torch.Tensor:
    """Safely convert FP8/BF16/FP16/FP32/FP64 tensors to float64 (CPU-safe for MPS)."""
    if tensor.device.type not in ("cpu", "cuda"):
        tensor = tensor.to(
            device="cpu",
            dtype=torch.float64 if tensor.dtype == torch.float64 else torch.float32,
        )
    if tensor.dtype == torch.float64:
        return tensor
    if tensor.dtype == torch.float32:
        return tensor.double()
    return tensor.float().double()


def _atomic_write_text(path: str, content: str) -> None:
    """Atomically write UTF-8 text via temp file -> fsync -> os.replace."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def compute_scale_stats(
    scale: Optional[torch.Tensor],
    outlier_threshold: float = DEFAULT_SCALE_OUTLIER_THRESHOLD,
    ratio_threshold: float = DEFAULT_SCALE_RATIO_THRESHOLD,
) -> Optional[Dict[str, Any]]:
    """Summarize scale dynamic range and flag extreme outliers."""
    if scale is None or not isinstance(scale, torch.Tensor) or scale.is_meta or scale.numel() == 0:
        return None

    with torch.no_grad():
        s = _to_fp64_chunk(scale.detach().reshape(-1))
        finite_mask = torch.isfinite(s)
        non_finite = int((~finite_mask).sum().item())
        valid = s[finite_mask].abs()
        if valid.numel() == 0:
            return {
                "scale_max": None,
                "scale_min": None,
                "scale_ratio": None,
                "scale_outlier": True,
                "non_finite_count": non_finite,
            }

        scale_max = float(valid.amax().item())
        nonzero = valid[valid > 0]
        scale_min = float(nonzero.amin().item()) if nonzero.numel() > 0 else 0.0
        if scale_min > 0.0:
            scale_ratio = _finite_or(scale_max / scale_min, None)
        elif scale_max == 0.0:
            scale_ratio = 1.0
        else:
            scale_ratio = None

        is_outlier = (
            non_finite > 0
            or scale_max > outlier_threshold
            or (scale_ratio is not None and scale_ratio > ratio_threshold)
        )
        return {
            "scale_max": _finite_or(scale_max, None),
            "scale_min": _finite_or(scale_min, None),
            "scale_ratio": scale_ratio,
            "scale_outlier": bool(is_outlier),
            "non_finite_count": non_finite,
        }


class StreamingErrorAccumulator:
    """Float64 streaming error accumulator for reference vs quantized tensors.

    Accumulates sufficient statistics chunk-by-chunk in float64 to avoid
    BF16/FP16 mantissa truncation and FP32 overflow on extreme residuals
    while keeping scratch memory bounded.
    """

    def __init__(self) -> None:
        self.sum_sq_err: float = 0.0
        self.sum_sq_ref: float = 0.0
        self.sum_sq_q: float = 0.0
        self.dot: float = 0.0
        self.max_abs_err: float = 0.0
        self.numel: int = 0
        self.samples: int = 0
        self.non_finite_count: int = 0

    @torch.no_grad()
    def update(self, ref: torch.Tensor, quant: torch.Tensor) -> None:
        """Stream a pair of equal-shaped reference and quantized tensors."""
        if ref.shape != quant.shape:
            raise ValueError(
                f"Cannot accumulate error for mismatched shapes: "
                f"{tuple(ref.shape)} vs {tuple(quant.shape)}"
            )
        if ref.is_meta or quant.is_meta:
            return
        total = ref.numel()
        if total == 0:
            return

        r_flat = ref.detach().reshape(-1)
        q_flat = quant.detach().reshape(-1)
        if r_flat.device.type not in ("cpu", "cuda"):
            r_flat = r_flat.to("cpu")
        if q_flat.device != r_flat.device:
            q_flat = q_flat.to(r_flat.device)

        self.samples += 1
        for start in range(0, total, _CHUNK_ELEMS):
            end = min(start + _CHUNK_ELEMS, total)
            r_chunk = _to_fp64_chunk(r_flat[start:end])
            q_chunk = _to_fp64_chunk(q_flat[start:end])
            finite_mask = torch.isfinite(r_chunk) & torch.isfinite(q_chunk)
            valid_count = int(finite_mask.sum().item())
            chunk_len = end - start
            if valid_count < chunk_len:
                self.non_finite_count += chunk_len - valid_count
                if valid_count == 0:
                    continue
                r_chunk = r_chunk[finite_mask]
                q_chunk = q_chunk[finite_mask]

            diff = r_chunk - q_chunk
            self.sum_sq_err += float(torch.sum(diff * diff).item())
            self.sum_sq_ref += float(torch.sum(r_chunk * r_chunk).item())
            self.sum_sq_q += float(torch.sum(q_chunk * q_chunk).item())
            self.dot += float(torch.sum(r_chunk * q_chunk).item())
            chunk_max = float(diff.abs().amax().item())
            if chunk_max > self.max_abs_err:
                self.max_abs_err = chunk_max
            self.numel += valid_count

    def compute(self) -> Dict[str, Any]:
        """Compute strictly finite error metrics from accumulated statistics."""
        if self.numel == 0:
            if self.non_finite_count > 0:
                return {
                    "numel": 0,
                    "samples": self.samples,
                    "non_finite_count": self.non_finite_count,
                    "mse": None,
                    "rmse": None,
                    "nsr": None,
                    "sqnr_db": _MIN_SQNR_DB,
                    "cosine_sim": 0.0,
                    "max_abs_err": None,
                }
            return {
                "numel": 0,
                "samples": self.samples,
                "non_finite_count": 0,
                "mse": 0.0,
                "rmse": 0.0,
                "nsr": 0.0,
                "sqnr_db": _MAX_SQNR_DB,
                "cosine_sim": 1.0,
                "max_abs_err": 0.0,
            }

        mse = self.sum_sq_err / self.numel
        rmse = math.sqrt(mse) if mse > 0.0 else 0.0

        if self.sum_sq_ref > 0.0:
            nsr = self.sum_sq_err / self.sum_sq_ref
        elif self.sum_sq_err == 0.0:
            nsr = 0.0
        else:
            nsr = self.sum_sq_err / _ZERO_SIGNAL_EPS

        if self.sum_sq_err == 0.0:
            sqnr_db = _MAX_SQNR_DB
        elif self.sum_sq_ref == 0.0:
            sqnr_db = _MIN_SQNR_DB
        else:
            ratio = self.sum_sq_ref / self.sum_sq_err
            raw_db = 10.0 * math.log10(ratio) if ratio > 0.0 else _MIN_SQNR_DB
            sqnr_db = max(_MIN_SQNR_DB, min(_MAX_SQNR_DB, raw_db))

        norm_ref = math.sqrt(self.sum_sq_ref) if self.sum_sq_ref > 0.0 else 0.0
        norm_q = math.sqrt(self.sum_sq_q) if self.sum_sq_q > 0.0 else 0.0
        denom = norm_ref * norm_q
        if denom > 0.0 and math.isfinite(denom):
            cosine_sim = max(-1.0, min(1.0, self.dot / denom))
        elif self.sum_sq_ref == 0.0 and self.sum_sq_q == 0.0:
            cosine_sim = 1.0
        else:
            cosine_sim = 0.0

        return {
            "numel": self.numel,
            "samples": self.samples,
            "non_finite_count": self.non_finite_count,
            "mse": _finite_or(mse, 0.0),
            "rmse": _finite_or(rmse, 0.0),
            "nsr": _finite_or(nsr, 0.0),
            "sqnr_db": _finite_or(sqnr_db, _MIN_SQNR_DB),
            "cosine_sim": _finite_or(cosine_sim, 0.0),
            "max_abs_err": _finite_or(self.max_abs_err, 0.0),
        }


def _merge_opt_max(a: Any, b: Any) -> Any:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


def _merge_opt_min(a: Any, b: Any) -> Any:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def _merge_scale_stats(a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]]) -> Any:
    if a is None:
        return b
    if b is None:
        return a
    return {
        "scale_max": _merge_opt_max(a.get("scale_max"), b.get("scale_max")),
        "scale_min": _merge_opt_min(a.get("scale_min"), b.get("scale_min")),
        "scale_ratio": _merge_opt_max(a.get("scale_ratio"), b.get("scale_ratio")),
        "scale_outlier": bool(a.get("scale_outlier") or b.get("scale_outlier")),
        "non_finite_count": int(
            _merge_opt_max(a.get("non_finite_count", 0), b.get("non_finite_count", 0))
        ),
    }


def _merge_metric_records(existing: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    """Conservatively merge colliding module/layer records across ranks (worst-case)."""
    merged = dict(existing)
    for k, v in incoming.items():
        if k not in merged or merged[k] is None:
            merged[k] = v

    for max_key in (
        "mse",
        "rmse",
        "nsr",
        "max_abs_err",
        "hessian_loss",
        "non_finite_count",
        "numel",
        "samples",
    ):
        if max_key in existing or max_key in incoming:
            merged[max_key] = _merge_opt_max(existing.get(max_key), incoming.get(max_key))

    for min_key in ("sqnr_db", "cosine_sim"):
        if min_key in existing or min_key in incoming:
            merged[min_key] = _merge_opt_min(existing.get(min_key), incoming.get(min_key))

    if "scale_outlier" in existing or "scale_outlier" in incoming:
        merged["scale_outlier"] = bool(
            existing.get("scale_outlier") or incoming.get("scale_outlier")
        )
    if "weight_scale" in existing or "weight_scale" in incoming:
        merged["weight_scale"] = _merge_scale_stats(
            existing.get("weight_scale"), incoming.get("weight_scale")
        )
    if "act_scale" in existing or "act_scale" in incoming:
        merged["act_scale"] = _merge_scale_stats(
            existing.get("act_scale"), incoming.get("act_scale")
        )

    warnings_union: List[str] = list(existing.get("warnings", []))
    for w in incoming.get("warnings", []):
        if w not in warnings_union:
            warnings_union.append(w)
    merged["warnings"] = warnings_union
    return _sanitize_json(merged)


def _ignore_rank_key(rec: Dict[str, Any]):
    """Order completely corrupted / non-finite modules first, then worst NSR."""
    non_finite = int(rec.get("non_finite_count") or 0)
    nsr = rec.get("nsr")
    mse = rec.get("mse")
    if non_finite > 0 and nsr is None:
        bucket = 0
    elif non_finite > 0:
        bucket = 1
    else:
        bucket = 2
    return (
        bucket,
        -non_finite,
        -(float(nsr) if nsr is not None else float("inf")),
        float(rec.get("cosine_sim", 1.0)),
        -(float(mse) if mse is not None else float("inf")),
        str(rec.get("module", "")),
    )


class QuantDiagnosticReporter:
    """Session-owned per-module weight QDQ and per-layer block-output reporter.

    All records are indexed strictly by canonical checkpoint module path string
    (never by ``nn.Module`` object id), with zero module-level mutable state.
    """

    def __init__(
        self,
        quant_algo: str = "",
        enabled: bool = True,
        report_path: Optional[str] = None,
        scale_outlier_threshold: float = DEFAULT_SCALE_OUTLIER_THRESHOLD,
        scale_ratio_threshold: float = DEFAULT_SCALE_RATIO_THRESHOLD,
        cos_sim_warn_threshold: float = DEFAULT_COS_SIM_WARN_THRESHOLD,
        top_k_ignore: int = DEFAULT_TOP_K_IGNORE,
    ) -> None:
        self.quant_algo = str(quant_algo)
        self.enabled = bool(enabled)
        self.report_path = report_path
        self.scale_outlier_threshold = float(scale_outlier_threshold)
        self.scale_ratio_threshold = float(scale_ratio_threshold)
        self.cos_sim_warn_threshold = float(cos_sim_warn_threshold)
        self.top_k_ignore = int(top_k_ignore)
        self.rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
        self.world_size = (
            dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        )
        self.weight_records: Dict[str, Dict[str, Any]] = {}
        self.layer_records: Dict[str, Dict[str, Any]] = {}
        self._layer_accumulators: Dict[str, StreamingErrorAccumulator] = {}

    def record_weight_error(
        self,
        module_name: str,
        ref_weight: torch.Tensor,
        quant_weight: torch.Tensor,
        *,
        weight_scale: Optional[torch.Tensor] = None,
        act_scale: Optional[torch.Tensor] = None,
        hessian_loss: Optional[float] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Compute and store pre-mutation weight QDQ error for a module path."""
        if not self.enabled:
            return None

        acc = StreamingErrorAccumulator()
        acc.update(ref_weight, quant_weight)
        metrics = acc.compute()

        warnings_list: List[str] = []
        if metrics["cosine_sim"] < self.cos_sim_warn_threshold:
            warnings_list.append("low_cosine_sim")
        if metrics["non_finite_count"] > 0:
            warnings_list.append("non_finite_values")

        w_scale_stats = compute_scale_stats(
            weight_scale,
            outlier_threshold=self.scale_outlier_threshold,
            ratio_threshold=self.scale_ratio_threshold,
        )
        a_scale_stats = compute_scale_stats(
            act_scale,
            outlier_threshold=self.scale_outlier_threshold,
            ratio_threshold=self.scale_ratio_threshold,
        )
        if w_scale_stats is not None and w_scale_stats["scale_outlier"]:
            warnings_list.append("weight_scale_outlier")
        if a_scale_stats is not None and a_scale_stats["scale_outlier"]:
            warnings_list.append("act_scale_outlier")

        record: Dict[str, Any] = {
            "module": str(module_name),
            **metrics,
            "scale_outlier": bool(
                (w_scale_stats is not None and w_scale_stats["scale_outlier"])
                or (a_scale_stats is not None and a_scale_stats["scale_outlier"])
            ),
            "warnings": warnings_list,
        }
        if w_scale_stats is not None:
            record["weight_scale"] = w_scale_stats
        if a_scale_stats is not None:
            record["act_scale"] = a_scale_stats
        if hessian_loss is not None:
            record["hessian_loss"] = _finite_or(hessian_loss, None)
        if extra:
            record.update(_sanitize_json(extra))

        sanitized = _sanitize_json(record)
        self.weight_records[str(module_name)] = sanitized
        return sanitized

    def update_layer_output(
        self,
        layer_name: str,
        ref_out: torch.Tensor,
        quant_out: torch.Tensor,
    ) -> None:
        """Stream one calibration sample's reference vs quantized block output."""
        if not self.enabled:
            return
        key = str(layer_name)
        acc = self._layer_accumulators.get(key)
        if acc is None:
            acc = StreamingErrorAccumulator()
            self._layer_accumulators[key] = acc
        acc.update(ref_out, quant_out)

    def finalize_layer_output(
        self,
        layer_name: str,
        *,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Finalize streaming block-output error for a layer and free accumulator."""
        if not self.enabled:
            return None
        key = str(layer_name)
        acc = self._layer_accumulators.pop(key, None)
        if acc is None:
            return None

        metrics = acc.compute()
        warnings_list: List[str] = []
        if metrics["cosine_sim"] < self.cos_sim_warn_threshold:
            warnings_list.append("low_cosine_sim")
        if metrics["non_finite_count"] > 0:
            warnings_list.append("non_finite_values")

        record: Dict[str, Any] = {
            "layer": key,
            **metrics,
            "warnings": warnings_list,
        }
        if extra:
            record.update(_sanitize_json(extra))

        sanitized = _sanitize_json(record)
        self.layer_records[key] = sanitized
        return sanitized

    def record_scale_analysis(
        self,
        act_scales_dict: Optional[Dict[str, Any]] = None,
        weight_scales_dict: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Attach scale outlier statistics from model scale dictionaries."""
        if not self.enabled:
            return
        act_scales_dict = act_scales_dict or {}
        weight_scales_dict = weight_scales_dict or {}

        for name in sorted(set(act_scales_dict.keys()) | set(weight_scales_dict.keys())):
            rec = self.weight_records.get(name)
            if rec is None:
                rec = {
                    "module": str(name),
                    "scale_outlier": False,
                    "warnings": [],
                }
                self.weight_records[str(name)] = rec

            warnings_list = list(rec.get("warnings", []))
            if name in weight_scales_dict and "weight_scale" not in rec:
                w_stats = compute_scale_stats(
                    weight_scales_dict[name],
                    outlier_threshold=self.scale_outlier_threshold,
                    ratio_threshold=self.scale_ratio_threshold,
                )
                if w_stats is not None:
                    rec["weight_scale"] = w_stats
                    if w_stats["scale_outlier"]:
                        rec["scale_outlier"] = True
                        if "weight_scale_outlier" not in warnings_list:
                            warnings_list.append("weight_scale_outlier")

            if name in act_scales_dict and "act_scale" not in rec:
                a_stats = compute_scale_stats(
                    act_scales_dict[name],
                    outlier_threshold=self.scale_outlier_threshold,
                    ratio_threshold=self.scale_ratio_threshold,
                )
                if a_stats is not None:
                    rec["act_scale"] = a_stats
                    if a_stats["scale_outlier"]:
                        rec["scale_outlier"] = True
                        if "act_scale_outlier" not in warnings_list:
                            warnings_list.append("act_scale_outlier")

            rec["warnings"] = warnings_list

    def to_rank_payload(self) -> Dict[str, Any]:
        """Serialize rank-local diagnostics into a plain CPU/JSON-safe dict."""
        for pending_layer in list(self._layer_accumulators.keys()):
            self.finalize_layer_output(pending_layer)
        rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else self.rank
        return _sanitize_json(
            {
                "rank": rank,
                "weight_records": dict(self.weight_records),
                "layer_records": dict(self.layer_records),
            }
        )

    def merge_rank_payloads(self, payloads: Sequence[Optional[Dict[str, Any]]]) -> None:
        """Deterministically merge rank-local payloads on Rank 0."""
        valid_payloads = [p for p in payloads if isinstance(p, dict)]
        valid_payloads.sort(key=lambda item: int(item.get("rank", 0)))
        if valid_payloads:
            self.world_size = max(self.world_size, len(valid_payloads))

        merged_weights: Dict[str, Dict[str, Any]] = {}
        merged_layers: Dict[str, Dict[str, Any]] = {}
        for payload in valid_payloads:
            for mod_name, rec in payload.get("weight_records", {}).items():
                key = str(mod_name)
                clean_rec = _sanitize_json(rec)
                if key not in merged_weights:
                    merged_weights[key] = clean_rec
                else:
                    merged_weights[key] = _merge_metric_records(merged_weights[key], clean_rec)
            for layer_name, rec in payload.get("layer_records", {}).items():
                key = str(layer_name)
                clean_rec = _sanitize_json(rec)
                if key not in merged_layers:
                    merged_layers[key] = clean_rec
                else:
                    merged_layers[key] = _merge_metric_records(merged_layers[key], clean_rec)

        self.weight_records = merged_weights
        self.layer_records = merged_layers

    def recommend_ignore_layers(self, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Rank quantized modules by worst degradation (non-finite first, NSR desc)."""
        k = self.top_k_ignore if top_k is None else int(top_k)
        if k <= 0:
            return []

        scored = [
            rec
            for rec in self.weight_records.values()
            if rec.get("nsr") is not None or int(rec.get("non_finite_count") or 0) > 0
        ]
        scored.sort(key=_ignore_rank_key)
        return [
            {
                "module": rec["module"],
                "nsr": rec.get("nsr"),
                "sqnr_db": rec.get("sqnr_db"),
                "cosine_sim": rec.get("cosine_sim"),
                "mse": rec.get("mse"),
                "warnings": list(rec.get("warnings", [])),
            }
            for rec in scored[:k]
        ]

    def build_report(self) -> Dict[str, Any]:
        """Build a complete, strictly finite, JSON-serializable diagnostic report."""
        for pending_layer in list(self._layer_accumulators.keys()):
            self.finalize_layer_output(pending_layer)

        ordered_modules = {k: self.weight_records[k] for k in sorted(self.weight_records.keys())}
        ordered_layers = {k: self.layer_records[k] for k in sorted(self.layer_records.keys())}

        metric_modules = [r for r in ordered_modules.values() if r.get("mse") is not None]
        sqnr_modules = [r for r in ordered_modules.values() if r.get("sqnr_db") is not None]
        cos_modules = [r for r in ordered_modules.values() if r.get("cosine_sim") is not None]
        scale_outliers = sum(1 for r in ordered_modules.values() if r.get("scale_outlier"))
        low_cos_modules = sum(
            1 for r in ordered_modules.values() if "low_cosine_sim" in r.get("warnings", [])
        )

        summary: Dict[str, Any] = {
            "num_modules": len(ordered_modules),
            "num_layers": len(ordered_layers),
            "world_size": self.world_size,
            "scale_outlier_modules": scale_outliers,
            "low_cosine_sim_modules": low_cos_modules,
            "mean_weight_mse": (
                sum(float(r["mse"]) for r in metric_modules) / len(metric_modules)
                if metric_modules
                else None
            ),
            "worst_weight_nsr": (
                max(float(r["nsr"]) for r in metric_modules) if metric_modules else None
            ),
            "min_weight_sqnr_db": (
                min(float(r["sqnr_db"]) for r in sqnr_modules) if sqnr_modules else None
            ),
            "min_weight_cosine_sim": (
                min(float(r["cosine_sim"]) for r in cos_modules) if cos_modules else None
            ),
        }

        report = {
            "schema_version": SCHEMA_VERSION,
            "quant_algo": self.quant_algo,
            "thresholds": {
                "scale_outlier_threshold": self.scale_outlier_threshold,
                "scale_ratio_threshold": self.scale_ratio_threshold,
                "cos_sim_warn_threshold": self.cos_sim_warn_threshold,
            },
            "summary": summary,
            "recommended_ignore_layers": self.recommend_ignore_layers(),
            "layers": ordered_layers,
            "modules": ordered_modules,
        }
        return _sanitize_json(report)

    def resolve_output_path(self, save_path: str) -> str:
        """Resolve JSON output file path from configured report_path and save_path."""
        if not self.report_path:
            return os.path.join(save_path, DEFAULT_REPORT_FILENAME)

        candidate = (
            self.report_path
            if os.path.isabs(self.report_path)
            else os.path.join(save_path, self.report_path)
        )
        if candidate.endswith(("/", "\\")) or os.path.isdir(candidate):
            return os.path.join(candidate, DEFAULT_REPORT_FILENAME)
        if not candidate.lower().endswith((".json", ".csv")):
            return os.path.join(candidate, DEFAULT_REPORT_FILENAME)
        return candidate

    def export(self, save_path: str, *, write_csv: bool = False) -> Optional[str]:
        """Atomically export the diagnostic report to JSON (and optional CSV)."""
        if not self.enabled:
            return None

        report = self.build_report()
        target_path = self.resolve_output_path(save_path)
        if target_path.lower().endswith(".csv"):
            csv_path = target_path
            json_path = target_path[:-4] + ".json"
            write_csv = True
        else:
            json_path = target_path
            csv_path = (
                target_path[:-5] + ".csv"
                if target_path.lower().endswith(".json")
                else target_path + ".csv"
            )

        json_text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        _atomic_write_text(json_path, json_text)

        if write_csv:
            self._write_csv(csv_path, report["modules"])

        return json_path

    @staticmethod
    def _write_csv(csv_path: str, modules: Dict[str, Dict[str, Any]]) -> None:
        fieldnames = [
            "module",
            "numel",
            "mse",
            "rmse",
            "nsr",
            "sqnr_db",
            "cosine_sim",
            "max_abs_err",
            "hessian_loss",
            "scale_outlier",
            "weight_scale_max",
            "weight_scale_min",
            "weight_scale_ratio",
            "warnings",
        ]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for mod_name, rec in modules.items():
            ws = rec.get("weight_scale") or {}
            writer.writerow(
                {
                    "module": mod_name,
                    "numel": rec.get("numel"),
                    "mse": rec.get("mse"),
                    "rmse": rec.get("rmse"),
                    "nsr": rec.get("nsr"),
                    "sqnr_db": rec.get("sqnr_db"),
                    "cosine_sim": rec.get("cosine_sim"),
                    "max_abs_err": rec.get("max_abs_err"),
                    "hessian_loss": rec.get("hessian_loss"),
                    "scale_outlier": rec.get("scale_outlier", False),
                    "weight_scale_max": ws.get("scale_max"),
                    "weight_scale_min": ws.get("scale_min"),
                    "weight_scale_ratio": ws.get("scale_ratio"),
                    "warnings": ";".join(rec.get("warnings", [])),
                }
            )
        _atomic_write_text(csv_path, buf.getvalue())


def capture_ref_weight(sub_layer: Any) -> Optional[torch.Tensor]:
    """Capture pre-mutation reference weight, dequantizing FP8-native source weights."""
    weight = getattr(sub_layer, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.is_meta:
        return None
    scale_inv = getattr(sub_layer, "weight_scale_inv", None)
    if weight.dtype == torch.float8_e4m3fn and isinstance(scale_inv, torch.Tensor):
        if weight.ndim == 2 and scale_inv.ndim == 2:
            from .quant_func import weight_dequant

            return weight_dequant(weight.detach().contiguous(), scale_inv.detach().contiguous())
        return weight.detach().float() * scale_inv.detach().float().to(weight.device)
    return weight.detach().clone()


def reconstruct_qdq_weight(qdq_module: Any) -> Optional[torch.Tensor]:
    """Reconstruct dequantized weight tensor from a converted QDQ module."""
    with torch.no_grad():
        if hasattr(qdq_module, "dequantize") and hasattr(qdq_module, "weight_scale_2"):
            return qdq_module.dequantize(
                qdq_module.weight,
                qdq_module.block_size,
                qdq_module.weight_scale,
                qdq_module.weight_scale_2,
            )
        if hasattr(qdq_module, "qweight") and hasattr(qdq_module, "weight_scale_int4"):
            from .packing_utils import unpack_weight_omni
            from .quant_func import quantize_weight_per_tensor_fp8

            unpacked = unpack_weight_omni(qdq_module.qweight, save_bit=4, pack_bit=8).float()
            scale_int4 = (
                qdq_module.weight_scale_int4.detach()
                .float()
                .repeat_interleave(qdq_module.group_size, dim=-1)
                .to(unpacked.device)
            )
            weight_deq = unpacked * scale_int4
            if getattr(qdq_module, "weight_scale", None) is not None:
                ws = qdq_module.weight_scale.detach().float().to(weight_deq.device)
                fp8_w, fp8_s = quantize_weight_per_tensor_fp8(weight_deq, ws)
                return fp8_w.float() * fp8_s.to(weight_deq.device)
            return weight_deq
        if hasattr(qdq_module, "weight") and getattr(qdq_module, "weight_scale", None) is not None:
            w_q = qdq_module.weight.detach().float()
            ws = qdq_module.weight_scale.detach().float().to(w_q.device)
            if ws.ndim == 2 and w_q.ndim == 2 and ws.shape[1] != w_q.shape[1] and ws.shape[1] > 1:
                ws = torch.repeat_interleave(ws, w_q.shape[1] // ws.shape[1], dim=-1)
            while ws.ndim < w_q.ndim:
                ws = ws.unsqueeze(-1)
            return w_q * ws
    return None


def _simulate_deferred_qdq_weight(
    name: str,
    ref_weight: torch.Tensor,
    quant_model: Any,
    quant_algo: str,
) -> Optional[torch.Tensor]:
    """Simulate FP8/W4A8_FP8 QDQ weight when get_qdq_module defers conversion to save()."""
    weight_scales_dict = getattr(quant_model, "weight_scales_dict", {})
    if name not in weight_scales_dict:
        return None
    raw_scale = weight_scales_dict[name]
    if not isinstance(raw_scale, torch.Tensor) or raw_scale.is_meta:
        return None
    with torch.no_grad():
        if "fp8" in quant_algo and "w4a8" in quant_algo:
            from .quant_func import (
                quantize_weight_int4_groupwise,
                quantize_weight_per_tensor_fp8,
            )

            algo_info = getattr(getattr(quant_model, "quant_config", None), "quant_algo_info", {})
            group_size = int(algo_info.get("w_group_size", 128))
            raw_s = raw_scale.detach().float().to(ref_weight.device)
            scale_int4 = raw_s / 8.0
            if (
                ref_weight.ndim == 2
                and ref_weight.shape[1] % group_size == 0
                and scale_int4.shape == (ref_weight.shape[0], ref_weight.shape[1] // group_size)
            ):
                q_int4 = quantize_weight_int4_groupwise(ref_weight, scale_int4, group_size)
                w_deq = q_int4 * scale_int4.repeat_interleave(group_size, dim=-1)
                fp8_w, fp8_s = quantize_weight_per_tensor_fp8(w_deq, raw_s.max() / 448.0)
                return fp8_w.float() * fp8_s.to(w_deq.device)
            return None
        if "fp8" in quant_algo:
            from .quant_func import quantize_weight_per_tensor_fp8

            raw_s = raw_scale.detach().float().to(ref_weight.device)
            fp8_w, fp8_s = quantize_weight_per_tensor_fp8(ref_weight.float(), raw_s)
            ws = fp8_s.to(fp8_w.device)
            while ws.ndim < fp8_w.ndim:
                ws = ws.unsqueeze(-1)
            return fp8_w.float() * ws
    return None


def _multiply_nvfp4_scales(s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    s1_f = s1.detach().float()
    s2_f = s2.detach().float().to(s1_f.device)
    if s2_f.ndim == 1 and s2_f.numel() > 1 and s1_f.ndim > 1:
        s2_f = s2_f.view(-1, *([1] * (s1_f.ndim - 1)))
    return s1_f * s2_f


def effective_scale_dicts(
    quant_model: Any,
    quant_algo: str,
) -> tuple:
    """Return float32 effective (act_scales, weight_scales) safe for CPU FP8/NVFP4/INT8."""
    raw_act = getattr(quant_model, "act_scales_dict", None) or {}
    raw_weight = getattr(quant_model, "weight_scales_dict", None) or {}
    raw_weight_2 = getattr(quant_model, "weight_scales_dict_2", None) or {}

    eff_act: Dict[str, torch.Tensor] = {}
    eff_weight: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for k, v in raw_act.items():
            if not isinstance(v, torch.Tensor) or v.is_meta:
                continue
            scale = v.detach().float()
            if "int8" in quant_algo:
                scale = scale / 127.0
            eff_act[k] = scale

        for k, v in raw_weight.items():
            if not isinstance(v, torch.Tensor) or v.is_meta:
                continue
            s2 = raw_weight_2.get(k)
            if isinstance(s2, torch.Tensor) and not s2.is_meta:
                eff_weight[k] = _multiply_nvfp4_scales(v, s2)
            else:
                eff_weight[k] = v.detach().float()

    return eff_act, eff_weight


def _effective_module_scales(
    name: str,
    qdq_module: Any,
    quant_model: Any,
    quant_algo: str,
) -> tuple:
    """Extract effective float32 (weight_scale, act_scale) for a converted QDQ module."""
    with torch.no_grad():
        w_scale = None
        if (
            getattr(qdq_module, "weight_scale", None) is not None
            and getattr(qdq_module, "weight_scale_2", None) is not None
        ):
            w_scale = _multiply_nvfp4_scales(qdq_module.weight_scale, qdq_module.weight_scale_2)
        elif getattr(qdq_module, "weight_scale_int4", None) is not None:
            w_scale = qdq_module.weight_scale_int4.detach().float()
        elif getattr(qdq_module, "weight_scale", None) is not None:
            w_scale = qdq_module.weight_scale.detach().float()
        else:
            raw_w = (getattr(quant_model, "weight_scales_dict", None) or {}).get(name)
            if isinstance(raw_w, torch.Tensor) and not raw_w.is_meta:
                raw_w2 = (getattr(quant_model, "weight_scales_dict_2", None) or {}).get(name)
                if isinstance(raw_w2, torch.Tensor) and not raw_w2.is_meta:
                    w_scale = _multiply_nvfp4_scales(raw_w, raw_w2)
                else:
                    w_scale = raw_w.detach().float()

        a_scale = None
        raw_a = getattr(qdq_module, "input_scale", None)
        if raw_a is None:
            raw_a = (getattr(quant_model, "act_scales_dict", None) or {}).get(name)
        if isinstance(raw_a, torch.Tensor) and not raw_a.is_meta:
            a_scale = raw_a.detach().float()
            if "int8" in quant_algo:
                a_scale = a_scale / 127.0

        return w_scale, a_scale


def record_qdq_weight_error(
    reporter: Optional[QuantDiagnosticReporter],
    name: str,
    sub_layer: Any,
    qdq_module: Any,
    quant_model: Any,
    quant_algo: str,
    ref_weight: Optional[torch.Tensor],
) -> Optional[Dict[str, Any]]:
    """Record pre-mutation QDQ weight error for PTQ._convert() and LeptoFP8.convert()."""
    if reporter is None or ref_weight is None:
        return None
    if qdq_module is sub_layer:
        dequant_weight = _simulate_deferred_qdq_weight(name, ref_weight, quant_model, quant_algo)
    else:
        dequant_weight = reconstruct_qdq_weight(qdq_module)
    if dequant_weight is None:
        return None

    w_scale, a_scale = _effective_module_scales(name, qdq_module, quant_model, quant_algo)
    return reporter.record_weight_error(
        name,
        ref_weight,
        dequant_weight,
        weight_scale=w_scale,
        act_scale=a_scale,
    )


def merge_distributed_reports(reporter: QuantDiagnosticReporter) -> bool:
    """Gather rank-local diagnostics onto Rank 0 using CPU-safe gather_object.

    Matches ``core/save.py:MoEExpertGather``'s Rank-0 ``dist.gather_object(..., dst=0)``
    pattern so non-zero ranks never pay O(world_size) memory replication.

    Returns:
        True on the rank responsible for writing the report (Rank 0 or single-process),
        False on non-zero ranks or when the reporter is disabled.
    """
    if not reporter.enabled:
        return False
    if not (dist.is_available() and dist.is_initialized()):
        reporter.rank = 0
        reporter.world_size = 1
        return True

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    reporter.rank = rank
    reporter.world_size = world_size
    if world_size <= 1:
        return True

    local_payload = reporter.to_rank_payload()
    gathered = [None] * world_size if rank == 0 else None
    dist.gather_object(local_payload, gathered, dst=0)
    if rank == 0:
        reporter.merge_rank_payloads(gathered)
        return True
    return False
