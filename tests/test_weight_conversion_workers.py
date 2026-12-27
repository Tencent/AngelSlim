"""Check offline conversion finalization without a CUDA device."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from angelslim.compressor.quant.core import weight_quantize
from tools import convert_int4_awq_offline as awq
from tools import fp8_quant_with_vllm_activation as fp8


@pytest.mark.parametrize(
    "convert",
    [
        awq.main,
        fp8.main,
        weight_quantize.mixed_weight_quantize,
        weight_quantize.fp8_blockwise_quantize,
    ],
    ids=["awq", "fp8-activation", "mixed", "fp8-blockwise"],
)
@pytest.mark.parametrize(
    "exitcodes, missing, error",
    [
        ([1, 0], True, "a.safetensors"),
        ([0, 0], True, "a.safetensors"),
        ([0, 2], False, "exit"),
        ([0, 0], False, None),
    ],
)
def test_conversion_requires_all_workers_and_shards(
    tmp_path, monkeypatch, convert, exitcodes, missing, error
):
    src, dst = tmp_path / "input", tmp_path / "output"
    src.mkdir()
    weights = {"first": "a.safetensors", "second": "b.safetensors"}
    index = "model.safetensors.index.json"
    (src / index).write_text(json.dumps({"weight_map": weights}))
    (src / "config.json").write_text("{}")

    results = {"b.safetensors": {"second": "b.safetensors"}}
    if not missing:
        results["a.safetensors"] = {"first": "a.safetensors"}
    workers = [Mock(exitcode=code) for code in exitcodes]
    if convert in (awq.main, fp8.main):
        module = awq if convert is awq.main else fp8
        monkeypatch.setattr(
            module,
            "args",
            SimpleNamespace(num_workers=2, input_vllm_ac_json_path=src),
            raising=False,
        )
        options = (
            {"group_size": 128, "bit": 4, "zero_point": True}
            if module is awq
            else {"block_size": (128, 128), "ac_json_data": {}}
        )
    else:
        module = weight_quantize
        options = {"num_workers": 2, "modules_to_not_convert": ["lm_head"]}

    monkeypatch.setattr(
        module,
        "mp",
        SimpleNamespace(
            set_start_method=Mock(),
            Manager=lambda: SimpleNamespace(dict=lambda: results),
            Process=Mock(side_effect=workers),
        ),
    )

    if error:
        with pytest.raises(RuntimeError, match=error):
            convert(src, dst, **options)
        assert not (dst / index).exists()
        assert not (dst / "config.json").exists()
    else:
        convert(src, dst, **options)
        assert json.loads((dst / index).read_text())["weight_map"] == weights
        assert json.loads((dst / "config.json").read_text())["quantization_config"]["quant_method"]

    for worker in workers:
        worker.join.assert_called_once_with()
