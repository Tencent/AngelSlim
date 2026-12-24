from types import SimpleNamespace

import pytest
from torch import nn

from angelslim.models.llm.llama import Llama
from angelslim.models.llm.qwen import Qwen


@pytest.mark.parametrize("adapter", [Llama, Qwen])
@pytest.mark.parametrize(
    "names,expected",
    [
        ("default", ["0.q_proj", "0.k_proj", "1.q_proj", "1.k_proj"]),
        ([], ["0.q_proj", "0.k_proj", "1.q_proj", "1.k_proj"]),
        (["q_proj"], ["0.q_proj", "1.q_proj"]),
        (["layers.1.", "q_proj"], ["1.q_proj"]),
        (["missing"], []),
    ],
)
def test_custom_observer_layers(adapter, names, expected):
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.Module(), nn.Module()])
    for layer in model.model.layers:
        layer.self_attn = nn.Module()
        layer.self_attn.q_proj = nn.Linear(2, 2)
        layer.self_attn.k_proj = nn.Linear(2, 2)
    model.lm_head = nn.Linear(2, 2)
    wrapper = adapter(model=model)
    wrapper.quant_config = SimpleNamespace(custom_observe_layers_names=names, quant_algo_info={})

    selected = wrapper.get_observer_layers()

    assert list(selected) == [
        f"model.layers.{i}.self_attn.{proj}" for i, proj in (name.split(".") for name in expected)
    ]
    assert all(model.get_submodule(key) is module for key, module in selected.items())
