from types import SimpleNamespace

import pytest
import torch

from angelslim.data.qat_dataset import QATDataset


@pytest.mark.parametrize("size, workers", [(7, 3), (2, 4), (5, 1)])
def test_qat_workers_visit_each_sample_once(monkeypatch, size, workers):
    data = [{"input_ids": torch.tensor([[i]]), "labels": torch.tensor([[i]])} for i in range(size)]
    dataset = QATDataset(data)
    expected = list(dataset)
    seen = []
    for worker_id in range(workers):
        info = SimpleNamespace(id=worker_id, num_workers=workers)
        monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda info=info: info)
        samples = list(dataset)
        assert samples == expected[worker_id::workers]
        seen.extend(samples)
    assert sorted(sample["input_ids"][0] for sample in seen) == list(range(size))
    assert len(dataset) == size
