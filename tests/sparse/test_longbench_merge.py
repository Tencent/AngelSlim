import json
import subprocess
import sys
from pathlib import Path


def test_variant_cannot_overwrite_dense_baseline(tmp_path):
    script = Path(__file__).resolve().parents[2] / "evaluation" / "longbench_lmeval_merge.py"
    out = tmp_path / "merged.json"

    def write(name, scores):
        part = {
            "env": {"git_sha": "same-commit"},
            "variants": {v: {"overall": score} for v, score in scores.items()},
        }
        (tmp_path / f"{name}.json").write_text(json.dumps(part))

    command = [
        sys.executable,
        str(script),
        "--workdir",
        str(tmp_path),
        "--out",
        str(out),
        "--variants",
        "dense,a_shape",
    ]
    write("dense", {"dense": 80})
    write("a_shape", {"a_shape": 75, "dense": 30})
    assert subprocess.run(command, check=False).returncode == 1
    failed = json.loads(out.read_text())
    assert not failed["complete"]
    assert failed["variants"]["dense"]["overall"] == 80
    assert failed["problems"][0]["variant"] == "a_shape"

    write("a_shape", {"a_shape": 75})
    subprocess.run(command, check=True)
    merged = json.loads(out.read_text())
    assert merged["complete"]
    assert merged["variants"]["a_shape"]["delta_vs_dense"] == -5


def test_same_revision_different_benchmark_inputs(tmp_path):
    script = Path(__file__).resolve().parents[2] / "evaluation" / "longbench_lmeval_merge.py"
    out = tmp_path / "merged.json"
    common = {
        "env": {"git_sha": "same-commit"},
        "model": "model-a",
        "max_len": 32768,
        "limit": 0,
        "dataset": {"id": "LongBench", "group": "longbench"},
    }
    dense = dict(common, device="cuda:0", variants={"dense": {"overall": 80}})
    (tmp_path / "dense.json").write_text(json.dumps(dense))
    command = [
        sys.executable,
        str(script),
        "--workdir",
        str(tmp_path),
        "--out",
        str(out),
        "--variants",
        "dense,a_shape",
    ]
    for changes in [
        {"model": "model-b"},
        {"max_len": 8192},
        {"limit": 20},
        {"dataset": {"id": "LongBench", "group": "subset"}},
        {},
    ]:
        sparse = dict(common, device="cuda:1", variants={"a_shape": {"overall": 75}})
        sparse.update(changes)
        (tmp_path / "a_shape.json").write_text(json.dumps(sparse))
        result = subprocess.run(command, check=False)
        report = json.loads(out.read_text())
        if changes:
            assert result.returncode == 1
            assert not report["complete"]
            assert list(report["variants"]) == ["dense"]
            assert report["problems"][0]["variant"] == "a_shape"
            assert next(iter(changes)) in report["problems"][0]["reason"]
        else:
            assert result.returncode == 0
            assert report["complete"]
            assert report["limit"] == 0
            assert report["variants"]["a_shape"]["delta_vs_dense"] == -5


def test_bad_worker_json_does_not_hide_valid_results(tmp_path):
    script = Path(__file__).resolve().parents[2] / "evaluation" / "longbench_lmeval_merge.py"
    out = tmp_path / "merged.json"
    dense = {"model": "current", "variants": {"dense": {"overall": 80}}}
    (tmp_path / "dense.json").write_text(json.dumps(dense))
    command = [
        sys.executable,
        str(script),
        "--workdir",
        str(tmp_path),
        "--out",
        str(out),
        "--variants",
        "a_shape,dense",
    ]
    for bad_data in (
        b'{"variants":',
        b"\xff",
        b"null",
        b'{"variants":null}',
        b'{"variants":{"a_shape":null}}',
        b'{"env":null,"variants":{}}',
        b'{"problems":null,"variants":{}}',
    ):
        (tmp_path / "a_shape.json").write_bytes(bad_data)
        out.write_text('{"complete":true}')
        result = subprocess.run(command, check=False)
        assert result.returncode == 1
        report = json.loads(out.read_text())
        assert not report["complete"]
        assert report["model"] == "current"
        assert report["variants"] == dense["variants"]
        assert report["problems"][0]["variant"] == "a_shape"
