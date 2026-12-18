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
