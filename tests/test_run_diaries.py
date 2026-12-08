# evaluation/run_diaries.py with our own writer's adapter: never another adapter than the job list names, and the
# writer's answers kept apart from the original's.
import json
import sys

import pytest

from evaluation import run_diaries
from evaluation.jobs import describer_of, job, largest_first
from modules.vlm_logger import adapter_fingerprint

REC = {"id": "charades_TEST", "dataset": "Charades-Ego", "role": "val", "person": "p",
       "parts": [{"video": "NOPE", "from": 0.0, "to": 30.0}], "timeline_s": 30.0}


def _adapter(tmp_path, content: bytes):
    folder = tmp_path / "adapter"
    folder.mkdir()
    (folder / "adapter_model.safetensors").write_bytes(content)
    return str(folder), adapter_fingerprint(str(folder))


def _run(tmp_path, monkeypatch, jobs, *extra):
    (tmp_path / "jobs.json").write_text(json.dumps({"jobs": jobs}))
    (tmp_path / "roots.json").write_text(json.dumps({"charades": str(tmp_path / "videos")}))
    monkeypatch.setattr(sys, "argv", ["run_diaries", "--jobs", str(tmp_path / "jobs.json"), "--roots",
                                      str(tmp_path / "roots.json"), "--out", str(tmp_path / "out"), "--fake", *extra])
    run_diaries.main()


def test_the_writer_and_the_original_are_different_describers():
    orig = job(REC, "states", "states-nocheck", "lines-v3")
    mine = job(REC, "states-writer", "states-nocheck", "lines-v3", adapter="abc123")
    assert "adapter" not in orig and describer_of(orig) == "Qwen/Qwen3-VL-4B-Instruct"
    assert describer_of(mine) == "Qwen/Qwen3-VL-4B-Instruct+lora-abc123"
    assert len(largest_first([orig, mine])) == 2                  # claimed and loaded separately


def test_a_wrong_or_missing_adapter_stops_before_any_work(tmp_path, monkeypatch):
    folder, fp = _adapter(tmp_path, b"our writer")
    jobs = [job(REC, "states-writer", "states-nocheck", "lines-v3", adapter="000000000000")]
    with pytest.raises(SystemExit, match="000000000000"):
        _run(tmp_path, monkeypatch, jobs, "--adapter", folder)
    with pytest.raises(SystemExit, match="need our writer's adapter"):
        _run(tmp_path, monkeypatch, jobs)
    assert not (tmp_path / "out" / "diaries").exists()


def test_the_right_adapter_is_accepted(tmp_path, monkeypatch, capsys):
    folder, fp = _adapter(tmp_path, b"our writer")
    _run(tmp_path, monkeypatch, [job(REC, "states-writer", "states-nocheck", "lines-v3", adapter=fp)],
         "--adapter", folder)
    out = capsys.readouterr().out
    assert "1 jobs, 1 to run" in out and "done" in out             # past the check; the made-up video is missing
