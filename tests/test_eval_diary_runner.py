# evaluation/diary_runner.py: each system makes its own VLM calls; answers are shared only for identical prompts.
import json

import cv2
import numpy as np

from evaluation.recording import Part, Recording, _subtract
from evaluation.diary_runner import PromptCache, prompt_text, rebuild_rows, rows_to_json, run_diary, windows_to_json
from evaluation.jobs import rec_id, share, val_jobs, validation_recordings
from tools.version import made_with


def _video(path, seconds=20, fps=10):
    """Window k (4 s) has brightness 50 * k, so the fake model can tell which window it sees."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(seconds * fps):
        out.write(np.full((48, 64, 3), 50 * (i // 40), np.uint8))
    out.release()
    return str(path)


class FakeVLM:
    """Window 0: the fridge is opened. Window 3: the fridge is closed, but the model only says so when asked
    (the CHECK line), as Qwen3-VL did on EPIC."""
    model_id = "fake-4b"

    def __init__(self):
        self.prompts, self.together = [], []

    def video_calls(self, clips):
        self.together.append(len(clips))
        return [self.answer(images, prompt) for images, _, prompt in clips]

    def answer(self, images, prompt):
        self.prompts.append(prompt)
        k = round(float(images[0][0, 0, 0]) / 50)
        if k == 0:
            return "PLACE: kitchen\nSTATE: fridge = open\nDID: opens | fridge | -"
        if k == 3 and "CHECK:" in prompt and "fridge" in prompt.split("CHECK:")[1]:
            return "PLACE: kitchen\nSTATE: fridge = closed"
        return "PLACE: kitchen\nDID: picks up | cup | -"


def _rec(path, off=()):
    parts = [Part("v", path, 0, 20, 0)]
    return Recording("r1", "test", "p", "test", parts, _subtract(parts, list(off)), 20, list(off))


def test_state_memory_asks_and_records_the_close(tmp_path):
    rec, vlm = _rec(_video(tmp_path / "v.mp4")), FakeVLM()
    ws, rows = run_diary(rec, vlm, "states", None, PromptCache(None), "lines-v3")
    assert [w["k"] for w in ws] == [0, 1, 2, 3, 4] and all(w["called"] for w in ws)
    assert ws[0]["check"] == [] and ws[1]["check"] == ["fridge"]
    assert any(r["verb"] == "closes" and r["object"] == "fridge" and r["source"] == "state" for r in rows)


def test_captions_never_see_a_check_line_and_miss_the_close(tmp_path):
    rec, vlm = _rec(_video(tmp_path / "v.mp4")), FakeVLM()
    _, rows = run_diary(rec, vlm, "actions", None, PromptCache(None), "lines-v3")
    assert not any("CHECK:" in p for p in vlm.prompts)
    assert not any(r["verb"] == "closes" for r in rows)


def test_several_windows_at_once_give_the_same_diary(tmp_path):
    rec = _rec(_video(tmp_path / "v.mp4"))
    for style in ("actions", "states-nocheck"):
        one, three = FakeVLM(), FakeVLM()
        ws1, rows1 = run_diary(rec, one, style, None, PromptCache(None), "lines-v3")
        ws3, rows3 = run_diary(rec, three, style, None, PromptCache(None), "lines-v3", together=3)
        assert one.together == [1] * 5 and three.together == [3, 2]
        assert rows1 == rows3 and [w["text"] for w in ws1] == [w["text"] for w in ws3]
    check = FakeVLM()                                     # with a CHECK line the next question needs the last answer
    run_diary(rec, check, "states", None, PromptCache(None), "lines-v3", together=3)
    assert check.together == [1] * 5


def test_answers_are_reused_only_for_the_identical_prompt(tmp_path):
    rec, cache = _rec(_video(tmp_path / "v.mp4")), PromptCache(str(tmp_path / "cache.jsonl"))
    first = FakeVLM()
    run_diary(rec, first, "states", None, cache, "lines-v3")
    assert len(first.prompts) == 5
    # a gated system that skips windows 1-2: window 3's CHECK still names the fridge (opened in window 0), so the
    # prompt is identical and the answer is reused; window 0 too. Nothing new is asked.
    gated = FakeVLM()
    ws, rows = run_diary(rec, gated, "states", {0: True, 3: True}, cache, "lines-v3")
    assert gated.prompts == [] and [w["cached"] for w in ws if w["called"]] == [True, True]
    assert sum(w["called"] for w in ws) == 2
    # the neutral wording is a different prompt: asked again
    neutral = FakeVLM()
    run_diary(rec, neutral, "states-neutral", None, cache, "lines-v3")
    # windows 1-3 carry the (neutral) CHECK line: asked again. Windows 0 and 4 have no CHECK line (nothing open yet /
    # the fridge was closed in window 3), so their prompts are identical to the first run's: reused.
    assert len(neutral.prompts) == 3 and all("CHECK:" in p for p in neutral.prompts)
    # a reloaded cache file gives the same answers (a stopped Kaggle run continues)
    assert len(PromptCache(str(tmp_path / "cache.jsonl")).d) == len(cache.d)


def test_another_model_never_reuses_answers(tmp_path):
    rec, cache = _rec(_video(tmp_path / "v.mp4")), PromptCache(None)
    run_diary(rec, FakeVLM(), "states", None, cache, "lines-v3")
    small = FakeVLM()
    small.model_id = "fake-2b"
    run_diary(rec, small, "states", None, cache, "lines-v3")
    assert len(small.prompts) == 5


def test_windows_inside_camera_off_time_are_never_described(tmp_path):
    rec, vlm = _rec(_video(tmp_path / "v.mp4"), off=[(4.0, 12.0)]), FakeVLM()
    ws, _ = run_diary(rec, vlm, "states", None, PromptCache(None), "lines-v3")
    assert [w["k"] for w in ws] == [0, 3, 4]


def test_saved_answers_give_the_same_diary_again(tmp_path):
    for style in ("states", "actions"):
        rec = _rec(_video(tmp_path / f"{style}.mp4"))
        ws, rows = run_diary(rec, FakeVLM(), style, None, PromptCache(None), "lines-v3")
        saved = json.loads(json.dumps({"job": {"style": style}, "windows": windows_to_json(ws), "rows": rows_to_json(rows)}))
        assert rebuild_rows(saved) == saved["rows"] and saved["rows"]


def test_prompt_styles_differ_only_where_they_should():
    a = prompt_text("states", 8, 4.0, [], "lines-v3")
    assert a == prompt_text("states-nocheck", 8, 4.0, ["fridge"], "lines-v3")
    assert "CHECK:" in prompt_text("states", 8, 4.0, ["fridge"], "lines-v3")
    assert "STATE" not in prompt_text("actions", 8, 4.0, ["fridge"], "lines-v3").split("Answer")[0][-50:]


def test_two_gpus_finish_together_and_never_share_a_recording():
    jobs = val_jobs()
    shares = [share(jobs, i, 2) for i in range(2)]
    assert shares[0] | shares[1] == {rec_id(j["rec"]) for j in jobs} and not shares[0] & shares[1]
    hours = [sum(r["recorded_s"] if "recorded_s" in r else r["length"] for r in validation_recordings()
                 if rec_id(r) in s) / 3600 for s in shares]
    assert sum(hours) > 5 and max(hours) / min(hours) < 1.2


def test_gpus_of_one_machine_take_recordings_as_they_become_free(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from evaluation.jobs import claim, largest_first
    jobs = val_jobs()
    order = largest_first(jobs)
    assert order[0] == ("Qwen/Qwen3-VL-4B-Instruct", "charades_OUKK")            # the longest first
    assert [m for m, _ in order] == sorted((m for m, _ in order), key=lambda m: "2B" in m)   # one model after the other
    with ThreadPoolExecutor(8) as pool:                                            # eight processes ask at the same time
        won = list(pool.map(lambda i: [x for x in order if claim(str(tmp_path), f"{x[0]}__{x[1]}")], range(8)))
    assert sorted(x for w in won for x in w) == sorted(order)                     # each pair taken exactly once


def test_results_name_their_code_and_packages():
    made = made_with()
    assert made["code"] != "unknown" and made["transformers"] and made["torch"]
