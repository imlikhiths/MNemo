# evaluation/run_answers.py, evaluation/qa_baselines.py: every answering system gets the same questions.
from datetime import timedelta

import numpy as np

from evaluation.qa_baselines import Shots, llovi_prompt
from evaluation.questions import Question
from evaluation.recording import CLOCK0
from evaluation.run_answers import FakeModel, answer_text


def _q(text="Did I drink anything today?", other="Have I had anything to drink today?"):
    return Question("s/drink/today/0", "s", "drink", "today", "yesno", text, 1800.0, 0.0, "", [], other)


def _row(t, verb="drinks", obj="water"):
    return {"t": t, "t_end": t + 4, "ts_start": CLOCK0 + timedelta(seconds=t), "ts_end": CLOCK0 + timedelta(seconds=t + 4),
            "verb": verb, "object": obj, "where": None, "place": "kitchen"}


def test_a_long_log_keeps_its_most_recent_lines():
    rows = [_row(t) for t in range(0, 1800, 4)]
    prompt, n = llovi_prompt(_q(), rows, max_chars=2000)
    assert 0 < n < len(rows)
    assert "09:29:56" in prompt and "09:00:00-" not in prompt                  # the last line is in, the first is not
    assert llovi_prompt(_q(), rows)[1] == len(rows)                          # half an hour fits easily


def test_mnemo_is_asked_both_wordings_the_others_one():
    m = FakeModel()
    a = answer_text("engram", [_q()], [_row(100)], m, None, 4)
    assert [x["wording"] for x in a] == [0, 1] and "Have I had anything to drink today?" in m.prompts[1]
    assert len(answer_text("llovi", [_q()], [_row(100)], m, None, 4)) == 1
    assert len(answer_text("engram", [_q(other="")], [_row(100)], m, None, 4)) == 1


def test_pictures_are_spread_over_the_asked_period():
    import cv2
    shots = Shots.__new__(Shots)
    shots.items = [(t / 2, cv2.imencode(".jpg", np.full((8, 8, 3), t % 255, np.uint8))[1]) for t in range(200)]
    got = shots.between(10.0, 60.0, 5)
    assert [t for t, _ in got] == [10.0, 22.5, 35.0, 47.0, 59.5]
    assert len(shots.between(10.0, 12.0, 96)) == 4 and shots.between(500, 600, 5) == []


def test_the_job_file_holds_no_truth():
    import json
    with open("evaluation/jobs/val-answers.json") as f:
        jobs = json.load(f)["jobs"]
    assert {k for j in jobs for q in j["questions"] for k in q} == {"id", "rec", "topic", "family", "kind", "text",
                                                                     "other_words", "asked_at", "since"}
    assert {j["gaps"] for j in jobs} == {False, True}


def test_captions_too_long_for_the_gpu_are_halved_and_the_size_is_kept():
    import torch

    from evaluation.run_answers import answer_llovi

    class Small(FakeModel):
        def chats(self, prompts, max_new_tokens=60):
            if len(prompts[0]) > 30_000:
                raise torch.OutOfMemoryError("too long")
            return super().chats(prompts, max_new_tokens)

    rows = [_row(t) for t in range(0, 1800, 4)] * 6                       # about 50,000 characters of captions
    answers, chars = answer_llovi([_q(), _q()], rows, Small(), max_chars=80_000)
    assert chars == 20_000 and all(a["chars"] < 30_000 for a in answers) and len(answers) == 2


def test_a_failing_job_leaves_the_others_running(tmp_path, monkeypatch, capsys):
    import json
    import sys

    import evaluation.run_answers as ra
    recs = [{"id": f"rec{i}", "dataset": "Charades-Ego"} for i in range(2)]
    (tmp_path / "jobs.json").write_text(json.dumps({"jobs": [{"rec": r, "gaps": False, "model": "m", "questions": []} for r in recs]}))
    (tmp_path / "roots.json").write_text("{}")
    for r in recs:
        (tmp_path / "diaries" / "diaries" / "states").mkdir(parents=True, exist_ok=True)
        (tmp_path / "diaries" / "diaries" / "states" / f"{r['id']}__nogap.json").write_text("{}")
    monkeypatch.setattr(ra, "diary_rows", lambda diary: [])

    def answer(system, qs, rows, model, embedder, together):
        if model.prompts == []:
            model.prompts.append("first job")
            raise RuntimeError("something broke")
        return []
    monkeypatch.setattr(ra, "answer_text", answer)
    monkeypatch.setattr(sys, "argv", ["run_answers", "--jobs", str(tmp_path / "jobs.json"), "--roots",
                                      str(tmp_path / "roots.json"), "--diaries", str(tmp_path / "diaries"),
                                      "--out", str(tmp_path / "out"), "--systems", "engram", "--fake"])
    ra.main()
    done = sorted(p.name for p in (tmp_path / "out" / "answers" / "engram").iterdir())
    assert len(done) == 1 and "FAILED" in capsys.readouterr().out


def test_memory_saving_attention_gives_the_same_answer(monkeypatch):
    import torch
    import transformers.integrations.sdpa_attention as sdpa
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from modules.vlm_logger import memory_saving_attention
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, attn_implementation="sdpa")
    model, ids = Qwen3ForCausalLM(cfg).eval(), torch.randint(0, 64, (1, 40))
    with torch.no_grad():
        before = model(ids).logits
        monkeypatch.setattr(sdpa, "use_gqa_in_sdpa", sdpa.use_gqa_in_sdpa)      # put back after the test
        assert sdpa.use_gqa_in_sdpa(None, ids)                                 # one prompt: grouped keys were asked for
        memory_saving_attention()
        assert not sdpa.use_gqa_in_sdpa(None, ids)
        after = model(ids).logits
    assert torch.allclose(before, after, atol=1e-5)
