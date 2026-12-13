# evaluation/freeze.py: after the freeze nothing that decides a result may change (TODO E3).
import json
import os

import pytest

from evaluation import freeze


@pytest.mark.skipif(not os.path.exists(freeze.FROZEN), reason="nothing is frozen yet")
def test_the_project_is_as_it_was_frozen():
    diff = freeze.check()
    assert not diff, "\n".join(diff) + "\nA change after the freeze needs an amendment in docs/evaluation_plan.md, " \
                                       "then: python -m evaluation.freeze --write \"why\""


def test_a_changed_value_file_or_prompt_is_named():
    a = {"settings": {"x": {"share": 0.3}}, "code": {"a.py": "11"}, "models": {"m.pt": "22"}}
    b = {"settings": {"x": {"share": 0.2}}, "code": {"a.py": "12"}, "models": {"m.pt": None}}
    assert freeze.differences(a, a) == []
    diff = freeze.differences(a, b)
    assert len(diff) == 2 and "settings / x / share: frozen 0.3, now 0.2" in diff      # a model not on this computer is fine
    assert freeze.differences(a, dict(a, models={"m.pt": "23"}))                       # another model is not


def test_test_recordings_do_not_run_with_a_changed_system(tmp_path, monkeypatch):
    frozen = {"history": [], **freeze.now()}
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(frozen))
    monkeypatch.setattr(freeze, "FROZEN", str(path))
    test, val = [{"rec": {"role": "test"}}], [{"rec": {"role": "val"}}]
    freeze.stop_unless_frozen(test)
    from query import coverage_qa
    monkeypatch.setattr(coverage_qa, "MIN_UNSEEN", 0.2)
    freeze.stop_unless_frozen(val)
    with pytest.raises(SystemExit, match="cant_tell_share_not_filmed: frozen 0.3, now 0.2"):
        freeze.stop_unless_frozen(test)
    monkeypatch.setattr(freeze, "FROZEN", str(tmp_path / "none.json"))
    with pytest.raises(SystemExit, match="nothing is frozen yet"):
        freeze.stop_unless_frozen(test)


def test_every_test_recording_says_so():
    """The guard looks at "role": every recording of the test sets has it."""
    from evaluation.jobs import load_set
    for name in ("epic_test_clips", "epic_sessions", "charades_sessions", "adl_sessions"):
        assert all(e.get("role") in ("test", "val") for e in load_set(name)), name
    assert all(e["role"] == "test" for e in load_set("epic_test_clips"))


def test_every_file_the_runs_load_is_frozen_or_has_a_reason_not_to_be():
    import ast

    def files(module):
        return [p for p in (module.replace(".", "/") + ".py", module.replace(".", "/") + "/__init__.py") if os.path.exists(p)]
    todo, loaded = ["evaluation/run_answers.py", "evaluation/run_diaries.py", "evaluation/window_choice.py", "query/ask.py",
                    "intake/pictures.py", "model/perception_store.py", "evaluation/questions.py", "evaluation/truth.py",
                    "evaluation/found.py", "evaluation/state_probes.py"], set()
    while todo:
        f = todo.pop()
        if f in loaded or not os.path.getsize(f):                                     # an empty __init__.py
            continue
        loaded.add(f)
        with open(f) as fh:
            for n in ast.walk(ast.parse(fh.read())):
                if isinstance(n, ast.Import):
                    todo += [p for a in n.names for p in files(a.name)]
                elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                    todo += files(n.module) + [p for a in n.names for p in files(f"{n.module}.{a.name}")]
    assert len(loaded) > 40
    assert not loaded - set(freeze.CODE) - set(freeze.FREE), "loaded by the runs, neither in CODE nor in FREE"
    assert not set(freeze.CODE) & set(freeze.FREE)
