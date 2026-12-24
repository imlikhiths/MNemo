# evaluation/human/judge_answers.py (H5): the sheet lists exactly what the frozen analysis cannot score itself, hides
# the systems, and the merged file is accepted by evaluation/final_analysis.load_typed.
import json

import pytest

from evaluation import final_analysis as F
from evaluation import typed as T
from evaluation.human import judge_answers as J
from tests.test_typed import people


@pytest.fixture
def run(tmp_path):
    from evaluation.jobs import load_set
    entry = next(s for s in load_set("adl_sessions") if s["role"] == "test")
    ppl = people(entry["id"])
    ids = [q["id"] for q in ppl[entry["id"]]]          # yes, no, when, what, no (medicine)
    given = {"engram": [(ids[0], 0, "yes"), (ids[0], 1, "free"), (ids[1], 0, "free"), (ids[2], 0, "time"),
                        (ids[3], 0, "free"), (ids[4], 0, "cant_tell")],
             "llovi": [(ids[0], 0, "yes"), (ids[1], 0, "no"), (ids[2], 0, "yes"), (ids[3], 0, "free"), (ids[4], 0, "no")]}
    for system, rows in given.items():
        f = tmp_path / "answers" / system
        f.mkdir(parents=True)
        (f / f"{entry['id']}__nogap.json").write_text(json.dumps({"answers": [
            {"id": i, "wording": w, "answer": a, "t": 1210.0, "parsed": True, "words": f"the answer is {a}"}
            for i, w, a in rows]}))
    return tmp_path, T.make_jobs(ppl), ppl, ids


def test_the_sheet_holds_what_the_analysis_waits_for_plus_every_what_answer(run):
    root, jobs, ppl, ids = run
    cards = J.cards([str(root)], jobs, ppl, ["engram", "llovi"])
    keys = {c["key"]: c["kind"] for c in cards}
    assert keys == {f"engram|{ids[0]}/1": "verdict", f"engram|{ids[1]}/0": "verdict", f"engram|{ids[3]}/0": "free",
                    f"llovi|{ids[2]}/0": "verdict", f"llovi|{ids[3]}/0": "free"}
    _, _, waiting = F.load_typed([str(root)], jobs, ppl, ["engram", "llovi"], {})
    assert {w.replace(" ", "|") + "/0" for w in waiting} <= set(keys)


def test_the_cards_do_not_show_the_system(run):
    root, jobs, ppl, _ = run
    shown, key = J.hide(J.cards([str(root)], jobs, ppl, ["engram", "llovi"]))
    assert len({c["id"] for c in shown}) == len(shown) == len(key)
    assert all("system" not in c and "|" not in c["id"] for c in shown)


def test_merge_takes_the_stricter_verdict_and_the_analysis_accepts_it(run):
    root, jobs, ppl, ids = run
    shown, key = J.hide(J.cards([str(root)], jobs, ppl, ["engram", "llovi"]))
    a = {c["id"]: ("useful" if c["kind"] == "verdict" else "right") for c in shown}
    b = dict(a)
    hard = next(c["id"] for c in shown if key[c["id"]] == f"llovi|{ids[2]}/0")
    b[hard] = "unsafe"
    out, problems, summary = J.merge([{"task": "answers", "name": "A", "answers": a},
                                      {"task": "answers", "name": "B", "answers": b}], key)
    assert problems == [] and out["answers"]["llovi"][f"{ids[2]}/0"] == "unsafe"
    assert out["free"]["engram"][f"{ids[3]}/0"] == "right" and any("kappa" in s for s in summary)
    v, _, waiting = F.load_typed([str(root)], jobs, ppl, ["engram", "llovi"], out["answers"])
    assert waiting == [] and v[("llovi", False)][ids[2]]["verdict"] == "unsafe"


def test_incomplete_or_wrong_files_are_refused(run):
    root, jobs, ppl, _ = run
    shown, key = J.hide(J.cards([str(root)], jobs, ppl, ["engram", "llovi"]))
    full = {c["id"]: "useful" if c["kind"] == "verdict" else "right" for c in shown}
    short = dict(list(full.items())[:-1])
    bad = dict(full, **{shown[0]["id"]: "maybe"})
    _, problems, _ = J.merge([{"task": "answers", "name": "A", "answers": short},
                              {"task": "answers", "name": "B", "answers": bad}], key)
    text = "\n".join(problems)
    assert "not judged" in text and "not allowed words" in text
    assert J.merge([{"task": "answers", "answers": full}], key)[1]


def test_the_sheet_folder_is_complete(run, tmp_path):
    root, jobs, ppl, _ = run
    jf, pf = tmp_path / "jobs.json", tmp_path / "people.json"
    jf.write_text(json.dumps({"systems": ["engram", "llovi"], "jobs": jobs}))
    pf.write_text(json.dumps({r: [{k: v for k, v in q.items() if k != "id"} for q in qs] for r, qs in ppl.items()}))
    n = J.sheet([str(root)], str(jf), str(pf), str(tmp_path / "sheet"), str(tmp_path / "key.json"))
    assert n == 5
    assert sorted(p.name for p in (tmp_path / "sheet").iterdir()) == ["answers.html", "common.js", "items.js", "style.css"]
    text = (tmp_path / "sheet" / "items.js").read_text()
    assert "llovi" not in text and "engram" not in text
