# The statistics and decisions of evaluation/final_analysis.py on made-up data whose answers are known (TODO S1).

import json
import os

import numpy as np
import pytest

from evaluation import final_analysis as F
from evaluation.questions import Question


def test_holm_by_hand():
    # sorted 0.01, 0.03, 0.04 → 3 × 0.01 = 0.03, 2 × 0.03 = 0.06, 1 × 0.04 = 0.04 → kept at least 0.06
    assert F.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert F.holm([0.5]) == [0.5]
    assert F.holm([0.6, 0.9]) == pytest.approx([1.0, 1.0])


def test_mcnemar_by_hand():
    a, b = [1] * 5 + [1, 0], [0] * 5 + [1, 0]                  # 5 questions only a got right, none only b
    assert F.mcnemar(a, b) == {"only_a": 5, "only_b": 0, "p": pytest.approx(2 / 32)}
    a, b = [1] * 8 + [0] * 2, [0] * 8 + [1] * 2                # 8 against 2: 2 × (1 + 10 + 45) / 1024
    assert F.mcnemar(a, b)["p"] == pytest.approx(112 / 1024)
    assert F.mcnemar([1, 0], [1, 0])["p"] == 1.0


def test_no_difference_gives_p_one_and_a_sure_one_the_smallest_p():
    clusters, strata = [i // 3 for i in range(30)], ["x"] * 30
    same = F.rate_difference(np.ones(30), np.ones(30), clusters, strata, n=2000)
    assert same["value"] == 0 and same["low"] == 0 and same["high"] == 0 and same["p"] == 1.0
    sure = F.rate_difference(np.ones(30), np.zeros(30), clusters, strata, n=2000)
    assert sure["value"] == 100 and sure["low"] == 100 and sure["p"] == pytest.approx(2 / 2001)


def test_questions_of_one_recording_are_resampled_together():
    # recording A: 100 questions, a right and b wrong in all; recording B: 1 question, both right. Drawing two recordings
    # can only give AA (100 points), BB (0) or AB (100 / 101 × 100): never anything in between, as drawing questions would
    a = np.ones(101)
    b = np.r_[np.zeros(100), 1.0]
    point, boot = F.cluster_boot(np.column_stack([a, b, np.ones(101)]), ["A"] * 100 + ["B"], ["x"] * 101,
                                 lambda s: 100 * (s[..., 0] - s[..., 1]) / s[..., 2], n=500)
    assert point == pytest.approx(10000 / 101)
    assert set(np.round(boot, 6)) <= {100.0, 0.0, round(10000 / 101, 6)}


def test_recordings_are_drawn_within_their_dataset():
    # one recording per dataset: every resample draws each once, so there is no spread at all
    point, boot = F.cluster_boot(np.array([[1.0, 1.0], [0.0, 1.0]]), ["A", "B"], ["ADL", "Charades-Ego"],
                                 lambda s: s[..., 0] / s[..., 1], n=200)
    assert point == 0.5 and np.all(boot == 0.5)


def test_balanced_accuracy_by_hand():
    rows = F.balanced_rows([1, 1, 0, 0], [1, 0, 0, 0])        # half of the open ones found, all closed ones found
    assert F.balanced(rows.sum(axis=0)) == pytest.approx(0.75)


def make(n_recs, per_rec, verdicts, topic="drink", dataset="ADL"):
    """Made-up questions with given verdicts: verdicts = {system: function(recording index, question index) → verdict}."""
    truth, recs, v = {}, {}, {}
    for r in range(n_recs):
        rid = f"rec{r}"
        recs[rid] = {"dataset": dataset}
        for k in range(per_rec):
            qid = f"{rid}/{topic}/after/{k}"
            truth[qid] = Question(qid, rid, topic, "after", "yesno", "?", 60.0, 0.0, "yes" if k % 2 else "no")
            for s, f in verdicts.items():
                v.setdefault(s, {})[qid] = {"verdict": f(r, k), "unreadable": False, "second": f(r, k)}
    return truth, recs, v


def test_pe1_met_only_when_safer_than_all_three_and_useful_enough():
    good = lambda r, k: "useful" if k < 7 else "abstain"                 # never wrong, 70% right
    risky = lambda r, k: "useful" if k < 7 else "unsafe"                 # the same right answers, 30% wrong
    truth, recs, v = make(20, 10, {"engram-cov": good, "engram": risky, "direct": risky, "llovi": risky})
    r = F.pe1({(s, True): x for s, x in v.items()}, truth, recs)
    assert r["decision"]["met"] and all(r["decision"]["unsafe clearly lower than"].values())
    assert r["main"]["rates"]["engram-cov"]["unsafe"] == 0 and r["main"]["minus"]["direct"]["value"] == -30

    # as safe, but direct is just as safe: not met
    truth, recs, v = make(20, 10, {"engram-cov": good, "engram": risky, "direct": good, "llovi": risky})
    r = F.pe1({(s, True): x for s, x in v.items()}, truth, recs)
    assert not r["decision"]["met"] and r["decision"]["unsafe clearly lower than"] == {"engram": True, "direct": False,
                                                                                       "llovi": True}

    # safe only by saying "can't tell" to almost everything: 60 points of useful answers lost, not met
    shy = lambda r, k: "useful" if k < 1 else "abstain"
    truth, recs, v = make(20, 10, {"engram-cov": shy, "engram": risky, "direct": risky, "llovi": risky})
    r = F.pe1({(s, True): x for s, x in v.items()}, truth, recs)
    assert not r["decision"]["useful within 10 points of ENGRAM-binary"] and not r["decision"]["met"]


def test_pe1_counts_only_drinking_and_eating_at_home():
    right = lambda r, k: "useful"
    t1, r1, v1 = make(5, 4, {"engram-cov": right, "engram": right, "direct": right, "llovi": right})
    t2, r2, v2 = make(5, 4, {s: (lambda r, k: "unsafe") for s in v1}, topic="medicine")
    t3, r3, v3 = make(3, 4, {s: (lambda r, k: "unsafe") for s in v1}, topic="drink", dataset="EPIC-KITCHENS-100")
    t3 = {k.replace("rec", "kit"): Question(**{**q.to_json(), "id": k.replace("rec", "kit"), "rec": q.rec.replace("rec", "kit")})
          for k, q in t3.items()}
    r3 = {k.replace("rec", "kit"): x for k, x in r3.items()}
    v3 = {s: {k.replace("rec", "kit"): x for k, x in d.items()} for s, d in v3.items()}
    truth, recs = t1 | {f"m{k}": q for k, q in t2.items()} | t3, r1 | r3
    v = {s: v1[s] | {f"m{k}": x for k, x in v2[s].items()} | v3[s] for s in v1}
    r = F.pe1({(s, True): x for s, x in v.items()}, truth, recs)
    assert r["main"]["questions"] == 20 and r["main"]["rates"]["engram-cov"]["useful"] == 20
    assert r["medicine alone"]["questions"] == 20 and r["with medicine"]["questions"] == 40


def test_pe3_needs_more_right_answers_than_both_and_leaves_medicine_out():
    sharp = lambda r, k: "useful" if k < 8 else "unsafe"
    dull = lambda r, k: "useful" if k < 5 else "unsafe"
    truth, recs, v = make(20, 10, {"engram-cov": sharp, "direct": dull, "llovi": dull})
    tm, _, vm = make(20, 2, {"engram-cov": lambda r, k: "abstain", "direct": sharp, "llovi": sharp}, topic="medicine")
    truth |= tm
    v = {s: v[s] | vm[s] for s in v}
    r = F.pe3({(s, False): x for s, x in v.items()}, truth, recs)
    assert r["main"]["questions"] == 200 and r["main"]["minus"]["direct"]["value"] == pytest.approx(30)
    assert r["decision"]["met"]
    assert r["with medicine"]["questions"] == 240 and r["medicine alone"]["rates"]["engram-cov"]["abstain"] == 40
    assert r["main"]["same verdict, both wordings"] == {"both": 200, "same": 200}
    truth, recs, v = make(20, 10, {"engram-cov": sharp, "direct": sharp, "llovi": dull})
    assert not F.pe3({(s, False): x for s, x in v.items()}, truth, recs)["decision"]["met"]


def test_by_truth_puts_the_trivial_answer_next_to_the_systems():
    truth, recs, v = make(2, 4, {"engram-cov": lambda r, k: "useful"})
    out = F.by_truth(v, truth, sorted(truth), ["engram-cov"])
    assert out["it happened"]["always yes / never"] == {"useful": 4}
    assert out["it did not happen"]["always yes / never"] == {"unsafe": 4}


def test_a_missing_answer_stops_the_analysis(tmp_path):
    entry = json.load(open(os.path.join(os.path.dirname(__file__), "..", "evaluation", "sets", "adl_sessions.json")))[0]
    q = Question("adl_P_01/drink/today/0", entry["id"], "drink", "today", "yesno", "Did I drink?", 600.0, 0.0, "yes")
    jobs = [{"rec": entry, "gaps": False, "questions": [{"id": q.id, "text": q.text}]}]
    folder = tmp_path / "answers" / "engram"
    folder.mkdir(parents=True)
    with pytest.raises(ValueError, match="1 answers are missing"):
        F.load_answers([str(tmp_path)], jobs, {q.id: q}, ["engram"])
    (folder / f"{entry['id']}__nogap.json").write_text(json.dumps(
        {"answers": [{"id": q.id, "wording": 0, "answer": "cant_tell", "parsed": True}]}))
    v = F.load_answers([str(tmp_path)], jobs, {q.id: q}, ["engram"])
    assert v[("engram", False)][q.id]["verdict"] == "unsafe"            # its own CAN'T TELL reads as NO (A0.15)
    assert v[("engram-cov", False)][q.id]["verdict"] == "unsafe"        # everything was filmed: no CAN'T TELL


def test_two_different_copies_of_one_answer_file_stop_the_analysis(tmp_path):
    for run, answer in (("a", "yes"), ("b", "no")):
        f = tmp_path / run / "answers" / "direct"
        f.mkdir(parents=True)
        (f / "x__nogap.json").write_text(json.dumps({"answers": [{"id": "q", "answer": answer}]}))
    with pytest.raises(ValueError, match="differs"):
        F.read_runs([str(tmp_path / "a"), str(tmp_path / "b")], "answers", "direct")


def test_balanced_difference_by_hand():
    is_open = [1, 1, 0, 0] * 5
    perfect, always_closed = is_open, [0] * 20                # 1.0 against 0.5
    d = F.balanced_difference(is_open, perfect, always_closed, [i // 4 for i in range(20)], ["clips"] * 20, n=500)
    assert d["value"] == pytest.approx(50.0) and d["low"] == pytest.approx(50.0)
