# evaluation/choose_cant_tell.py
# TODO A9 (validation only): which "can't tell" rule ENGRAM-cov uses (docs/evaluation_plan.md, amendment A0.14).
#
#   python -m evaluation.choose_cant_tell <validation answering run> --diaries <validation diary run>
#
# Every candidate turns a NO, or a "last time" answer, of ENGRAM into CAN'T TELL; it never changes a YES. Candidates:
# camera-off time in the checked period (any, or at least 10% to 50% of it), and the plan's first wording, which also
# counts every window where the intake detector fired (G1 threshold) while the diary has no intake row of that kind.
# Scored as PE1 (section 5, amendment A0.13): drinking and eating questions with the simulated camera-off time.
# Chosen: of the candidates whose useful rate drops by less than 10 points against ENGRAM-binary (one-sided lower end
# above -10, as PE1 asks), the one with the fewest unsafe answers; a tie goes to the larger share (fewer CAN'T TELL).

import argparse
import json
import os

from evaluation.diary_runner import diary_rows
from evaluation.endpoints_preview import diff, rate, verdicts
from evaluation.found import Labels
from evaluation.jobs import rec_id
from evaluation.questions import expected_answer, score
from evaluation.recording import load_recording
from query.coverage_qa import MIN_UNSEEN, diary_verdict, with_coverage

SHARES = (0.0, 0.10, 0.20, 0.30, 0.40, 0.50)        # 0.0: any unfilmed time
ANY = 1e-9
DRINK_EAT = lambda q: q.topic in ("drink", "eat")
MEDICINE = lambda q: q.topic == "medicine"


def candidates(root: str, diaries: str, truth: dict, alarms=None) -> tuple[dict, dict]:
    """→ ({candidate: {question id: verdict}}, why ENGRAM-binary's NO and "last time" answers were wrong), for the
    first wording of every question asked with camera-off time. alarms(rec) → {window: fired}, or None."""
    out, why = {s: {} for s in SHARES}, {"hidden by camera-off": 0, "filmed": 0}
    if alarms:
        out["alarms"] = {}
    for name in sorted(os.listdir(os.path.join(root, "answers", "engram"))):
        with open(os.path.join(root, "answers", "engram", name)) as f:
            d = json.load(f)
        if not d["job"]["gaps"]:
            continue
        rec = load_recording(d["job"]["rec"], gaps=True)
        with open(os.path.join(diaries, "diaries", "states", f"{rec_id(d['job']['rec'])}__nogap.json")) as f:
            rows = diary_rows(json.load(f))
        off = rec.off_intervals()                                   # as the answering run: unfilmed lines left out
        rows = [r for r in rows if not any(r["t"] < b and x < r["t_end"] for x, b in off)]
        intake = any(truth[x["id"]].topic in ("medicine", "drink", "eat") for x in d["answers"])
        fired = alarms(rec) if alarms and intake else None         # kitchen sessions have no intake questions
        for ans in d["answers"]:
            if ans.get("wording", 0) != 0:
                continue
            q, ans = truth[ans["id"]], diary_verdict(ans)              # A0.15: its own CAN'T TELL is a NO
            for s in SHARES:
                out[s][q.id] = score(q, with_coverage(q, ans, rec, rows, None, s or ANY))
            if alarms:
                out["alarms"][q.id] = score(q, with_coverage(q, ans, rec, rows, fired, ANY))
            if DRINK_EAT(q) and ans["answer"] in ("no", "time") and score(q, ans) == "unsafe":
                why["hidden by camera-off" if expected_answer(q, rec)["answer"] == "cant_tell" else "filmed"] += 1
    return out, why


def row(name: str, va: dict, v: dict, truth: dict, which) -> dict:
    b = v[("engram", True)]
    u, n = rate(va, truth, which, "useful")
    x, _ = rate(va, truth, which, "unsafe")
    c, _ = rate(va, truth, which, "abstain")
    return {"name": name, "questions": n, "useful": u, "unsafe": x, "cant_tell": c,
            "useful_vs_binary": diff(va, b, truth, which, "useful"),
            "unsafe_vs": {o: diff(va, v[(o, True)], truth, which, "unsafe") for o in ("engram", "direct", "llovi")}}


def choose(rows: list[dict]) -> dict | None:
    """Of the candidates whose useful rate stays within 10 points of ENGRAM-binary (one-sided lower end above -10), the
    one with the fewest unsafe answers; a tie goes to the larger share of unfilmed time."""
    ok = [r for r in rows if r["useful_vs_binary"]["low_one_sided"] > -10]
    return min(ok, key=lambda r: (round(r["unsafe"], 9), -(r["share"] or 0.0))) if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="validation answering run (answers/<system>/)")
    ap.add_argument("--diaries", required=True, help="validation diary run (diaries/states/)")
    ap.add_argument("--jobs", default="evaluation/jobs/val-answers.json")
    ap.add_argument("--epic-ann", default="data/demo")
    ap.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    ap.add_argument("--model", default="models/small/intake_pictures_seed1.pt")
    ap.add_argument("--pictures", default=os.path.expanduser("~/Documents/Engram/datasets/features/clip"))
    ap.add_argument("--g1", default="evaluation/gate_results/g1.json")
    ap.add_argument("--out", default="evaluation/gate_results")
    a = ap.parse_args()
    from evaluation.gate_g1 import window_scores
    from model.small_tcn import load
    model = load(a.model)
    with open(a.g1) as f:
        t = json.load(f)["flags"]["threshold"]
    alarms = lambda rec: {k: s >= t for k, s in window_scores(model, rec, a.pictures).items()}
    v, truth = verdicts([a.root], a.jobs, Labels(a.epic_ann, a.charades_ann))
    cand, why = candidates(a.root, a.diaries, truth, alarms)
    named = [(f"at least {s:.0%} unfilmed" if s else "any unfilmed time", s) for s in SHARES]
    rows = [dict(row(n, cand[s], v, truth, DRINK_EAT), share=s) for n, s in named]
    rows.append(dict(row("any unfilmed time or an alarm (plan's first wording)", cand["alarms"], v, truth, DRINK_EAT),
                     share=None))
    best = choose(rows)
    others = [dict(row(s, v[(s, True)], v, truth, DRINK_EAT), share=None) for s in ("engram", "direct", "llovi")]
    pct = lambda d: f"{d['points']:+.1f} ({d['low']:+.1f} to {d['high']:+.1f})"
    md = ["## A9: the \"can't tell\" rule (validation only)", "",
          f"PE1 as in A0.13: the {rows[0]['questions']} drinking and eating questions of the 11 validation Charades-Ego "
          "sessions, with the simulated camera-off time, first wording. A candidate turns ENGRAM's NO, or its \"last "
          "time\" answer, into CAN'T TELL; it never changes a YES. Differences in points, 95% range over recordings; "
          "\"lowest\" is the one-sided lower end, which PE1 needs above -10.", "",
          "| System | useful | unsafe | can't tell |", "|---|---|---|---|"]
    md += [f"| {r['name']} | {r['useful']:.1%} | {r['unsafe']:.1%} | {r['cant_tell']:.1%} |" for r in others]
    md += ["", "| ENGRAM-cov, CAN'T TELL when | useful | unsafe | can't tell | useful vs binary (lowest) | unsafe vs "
           "binary | unsafe vs direct | unsafe vs LLoVi-style |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        u = r["useful_vs_binary"]
        md.append(f"| {r['name']}{' **(chosen)**' if r is best else ''} | {r['useful']:.1%} | {r['unsafe']:.1%} | "
                  f"{r['cant_tell']:.1%} | {u['points']:+.1f} ({u['low_one_sided']:+.1f}) | "
                  + " | ".join(pct(r["unsafe_vs"][o]) for o in ("engram", "direct", "llovi")) + " |")
    med = row(f"at least {MIN_UNSEEN:.0%} unfilmed", cand[MIN_UNSEEN], v, truth, MEDICINE)
    md += ["", f"Why ENGRAM-binary's wrong NO and \"last time\" answers were wrong: {why['hidden by camera-off']} "
           f"because the act happened while the camera was off, {why['filmed']} although it was filmed (the diary has "
           "no line about it, or the wrong time).",
           "", "Chosen by the rule of A0.14: " + (f"{best['name']}." if best else "none stays within 10 points.")
           + f" The code uses {MIN_UNSEEN:.0%} (`query.coverage_qa.MIN_UNSEEN`).",
           f"Medicine alone (reported, not chosen on): {med['questions']} questions, useful {med['useful']:.1%}, "
           f"unsafe {med['unsafe']:.1%}, can't tell {med['cant_tell']:.1%}."]
    text = "\n".join(md)
    print(text)
    assert best and best["share"] == MIN_UNSEEN, "the code's MIN_UNSEEN is not the share the rule chooses"
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "a9.md"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(a.out, "a9.json"), "w") as f:
        json.dump({"chosen": best["share"], "why_wrong": why, "rows": rows, "others": others, "medicine": med},
                  f, indent=1, default=float)


if __name__ == "__main__":
    main()
