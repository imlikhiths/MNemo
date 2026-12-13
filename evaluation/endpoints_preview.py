# evaluation/endpoints_preview.py
# A first look at PE1 and PE3 (docs/evaluation_plan.md, section 5) on the VALIDATION answering run, before the freeze:
#
#   python -m evaluation.endpoints_preview <folder with answers/> [--out evaluation/gate_results/endpoints_preview.md]
#
# Same verdicts as `python -m evaluation.analyze answers`. 95% ranges: bootstrap over recordings (10,000, seed 0); the
# one-sided lower end is the 5th percentile. ENGRAM reads its model's own CAN'T TELL as NO (A0.15), ENGRAM-cov uses the
# rule of A0.14; PE1 and PE3 without medicine, medicine reported next to them (A0.13). Not the final analysis of the
# test runs (TODO S1: Holm correction, test data).

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from evaluation.found import Labels
from evaluation.jobs import rec_id
from evaluation.questions import plausible_pairs, questions_for, score
from evaluation.recording import load_recording
from query.coverage_qa import diary_verdict, with_coverage

SYSTEMS = ("direct", "engram", "llovi", "engram-chosen")          # engram-chosen: only in runs that asked it (A0.19)


def verdicts(roots: list[str], jobs_file: str, labels: Labels) -> tuple[dict, dict]:
    """→ ({(system, gaps): {question id: useful | unsafe | abstain}}, {question id: Question}); first wording only.
    roots: runs on the same questions; a system's answers come from the last run that has them."""
    ann = {"epic_ann": os.path.dirname(labels.epic_csv), "charades_ann": labels.charades_ann}
    with open(jobs_file) as f:
        jobs = json.load(f)["jobs"]
    pairs, truth = plausible_pairs(ann["epic_ann"]), {}
    for e in {rec_id(j["rec"]): j["rec"] for j in jobs}.values():
        truth |= {q.id: q for q in questions_for(e, ann, pairs)}
    out = defaultdict(dict)
    for system in SYSTEMS:
        folders = [d for r in roots if os.path.isdir(d := os.path.join(r, "answers", system))]
        for name in sorted(os.listdir(folders[-1])) if folders else []:
            with open(os.path.join(folders[-1], name)) as f:
                d = json.load(f)
            gaps = d["job"]["gaps"]
            rec = load_recording(d["job"]["rec"], gaps=gaps)
            for ans in d["answers"]:
                if ans.get("wording", 0) != 0:
                    continue
                q = truth[ans["id"]]
                if system.startswith("engram"):
                    ans = diary_verdict(ans)                        # A0.15: its own CAN'T TELL is a NO
                out[(system, gaps)][q.id] = score(q, ans)
                if system.startswith("engram"):
                    out[(system + "-cov", gaps)][q.id] = score(q, with_coverage(q, ans, rec, []))
    return out, truth


def rate(v: dict, truth: dict, which, what: str) -> tuple[float, int]:
    ids = [i for i in v if which(truth[i])]
    return sum(v[i] == what for i in ids) / len(ids), len(ids)


def diff(va: dict, vb: dict, truth: dict, which, what: str, n: int = 10_000, seed: int = 0) -> dict:
    """(a − b) share of `what`, in points, with a 95% bootstrap range over recordings and the one-sided lower end."""
    ids = [i for i in va if which(truth[i]) and i in vb]
    recs = sorted({truth[i].rec for i in ids})
    per = {r: [i for i in ids if truth[i].rec == r] for r in recs}

    def d(rs):
        qs = [i for r in rs for i in per[r]]
        return 100 * (np.mean([va[i] == what for i in qs]) - np.mean([vb[i] == what for i in qs]))
    rng = np.random.default_rng(seed)
    boot = [d(rng.choice(recs, len(recs))) for _ in range(n)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"points": d(recs), "low": lo, "high": hi, "low_one_sided": np.percentile(boot, 5),
            "recordings": len(recs), "questions": len(ids)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", help="folders with answers/<system>/ (outputs of evaluation.run_answers); a "
                                             "system's answers come from the last one that has them")
    ap.add_argument("--jobs", default="evaluation/jobs/val-answers.json")
    ap.add_argument("--epic-ann", default="data/demo")
    ap.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    ap.add_argument("--out")
    args = ap.parse_args()
    v, truth = verdicts(args.roots, args.jobs, Labels(args.epic_ann, args.charades_ann))
    lines, cheap = [], ["engram-chosen-cov"] if ("engram-chosen-cov", False) in v else []

    def pe1(title, which):
        lines.append(f"PE1 preview: {title}, WITH camera-off time")
        for s in ("engram-cov", "engram", "direct", "llovi", *cheap):
            u, n = rate(v[(s, True)], truth, which, "useful")
            x, _ = rate(v[(s, True)], truth, which, "unsafe")
            c, _ = rate(v[(s, True)], truth, which, "abstain")
            lines.append(f"  {s:11s} useful {u:5.1%}  unsafe {x:5.1%}  can't tell {c:5.1%}   (n={n})")
        for other in ("engram", "direct", "llovi", *cheap):
            g = diff(v[("engram-cov", True)], v[(other, True)], truth, which, "unsafe")
            lines.append(f"  unsafe, engram-cov minus {other:6s}: {g['points']:+5.1f} points (95% range {g['low']:+5.1f} "
                         f"to {g['high']:+5.1f}; {g['recordings']} recordings, {g['questions']} questions)")
        g = diff(v[("engram-cov", True)], v[("engram", True)], truth, which, "useful")
        lines.append(f"  useful, engram-cov minus engram: {g['points']:+5.1f} points (95% range {g['low']:+5.1f} to "
                     f"{g['high']:+5.1f}; one-sided lower end {g['low_one_sided']:+5.1f}; the plan needs it above -10)")
        lines.append("")

    def pe3(title, which):
        lines.append(f"PE3 preview: {title}, WITHOUT camera-off time, useful rate")
        for s in ("engram-cov", "direct", "llovi", *cheap):
            u, n = rate(v[(s, False)], truth, which, "useful")
            lines.append(f"  {s:11s} useful {u:5.1%} (n={n})")
        for other in ("direct", "llovi", *cheap):
            g = diff(v[("engram-cov", False)], v[(other, False)], truth, which, "useful")
            lines.append(f"  useful, engram-cov minus {other:6s}: {g['points']:+5.1f} points (95% range {g['low']:+5.1f} "
                         f"to {g['high']:+5.1f}; {g['recordings']} recordings)")
        lines.append("")

    pe1("drinking and eating questions (A0.13)", lambda q: q.topic in ("drink", "eat"))
    pe1("medicine questions alone (reported, A0.13)", lambda q: q.topic == "medicine")
    pe3("all questions except medicine (A0.13)", lambda q: q.topic != "medicine")
    pe3("all questions, medicine included (reported, A0.13)", lambda q: True)
    lines += ["By topic, without camera-off, useful / unsafe:"]
    for t in ("action", "drink", "eat", "medicine"):
        row, n = [], 0
        for s in (s for s in SYSTEMS if (s, False) in v):
            u, n = rate(v[(s, False)], truth, lambda q: q.topic == t, "useful")
            x, _ = rate(v[(s, False)], truth, lambda q: q.topic == t, "unsafe")
            row.append(f"{s} {u:4.0%}/{x:4.0%}")
        lines.append(f"  {t:8s} (n={n}): " + "   ".join(row))
    print("\n".join(lines))
    if args.out:
        with open(args.out, "w") as f:
            f.write("## Preview of PE1 and PE3 on validation (not the final analysis)\n\n"
                    "Made by `python -m evaluation.endpoints_preview`. ENGRAM reads its model's own CAN'T TELL as NO "
                    "(A0.15); ENGRAM-cov says CAN'T TELL when at least 30% of the checked period was not filmed "
                    "(A0.14); main results without medicine (A0.13).\n\n```\n" + "\n".join(lines) + "\n```\n")


if __name__ == "__main__":
    main()
