# evaluation/wording_check.py
# TODO A6 (validation only): does Mnemo give the same verdict when a question is asked in other words (amendment A0.2)?
#
#   python -m evaluation.wording_check <validation answering run> [--out evaluation/gate_results]
#
# Mnemo answered every question in both of its wordings, without camera-off time. A verdict is useful, unsafe or
# CAN'T TELL (evaluation.questions.score). Counted twice: as the language model said it, and as Mnemo reads it
# (amendment A0.15: the model's own CAN'T TELL is a NO, "the diary does not show it"). The target is 90%.

import argparse
import json
import os
from collections import Counter

from evaluation.jobs import rec_id
from evaluation.questions import plausible_pairs, questions_for, score
from query.coverage_qa import diary_verdict

TARGET = 0.90
GROUPS = (("drinking and eating", lambda q: q.topic in ("drink", "eat")),
          ("kitchen actions", lambda q: q.topic == "action"),
          ("medicine", lambda q: q.topic == "medicine"))


def pairs_of(root: str, roots: dict) -> list[tuple]:
    """[(question, first wording's answer, second wording's answer)] of Mnemo, without camera-off time."""
    plausible, out = plausible_pairs(roots["epic_ann"]), []
    folder = os.path.join(root, "answers", "engram")
    for name in sorted(os.listdir(folder)):
        with open(os.path.join(folder, name)) as f:
            d = json.load(f)
        if d["job"]["gaps"]:
            continue
        truth = {q.id: q for q in questions_for(d["job"]["rec"], roots, plausible)}
        by = {}
        for a in d["answers"]:
            by.setdefault(a["id"], {})[a.get("wording", 0)] = a
        out += [(truth[i], w[0], w[1]) for i, w in by.items() if 0 in w and 1 in w]
    return out


def agreement(pairs: list[tuple], read=lambda a: a) -> tuple[int, int]:
    return sum(score(q, read(a)) == score(q, read(b)) for q, a, b in pairs), len(pairs)


def kind_of(q, a: dict, b: dict) -> str:
    x, y = sorted((a["answer"], b["answer"]))
    return "two different times" if x == y else f"{x} / {y}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="validation answering run (answers/engram/)")
    ap.add_argument("--epic-ann", default="data/demo")
    ap.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    ap.add_argument("--out", default="evaluation/gate_results")
    a = ap.parse_args()
    pairs = pairs_of(a.root, {"epic_ann": a.epic_ann, "charades_ann": a.charades_ann})
    pct = lambda s, n: f"{s} of {n} ({s / n:.1%})" if n else "-"
    res = {}
    for how, read in (("as the model said it", lambda x: x), ("as Mnemo reads it (A0.15)", diary_verdict)):
        res[how] = {"all": agreement(pairs, read)}
        for name, which in GROUPS:
            res[how][name] = agreement([p for p in pairs if which(p[0])], read)
    rd = lambda x: diary_verdict(x)
    left = Counter(kind_of(q, rd(x), rd(y)) for q, x, y in pairs if score(q, rd(x)) != score(q, rd(y)))
    same_lines = sum(x.get("lines") == y.get("lines") for q, x, y in pairs if score(q, x) != score(q, y))
    differ = sum(score(q, x) != score(q, y) for q, x, y in pairs)
    hows = list(res)
    md = ["## A6: the same verdict in other words (validation only)", "",
          f"Mnemo's answers to the {len(pairs)} validation questions asked in two wordings, without camera-off time "
          f"(answering run of 2026-12-09). Target: at least {TARGET:.0%}.", "",
          "| Questions | " + " | ".join(hows) + " |", "|---|---|---|"]
    for name in ["all"] + [g for g, _ in GROUPS]:
        md.append(f"| {name} | " + " | ".join(pct(*res[h][name]) for h in hows) + " |")
    s, n = res[hows[1]]["all"]
    md += ["", f"As the model said it, {differ} pairs differ; in {same_lines} of them the model saw the same number of "
           "diary lines for both wordings. Left as Mnemo reads it: "
           + ", ".join(f"{v} {k}" for k, v in left.most_common()) + ".",
           f"**{'Met' if s / n >= TARGET else 'Not met'}:** {s / n:.1%} as Mnemo reads it."]
    text = "\n".join(md)
    print(text)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "a6.md"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(a.out, "a6.json"), "w") as f:
        json.dump({"pairs": len(pairs), "agreement": res, "left": dict(left), "target": TARGET}, f, indent=1)


if __name__ == "__main__":
    main()
