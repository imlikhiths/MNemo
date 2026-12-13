# evaluation/chosen_moments.py
# What does Mnemo's diary lose when Qwen describes only the moments our small models choose? (amendment A0.19)
#
#   python -m evaluation.chosen_moments --diaries <validation run>      → evaluation/gate_results/chosen_moments.md
#
# Qwen described every 4-s window of the validation recordings once. Here only its answers for the chosen windows are kept
# (evaluation/window_choice.py, the same choice as the system engram-chosen), so no GPU is needed. Next to it: as many
# windows per recording, evenly spaced. Counted as everywhere: labelled moments found, and what the same lines find by luck.

import argparse
import os
from collections import defaultdict

import numpy as np

from evaluation import selectors as S
from evaluation import window_choice as W
from evaluation.analyze import load_diaries
from evaluation.choose_windows import lines
from evaluation.found import Found, Labels
from evaluation.jobs import load_set, rec_id
from evaluation.luck import gain
from evaluation.recording import load_recording

WHAT = {"epic_val_clips": ("Kitchen clips of one minute (EPIC-KITCHENS)", ("actions",), "kitchen actions"),
        "epic_sessions": ("Kitchen sessions of 30 minutes (EPIC-KITCHENS)", ("actions",), "kitchen actions"),
        "charades_sessions": ("Homes (Charades-Ego)", ("drink", "eat"), "drinking and eating")}
WAYS = ("every window", "chosen", "evenly spaced")


def one(entry: dict, diary: dict, kinds, labels: Labels, hands, detector) -> dict:
    """One recording: the windows each way describes, and what is found with them. hands, detector: score per window."""
    rec, ks = load_recording(entry), [w["k"] for w in diary["windows"]]
    on = W.choose(rec, ks, hands, detector)
    ways = {"every window": dict.fromkeys(ks, True), "chosen": on, "evenly spaced": S.uniform(ks, sum(on.values()))}
    rows = lines(diary)
    m, line_k = labels.match(entry, rows), [r["k"] for r in rows]
    found = {}
    for way, use in ways.items():
        f = m.found(np.array([use[k] for k in line_k], bool))
        found[way] = sum((f[k] for k in kinds if k in f), Found())
    alone = {"the action model": W.choose(rec, ks, hands, None) if hands is not None else None,
             "the intake detector": W.choose(rec, ks, None, detector) if detector is not None else None}
    return {"name": rec.id, "windows": len(ks), "described": {w: sum(u.values()) for w, u in ways.items()}, "found": found,
            "alone": {n: sum(u.values()) if u else None for n, u in alone.items()},
            "without": [n for n, x in (("the action model", hands), ("the intake detector", detector)) if x is None]}


def table(title: str, what: str, recs: list[dict], each: bool = True) -> list[str]:
    """each: one line per recording, not only the sum."""
    out = [f"## {title}: {what}", "", "| Recording | windows | described when chosen | " +
           " | ".join(f"found, {w}" for w in WAYS) + " | chosen without |", "|---|---|---|" + "---|" * (len(WAYS) + 1)]
    for r in recs if each else []:
        out.append(f"| {r['name']} | {r['windows']} | {r['described']['chosen'] / r['windows']:.0%} | " +
                   " | ".join(str(r["found"][w]) for w in WAYS) + f" | {', '.join(r['without']) or '-'} |")
    total = {w: sum((r["found"][w] for r in recs), Found()) for w in WAYS}
    n, c = sum(r["windows"] for r in recs), sum(r["described"]["chosen"] for r in recs)
    out += [f"| **all** | {n} | {c / n:.0%} | " + " | ".join(f"**{total[w]}**" for w in WAYS) + " | |", ""]
    pairs = {w: [(r["found"][w].found, r["found"][w].luck) for r in recs] for w in WAYS}
    above = {w: total[w].above_luck for w in WAYS}
    out.append(f"Above luck: {above['every window']:.0f} with every window, {above['chosen']:.0f} with the chosen ones "
               f"({above['chosen'] / above['every window']:.0%} of it), {above['evenly spaced']:.0f} evenly spaced.")
    for name in ("the action model", "the intake detector"):
        has = [r for r in recs if r["alone"][name] is not None]
        if has:
            out.append(f"- {name} alone (and a window every 20 s) describes "
                       f"{sum(r['alone'][name] for r in has) / sum(r['windows'] for r in has):.0%}"
                       + (f", on the {len(has)} of {len(recs)} recordings that have its features" if len(has) < len(recs) else ""))
    for w in ("every window", "evenly spaced"):
        g = gain(pairs["chosen"], pairs[w])
        out.append(f"- chosen minus {w}: {g['gain']:+.0f} (95% range over recordings {g['low']:+.0f} to {g['high']:+.0f})")
    return out + [""]


def main():
    from model.small_tcn import load as load_small
    ap = argparse.ArgumentParser()
    ap.add_argument("--diaries", required=True)
    ap.add_argument("--stores", default=os.path.expanduser("~/Documents/Engram/datasets/features/dev"))
    ap.add_argument("--pictures", default=os.path.expanduser("~/Documents/Engram/datasets/features/clip"))
    ap.add_argument("--out", default="evaluation/gate_results/chosen_moments.md")
    a = ap.parse_args()
    gate, detector = load_small(W.GATE_MODEL), load_small(W.DETECTOR_MODEL)
    labels, diaries, recs = Labels(), load_diaries(a.diaries, "states"), defaultdict(list)
    for s, (_, kinds, _) in WHAT.items():
        for e in load_set(s):
            if e["role"] != "val":
                continue
            hands, pictures = W.scores(load_recording(e), s, a.stores, a.pictures, gate, detector)
            recs[s].append(one(e, diaries[f"{rec_id(e)}__nogap"], kinds, labels, hands, pictures))
    md = ["# Describing only the chosen moments (validation recordings)", "",
          f"A window is chosen when the action model reaches {W.GATE_THRESHOLD} or the intake detector reaches "
          f"{W.DETECTOR_THRESHOLD:.3f}, and at least every 20 s. Each cell: found / labelled (found by luck).", ""]
    for s, (title, _, what) in WHAT.items():
        md += table(title, what, recs[s], each=len(recs[s]) < 20)
    md = "\n".join(md)
    with open(a.out, "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
