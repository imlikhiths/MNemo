# evaluation/choose_windows.py
# Gate G2: which moments are worth describing? Qwen described every 4-s window of the validation kitchen clips once. Every
# rule then keeps a part of those answers, so no GPU is needed and all rules are judged on the same answers.
#
#   python -m evaluation.choose_windows --diaries <validation run> --stores <feature folder>
#
# Our small model describes a window when its score reaches the threshold, and at least every 20 s. Each simple rule may
# describe as many windows per recording as our model did, and picks them over the whole recording (which favours it):
#   evenly spaced, random (average of 3 seeds), picture change, hand movement, new scene, and the draft's old model.
# Score: labelled kitchen actions found above luck (evaluation/found.py), with a 95% range over recordings.
# The threshold with the largest gain over evenly spaced windows wins, ties go to fewer descriptions (analysis plan, 8).

import argparse
import json
import os
from dataclasses import dataclass

import numpy as np

import config as C
from evaluation import selectors as S
from evaluation.analyze import load_diaries
from evaluation.found import Found, Labels, Matches
from evaluation.jobs import load_set, rec_id
from evaluation.luck import gain
from evaluation.recording import load_recording
from modules.vlm_logger import parse_output

THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)
SEEDS = 3


@dataclass
class Described:
    """One recording whose every window was described."""
    name: str
    ks: list[int]                         # windows
    line_k: np.ndarray                    # the window each diary line comes from
    matches: Matches
    signal: dict[str, dict[int, float]]   # rule → {window: score}

    def found(self, on: dict[int, bool], kind: str = "actions") -> tuple[float, float]:
        f: Found = self.matches.found(np.array([on[k] for k in self.line_k], bool))[kind]
        return f.found, f.luck


def lines(diary: dict) -> list[dict]:
    """Every action in the saved answers, with its window."""
    return [{"k": w["k"], "t": w["t"], "t_end": w["t"] + w["seconds"], "verb": a["verb"], "object": a["object"]}
            for w in diary["windows"] if w["called"] for a in parse_output(w["text"] or "")["actions"]]


def described(entry: dict, diary: dict, labels: Labels, store: dict, models: dict) -> Described:
    from model.perception_store import features_for
    ks = [w["k"] for w in diary["windows"]]
    rows = lines(diary)
    stretches = features_for(store, load_recording(entry))
    signal = {name: S.model_scores(m, stretches, store, kind) for name, (m, kind) in models.items()}
    signal |= {"picture change": S.frame_difference(store, stretches), "hand movement": S.hand_motion(store, stretches),
               "new scene": S.clip_novelty(store, ks)}
    return Described(rec_id(entry), ks, np.array([r["k"] for r in rows], int), labels.match(entry, rows), signal)


def simple_rules(d: Described, n: int) -> dict[str, list[dict[int, bool]]]:
    """Every simple rule's choice of n windows (random: one per seed)."""
    out = {"evenly spaced": [S.uniform(d.ks, n)],
           "random": [S.random_pick(d.ks, n, s, d.name) for s in range(SEEDS)]}
    out |= {name: [S.top_k(d.ks, score, n)] for name, score in d.signal.items() if name != "our model"}
    return out


def curve(recs: list[Described], kind: str = "actions") -> list[dict]:
    """Per threshold: the share of windows our model describes, what it finds, and what each simple rule finds with the
    same number of windows. "found" holds (found, luck level) per recording."""
    out = []
    for th in THRESHOLDS:
        on = [S.gate(d.ks, d.signal["our model"], th, set()) for d in recs]
        calls = [sum(x.values()) for x in on]
        found = {"our model": [d.found(x, kind) for d, x in zip(recs, on)]}
        for d, n in zip(recs, calls):
            for name, choices in simple_rules(d, n).items():
                f = np.mean([d.found(c, kind) for c in choices], axis=0)
                found.setdefault(name, []).append((float(f[0]), float(f[1])))
        out.append({"threshold": float(th), "calls": int(sum(calls)), "share": sum(calls) / sum(len(d.ks) for d in recs),
                    "found": found, "gain_over_even": gain(found["our model"], found["evenly spaced"])})
    return out


def best(points: list[dict]) -> dict:
    """The analysis plan's rule: the largest gain over evenly spaced windows; a tie goes to fewer descriptions."""
    return max(points, key=lambda p: (round(p["gain_over_even"]["gain"], 6), -p["calls"]))


def report(points: list[dict], everything: tuple[float, float]) -> str:
    names = list(points[0]["found"])
    above = lambda f: sum(a - b for a, b in f)
    chosen = best(points)
    out = ["## Gate G2: choosing the moments to describe (validation kitchens only)", "",
           "Labelled kitchen actions found above luck. Every rule describes the same number of windows per recording. "
           f"Describing every window finds {everything[0] - everything[1]:.0f}.", "",
           "| Threshold | windows described | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    seen = set()
    for p in points:
        if p["calls"] in seen:                                    # thresholds that describe the same windows
            continue
        seen.add(p["calls"])
        mark = " **(chosen)**" if p is chosen else ""
        out.append(f"| {p['threshold']:.2f}{mark} | {p['share']:.0%} | " +
                   " | ".join(f"{above(p['found'][n]):.0f}" for n in names) + " |")
    out += ["", f"At the chosen threshold {chosen['threshold']:.2f}, our model minus each simple rule "
            "(95% range over recordings):", ""]
    for n in names[1:]:
        g = gain(chosen["found"]["our model"], chosen["found"][n])
        out.append(f"- {n}: {g['gain']:+.0f} ({g['low']:+.0f} to {g['high']:+.0f})")
    worse = [n for n in names[1:] if gain(chosen["found"][n], chosen["found"]["our model"])["low"] > 0]
    out += ["", "What the paper may claim: " +
            (f"our model does **not** choose better moments than simple rules ({', '.join(worse)} found clearly more)."
             if worse else "no simple rule found clearly more than our model.")]
    return "\n".join(out)


def main():
    from model.architecture import load_model
    from model.perception_store import load
    from model.small_tcn import load as load_small
    ap = argparse.ArgumentParser()
    ap.add_argument("--diaries", required=True)
    ap.add_argument("--system", default="states")
    ap.add_argument("--stores", required=True, help="folder with epic_val_clips/*.npz (model.perception_store)")
    ap.add_argument("--model", default="models/small/gate_seed0.pt")
    ap.add_argument("--old-model", default=C.MODEL_CHECKPOINT)
    ap.add_argument("--out", default="evaluation/gate_results")
    a = ap.parse_args()
    labels, diaries = Labels(), load_diaries(a.diaries, a.system)
    models = {"our model": (load_small(a.model), "small"), "old model": (load_model(a.old_model), "hoi")}
    recs = [described(e, diaries[f"{rec_id(e)}__nogap"], labels,
                      load(os.path.join(a.stores, "epic_val_clips", f"{rec_id(e)}.npz")), models)
            for e in load_set("epic_val_clips")]
    everything = np.sum([d.found(dict.fromkeys(d.ks, True)) for d in recs], axis=0)
    points = curve(recs)
    md = report(points, everything)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "g2.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(a.out, "g2.json"), "w") as f:
        json.dump({"chosen": best(points)["threshold"], "recordings": [d.name for d in recs], "points": points}, f, indent=1)
    print(md)


if __name__ == "__main__":
    main()
