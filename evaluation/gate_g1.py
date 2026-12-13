# evaluation/gate_g1.py
# Gate G1 (docs/evaluation_plan.md, section 8, counted as written in amendment A0.12): is the intake detector good
# enough to be evidence for ENGRAM-cov, and from which score does it make the window choice call Qwen?
#
#   python -m evaluation.gate_g1 [--model models/small/intake_pictures_seed1.pt] [--pictures <intake.pictures output>]
#
# Unit: the 4-s window, as the coverage rule (query/coverage_qa.py) and the window choice (evaluation/selectors.py) use
# it. A window's score is the highest any-intake score of its frames (the largest of the three heads), with the detector
# run on each visible video of a session separately, as in training. Events: the medicine, drinking and eating events of
# the 11 validation Charades-Ego sessions, as the scorer counts them (evaluation/truth.py). At a threshold t a window is
# flagged when its score >= t; an event is found when a flagged window overlaps it; precision is the share of flagged
# windows that overlap an event (each one can turn a "no" into CAN'T TELL).
#
#   window threshold  the highest t that finds at least 90% of the events
#   G1                passes if some t finds at least 70% of the events with precision at least 0.30; the flags then
#                     use the highest such t. Otherwise the detector only helps choose windows.

import argparse
import json
import os

import numpy as np

from evaluation.recording import WINDOW_S, load_recording

WINDOW_RECALL, FLAG_RECALL, FLAG_PRECISION = 0.90, 0.70, 0.30


def overlaps(k: int, start: float, end: float) -> bool:
    """Does window k ([4k, 4k + 4) seconds) overlap the event [start, end]?"""
    return k * WINDOW_S < end and (k + 1) * WINDOW_S > start


def window_scores(model, rec, folder: str) -> dict[int, float]:
    """{window: highest any-intake score of its frames}, the detector run on each visible video separately."""
    from model.train_small import picture_features
    out: dict[int, float] = {}
    for p in rec.visible:
        t, f = picture_features(os.path.join(folder, f"{p.piece}.npz"))             # t: seconds in the file
        sel = (t >= p.file_from) & (t < p.file_to)
        if not sel.any():
            continue
        ts = p.at + (t[sel].astype(float) - p.file_from)
        for k, v in zip((ts // WINDOW_S).astype(int), model.predict(f[sel]).max(axis=1)):
            out[int(k)] = max(out.get(int(k), 0.0), float(v))
    return out


def flatten(scores: list[dict[int, float]], events: list[list[tuple]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per window: its score and whether it overlaps an event; per event: the best score of a window overlapping it
    (-1 when no window does: it can never be found). events: per recording [(start, end), ...]."""
    w_score, w_on, e_best = [], [], []
    for sc, evs in zip(scores, events):
        for k, v in sc.items():
            w_score.append(v)
            w_on.append(any(overlaps(k, s, e) for s, e in evs))
        for s, e in evs:
            e_best.append(max((v for k, v in sc.items() if overlaps(k, s, e)), default=-1.0))
    return np.array(w_score, float), np.array(w_on, bool), np.array(e_best, float)


def at(t: float, w_score: np.ndarray, w_on: np.ndarray, e_best: np.ndarray) -> dict:
    flag = w_score >= t
    return {"threshold": float(t), "events": int(len(e_best)), "found": int((e_best >= t).sum()),
            "recall": float((e_best >= t).mean()) if len(e_best) else 0.0,
            "flagged": int(flag.sum()), "flagged_on_event": int((flag & w_on).sum()),
            "precision": float((flag & w_on).sum() / flag.sum()) if flag.any() else 0.0}


def decide(w_score: np.ndarray, w_on: np.ndarray, e_best: np.ndarray) -> dict:
    """The window threshold and gate G1, over every threshold that changes something (the window scores)."""
    rows = [at(t, w_score, w_on, e_best) for t in np.unique(w_score)]
    win = [r for r in rows if r["recall"] >= WINDOW_RECALL]
    ok = [r for r in rows if r["recall"] >= FLAG_RECALL and r["precision"] >= FLAG_PRECISION]
    return {"window": max(win, key=lambda r: r["threshold"]) if win else None,
            "flags": max(ok, key=lambda r: r["threshold"]) if ok else None,
            "passes": bool(ok), "rows": rows}


def main():
    from evaluation.jobs import load_set
    from evaluation.truth import charades_events
    from model.small_tcn import load
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/small/intake_pictures_seed1.pt")
    ap.add_argument("--pictures", default=os.path.expanduser("~/Documents/Engram/datasets/features/clip"))
    ap.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    ap.add_argument("--out", default="evaluation/gate_results")
    a = ap.parse_args()
    model = load(a.model)
    recs = [load_recording(s) for s in load_set("charades_sessions") if s["role"] == "val"]
    scores, events, kinds = [], [], []
    for rec in recs:
        missing = [p.piece for p in rec.visible if not os.path.exists(os.path.join(a.pictures, f"{p.piece}.npz"))]
        assert not missing, f"{rec.id}: no picture features for {missing[:3]}"
        evs = [e for e in charades_events(rec, a.charades_ann) if e.kind]
        scores.append(window_scores(model, rec, a.pictures))
        events.append([(e.start, e.end) for e in evs])
        kinds.append([e.kind for e in evs])
    w_score, w_on, e_best = flatten(scores, events)
    d = decide(w_score, w_on, e_best)
    kind_of = np.array([k for ks in kinds for k in ks])
    per_kind = {}
    for name, r in (("window", d["window"]), ("flags", d["flags"])):
        if r:
            per_kind[name] = {k: f"{int((e_best[kind_of == k] >= r['threshold']).sum())} of {int((kind_of == k).sum())}"
                              for k in ("medicine", "drink", "eat")}
    curve = []                                     # (wanted share, highest threshold that finds it); unreachable ones left out
    for want in (0.95, 0.90, 0.80, 0.70, 0.60, 0.50):
        r = [x for x in d["rows"] if x["recall"] >= want]
        if r:
            curve.append((want, max(r, key=lambda x: x["threshold"])))
    pct = lambda r: (f"{r['threshold']:.3f} | {r['found']} of {r['events']} ({r['recall']:.0%}) | {r['flagged']} | "
                     f"{r['flagged_on_event']} ({r['precision']:.1%})")
    lines = ["## Gate G1: the intake detector (validation only)", "",
             f"Detector `{a.model}`, on the {len(recs)} validation Charades-Ego sessions: {len(w_score)} four-second "
             f"windows, {len(e_best)} medicine, drinking and eating events. Counted as written in A0.12.", "",
             "| Highest threshold that finds at least | threshold | events found | flagged windows | of them on an event "
             "(precision) |", "|---|---|---|---|---|"]
    for want, r in curve:
        lines.append(f"| {want:.0%} | " + pct(r) + " |")
    w, blind = d["window"], at(float(w_score.min()), w_score, w_on, e_best)
    lines.append(f"| every window flagged | - | {blind['found']} of {blind['events']} | {blind['flagged']} | "
                 f"{blind['flagged_on_event']} ({blind['precision']:.1%}) |")
    lines += ["", f"**Window threshold** (the highest that finds at least 90% of the events): "
              + (f"{w['threshold']:.3f}: " + pct(w).split(' | ', 1)[1] if w else "none reaches 90%") + ".",
              f"**G1: {'passes' if d['passes'] else 'does not pass'}** (some threshold must find at least 70% of the "
              f"events with at least 30% of its flagged windows on an event)."
              + (f" Flags use {d['flags']['threshold']:.3f}: " + pct(d["flags"]).split(" | ", 1)[1] + "."
                 if d["flags"] else " The detector only helps choose windows; ENGRAM-cov gets no flags."), "",
              "Events found per kind (any-intake score): "
              + "; ".join(f"at the {n} threshold " + ", ".join(f"{k} {v}" for k, v in pk.items())
                          for n, pk in per_kind.items()) + "."]
    md = "\n".join(lines)
    print(md)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "g1.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(a.out, "g1.json"), "w") as f:
        json.dump({"model": a.model, "window": d["window"], "flags": d["flags"], "passes": d["passes"],
                   "per_kind": per_kind, "blind_precision": blind["precision"], "curve": [dict(r, wanted=w) for w, r in curve], "windows": int(len(w_score)), "events": int(len(e_best))},
                  f, indent=1)


if __name__ == "__main__":
    main()
