# evaluation/alerts.py
# SE6: "left open" alerts on the long kitchen recordings (TODO S3, amendment A4).
#
#   python -m evaluation.alerts --diaries RUN [RUN ...] --jobs evaluation/jobs/test.json [--out REPORT.md]
#
# An alert fires when an object has been believed open or switched on, without a break, for WAIT seconds (the plan:
# 5 minutes; 1 and 2 minutes are reported too, A4). After it fires, the next alert for that object needs the belief to
# have been "closed" in between. Three ways of believing:
#   memory     the state memory of the paper (modules/state_memory.py, frozen thresholds), on every window's diary
#   app        what the app shows today: the last open / close / on / off line of the diary (query/ask.object_states)
#   captions   the last open / close / on / off line of the captions' own diary
# The truth and the moments that count are those of PE2 (A0.6, evaluation/state_probes.py): the ends of the filmed
# 4-second windows where the order of the labels leaves no doubt. Beliefs are looked at only there.
#   correct alert    the object is truly open or on at that moment
#   false alarm      it is truly closed or off; also given per hour of filmed footage
#   episode          a stretch in which the object is truly open or on for at least WAIT seconds
#   found            an episode with a correct alert inside it; delay = that alert minus (start of the episode + WAIT)

import argparse
import os
from collections import defaultdict
from datetime import timedelta

import numpy as np

from evaluation.recording import CLOCK0, WINDOW_S

WAITS = (300, 120, 60)                 # seconds; 300 is the plan's (section 5), the others are reported too (A4)
RULES = ("memory", "app", "captions")


def streams(ask: list[tuple[str, float, bool]], believed: np.ndarray) -> dict[str, list[tuple[float, bool, bool]]]:
    """{object: [(time, truly open, believed open)]} in time order."""
    out = defaultdict(list)
    for (k, t, o), b in zip(ask, believed):
        out[k].append((t, bool(o), bool(b)))
    return {k: sorted(v) for k, v in out.items()}


def fire(stream: list[tuple[float, bool, bool]], wait: float) -> list[float]:
    """Moments at which an alert fires: believed open, without a "closed" in between, for at least `wait` seconds."""
    out, since, fired = [], None, False
    for t, _, b in stream:
        if not b:
            since, fired = None, False
            continue
        since = t if since is None else since
        if not fired and t - since >= wait:
            out.append(t)
            fired = True
    return out


def episodes(stream: list[tuple[float, bool, bool]], wait: float) -> list[tuple[float, float]]:
    """Stretches of consecutive moments truly open (no gap of more than one window), at least `wait` seconds long."""
    out, start, last = [], None, None
    for t, o, _ in stream + [(float("inf"), False, False)]:
        if o and start is not None and t - last <= WINDOW_S + 0.01:
            last = t
            continue
        if start is not None and last - start >= wait:
            out.append((start, last))
        start, last = (t, t) if o else (None, None)
    return out


def score(streams_by_rec: dict[str, dict], hours: float, wait: float) -> dict:
    """Counts over all recordings for one way of believing."""
    alerts = correct = 0
    found, delays, n_episodes = 0, [], 0
    for objects in streams_by_rec.values():
        for stream in objects.values():
            truth = {t: o for t, o, _ in stream}
            times = fire(stream, wait)
            alerts += len(times)
            good = [t for t in times if truth[t]]
            correct += len(good)
            for a, b in episodes(stream, wait):
                n_episodes += 1
                inside = [t for t in good if a <= t <= b]
                if inside:
                    found += 1
                    delays.append(inside[0] - (a + wait))
    return {"alerts": alerts, "correct": correct, "false": alerts - correct,
            "false_per_hour": (alerts - correct) / hours if hours else None,
            "episodes": n_episodes, "found": found, "delays": delays,
            "median_delay": float(np.median(delays)) if delays else None}


def app_beliefs(rows: list[dict], ask: list[tuple[str, float, bool]]) -> np.ndarray:
    """The app's rule at each moment: the last open / close / on / off line that had ended by then."""
    from query.ask import object_states
    at = lambda t: CLOCK0 + timedelta(seconds=t)
    rows = sorted(rows, key=lambda r: r["t"])
    out, i, seen = [], 0, []
    for k, t, _ in sorted(ask, key=lambda x: x[1]):
        while i < len(rows) and rows[i]["t_end"] <= t + 0.5:
            seen.append(dict(rows[i], ts_start=at(rows[i]["t"]), ts_end=at(rows[i]["t_end"])))
            i += 1
        out.append(((k, t), object_states(seen).get(k, ("closed", None))[0] in ("open", "on")))
    got = dict(out)
    return np.array([got[(k, t)] for k, t, _ in ask])


def run(diary_roots: list[str], jobs: list[dict], epic_ann: str) -> dict:
    from evaluation.diary_runner import diary_rows
    from evaluation.final_analysis import read_runs
    from evaluation.jobs import rec_id
    from evaluation.recording import load_recording
    from evaluation.state_probes import LastReport, believed, open_labels, probes
    from modules.state_memory import StateMemory, group
    labels, frozen = open_labels(epic_ann), StateMemory().thresholds
    sessions = {rec_id(j["rec"]): j["rec"] for j in jobs if j["rec"]["dataset"] == "EPIC-KITCHENS-100" and "parts" in j["rec"]
                and j["system"] == "states"}
    diaries = {s: read_runs(diary_roots, "diaries", s) for s in ("states", "captions")}
    missing = [f"{s} {r}" for s in diaries for r in sessions if f"{r}__nogap.json" not in diaries[s]]
    if missing:
        raise ValueError(f"{len(missing)} diaries are missing, for example: {missing[:5]}")
    by_rule, hours = {r: {} for r in RULES}, 0.0
    for rid, entry in sorted(sessions.items()):
        rec = load_recording(entry)
        hours += sum(p.length for p in rec.visible) / 3600
        ask = probes(rec, labels)
        if not ask:
            continue
        states, captions = diaries["states"][f"{rid}__nogap.json"], diaries["captions"][f"{rid}__nogap.json"]
        cut = np.array([frozen.get(group(k), 0.5) for k, _, _ in ask])
        beliefs = {"memory": believed(states["windows"], StateMemory(), ask) >= cut,
                   "app": app_beliefs(diary_rows(states), ask),
                   "captions": believed(captions["windows"], LastReport(states=False), ask) >= 0.5}
        for r in RULES:
            by_rule[r][rid] = streams(ask, beliefs[r])
    return {"recordings": len(sessions), "hours": hours,
            "results": {w: {r: score(by_rule[r], hours, w) for r in RULES} for w in WAITS}}


def report(r: dict) -> str:
    lines = ["# \"Left open\" alerts (SE6, amendment A4)", "",
             f"{r['recordings']} long kitchen recordings, {r['hours']:.1f} hours of filmed footage. Only moments whose "
             "state the labels make sure count (as PE2).", ""]
    for w, res in r["results"].items():
        lines += [f"## Alert after {w // 60} minute{'s' if w != 60 else ''} believed open or on", "",
                  "| Belief | alerts | correct | false alarms | false alarms per hour | episodes found | median delay |",
                  "|---|---|---|---|---|---|---|"]
        for rule, x in res.items():
            delay = f"{x['median_delay']:+.0f} s" if x["median_delay"] is not None else "-"
            lines.append(f"| {rule} | {x['alerts']} | {x['correct']} | {x['false']} | {x['false_per_hour']:.1f} | "
                         f"{x['found']} of {x['episodes']} | {delay} |")
        lines.append("")
    return "\n".join(lines)


def main():
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--diaries", nargs="+", required=True)
    ap.add_argument("--jobs", default="evaluation/jobs/test.json")
    ap.add_argument("--epic-ann", default="data/demo")
    ap.add_argument("--out")
    a = ap.parse_args()
    with open(a.jobs) as f:
        r = run(a.diaries, json.load(f)["jobs"], a.epic_ann)
    text = report(r)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
