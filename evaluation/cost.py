# evaluation/cost.py
# SE3: cost and waiting time (docs/evaluation_plan.md, section 5), for every way of describing and for Mnemo's own
# choice of windows (A5).
#
#   python -m evaluation.cost --diaries RUN [RUN ...] --jobs evaluation/jobs/test.json \
#       --chosen-jobs evaluation/jobs/test-answers.json --out REPORT.md
#
# Cost: Qwen's GPU seconds per second of video (the "dt" of each described window, measured on the T4; for Mnemo only
# the windows our gate chose). Waiting: if the video arrived live, one GPU worker describes the windows in blocks of up
# to 8 consecutive described windows (as they were measured); a block closes when it holds 8 windows or when 32 s of
# video have passed since its first window, so no window waits longer for company than when every window is described.
# A block starts when its last window has ended and the worker is free, and takes the sum of its windows' measured
# times. Delay of a window = the moment its line is written minus the end of its 4 seconds. Styles with the CHECK line
# are described one by one. Assumption (UNVERIFIED): a smaller block costs the same per window as a block of 8.
# Only recordings of sessions (not one-minute clips) are used for the waiting line.

import argparse
import json
import os
from collections import defaultdict

import numpy as np

BLOCK, SPAN_S, LATE_S = 8, 32.0, 60.0
ONE_BY_ONE = ("states-check", "states-neutral")              # the CHECK line needs the previous answer


def blocks(windows: list[dict], size: int = BLOCK, span: float = SPAN_S) -> list[list[dict]]:
    """Described windows (time order) → blocks of at most `size`, each within `span` seconds of video."""
    out, cur = [], []
    for w in windows:
        if cur and (len(cur) == size or w["t"] - cur[0]["t"] >= span):
            out.append(cur)
            cur = []
        cur.append(w)
    return out + ([cur] if cur else [])


def delays(windows: list[dict], size: int = BLOCK) -> np.ndarray:
    """One GPU worker, blocks as above → delay of every described window, in seconds."""
    free, out = 0.0, []
    for b in blocks(windows, size):
        start = max(free, max(w["t"] + w["seconds"] for w in b))
        free = start + sum(w["dt"] for w in b)
        out += [free - (w["t"] + w["seconds"]) for w in b]
    return np.array(out)


def group(entry: dict) -> str:
    if entry["dataset"] == "EPIC-KITCHENS-100":
        return "kitchen sessions" if "parts" in entry else "kitchen clips"
    return {"Charades-Ego": "homes (Charades-Ego)", "ADL": "homes, chest camera (ADL)"}[entry["dataset"]]


def measure(diary_roots: list[str], jobs: list[dict], chosen: dict[str, list[int]]) -> dict:
    """{(group, system): {"gpu_s", "video_s", "delays": [...], "recordings"}}; system "engram-chosen" = the states diary
    restricted to the chosen windows."""
    from evaluation.final_analysis import read_runs
    from evaluation.jobs import rec_id
    out = defaultdict(lambda: {"gpu_s": 0.0, "video_s": 0.0, "delays": [], "recordings": 0})
    systems = sorted({j["system"] for j in jobs})
    runs = {s: read_runs(diary_roots, "diaries", s) for s in systems}
    for j in jobs:
        rid = rec_id(j["rec"])
        d = runs[j["system"]].get(f"{rid}__nogap.json")
        if d is None:
            continue
        variants = [(j["system"], [w for w in d["windows"] if w["called"]])]
        if j["system"] == "states" and j.get("model", "").endswith("4B-Instruct") and j.get("frames", 8) == 8 and rid in chosen:
            keep = set(chosen[rid])
            variants.append(("engram-chosen", [w for w in d["windows"] if w["called"] and w["k"] in keep]))
        for name, ws in variants:
            r = out[(group(j["rec"]), name)]
            r["gpu_s"] += sum(w["dt"] for w in ws)
            r["video_s"] += d["stats"]["video_seconds"]
            r["recordings"] += 1
            if "kitchen clips" != group(j["rec"]):
                r["delays"] += list(delays(ws, 1 if name in ONE_BY_ONE else BLOCK))
    return dict(out)


def report(m: dict) -> str:
    lines = ["# Cost and waiting time (SE3)", "",
             "GPU seconds per second of video on a T4, and the delay of each diary line if the video arrived live "
             "(one GPU, blocks of up to 8 windows; see evaluation/cost.py for the assumptions).", "",
             "| Recordings | System | recordings | GPU s per video s | median delay | 95% delay | largest | over 60 s |",
             "|---|---|---|---|---|---|---|---|"]
    for (g, s), r in sorted(m.items()):
        x = np.array(r["delays"])
        late = f"{np.mean(x > LATE_S):.0%}" if len(x) else "-"
        cells = [f"{np.median(x):.0f} s", f"{np.percentile(x, 95):.0f} s", f"{x.max():.0f} s"] if len(x) else ["-"] * 3
        lines.append(f"| {g} | {s} | {r['recordings']} | {r['gpu_s'] / r['video_s']:.2f} | " + " | ".join(cells) + f" | {late} |")
    return "\n".join(lines) + "\n"


def main():
    from evaluation.jobs import rec_id
    ap = argparse.ArgumentParser()
    ap.add_argument("--diaries", nargs="+", required=True)
    ap.add_argument("--jobs", default="evaluation/jobs/test.json")
    ap.add_argument("--chosen-jobs", default="evaluation/jobs/test-answers.json",
                    help="the answer job file whose jobs carry 'chosen' (evaluation/window_choice.py)")
    ap.add_argument("--out")
    a = ap.parse_args()
    with open(a.jobs) as f:
        jobs = json.load(f)["jobs"]
    chosen = {}
    if os.path.exists(a.chosen_jobs):
        with open(a.chosen_jobs) as f:
            chosen = {rec_id(j["rec"]): j["chosen"] for j in json.load(f)["jobs"] if not j["gaps"] and "chosen" in j}
    text = report(measure(a.diaries, jobs, chosen))
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
