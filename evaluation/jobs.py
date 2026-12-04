# evaluation/jobs.py
# Job files for evaluation/run_diaries.py, written on the laptop from the frozen sets (and, for gated systems, the
# window decisions of evaluation/selectors.py), and how several GPUs share them.
#
#   python -m evaluation.jobs g0      gate G0, the prompt: every window, lines-v3 vs lines-v6
#   python -m evaluation.jobs val     validation answers without the CHECK line (state memory, gate G2, speed)
#
# A job: {"rec": set entry, "gaps": bool, "system": name, "style": prompt style, "call": {k: bool} | null,
#         "model": VLM id, "frames": frames per window, "version": prompt version}

import argparse
import json
import os
from collections import Counter

import config as C
from evaluation.diary_runner import CHECK_STYLES
from evaluation.sets import SETS_DIR

MODEL_4B = "Qwen/Qwen3-VL-4B-Instruct"
MODEL_2B = "Qwen/Qwen3-VL-2B-Instruct"
JOBS_DIR = os.path.join(C.ROOT, "evaluation", "jobs")


def load_set(name: str) -> list[dict]:
    with open(os.path.join(SETS_DIR, f"{name}.json")) as f:
        return json.load(f)


def validation_recordings() -> list[dict]:
    return (load_set("epic_val_clips") + [s for s in load_set("epic_sessions") if s["role"] == "val"]
            + [s for s in load_set("charades_sessions") if s["role"] == "val"])


def job(rec: dict, system: str, style: str, version: str, call=None, gaps=False, model=MODEL_4B,
        frames=C.VLM_FRAMES) -> dict:
    return {"rec": rec, "gaps": gaps, "system": system, "style": style, "call": call, "model": model,
            "frames": frames, "version": version}


def g0_jobs() -> list[dict]:
    """Gate G0 (the prompt): every window, state memory with CHECK, lines-v3 and lines-v6, on the validation EPIC
    clips and the validation Charades-Ego sessions (analysis plan, section 8)."""
    recs = load_set("epic_val_clips") + [s for s in load_set("charades_sessions") if s["role"] == "val"]
    return [job(r, f"every-window-{v}", "states", v) for r in recs for v in ("lines-v3", "lines-v6")]


def val_jobs() -> list[dict]:
    """Every validation recording, every window, with the chosen prompt. The most important answers first: a run that
    has to stop early still has them complete."""
    recs, v = validation_recordings(), "lines-v3"
    sessions = [r for r in recs if "parts" in r and r["dataset"] == "EPIC-KITCHENS-100"]        # g0 did not have these
    return ([job(r, "states", "states-nocheck", v) for r in recs]
            + [job(r, "captions", "actions", v) for r in recs]
            + [job(r, "states-check", "states", v) for r in sessions]
            + [job(r, "states-4-frames", "states-nocheck", v, frames=4) for r in recs]
            + [job(r, "states-2b", "states-nocheck", v, model=MODEL_2B) for r in recs])


# ── sharing ──

def rec_id(rec: dict) -> str:
    return rec.get("id") or f"epic_{rec['name']}"


def _work(j: dict) -> float:
    """Expected GPU time of a job, in seconds of video. A style with a CHECK line answers one window at a time, which
    takes about three times as long."""
    described = sum(j["call"].values()) / len(j["call"]) if j["call"] else 1.0
    seconds = j["rec"].get("recorded_s") or j["rec"].get("length") or 1800.0              # ADL: about half an hour
    return seconds * described * (3 if j["style"] in CHECK_STYLES else 1)


def share(jobs: list[dict], i: int, n: int) -> set[str]:
    """The recordings GPU i of n works on, split so that all of them finish at about the same time: longest first, each
    to the GPU with the least work so far. A recording never has two GPUs, because its systems reuse each other's answers."""
    answers: dict[tuple, float] = {}
    for j in jobs:                                      # the same question about the same window is answered only once
        key = (rec_id(j["rec"]), j["style"], j["version"], j["model"], j["frames"])
        answers[key] = max(answers.get(key, 0.0), _work(j))
    recs = Counter()
    for key, w in answers.items():
        recs[key[0]] += w
    load, mine = [0.0] * n, set()
    for r, w in sorted(recs.items(), key=lambda x: (-x[1], x[0])):
        g = load.index(min(load))
        load[g] += w
        if g == i:
            mine.add(r)
    return mine


def main():
    stages = {"g0": g0_jobs, "val": val_jobs}
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=stages)
    a = ap.parse_args()
    jobs, path = stages[a.stage](), os.path.join(JOBS_DIR, f"{a.stage}.json")
    with open(path, "w") as f:
        json.dump({"stage": a.stage, "jobs": jobs}, f)
    print(f"{a.stage}: {len(jobs)} jobs on {len({rec_id(j['rec']) for j in jobs})} recordings → {path}")


if __name__ == "__main__":
    main()
