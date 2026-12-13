# evaluation/jobs.py
# Job files for evaluation/run_diaries.py, written on the laptop from the frozen sets (and, for gated systems, the
# window decisions of evaluation/selectors.py), and how several GPUs share them: Kaggle accounts get fixed shares
# (share), and the GPUs of one account take the next unfinished recording whenever they are free (claim).
#
#   python -m evaluation.jobs g0      gate G0, the prompt: every window, lines-v3 vs lines-v6
#   python -m evaluation.jobs val     validation answers without the CHECK line (state memory, gate G2, speed)
#   python -m evaluation.jobs val-answers   every answering system on the validation questions (evaluation/run_answers.py)
#   python -m evaluation.jobs val-rehearsal    before the final tests: the two systems whose code changed after the last
#                                              validation run (A0.19), on the same questions; afterwards add the chosen
#                                              windows with python -m evaluation.window_choice
#   python -m evaluation.jobs writer-teacher   the original Qwen describes every window of the training recordings of
#                                              our own diary writer (writer/data.py)
#   python -m evaluation.jobs val-writer   our own diary writer on exactly the validation jobs of the original
#                                          ("states" in val): the decision of amendment A0.8
#   python -m evaluation.jobs test            THE FINAL TEST: every diary of the test recordings (analysis plan, section 5)
#   python -m evaluation.jobs test-answers    THE FINAL TEST: every answering system on the questions made by rules;
#                                             afterwards add the chosen windows with python -m evaluation.window_choice
#
# A job: {"rec": set entry, "gaps": bool, "system": name, "style": prompt style, "call": {k: bool} | null,
#         "model": VLM id, "frames": frames per window, "version": prompt version
#         [, "adapter": fingerprint of our own writer's LoRA adapter (modules.vlm_logger.adapter_fingerprint)]}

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
WRITER_ADAPTER = "74c188d30c8c"      # our own diary writer, trained on Kaggle on 7 Dec 2026 (TODO D4, code 4743784)


def load_set(name: str) -> list[dict]:
    with open(os.path.join(SETS_DIR, f"{name}.json")) as f:
        return json.load(f)


def validation_recordings() -> list[dict]:
    return (load_set("epic_val_clips") + [s for s in load_set("epic_sessions") if s["role"] == "val"]
            + [s for s in load_set("charades_sessions") if s["role"] == "val"])


def describer_of(j: dict) -> str:
    """The model that answers a job: the VLM, with our writer's adapter when the job has one (its answers are its own)."""
    return j["model"] + (f"+lora-{j['adapter']}" if j.get("adapter") else "")


def job(rec: dict, system: str, style: str, version: str, call=None, gaps=False, model=MODEL_4B,
        frames=C.VLM_FRAMES, adapter=None) -> dict:
    out = {"rec": rec, "gaps": gaps, "system": system, "style": style, "call": call, "model": model,
           "frames": frames, "version": version}
    if adapter:
        out["adapter"] = adapter
    return out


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


def val_writer_jobs() -> list[dict]:
    """Amendment A0.8: our own writer on the same 44 validation recordings, every window, the same prompt, frames and
    model as the original ("states" in val_jobs); only the adapter differs."""
    return [job(r, "states-writer", "states-nocheck", "lines-v3", adapter=WRITER_ADAPTER) for r in validation_recordings()]


def test_recordings() -> dict[str, list[dict]]:
    """The test sets of the analysis plan (section 2): T1 kitchen clips, T2 kitchen sessions, T3 ADL, T4 Charades-Ego."""
    sets = {"T1": "epic_test_clips", "T2": "epic_sessions", "T3": "adl_sessions", "T4": "charades_sessions"}
    return {t: [e for e in load_set(name) if e["role"] == "test"] for t, name in sets.items()}


def test_jobs() -> list[dict]:
    """Every diary the endpoints need, the most important first: the diary of every window on all test recordings (all
    of ENGRAM, and by choosing from it ENGRAM-chosen and every rule that chooses windows, SE1), the captions (LLoVi-style
    answers, PE2), the two CHECK prompts on T2 (PE2), and the smaller and cheaper describers on T1 (SE7)."""
    t, v = test_recordings(), "lines-v3"
    everything = [r for name in ("T4", "T3", "T2", "T1") for r in t[name]]
    return ([job(r, "states", "states-nocheck", v) for r in everything]
            + [job(r, "captions", "actions", v) for r in everything]
            + [job(r, "states-check", "states", v) for r in t["T2"]]
            + [job(r, "states-neutral", "states-neutral", v) for r in t["T2"]]
            + [job(r, "states-4-frames", "states-nocheck", v, frames=4) for r in t["T1"]]
            + [job(r, "states-2b", "states-nocheck", v, model=MODEL_2B) for r in t["T1"]])


ASK = ("id", "rec", "topic", "family", "kind", "text", "other_words", "asked_at", "since")


def writer_teacher_jobs() -> list[dict]:
    """Every window of the writer's training recordings, with the diary's prompt (TODO D4)."""
    from writer.data import training_recordings
    return [job(r, "teacher", "states-nocheck", "lines-v3") for r in training_recordings()]


def answer_jobs(recs: list[dict], epic_ann: str = "data/demo", charades_ann: str = "data/charades_ann/CharadesEgo",
                adl_ann: str = os.path.expanduser("~/Documents/Engram/datasets/ADL/ADL_annotations")) -> list[dict]:
    """One job per recording and camera-off condition. The questions are made here from the labels, and only what is
    asked goes into the file: the truth stays on the laptop (evaluation.questions rebuilds it)."""
    from evaluation.questions import plausible_pairs, questions_for
    roots, pairs = {"epic_ann": epic_ann, "charades_ann": charades_ann, "adl_ann": adl_ann}, plausible_pairs(epic_ann)
    out = []
    for r in recs:
        qs = [{k: q.to_json()[k] for k in ASK} for q in questions_for(r, roots, pairs)]
        out += [{"rec": r, "gaps": gaps, "model": MODEL_4B, "questions": qs} for gaps in (False, True)]
    return out


def val_answer_jobs() -> list[dict]:
    """The validation sessions: EPIC (actions) and Charades-Ego (medicine, drinking, eating)."""
    return answer_jobs([s for s in load_set("epic_sessions") + load_set("charades_sessions") if s["role"] == "val"])


def val_rehearsal_jobs() -> list[dict]:
    """The questions of val_answer_jobs again (SYSTEMS below says who answers them)."""
    return val_answer_jobs()


def test_answer_jobs() -> list[dict]:
    """T2 (kitchen actions), T3 and T4 (medicine, drinking, eating), each with and without camera-off time."""
    t = test_recordings()
    return answer_jobs(t["T4"] + t["T3"] + t["T2"])


SYSTEMS = {"test-answers": ["engram", "engram-chosen", "llovi", "direct"], "val-answers": ["engram", "llovi", "direct"], "val-rehearsal": ["engram-chosen", "direct"]}


# ── sharing ──

def rec_id(rec: dict) -> str:
    return rec.get("id") or f"epic_{rec['name']}"


def _work(j: dict) -> float:
    """Expected GPU time of a job, in seconds of video. A style with a CHECK line answers one window at a time, which
    takes about three times as long. Answering: about 10 s per question and system, plus reading the video once."""
    r = j["rec"]
    seconds = r.get("recorded_s") or r.get("length") or r.get("timeline_s") or 1800.0     # ADL: about half an hour
    if "questions" in j:
        return 10.0 * len(j["questions"]) + 0.05 * seconds
    described = sum(j["call"].values()) / len(j["call"]) if j["call"] else 1.0
    return seconds * described * (3 if j["style"] in CHECK_STYLES else 1)


def share(jobs: list[dict], i: int, n: int) -> set[str]:
    """The recordings GPU i of n works on, split so that all of them finish at about the same time: longest first, each
    to the GPU with the least work so far. A recording never has two GPUs, because its systems reuse each other's answers."""
    answers: dict[tuple, float] = {}
    for j in jobs:                                      # the same question about the same window is answered only once
        key = (rec_id(j["rec"]), j.get("style"), j.get("version"), describer_of(j), j.get("frames"), j.get("gaps"))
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


def claim(folder: str, name: str) -> bool:
    """For GPUs of one machine that share a list: True for the first process that asks for `name`, False for the others."""
    os.makedirs(folder, exist_ok=True)
    try:
        os.close(os.open(os.path.join(folder, name.replace("/", "__")), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def largest_first(jobs: list[dict]) -> list[tuple[str, str]]:
    """(describer, recording) pairs: one describer after the other, and for each the recordings with the most work
    first, so that the last ones to finish are short."""
    work: Counter = Counter()
    for j in jobs:
        work[(describer_of(j), rec_id(j["rec"]))] += _work(j)
    models = list(dict.fromkeys(describer_of(j) for j in jobs))
    return sorted(work, key=lambda mr: (models.index(mr[0]), -work[mr], mr[1]))


def main():
    stages = {"g0": g0_jobs, "val": val_jobs, "val-answers": val_answer_jobs, "writer-teacher": writer_teacher_jobs,
              "val-writer": val_writer_jobs, "val-rehearsal": val_rehearsal_jobs,
              "test": test_jobs, "test-answers": test_answer_jobs}
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=stages)
    a = ap.parse_args()
    jobs, path = stages[a.stage](), os.path.join(JOBS_DIR, f"{a.stage}.json")
    with open(path, "w") as f:
        json.dump({"stage": a.stage, "kind": "answers" if a.stage in SYSTEMS else "diaries",
                   **({"systems": SYSTEMS[a.stage]} if a.stage in SYSTEMS else {}), "jobs": jobs}, f)
    print(f"{a.stage}: {len(jobs)} jobs on {len({rec_id(j['rec']) for j in jobs})} recordings → {path}")


if __name__ == "__main__":
    main()
