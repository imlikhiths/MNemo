# evaluation/run_answers.py
# Every answering system answers the same questions about the same recordings, on a GPU (Kaggle T4).
#
#   python -m evaluation.run_answers --jobs evaluation/jobs/val-answers.json --diaries DIR --roots roots.json --out OUT
#
#   engram          the diary lines that search finds → the language model; each question in both of its wordings
#   engram-chosen   the same from the diary of the moments our small models choose (job["chosen"], evaluation/window_choice.py)
#   llovi           all caption lines of the asked period → the same language model
#   direct          Qwen looks at pictures of the asked period
#
# Jobs with "typed" (the questions people write, evaluation/typed.py, amendment A3) are asked as a person types them:
# Mnemo through query/ask.py as in the app, the comparison systems with the kind and period read from the same words.
#
# The sizes are fixed before the run (amendment A0.9, evaluation/qa_baselines.py). Should one question not fit on the
# GPU all the same, it alone is asked with fewer pictures or captions ("frames" / "chars" of the answer say how many);
# the next question starts at the full size again. A job that fails anyway is left for the next run, and the others go on.
#
# "Can't tell" is a fixed rule applied to these saved answers afterwards, on the laptop (query/coverage_qa.py), so no GPU
# run has to be repeated when the rule or the intake detector changes. The truth is not in the job file.
# The diaries come from evaluation/run_diaries.py and are written again from the saved answers with today's parser.
#
# Output: OUT/answers/<system>/<recording>__<nogap|gaps>.json  {job, answers, stats, made_with}

import argparse
import dataclasses
import json
import os
import time
import traceback

from evaluation.diary_runner import diary_rows, gpu_name
from evaluation.freeze import stop_unless_frozen
from evaluation.jobs import claim, rec_id, share
from evaluation.qa_baselines import LLOVI_MAX_CHARS, PICTURES, Shots, direct, llovi_prompt
from evaluation.questions import Question
from evaluation.recording import load_recording
from evaluation.window_choice import chosen_diary
from query.coverage_qa import engram_prompt, parse
from tools.version import made_with

SYSTEMS = ("engram", "llovi", "direct")                    # engram-chosen needs jobs with "chosen"
DIARY = {"engram": "states", "engram-chosen": "states", "llovi": "captions"}    # whose diary a system reads (evaluation/jobs.py)
FEWER = (64, 48, 32, 24, 16)                               # "direct", when a question does not fit on the GPU
MAX_TOKENS = 60
TOGETHER = 4
MIN_LLOVI_CHARS = 5_000


class FakeModel:
    """For dry runs (--fake): checks every file and prompt without a GPU."""

    def __init__(self, model_id="fake"):
        self.model_id, self.prompts = model_id, []

    def chats(self, prompts, max_new_tokens=MAX_TOKENS):
        self.prompts += prompts
        return ["YES, at 09:10:00." if i % 2 else "NO." for i in range(len(prompts))]

    def look(self, images, labels, prompt, max_new_tokens=MAX_TOKENS):
        return f"CAN'T TELL ({len(images)} pictures)"

    def chat(self, prompt, max_new_tokens=MAX_TOKENS):
        return self.chats([prompt], max_new_tokens)[0]


def out_path(out: str, system: str, job: dict) -> str:
    return os.path.join(out, "answers", system, f"{rec_id(job['rec'])}__{'gaps' if job['gaps'] else 'nogap'}.json")


def in_groups(model, prompts: list[str], together: int) -> list[tuple[str, float]]:
    """[(answer, seconds)] in the order of the prompts. Prompts of similar length are answered together."""
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: dict[int, tuple] = {}
    for g in range(0, len(order), together):
        ids = order[g:g + together]
        t0 = time.time()
        texts = model.chats([prompts[i] for i in ids], max_new_tokens=MAX_TOKENS)
        dt = (time.time() - t0) / len(ids)
        out |= {i: (text, dt) for i, text in zip(ids, texts, strict=True)}
    return [out[i] for i in range(len(prompts))]


def answer_text(system: str, questions: list[Question], rows: list[dict], model, embedder, together: int) -> list[dict]:
    """Mnemo: each question in both of its wordings, `together` at a time."""
    if system == "llovi":
        return answer_llovi(questions, rows, model)[0]
    asked, prompts, used = [], [], []
    for q in questions:
        for w, text in enumerate([q.text, q.other_words] if q.other_words else [q.text]):
            p, n = engram_prompt(dataclasses.replace(q, text=text), rows, embedder)
            asked.append((q, w))
            prompts.append(p)
            used.append(n)
    return [{"id": q.id, "wording": w, "raw": raw, "lines": n, "seconds": round(dt, 2), **parse(raw, q.kind)}
            for (q, w), n, (raw, dt) in zip(asked, used, in_groups(model, prompts, together))]


def _out_of_memory():
    import torch
    return torch.OutOfMemoryError


def _free_memory():
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def answer_llovi(questions: list[Question], rows: list[dict], model,
                 max_chars: int = LLOVI_MAX_CHARS) -> tuple[list[dict], int]:
    """All caption lines of the asked period, one question at a time (long prompts: nothing is padded).
    → (answers, the smallest limit used). A prompt too long for the GPU: half as many characters for this question."""
    oom, out, smallest = _out_of_memory(), [], max_chars
    for q in questions:
        chars = max_chars
        while True:
            p, n = llovi_prompt(q, rows, chars)
            t0 = time.time()
            try:
                raw = model.chats([p], max_new_tokens=MAX_TOKENS)[0]
                break
            except oom:
                if chars // 2 < MIN_LLOVI_CHARS:
                    raise
                chars //= 2
                smallest = min(smallest, chars)
                print(f"  {q.id}: the caption lines do not fit on the GPU, using at most {chars:,} characters", flush=True)
            _free_memory()                                    # outside "except", so that the failed try is freed first
        out.append({"id": q.id, "wording": 0, "raw": raw, "lines": n, "chars": len(p),
                    "seconds": round(time.time() - t0, 2), **parse(raw, q.kind)})
    return out, smallest


def answer_pictures(questions: list[Question], rec, model) -> tuple[list[dict], int]:
    """→ (answers, the most pictures a question got). Too many for the GPU: fewer for this question only."""
    oom, shots, out = _out_of_memory(), Shots(rec), []
    for q in questions:
        frames = PICTURES
        while True:
            t0 = time.time()
            try:
                a = direct(q, shots, model, frames)
                break
            except oom:
                smaller = [n for n in FEWER if n < frames]
                if not smaller:
                    raise
                print(f"  {q.id}: the pictures do not fit on the GPU, using at most {smaller[0]}", flush=True)
                frames = smaller[0]
            _free_memory()                                    # outside "except", so that the failed try is freed first
        out.append({"id": q.id, "seconds": round(time.time() - t0, 2), **a})
    return out, max((a["frames"] for a in out), default=0)


def answer_typed(system: str, job: dict, rec, rows: list[dict] | None, model, embedder) -> tuple[list[dict], int | None]:
    """The questions people write (evaluation/typed.py). rec: with the video files for direct. rows: the system's diary
    lines (None for direct). → (answers, the most pictures or the fewest caption characters used)."""
    from evaluation import typed as T
    items = job["questions"]
    if system in ("engram", "engram-chosen"):
        return T.answer_mnemo(items, rec, rows, model, embedder), None
    oom, out = _out_of_memory(), []
    shots = Shots(rec) if system == "direct" else None
    size = PICTURES if system == "direct" else LLOVI_MAX_CHARS
    used = 0 if system == "direct" else size
    for q in items:
        kind, tq = T.read_question(q["id"], q["text"], rec, rows or ())
        limit = size
        while True:
            t0 = time.time()
            try:
                if system == "direct":
                    if kind in T.FREE:
                        words, n = T.free_pictures(tq, shots, model, limit)
                        a = {"answer": "free", "parsed": True, "words": words, "frames": n}
                    else:
                        a = direct(tq, shots, model, limit)
                else:
                    if kind in T.FREE:
                        words, n = T.free_captions(tq, rows, model, limit)
                        a = {"answer": "free", "parsed": True, "words": words, "chars": n}
                    else:
                        p, _ = llovi_prompt(tq, rows, limit)
                        raw = model.chats([p], max_new_tokens=MAX_TOKENS)[0]
                        a = {"raw": raw, "chars": len(p), **parse(raw, tq.kind)}
                break
            except oom:
                smaller = [n for n in FEWER if n < limit] if system == "direct" else [limit // 2] * (limit // 2 >= MIN_LLOVI_CHARS)
                if not smaller:
                    raise
                limit = smaller[0]
                print(f"  {q['id']}: too large for the GPU, using at most {limit}", flush=True)
            _free_memory()                                    # outside "except", so that the failed try is freed first
        used = max(used, a.get("frames") or 0) if system == "direct" else min(used, limit)
        out.append({"id": q["id"], "wording": 0, "kind": kind, "since": tq.since, "until": tq.asked_at,
                    "seconds": round(time.time() - t0, 2), **a})
    return out, used


def _reset_peak():
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _peak_gb() -> float | None:
    import torch
    return round(torch.cuda.max_memory_allocated() / 1e9, 1) if torch.cuda.is_available() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--diaries", required=True, help="folder with diaries/<system>/ (output of evaluation.run_diaries)")
    ap.add_argument("--roots", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--share", default="0/1", help="i/n: this run is number i of n that share the recordings")
    ap.add_argument("--claims", help="folder shared by the GPUs of one machine: each takes the next job when it is free")
    ap.add_argument("--systems", help="default: those the job file names, or engram, llovi and direct")
    ap.add_argument("--together", type=int, default=TOGETHER, help="questions answered in one go")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--fake", action="store_true", help="dry run without a GPU: a fake model answers everything")
    ap.add_argument("--deadline-min", type=float, default=None)
    a = ap.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")     # before the first GPU memory
    with open(a.jobs) as f:
        spec = json.load(f)
    jobs, systems = spec["jobs"], a.systems.split(",") if a.systems else spec.get("systems", list(SYSTEMS))
    stop_unless_frozen(jobs)
    with open(a.roots) as f:
        roots = json.load(f)
    mine = share(jobs, *map(int, a.share.split("/")))
    todo = [(s, j) for j in sorted(jobs, key=lambda j: -len(j["questions"])) for s in systems
            if rec_id(j["rec"]) in mine and not os.path.exists(out_path(a.out, s, j))]
    made = made_with()
    print(f"{len(todo)} to run in share {a.share} on {gpu_name()} | {made}", flush=True)
    if a.fake:
        model, embedder = FakeModel(a.model), None
    else:
        from modules.text_embed import TextEmbedder
        from modules.vlm_logger import VLMDescriber
        model, embedder = VLMDescriber(model_id=a.model), TextEmbedder(device="cpu")
    t_start, failed = time.time(), 0
    mine_now = ((s, j) for s, j in todo if not a.claims or claim(a.claims, os.path.relpath(out_path(a.out, s, j), a.out)))
    for k, (system, job) in enumerate(mine_now, 1):
        if a.deadline_min is not None and (time.time() - t_start) / 60 > a.deadline_min:
            print("DEADLINE: no new job is started; run once more (finished answers are kept)", flush=True)
            break
        typed = job.get("typed", False)
        qs = [] if typed else [Question(**dict(q, truth="", events=[])) for q in job["questions"]]
        name = f"{system:>7s} {rec_id(job['rec'])}{' (gaps)' if job['gaps'] else ''}"
        t0, frames, chars = time.time(), None, None
        _reset_peak()
        try:
            if system == "direct":
                rec = load_recording(job["rec"], roots, gaps=job["gaps"])
                answers, frames = answer_typed(system, job, rec, None, model, embedder) if typed else answer_pictures(qs, rec, model)
            else:
                path = os.path.join(a.diaries, "diaries", DIARY[system], f"{rec_id(job['rec'])}__nogap.json")
                if not os.path.exists(path):
                    print(f"  [{k}] {name}: MISSING DIARY {path}", flush=True)
                    continue
                with open(path) as f:
                    diary = json.load(f)
                rows = chosen_diary(diary, job["chosen"]) if system == "engram-chosen" else diary_rows(diary)
                if job["gaps"]:                                       # lines from windows that were not filmed are left out
                    off = load_recording(job["rec"], gaps=True).off_intervals()
                    rows = [r for r in rows if not any(r["t"] < b and x < r["t_end"] for x, b in off)]
                if typed:
                    answers, chars = answer_typed(system, job, load_recording(job["rec"]), rows, model, embedder)
                elif system == "llovi":
                    answers, chars = answer_llovi(qs, rows, model)
                else:
                    answers = answer_text(system, qs, rows, model, embedder, a.together)
        except Exception as e:                                        # the other jobs go on; the next run repeats this one
            failed += 1
            print(f"  [{k}] {name}: FAILED, left for the next run: {type(e).__name__}: {str(e)[:300]}", flush=True)
            traceback.print_exc()
            _free_memory()
            continue
        path = out_path(a.out, system, job)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        stats = {"answers": len(answers), "seconds": round(time.time() - t0, 1), "gpu": gpu_name(),
                 "readable": sum(x["parsed"] for x in answers), "frames": frames, "chars": chars, "peak_gb": _peak_gb()}
        with open(path + ".part", "w") as f:
            json.dump({"job": {x: job[x] for x in job if x not in ("questions", "chosen")}, "model": a.model, "answers": answers,
                       "stats": stats, "made_with": made}, f)
        os.replace(path + ".part", path)
        print(f"  [{k}] {name}: {stats['answers']} answers, {stats['readable']} readable, {stats['seconds']:.0f} s, "
              f"{stats['peak_gb']} GB", flush=True)
    if failed:
        print(f"{failed} jobs FAILED (see above); run once more to repeat them", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
