# evaluation/run_answers.py
# Every answering system answers the same questions about the same recordings, on a GPU (Kaggle T4).
#
#   python -m evaluation.run_answers --jobs evaluation/jobs/val-answers.json --diaries DIR --roots roots.json --out OUT
#
#   engram   the diary lines that search finds → the language model; each question in both of its wordings
#   llovi    all caption lines of the asked period → the same language model
#   direct   Qwen looks at pictures of the asked period
#
# What does not fit on the GPU is made smaller and the size that fits is kept from then on (gate G3): fewer pictures for
# "direct", half as many caption characters for "llovi". A job that fails anyway is left for the next run, and the
# other jobs go on.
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
from evaluation.jobs import claim, rec_id, share
from evaluation.qa_baselines import LLOVI_MAX_CHARS, Shots, direct, llovi_prompt
from evaluation.questions import Question
from evaluation.recording import load_recording
from query.coverage_qa import engram_prompt, parse
from tools.version import made_with

SYSTEMS = ("engram", "llovi", "direct")
DIARY = {"engram": "states", "llovi": "captions"}          # whose diary a system reads (evaluation/jobs.py)
FRAME_COUNTS = (96, 64, 48, 32)                            # gate G3: the largest that fits on the GPU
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
    → (answers, characters that fit). A prompt too long for the GPU: half as many characters from then on."""
    oom, out = _out_of_memory(), []
    for q in questions:
        while True:
            p, n = llovi_prompt(q, rows, max_chars)
            t0 = time.time()
            try:
                raw = model.chats([p], max_new_tokens=MAX_TOKENS)[0]
                break
            except oom:
                if max_chars // 2 < MIN_LLOVI_CHARS:
                    raise
                max_chars //= 2
                print(f"  the caption lines do not fit on the GPU, using at most {max_chars:,} characters", flush=True)
            _free_memory()                                    # outside "except", so that the failed try is freed first
        out.append({"id": q.id, "wording": 0, "raw": raw, "lines": n, "chars": len(p),
                    "seconds": round(time.time() - t0, 2), **parse(raw, q.kind)})
    return out, max_chars


def answer_pictures(questions: list[Question], rec, model, frames: int) -> tuple[list[dict], int]:
    """→ (answers, number of pictures per question). Too many for the GPU: the next smaller number is used from then on."""
    oom, shots, out = _out_of_memory(), Shots(rec), []
    for q in questions:
        while True:
            t0 = time.time()
            try:
                a = direct(q, shots, model, frames)
                break
            except oom:
                smaller = [n for n in FRAME_COUNTS if n < frames]
                if not smaller:
                    raise
                print(f"  {frames} pictures do not fit on the GPU, using {smaller[0]}", flush=True)
                frames = smaller[0]
            _free_memory()                                    # outside "except", so that the failed try is freed first
        out.append({"id": q.id, "seconds": round(time.time() - t0, 2), **a})
    return out, frames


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
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--frames", type=int, default=FRAME_COUNTS[0], help="pictures per question for 'direct'")
    ap.add_argument("--llovi-chars", type=int, default=LLOVI_MAX_CHARS, help="caption characters per question for 'llovi'")
    ap.add_argument("--together", type=int, default=TOGETHER, help="questions answered in one go")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--fake", action="store_true", help="dry run without a GPU: a fake model answers everything")
    ap.add_argument("--deadline-min", type=float, default=None)
    a = ap.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")     # before the first GPU memory
    with open(a.jobs) as f:
        jobs = json.load(f)["jobs"]
    with open(a.roots) as f:
        roots = json.load(f)
    mine = share(jobs, *map(int, a.share.split("/")))
    todo = [(s, j) for j in sorted(jobs, key=lambda j: -len(j["questions"])) for s in a.systems.split(",")
            if rec_id(j["rec"]) in mine and not os.path.exists(out_path(a.out, s, j))]
    made = made_with()
    print(f"{len(todo)} to run in share {a.share} on {gpu_name()} | {made}", flush=True)
    if a.fake:
        model, embedder = FakeModel(a.model), None
    else:
        from modules.text_embed import TextEmbedder
        from modules.vlm_logger import VLMDescriber
        model, embedder = VLMDescriber(model_id=a.model), TextEmbedder(device="cpu")
    t_start, frames, chars, failed = time.time(), a.frames, a.llovi_chars, 0
    mine_now = ((s, j) for s, j in todo if not a.claims or claim(a.claims, os.path.relpath(out_path(a.out, s, j), a.out)))
    for k, (system, job) in enumerate(mine_now, 1):
        if a.deadline_min is not None and (time.time() - t_start) / 60 > a.deadline_min:
            print("DEADLINE: no new job is started; run once more (finished answers are kept)", flush=True)
            break
        qs = [Question(**dict(q, truth="", events=[])) for q in job["questions"]]
        name = f"{system:>7s} {rec_id(job['rec'])}{' (gaps)' if job['gaps'] else ''}"
        t0 = time.time()
        _reset_peak()
        try:
            if system == "direct":
                rec = load_recording(job["rec"], roots, gaps=job["gaps"])
                answers, frames = answer_pictures(qs, rec, model, frames)
            else:
                path = os.path.join(a.diaries, "diaries", DIARY[system], f"{rec_id(job['rec'])}__nogap.json")
                if not os.path.exists(path):
                    print(f"  [{k}] {name}: MISSING DIARY {path}", flush=True)
                    continue
                with open(path) as f:
                    rows = diary_rows(json.load(f))
                if job["gaps"]:                                       # lines from windows that were not filmed are left out
                    off = load_recording(job["rec"], gaps=True).off_intervals()
                    rows = [r for r in rows if not any(r["t"] < b and x < r["t_end"] for x, b in off)]
                if system == "llovi":
                    answers, chars = answer_llovi(qs, rows, model, chars)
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
                 "readable": sum(x["parsed"] for x in answers), "frames": frames if system == "direct" else None,
                 "chars": chars if system == "llovi" else None, "peak_gb": _peak_gb()}
        with open(path + ".part", "w") as f:
            json.dump({"job": {x: job[x] for x in job if x != "questions"}, "model": a.model, "answers": answers,
                       "stats": stats, "made_with": made}, f)
        os.replace(path + ".part", path)
        print(f"  [{k}] {name}: {stats['answers']} answers, {stats['readable']} readable, {stats['seconds']:.0f} s, "
              f"{stats['peak_gb']} GB", flush=True)
    if failed:
        print(f"{failed} jobs FAILED (see above); run once more to repeat them", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
