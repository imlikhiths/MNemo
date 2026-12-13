# evaluation/run_diaries.py
# Run diary jobs on a GPU (Kaggle T4): each job = one system on one recording under one camera-off condition
# (evaluation/jobs.py writes the job files on the laptop). Answers are cached per model under the exact prompt
# (evaluation/diary_runner.py), so a stopped run continues and identical prompts are never asked twice.
#
#   python -m evaluation.run_diaries --jobs jobs.json --roots roots.json --out OUT [--share 0/2] [--claims DIR]
#                                    [--adapter DIR]   our own writer's LoRA adapter, for jobs that name it
#
# Output: OUT/diaries/<system>/<recording>__<nogap|gaps>.json  {job, windows, rows, stats, made_with}
#         OUT/cache/<model>[+lora-<adapter>].jsonl             the prompt cache

import argparse
import json
import os
import time
import traceback

from evaluation.diary_runner import PromptCache, gpu_name, rows_to_json, run_diary, windows_to_json
from evaluation.freeze import stop_unless_frozen
from evaluation.jobs import claim, describer_of, largest_first, rec_id, share
from evaluation.recording import load_recording
from tools.version import made_with


class FakeDescriber:
    """For dry runs (--fake): checks videos, windows and files without a GPU."""

    def __init__(self, model):
        self.model_id = "fake:" + model

    def video_calls(self, clips):
        return ["PLACE: kitchen\nDID: picks up | cup | -" for _ in clips]


def out_path(out: str, job: dict) -> str:
    return os.path.join(out, "diaries", job["system"],
                        f"{rec_id(job['rec'])}__{'gaps' if job['gaps'] else 'nogap'}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--roots", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--share", default="0/1", help="i/n: this run is number i of n that share the recordings")
    ap.add_argument("--claims", help="folder shared by the GPUs of one machine: each takes the next unfinished recording "
                                     "when it is free, instead of a fixed part of the share")
    ap.add_argument("--together", type=int, default=8, help="windows described in one go (styles without a CHECK line)")
    ap.add_argument("--fake", action="store_true", help="dry run without a GPU: a fake model answers every window")
    ap.add_argument("--deadline-min", type=float, default=None,
                    help="no new job starts after this many minutes (Kaggle stops a run at 12 h)")
    ap.add_argument("--adapter", help="folder of our own writer's LoRA adapter (writer/train.py), for jobs with 'adapter'")
    a = ap.parse_args()
    with open(a.jobs) as f:
        jobs = json.load(f)["jobs"]
    stop_unless_frozen(jobs)
    with open(a.roots) as f:
        roots = json.load(f)
    mine = share(jobs, *map(int, a.share.split("/")))
    models = list(dict.fromkeys(describer_of(j) for j in jobs))
    todo = sorted((j for j in jobs if rec_id(j["rec"]) in mine and not os.path.exists(out_path(a.out, j))),
                  key=lambda j: models.index(describer_of(j)))     # one model at a time, otherwise as listed
    needed = sorted({j["adapter"] for j in todo if j.get("adapter")})
    if needed:                                                     # never describe with another adapter than the list's
        from modules.vlm_logger import adapter_fingerprint
        have = adapter_fingerprint(a.adapter) if a.adapter else None
        if len(needed) > 1 or have != needed[0]:
            raise SystemExit(f"these jobs need our writer's adapter {needed}, but --adapter gives {have}: "
                             "attach the right writer notebook output")
    made = made_with()
    print(f"{len(jobs)} jobs, {len(todo)} to run in share {a.share} on {gpu_name()} | {made}", flush=True)

    def mine_now():
        """The jobs in order; with --claims only those of recordings this process takes when it gets to them."""
        if not a.claims:
            yield from todo
            return
        for model, rec in largest_first(todo):
            if claim(a.claims, f"{model}__{rec}"):
                yield from (j for j in todo if describer_of(j) == model and rec_id(j["rec"]) == rec)
    from modules.vlm_logger import VLMDescriber
    describers, caches = {}, {}
    os.makedirs(os.path.join(a.out, "cache"), exist_ok=True)
    t_start, failed = time.time(), 0
    of = "" if a.claims else f"/{len(todo)}"
    for k, job in enumerate(mine_now(), 1):
        if a.deadline_min is not None and (time.time() - t_start) / 60 > a.deadline_min:
            print("DEADLINE: no new job is started; run once more (finished diaries are kept)",
                  flush=True)
            break
        model = describer_of(job)
        if model not in describers:
            describers.clear()                                    # one model in GPU memory at a time
            import gc
            gc.collect()
            adapter = a.adapter if job.get("adapter") else None
            describers[model] = (FakeDescriber(model) if a.fake else
                                 VLMDescriber(model_id=job["model"], adapter=adapter))
        if model not in caches:
            caches[model] = PromptCache(os.path.join(a.out, "cache", model.replace("/", "__") + ".jsonl"))
        cache = caches[model]
        try:
            rec = load_recording(job["rec"], roots, gaps=job["gaps"])
        except FileNotFoundError as e:
            print(f"  [{k}{of}] {job['system']} {job['rec'].get('id')}: MISSING VIDEO {e}", flush=True)
            continue
        try:
            call = None if job["call"] is None else {int(x): bool(v) for x, v in job["call"].items()}
            t0 = time.time()
            ws, rows = run_diary(rec, describers[model], job["style"], call, cache, job["version"], job["frames"], a.together)
            called = [w for w in ws if w["called"]]
            video_s = sum(p.length for p in rec.visible)
            stats = {"windows": len(ws), "calls": len(called), "new_calls": sum(not w["cached"] for w in called),
                     "vlm_seconds": round(sum(w["dt"] for w in called), 1), "video_seconds": round(video_s, 1),
                     "vlm_per_video_second": round(sum(w["dt"] for w in called) / video_s, 3) if video_s else None,
                     "gpu": gpu_name(), "together": a.together, "wall_seconds": round(time.time() - t0, 1)}
            path = out_path(a.out, job)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + ".part", "w") as f:
                json.dump({"job": {x: job[x] for x in job if x != "call"}, "windows": windows_to_json(ws),
                           "rows": rows_to_json(rows), "stats": stats, "made_with": made}, f)
            os.replace(path + ".part", path)
            el = (time.time() - t_start) / 60
            print(f"  [{k}{of}] {job['system']:>18s} {rec.id}{' (gaps)' if job['gaps'] else ''}: "
                  f"{stats['calls']}/{stats['windows']} calls, {stats['new_calls']} new, "
                  f"{stats['vlm_per_video_second']} VLM s/s | {el:.0f} min", flush=True)
        except Exception as e:                    # the other recordings go on; the next run repeats this one
            failed += 1
            print(f"  [{k}{of}] {job['system']} {rec_id(job['rec'])}: FAILED, left for the next run: "
                  f"{type(e).__name__}: {str(e)[:300]}", flush=True)
            traceback.print_exc()
    if failed:
        print(f"{failed} jobs FAILED (see above); run once more to repeat them", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
