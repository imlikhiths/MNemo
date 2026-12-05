# evaluation/diary_runner.py
# Builds one diary for one system on one recording, with the system's OWN VLM calls (analysis plan, section 3).
#
# A system = which windows are described (`call`, None = every window) + the prompt style:
#   actions          actions only, no state memory                          (Captions)
#   states           states + state memory + the CHECK line                 (Every window, ENGRAM, selectors)
#   states-neutral   the same, CHECK worded neutrally                       (CHECK bias test, PE2)
#   states-nocheck   states + state memory, no CHECK line                   (CHECK bias test, PE2)
# The CHECK line depends on what the state memory believes, which depends on which earlier windows were
# described. So outputs are shared between systems only when the WHOLE prompt is identical: the cache key is the
# model, frame size, recording, window, the exact frame times and the exact prompt text.

import hashlib
import json
import os
import time
from datetime import datetime

import config as C
from evaluation.recording import WINDOW_S, windows
from modules.vlm_logger import StateTracker, build_prompt, ingest, replay

CHECK_STYLES = ("states", "states-neutral")
STYLES = ("actions", "states-nocheck") + CHECK_STYLES
CHECK_NEUTRAL = """
CHECK: for each of these, if it is visible in the LAST frame, write a STATE line with its state: {objects}."""


def prompt_text(style: str, n: int, sec: float, check: list[str], version: str) -> str:
    if style == "actions":
        return build_prompt(n, sec, track_states=False, version=version)
    if style == "states-nocheck" or not check:
        return build_prompt(n, sec, track_states=True, check=None, version=version)
    if style == "states":
        return build_prompt(n, sec, track_states=True, check=check, version=version)
    if style == "states-neutral":
        return build_prompt(n, sec, track_states=True, check=None, version=version) + \
            CHECK_NEUTRAL.format(objects=", ".join(check))
    raise ValueError(style)


def cache_key(model_id: str, frame_w: int, rec_id: str, k: int, frame_times: list[float], prompt: str) -> str:
    blob = json.dumps([model_id, frame_w, rec_id, k, [round(t, 3) for t in frame_times], prompt])
    return hashlib.sha1(blob.encode()).hexdigest()


class PromptCache:
    """key → {"text", "dt", "gpu"}, kept in a JSON-lines file so a stopped run continues where it stopped."""

    def __init__(self, path: str | None):
        self.path, self.d = path, {}
        if path and os.path.exists(path):
            with open(path) as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        self.d[r["key"]] = r

    def get(self, key: str) -> dict | None:
        return self.d.get(key)

    def put(self, key: str, text: str, dt: float, gpu: str):
        r = {"key": key, "text": text, "dt": dt, "gpu": gpu}
        self.d[key] = r
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(r) + "\n")


def gpu_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:                                         # noqa: BLE001 (no torch on a test machine)
        return "cpu"


def run_diary(rec, describer, style: str, call: dict | None, cache: PromptCache, version: str,
              n_frames: int = C.VLM_FRAMES, together: int = 1, verbose: bool = False):
    """→ (windows, rows). windows: one dict per window with at least 2 frames: k, t, seconds, n, called, check,
    text, dt (VLM seconds, also for answers taken from the cache), cached. rows: the diary (modules.vlm_logger).
    describer.model_id is part of the cache key, so a 2B and a 4B run never share answers.
    together: windows described in one go (their dt is the shared time divided by their number). With a CHECK line the
    next question depends on the last answer, so those styles always go one by one."""
    assert style in STYLES, style
    asks = style in CHECK_STYLES
    tracker = StateTracker() if asks else None
    out, rows, waiting, gpu = [], [], [], gpu_name()

    def describe_waiting():
        if not waiting:
            return
        t0 = time.time()
        texts = describer.video_calls([(images, w["seconds"], prompt) for w, images, prompt, _ in waiting])
        dt = (time.time() - t0) / len(waiting)
        for (w, _, _, key), text in zip(waiting, texts, strict=True):
            cache.put(key, text, dt, gpu)
            w.update(text=text, dt=dt)
            if verbose:
                print(f"  [{w['t']:7.1f}s] {dt:4.1f}s | {text[:90]!r}", flush=True)
        waiting.clear()

    for k, fs in windows(rec, fps=n_frames / WINDOW_S):
        w = {"k": k, "t": fs[0].t, "ts": fs[0].ts, "seconds": fs[-1].t - fs[0].t + WINDOW_S / n_frames, "n": len(fs),
             "called": call is None or bool(call.get(k, False)), "check": [], "text": None, "dt": 0.0,
             "cached": False}
        out.append(w)
        if not w["called"]:
            continue
        if asks:
            w["check"] = tracker.to_check(w["ts"])
        prompt = prompt_text(style, len(fs) + len(fs) % 2, w["seconds"], w["check"], version)     # frames go in pairs
        key = cache_key(describer.model_id, C.VLM_FRAME_W, rec.id, k, [f.t for f in fs], prompt)
        hit = cache.get(key)
        if hit:
            w.update(text=hit["text"], dt=hit["dt"], cached=True)
        else:
            waiting.append((w, [f.image for f in fs], prompt, key))
        if asks or len(waiting) >= together:
            describe_waiting()
        if asks:
            ingest(w, rows, tracker, None)
    describe_waiting()
    if not asks:
        rows = replay(out, None, track_states=style != "actions")
    return out, rows


def rows_to_json(rows: list[dict]) -> list[dict]:
    keep = ("ts_start", "ts_end", "verb", "object", "where", "place", "source", "t", "t_end", "raw")
    return [{k: (r[k].isoformat() if hasattr(r.get(k), "isoformat") else r.get(k)) for k in keep} for r in rows]


def windows_to_json(ws: list[dict]) -> list[dict]:
    return [dict(w, ts=w["ts"].isoformat()) for w in ws]


def diary_rows(diary: dict, states: bool = True) -> list[dict]:
    """The diary lines of a saved run, written again from the VLM's saved answers with today's parser and state memory:
    old runs are always scored with today's code, without a GPU. What the VLM was asked cannot change (its CHECK lines
    are those of the original run). states=False: without the lines about reported changes."""
    ws = [dict(w, ts=datetime.fromisoformat(w["ts"])) for w in diary["windows"] if w["called"]]
    return replay(ws, None, track_states=states and diary["job"]["style"] != "actions")


def rebuild_rows(diary: dict, states: bool = True) -> list[dict]:
    """diary_rows, ready to be saved as JSON."""
    return rows_to_json(diary_rows(diary, states))
