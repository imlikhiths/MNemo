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

STYLES = ("actions", "states", "states-neutral", "states-nocheck")
CHECK_NEUTRAL = """
CHECK: for each of these, if it is visible in the LAST frame, write a STATE line with its state: {objects}."""


def prompt_text(style: str, n: int, sec: float, check: list[str], version: str) -> str:
    if style == "actions":
        return build_prompt(n, sec, track_states=False, version=version)
    if style in ("states-nocheck",) or not check:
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


def describe(describer, images, seconds: float, prompt: str, n_eff: int) -> str:
    """One VLM call with exactly this prompt (VLMDescriber pads an odd number of frames, as n_eff assumes)."""
    def fn(n):
        assert n == n_eff, (n, n_eff)
        return prompt
    return describer._video_call(images, seconds, fn, C.VLM_MAX_NEW_TOKENS, stop_on_loop=C.VLM_FORMAT == "lines")


def run_diary(rec, describer, style: str, call: dict | None, cache: PromptCache, version: str,
              n_frames: int = C.VLM_FRAMES, verbose: bool = False):
    """→ (windows, rows). windows: one dict per window with at least 2 frames: k, t, seconds, n, called, check,
    text, dt (VLM seconds, also for answers taken from the cache), cached. rows: the diary (modules.vlm_logger).
    describer.model_id is part of the cache key, so a 2B and a 4B run never share answers."""
    assert style in STYLES, style
    model_id = describer.model_id
    tracker = None if style == "actions" else StateTracker()
    out, rows, gpu = [], [], gpu_name()
    for k, fs in windows(rec, fps=n_frames / WINDOW_S):
        seconds = fs[-1].t - fs[0].t + WINDOW_S / n_frames
        w = {"k": k, "t": fs[0].t, "ts": fs[0].ts, "seconds": seconds, "n": len(fs),
             "called": call is None or bool(call.get(k, False)), "check": [], "text": None, "dt": 0.0,
             "cached": False}
        if w["called"]:
            check = tracker.to_check(fs[0].ts) if tracker is not None and style in ("states", "states-neutral") \
                else []
            n_eff = len(fs) + len(fs) % 2
            prompt = prompt_text(style, n_eff, seconds, check, version)
            key = cache_key(model_id, C.VLM_FRAME_W, rec.id, k, [f.t for f in fs], prompt)
            hit = cache.get(key)
            if hit is None:
                t0 = time.time()
                text = describe(describer, [f.image for f in fs], seconds, prompt, n_eff)
                dt = time.time() - t0
                cache.put(key, text, dt, gpu)
            else:
                text, dt = hit["text"], hit["dt"]
            w.update(check=check, text=text, dt=dt, cached=hit is not None)
            ingest(w, rows, tracker, None)
            if verbose:
                print(f"  [{w['t']:7.1f}s] {'cache' if hit else f'{dt:4.1f}s'} | {text[:90]!r}", flush=True)
        out.append(w)
    return out, rows


def rows_to_json(rows: list[dict]) -> list[dict]:
    keep = ("ts_start", "ts_end", "verb", "object", "where", "place", "source", "t", "t_end", "raw")
    return [{k: (r[k].isoformat() if hasattr(r.get(k), "isoformat") else r.get(k)) for k in keep} for r in rows]


def windows_to_json(ws: list[dict]) -> list[dict]:
    return [dict(w, ts=w["ts"].isoformat()) for w in ws]


def rebuild_rows(diary: dict) -> list[dict]:
    """The diary lines of a saved run, written again from the VLM's saved answers with today's parser and state memory:
    old runs are always scored with today's code, without a GPU. What the VLM was asked cannot change (its CHECK lines
    are those of the original run)."""
    ws = [dict(w, ts=datetime.fromisoformat(w["ts"])) for w in diary["windows"] if w["called"]]
    return rows_to_json(replay(ws, None, track_states=diary["job"]["style"] != "actions"))
