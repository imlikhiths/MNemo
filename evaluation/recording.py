# evaluation/recording.py
# A recording of the evaluation: one EPIC clip, or a session made of several videos with camera-off time
# between them (evaluation/sets/*.json). Everything downstream works in SESSION TIME (seconds since the session
# started) and clock time (CLOCK0 + session time).
#
#   rec = load_recording(entry, roots, gaps=True)   # entry from a sets file; gaps=True drops the simulated
#                                                   # camera-off blocks (Q1 of the analysis plan)
#   for f in frames(rec, fps=2): ...                # Frame(t=session time, ts=clock time, image)
#   wins = windows(rec, fps=2)                      # 4-s windows on the session-time grid, k = floor(t / 4)
#
# A part is a stretch of one video file shown at session time `at`. Video time v of a part's video is file time
# v - offset (EPIC clips are cut from longer videos; everything else has offset 0).

import glob
import json
import os
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

import config as C

CLOCK0 = datetime(2026, 11, 2, 9, 0, 0)           # every session starts at 09:00:00
WINDOW_S = C.VLM_WINDOW_S
CUT_SHORT_S = 2.0         # a video that ends this much before its stretch is a broken file, not a short recording
                          # (tools/fetch_epic_sets.py accepted kitchen pieces that are up to 1.5 s short)
ADL_LENGTHS = os.path.join(C.ROOT, "evaluation", "sets", "adl_lengths.json")      # seconds, from the dataset's own files


@dataclass
class Part:
    video: str              # dataset video id (EPIC video, Charades id, ADL P_XX)
    file: str               # local video file
    file_from: float        # first second of the file used
    file_to: float          # end (exclusive) in file seconds
    at: float               # session time of file_from
    offset: float = 0.0     # video time of file second 0
    piece: str = ""         # the file's name without its ending: an EPIC video is cut into several pieces

    @property
    def length(self) -> float:
        return self.file_to - self.file_from

    def session_time(self, video_t: float) -> float:
        return self.at + (video_t - self.offset - self.file_from)


@dataclass
class Recording:
    id: str
    dataset: str
    person: str
    role: str
    parts: list[Part]                     # all footage, in session order
    visible: list[Part]                   # footage that is shown: parts minus simulated camera-off blocks
    timeline_s: float
    camera_off: list[tuple[float, float]] = field(default_factory=list)    # simulated blocks (session time)
    not_scored: list[tuple[float, float]] = field(default_factory=list)
    gaps: bool = False

    def clock(self, t: float) -> datetime:
        return CLOCK0 + timedelta(seconds=t)

    def off_intervals(self) -> list[tuple[float, float]]:
        """Session-time stretches without footage: between videos and inside simulated blocks."""
        out, last = [], 0.0
        for p in self.visible:
            if p.at > last + 1e-6:
                out.append((last, p.at))
            last = max(last, p.at + p.length)
        if self.timeline_s > last + 1e-6:
            out.append((last, self.timeline_s))
        return out

    def seen_share(self, a: float, b: float) -> float:
        """Share of [a, b) with footage."""
        if b <= a:
            return 0.0
        seen = sum(max(0.0, min(b, p.at + p.length) - max(a, p.at)) for p in self.visible)
        return seen / (b - a)

    def to_session(self, video: str, video_t: float) -> float | None:
        """Session time of second video_t of a video, or None when that moment is not in the recording."""
        for p in self.parts:
            if p.video == video and p.file_from <= video_t - p.offset <= p.file_to:
                return p.session_time(video_t)
        return None


# ── building recordings from the frozen sets ──

_INDEX: dict[str, dict[str, str]] = {}


def _find(root: str, name: str) -> str:
    """Path of <name>.mp4 anywhere under root (the folder is indexed once)."""
    if root not in _INDEX:
        _INDEX[root] = {os.path.splitext(os.path.basename(p))[0]: p
                        for ext in ("mp4", "MP4") for p in glob.glob(os.path.join(root, "**", f"*.{ext}"),
                                                                     recursive=True)}
    if name not in _INDEX[root]:
        raise FileNotFoundError(f"{name} not found under {root}")
    return _INDEX[root][name]


def _adl_seconds(video: str) -> float:
    with open(ADL_LENGTHS) as f:
        return json.load(f)[video]


def _subtract(parts: list[Part], blocks: list[tuple[float, float]]) -> list[Part]:
    out = []
    for p in parts:
        pieces = [(p.at, p.at + p.length)]
        for a, b in blocks:
            nxt = []
            for s, e in pieces:
                if b <= s or a >= e:
                    nxt.append((s, e))
                    continue
                if s < a:
                    nxt.append((s, a))
                if b < e:
                    nxt.append((b, e))
            pieces = nxt
        for s, e in pieces:
            if e - s > 1e-6:
                out.append(replace(p, file_from=p.file_from + (s - p.at), file_to=p.file_from + (e - p.at), at=s))
    return out


def recorded_to_session(parts: list[Part], fractions: list[list[float]]) -> list[tuple[float, float]]:
    """Simulated blocks are stored as fractions of the RECORDED time (parts back to back); map them to session
    time. A block that spans the camera-off time between two parts becomes two blocks."""
    total = sum(p.length for p in parts)
    out = []
    for f0, f1 in fractions:
        r0, r1 = f0 * total, f1 * total
        pos = 0.0
        for p in parts:
            a, b = max(r0, pos), min(r1, pos + p.length)
            if a < b:
                out.append((p.at + (a - pos), p.at + (b - pos)))
            pos += p.length
    return out


def load_recording(entry: dict, roots: dict | None = None, gaps: bool = False) -> Recording:
    """entry: one item of epic_test_clips / epic_val_clips / epic_train_pieces / epic_sessions / charades_sessions /
    adl_sessions. roots: {"epic": folder with clips/ and sessions/, "charades": folder with <id>.mp4, "adl": ADL folder}.
    roots=None: without the video files, which is enough for labels, questions and features."""
    ds = entry["dataset"]
    if "parts" not in entry and ds == "EPIC-KITCHENS-100":           # one-minute clip or training piece
        folder = "train" if entry["role"] == "train" else "clips"
        parts = [Part(entry["video"], roots and os.path.join(roots["epic"], folder, entry["name"] + ".mp4") or "", 0.0,
                      entry["length"], 0.0, entry["start"], entry["name"])]
        timeline, blocks, not_scored = entry["length"], [], []
    elif ds == "EPIC-KITCHENS-100":
        from tools.fetch_epic_sets import part_name
        parts = [Part(p["video"], roots and os.path.join(roots["epic"], "sessions", part_name(p) + ".mp4") or "",
                      p["from_s"], p["to_s"], p["at_s"], piece=part_name(p)) for p in entry["parts"]]
        timeline, blocks, not_scored = entry["timeline_s"], entry["camera_off_gaps"], entry["not_scored"]
    elif ds == "Charades-Ego":
        parts = [Part(p["video"], roots and _find(roots["charades"], p["video"]) or "", p["from_s"], p["to_s"], p["at_s"],
                      piece=p["video"]) for p in entry["parts"]]
        timeline, blocks, not_scored = entry["timeline_s"], entry.get("camera_off_gaps", []), []
    elif ds == "ADL":
        path = roots and os.path.join(roots["adl"], "videos", entry["video"]) or ""
        dur = entry.get("length_s") or _adl_seconds(entry["video"])
        parts = [Part(entry["person"], path, 0.0, dur, 0.0, piece=os.path.splitext(entry["video"])[0])]
        timeline, blocks, not_scored = dur, entry["camera_off_gaps"], []
    else:
        raise ValueError(f"unknown dataset {ds}")
    rec_id = entry.get("id") or f"epic_{entry['name']}"
    off = recorded_to_session(parts, blocks) if gaps and blocks else []
    return Recording(rec_id, ds, entry["person"], entry["role"], parts, _subtract(parts, off), timeline,
                     off, [tuple(x) for x in not_scored], gaps)


# ── frames and windows ──

def frames(rec: Recording, fps: float, width: int = C.PROCESS_WIDTH):
    """Frames of the visible footage at `fps`, sampled by time from the start of each visible stretch (as
    modules.video_source.get_frames does for a whole file). Each file is read once, front to back. A video that ends
    before its stretch does (a download that was cut off) is an error: its recording must not count as a short one."""
    import cv2
    from modules.types import Frame
    period, index = 1.0 / fps, 0
    groups: list[list[Part]] = []
    for p in rec.visible:
        if groups and groups[-1][-1].file == p.file and p.file_from >= groups[-1][-1].file_to - 1e-6:
            groups[-1].append(p)
        else:
            groups.append([p])
    for group in groups:
        cap = cv2.VideoCapture(group[0].file)
        if not cap.isOpened():
            raise ValueError(f"cannot open {group[0].file}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        stretches = iter(group)
        cur = next(stretches)
        next_t = cur.file_from
        i = -1
        try:
            while cur is not None:
                if not cap.grab():
                    break
                i += 1
                tf = i / src_fps
                while cur is not None and tf >= cur.file_to - 1e-9:      # past this stretch: go to the next
                    cur = next(stretches, None)
                    if cur is not None:
                        next_t = cur.file_from
                if cur is None:
                    break
                if tf + 1e-6 < next_t:
                    continue
                next_t += period
                ok, image = cap.retrieve()
                if not ok:
                    break
                if image.shape[1] > width:
                    image = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])),
                                       interpolation=cv2.INTER_AREA)
                t = cur.at + (tf - cur.file_from)
                yield Frame(index=index, t=t, ts=rec.clock(t), image=image)
                index += 1
            if cur is not None and cur.file_to - (i + 1) / src_fps > CUT_SHORT_S:
                raise ValueError(f"{group[0].file} ends after {(i + 1) / src_fps:.0f} s, {cur.file_to:.0f} s are needed: "
                                 "download it again")
        finally:
            cap.release()


def windows(rec: Recording, fps: float = C.VLM_FRAMES / C.VLM_WINDOW_S, window_s: float = WINDOW_S,
            min_frames: int = 2):
    """Yield (k, [frames]) for every window k = floor(t / window_s) with at least min_frames frames, in order.
    Frames are kept only for the current window (RAM)."""
    k_cur, buf = None, []
    for f in frames(rec, fps):
        k = int(f.t // window_s)
        if k != k_cur:
            if buf and len(buf) >= min_frames:
                yield k_cur, buf
            k_cur, buf = k, []
        buf.append(f)
    if buf and len(buf) >= min_frames:
        yield k_cur, buf


def after_off(rec: Recording, ks: list[int], window_s: float = WINDOW_S) -> set[int]:
    """The first window, and every window in which footage starts again after camera-off time: the scene must be
    described again there."""
    resume = [b for _, b in rec.off_intervals()]
    out = {ks[0]} if ks else set()
    for k in ks:
        if any(k * window_s - 1e-6 <= b < (k + 1) * window_s for b in resume):
            out.add(k)
    return out
