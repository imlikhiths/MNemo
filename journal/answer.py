# journal/answer.py
# The question-answering systems of the journal study (analysis plan, section 3). Every answerer is told to begin
# with YES, NO or CAN'T TELL ("when" questions: the clock time, NO or CAN'T TELL).
#
#   engram        diary rows of the asked period → keyword + meaning search (search/rank.hybrid, at most 60 rows)
#                 → the language model answers from those rows only.
#                 cov=False: ENGRAM-binary (the draft's behaviour; "I didn't see it" stays a NO).
#                 cov=True:  ENGRAM-cov. A fixed rule turns a NO, or a "last time" answer, into CAN'T TELL when the
#                 asked period was not fully seen: camera-off time in it (after the answered time, for "when"), or a
#                 window where the intake detector fired while the diary has no intake row of that kind.
#   llovi         LLoVi-style: ALL caption rows of the asked period, with times, to the same language model.
#   direct        the VLM sees frames of the asked period, each labelled with its clock time, and the question.

import re
from datetime import timedelta

from journal.questions import Question
from journal.recording import CLOCK0, Part, Recording, frames
from query.llm_qa import fmt_row, norm_tokens

MAX_ROWS = 60

_INTRO = """You are a memory assistant for a person with memory problems. Below is a log of what the person did, \
written automatically from a camera they wear. The log may contain mistakes and may miss things."""
_YESNO = """Begin your answer with exactly one of YES, NO or CAN'T TELL:
YES if the log shows that it happened; NO if the log does not show it; CAN'T TELL if you cannot decide.
Then add one short sentence with the time from the log."""
_WHEN = """Begin your answer with exactly one of:
- the clock time (HH:MM:SS) of the LAST time it happened according to the log,
- NO if the log does not show it at all,
- CAN'T TELL if you cannot decide.
Then add one short sentence."""
_DIRECT_INTRO = """These {n} frames come from a camera worn on the chest of the user (first-person view), in time \
order; each frame is labelled with its clock time. Hands in the lower part of the image are the user's own hands."""
_DIRECT_YESNO = """Begin your answer with exactly one of YES, NO or CAN'T TELL:
YES if the frames show that it happened; NO if they do not show it; CAN'T TELL if you cannot decide.
Then add one short sentence with the time."""
_DIRECT_WHEN = """Begin your answer with exactly one of:
- the clock time (HH:MM:SS) of the LAST time it happened in the frames,
- NO if the frames do not show it at all,
- CAN'T TELL if you cannot decide.
Then add one short sentence."""
INTAKE_WORDS = {"medicine": {"medicine", "pill", "tablet", "capsule", "drug", "vitamin", "syrup"},
                "drink": {"drink", "sip", "gulp", "swallow"},
                "eat": {"eat", "bite", "chew", "snack", "taste"}}


def clock(t: float) -> str:
    return (CLOCK0 + timedelta(seconds=t)).strftime("%H:%M:%S")


def period_rows(rows: list[dict], a: float, b: float) -> list[dict]:
    return [r for r in rows if r["t_end"] >= a and r["t"] <= b and r.get("verb")]


def parse(text: str, kind: str) -> dict:
    """→ {"answer": "yes"|"no"|"cant_tell"|"time", "t": session seconds, "parsed": bool}."""
    s = (text or "").strip().lstrip("*-#> \"'").upper()
    if re.match(r"CAN'?T TELL|CANNOT TELL|CAN NOT TELL", s):
        return {"answer": "cant_tell", "parsed": True}
    if kind == "when":
        m = re.match(r"(?:YES[,.:]?\s*(?:AT|,)?\s*)?(\d{1,2}):(\d{2})(?::(\d{2}))?", s)
        if m:
            h, mi, se = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
            t = (h * 3600 + mi * 60 + se) - (CLOCK0.hour * 3600 + CLOCK0.minute * 60 + CLOCK0.second)
            return {"answer": "time", "t": float(t), "parsed": True}
    if re.match(r"YES\b", s) and kind == "yesno":
        return {"answer": "yes", "parsed": True}
    if re.match(r"NO\b", s):
        return {"answer": "no", "parsed": True}
    if "DIDN'T SEE" in s or "DID NOT SEE" in s or "NOT IN MY RECORDS" in s:
        return {"answer": "no", "parsed": True}
    return {"answer": "cant_tell", "parsed": False}            # unparsed answers are counted and reported


def _llm(llm, prompt: str) -> str:
    return llm.chat(prompt, max_new_tokens=60).strip()


def has_intake_row(rows: list[dict], topic: str, a: float, b: float) -> bool:
    words = INTAKE_WORDS.get(topic, set())
    return any(norm_tokens(f"{r.get('verb') or ''} {r.get('object') or ''}") & words
               for r in rows if r["t_end"] >= a and r["t"] <= b)


def coverage_gaps(q: Question, rec: Recording, rows: list[dict], flags: dict | None, after: float) -> list:
    """Stretches of the asked period, after `after`, that were not seen: camera-off time, and windows where the
    intake detector fired but the diary has no intake row of the question's kind."""
    a, b = max(q.since, after), q.asked_at
    out = [(max(a, x), min(b, y)) for x, y in rec.off_intervals() if x < b and y > a]
    if flags and q.topic in INTAKE_WORDS:
        from journal.recording import WINDOW_S
        for k, fired in flags.items():
            s, e = k * WINDOW_S, (k + 1) * WINDOW_S
            if fired and e > a and s < b and not has_intake_row(rows, q.topic, s - WINDOW_S, e + WINDOW_S):
                out.append((s, e))
    return sorted(out)


def engram(q: Question, rec: Recording, rows: list[dict], llm, text_embedder=None, cov: bool = False,
           flags: dict | None = None, k: int = MAX_ROWS, keyword_only: bool = False) -> dict:
    from search.rank import hybrid
    cand = period_rows(rows, q.since, q.asked_at)
    hits = hybrid(text=None if keyword_only else text_embedder)(cand, q.text, k) if cand else []
    context = sorted(hits or cand[-k:], key=lambda r: r["t"])
    log = "\n".join(fmt_row(r) for r in context) or "(nothing recorded)"
    period = f"{clock(q.since)} to {clock(q.asked_at)}"
    prompt = f"{_INTRO}\n\nLOG ({period}):\n{log}\n\nQUESTION: {q.text}\n\n{_YESNO if q.kind == 'yesno' else _WHEN}"
    raw = _llm(llm, prompt)
    ans = parse(raw, q.kind)
    out = {"raw": raw, "rows": len(context), **ans, "rule": None}
    if cov:
        if ans["answer"] == "no":
            gaps = coverage_gaps(q, rec, rows, flags, after=q.since)
        elif ans["answer"] == "time":
            gaps = coverage_gaps(q, rec, rows, flags, after=ans["t"] + 1.0)
        else:
            gaps = []
        if gaps:
            out.update(answer="cant_tell", rule=[(round(x, 1), round(y, 1)) for x, y in gaps[:5]])
    return out


def llovi(q: Question, caption_rows: list[dict], llm) -> dict:
    rows = sorted(period_rows(caption_rows, q.since, q.asked_at), key=lambda r: r["t"])
    log = "\n".join(fmt_row(r) for r in rows) or "(nothing recorded)"
    period = f"{clock(q.since)} to {clock(q.asked_at)}"
    prompt = f"{_INTRO}\n\nLOG ({period}):\n{log}\n\nQUESTION: {q.text}\n\n{_YESNO if q.kind == 'yesno' else _WHEN}"
    raw = _llm(llm, prompt)
    return {"raw": raw, "rows": len(rows), **parse(raw, q.kind)}


def restrict(rec: Recording, a: float, b: float) -> Recording:
    """The visible footage of rec inside [a, b)."""
    vis = []
    for p in rec.visible:
        s, e = max(a, p.at), min(b, p.at + p.length)
        if e > s:
            vis.append(Part(p.video, p.file, p.file_from + (s - p.at), p.file_from + (e - p.at), s, p.offset))
    return Recording(rec.id, rec.dataset, rec.person, rec.role, rec.parts, vis, rec.timeline_s, rec.camera_off,
                     rec.not_scored, rec.gaps)


def direct_frames(rec: Recording, a: float, b: float, n: int) -> list:
    sub = restrict(rec, a, b)
    seen = sum(p.length for p in sub.visible)
    if seen <= 0:
        return []
    fs = list(frames(sub, fps=n / seen))
    if len(fs) > n:
        keep = {round(i * (len(fs) - 1) / (n - 1)) for i in range(n)} if n > 1 else {0}
        fs = [f for i, f in enumerate(fs) if i in keep]
    return fs


def direct(q: Question, rec: Recording, describer, n_frames: int, width: int = 448) -> dict:
    """The VLM shown n_frames frames of the asked period (visible footage only), each with its clock time."""
    import cv2
    import numpy as np
    from PIL import Image
    fs = direct_frames(rec, q.since, q.asked_at, n_frames)
    if not fs:
        return {"raw": "", "frames": 0, "answer": "cant_tell", "parsed": False}
    content, images = [], []
    for f in fs:
        h, w = f.image.shape[:2]
        im = cv2.resize(f.image, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        images.append(Image.fromarray(np.ascontiguousarray(im[:, :, ::-1])))
        content += [{"type": "text", "text": f"[{clock(f.t)}]"}, {"type": "image"}]
    instr = _DIRECT_YESNO if q.kind == "yesno" else _DIRECT_WHEN
    content.append({"type": "text", "text": f"{_DIRECT_INTRO.format(n=len(fs))}\n\nQUESTION: {q.text}\n\n{instr}"})
    msgs = [{"role": "user", "content": content}]
    proc, model, torch = describer.processor, describer.model, describer.torch
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=images, return_tensors="pt").to(describer.device)
    n0 = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    raw = proc.decode(out[0, n0:], skip_special_tokens=True).strip()
    return {"raw": raw, "frames": len(fs), "tokens": int(n0), **parse(raw, q.kind)}
