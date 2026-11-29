# evaluation/qa_baselines.py
# The question-answering systems ENGRAM is compared with (docs/evaluation_plan.md, section 3). They get the same
# YES / NO / CAN'T TELL instruction as ENGRAM (query/coverage_qa.py) and are scored the same way.
#
#   llovi         LLoVi-style: ALL caption rows of the asked period, with times, to the same language model.
#   direct        the VLM sees frames of the asked period (visible footage only), each labelled with its clock time.

from evaluation.questions import Question
from evaluation.recording import Part, Recording, frames
from query.coverage_qa import _INTRO, _WHEN, _YESNO, _llm, clock, parse, period_rows
from query.llm_qa import fmt_row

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
