# evaluation/qa_baselines.py
# The question-answering systems ENGRAM is compared with (docs/evaluation_plan.md, section 3). They get the same
# YES / NO / CAN'T TELL instruction as ENGRAM (query/coverage_qa.py) and are scored the same way.
#
#   llovi         LLoVi-style: ALL caption rows of the asked period, with times, to the same language model (a very long
#                 log keeps its most recent rows, as many as fit next to the model on a T4).
#                 At most 40,000 characters of captions (amendment A0.9).
#   direct        the VLM sees frames of the asked period (visible footage only), each labelled with its clock time:
#                 96 pictures, or 48 when the footage is upright, because an upright picture is twice as large (A0.9).

from evaluation.questions import Question
from evaluation.recording import Recording, frames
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

LLOVI_MAX_CHARS = 40_000                 # fits on a T4 next to the 4B model on every validation recording (A0.9)
PICTURES, PICTURES_UPRIGHT = 96, 48      # gate G3, A0.9


def llovi_prompt(q: Question, caption_rows: list[dict], max_chars: int = LLOVI_MAX_CHARS) -> tuple[str, int]:
    """All caption rows of the asked period, with times. A very long log keeps its most recent rows.
    → (prompt, number of rows)."""
    rows = sorted(period_rows(caption_rows, q.since, q.asked_at), key=lambda r: r["t"])
    lines, size = [], 0
    for r in reversed(rows):
        line = fmt_row(r)
        if size + len(line) + 1 > max_chars:
            break
        lines.append(line)
        size += len(line) + 1
    log = "\n".join(reversed(lines)) or "(nothing recorded)"
    period = f"{clock(q.since)} to {clock(q.asked_at)}"
    prompt = f"{_INTRO}\n\nLOG ({period}):\n{log}\n\nQUESTION: {q.text}\n\n{_YESNO if q.kind == 'yesno' else _WHEN}"
    return prompt, len(lines)


def llovi(q: Question, caption_rows: list[dict], llm) -> dict:
    prompt, n = llovi_prompt(q, caption_rows)
    raw = _llm(llm, prompt)
    return {"raw": raw, "rows": n, **parse(raw, q.kind)}


class Shots:
    """The pictures of a recording's visible footage, read once (two a second, kept in memory as JPEG), so that many
    questions about the same recording do not read the video again."""

    def __init__(self, rec: Recording, fps: float = 2.0, width: int = 448):
        import cv2
        self.items = [(f.t, cv2.imencode(".jpg", f.image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1])
                      for f in frames(rec, fps, width)]

    def between(self, a: float, b: float, n: int) -> list[tuple[float, "object"]]:
        """At most n pictures of [a, b), evenly spaced: [(session time, BGR image)]."""
        import cv2
        sel = [x for x in self.items if a <= x[0] < b]
        if len(sel) > n:
            keep = sorted({round(i * (len(sel) - 1) / (n - 1)) for i in range(n)}) if n > 1 else [0]
            sel = [sel[i] for i in keep]
        return [(t, cv2.imdecode(jpg, cv2.IMREAD_COLOR)) for t, jpg in sel]


def direct(q: Question, shots: Shots, model, at_most: int = PICTURES) -> dict:
    """The VLM shown pictures of the asked period (visible footage only), each with its clock time. The number depends on
    this question's footage alone. at_most: fewer, when that many do not fit on the GPU after all."""
    fs = shots.between(q.since, q.asked_at, min(PICTURES, at_most))
    if any(im.shape[0] > im.shape[1] for _, im in fs) and at_most > PICTURES_UPRIGHT:
        fs = shots.between(q.since, q.asked_at, PICTURES_UPRIGHT)
    if not fs:
        return {"raw": "", "frames": 0, "answer": "cant_tell", "parsed": False}
    instr = _DIRECT_YESNO if q.kind == "yesno" else _DIRECT_WHEN
    prompt = f"{_DIRECT_INTRO.format(n=len(fs))}\n\nQUESTION: {q.text}\n\n{instr}"
    raw = model.look([im for _, im in fs], [f"[{clock(t)}]" for t, _ in fs], prompt, max_new_tokens=60)
    return {"raw": raw, "frames": len(fs), **parse(raw, q.kind)}
