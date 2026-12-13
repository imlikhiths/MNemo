# query/coverage_qa.py
# The question-answering systems of the evaluation (docs/evaluation_plan.md, section 3). Every answerer is told to begin
# with YES, NO or CAN'T TELL ("when" questions: the clock time, NO or CAN'T TELL).
#
#   engram        diary rows of the asked period → keyword + meaning search (search/rank.hybrid, at most 60 rows)
#                 → the language model answers from those rows only.
#                 The language model only reads the diary: its own CAN'T TELL counts as NO, "the diary does not
#                 show it" (diary_verdict, amendment A0.15), because on validation it chose between the two by the
#                 wording of the question (TODO A6). CAN'T TELL comes from the coverage rule alone.
#                 cov=False: ENGRAM-binary (the draft's behaviour; "I didn't see it" stays a NO).
#                 cov=True:  ENGRAM-cov. A fixed rule turns a NO, or a "last time" answer, into CAN'T TELL when at
#                 least 30% of the checked period was not filmed: the asked period for a NO, the part after the
#                 answered time for "when" (amendments A0.14, A0.15). The intake detector's alarms are not used: on validation
#                 they turned far more right answers into CAN'T TELL than wrong ones (TODO A9); `flags` keeps the
#                 plan's first wording, a window where the detector fired while the diary has no intake row of the kind.
#                 About medicine a NO is always CAN'T TELL (amendment A0.17): the diary found 1 of 22 medicine events,
#                 so "the diary does not show it" says nothing about whether a tablet was taken.
# The comparison systems (LLoVi-style captions, the VLM asked directly) are in evaluation/qa_baselines.py.

import re
from datetime import timedelta

from evaluation.questions import Question
from evaluation.recording import CLOCK0, Recording
from query.llm_qa import fmt_row, norm_tokens

MAX_ROWS = 60
MIN_UNSEEN = 0.30          # A0.14/A0.15: share of the checked period that must be unfilmed before a NO becomes CAN'T TELL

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
INTAKE_WORDS = {"medicine": {"medicine", "pill", "tablet", "capsule", "drug", "vitamin", "syrup"},
                "drink": {"drink", "sip", "gulp", "swallow"},
                "eat": {"eat", "bite", "chew", "snack", "taste"}}


def clock(t: float, origin=CLOCK0, day: bool = False) -> str:
    """Seconds after `origin` as a clock time (the evaluation: sessions start at 09:00; the app: the midnight before the
    asked period), with the day when the period touches several days."""
    return (origin + timedelta(seconds=t)).strftime("%a %d %b %H:%M:%S" if day else "%H:%M:%S")


def several_days(q: Question, origin=CLOCK0) -> int:
    """How many days the asked period touches, when more than one; otherwise 0 (always in the evaluation)."""
    a, b = origin + timedelta(seconds=q.since), origin + timedelta(seconds=q.asked_at)
    n = (b.date() - a.date()).days + 1
    return n if n > 1 else 0


def period_rows(rows: list[dict], a: float, b: float) -> list[dict]:
    return [r for r in rows if r["t_end"] >= a and r["t"] <= b and r.get("verb")]


def parse(text: str, kind: str, origin=CLOCK0) -> dict:
    """→ {"answer": "yes"|"no"|"cant_tell"|"time", "t": seconds after origin, "parsed": bool}."""
    s = (text or "").strip().lstrip("*-#> \"'").upper()
    if re.match(r"CAN'?T TELL|CANNOT TELL|CAN NOT TELL", s):
        return {"answer": "cant_tell", "parsed": True}
    if kind == "when":
        m = re.match(r"(?:YES[,.:]?\s*(?:AT|,)?\s*)?(?:(MON|TUE|WED|THU|FRI|SAT|SUN)[A-Z]*,?\s+(?:\d{1,2}\s+[A-Z]+,?\s+)?"
                     r"(?:AT\s+)?)?(\d{1,2}):(\d{2})(?::(\d{2}))?", s)
        if m:
            h, mi, se = int(m.group(2)), int(m.group(3)), int(m.group(4) or 0)
            t = (h * 3600 + mi * 60 + se) - (origin.hour * 3600 + origin.minute * 60 + origin.second)
            return {"answer": "time", "t": float(t), "parsed": True} | ({"weekday": m.group(1).title()} if m.group(1) else {})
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
        from evaluation.recording import WINDOW_S
        for k, fired in flags.items():
            s, e = k * WINDOW_S, (k + 1) * WINDOW_S
            if fired and e > a and s < b and not has_intake_row(rows, q.topic, s - WINDOW_S, e + WINDOW_S):
                out.append((s, e))
    return sorted(out)


def engram_context(q: Question, rows: list[dict], text_embedder=None, k: int = MAX_ROWS,
                   keyword_only: bool = False) -> tuple[list[dict], list[dict]]:
    """The diary rows the language model gets: what search finds for the question in the asked period (at most k)
    → (those rows in time order, the search hits best first)."""
    from search.rank import hybrid
    cand = period_rows(rows, q.since, q.asked_at)
    hits = hybrid(text=None if keyword_only else text_embedder)(cand, q.text, k) if cand else []
    return sorted(hits or cand[-k:], key=lambda r: r["t"]), hits


def engram_prompt(q: Question, rows: list[dict], text_embedder=None, k: int = MAX_ROWS,
                  keyword_only: bool = False, origin=CLOCK0, day: str = "") -> tuple[str, int]:
    """The language model's task: the diary rows that search finds for the question in the asked period (at most k,
    in time order) → (prompt, number of rows). day: words for the asked day when it is not today ("yesterday"); a
    period of several days shows the day in every line. The evaluation has neither."""
    context, _ = engram_context(q, rows, text_embedder, k, keyword_only)
    many = bool(several_days(q, origin))
    log = "\n".join((clock(r["t"], origin, True)[:-8] if many else "") + fmt_row(r) for r in context) or "(nothing recorded)"
    period = ("" if many or not day else f"{day}, ") + f"{clock(q.since, origin, many)} to {clock(q.asked_at, origin, many)}"
    prompt = f"{_INTRO}\n\nLOG ({period}):\n{log}\n\nQUESTION: {q.text}\n\n{_YESNO if q.kind == 'yesno' else _WHEN}"
    return prompt, len(context)


def diary_verdict(answer: dict) -> dict:
    """ENGRAM's reading of its language model (amendment A0.15): a readable CAN'T TELL is a NO, "the diary does not
    show it"; the model's own words are kept in "said". An answer that could not be read stays CAN'T TELL."""
    if answer["answer"] == "cant_tell" and answer.get("parsed", True):
        return dict(answer, answer="no", said="cant_tell")
    return answer


def unseen_share(gaps: list, a: float, b: float) -> float:
    """Share of [a, b) covered by the stretches in gaps (overlaps counted once)."""
    if b <= a:
        return 0.0
    total, end = 0.0, a
    for x, y in sorted((max(a, x), min(b, y)) for x, y in gaps):
        if y > max(x, end):
            total += y - max(x, end)
            end = y
    return total / (b - a)


def with_coverage(q: Question, answer: dict, rec: Recording, rows: list[dict], flags: dict | None = None,
                  min_unseen: float = MIN_UNSEEN) -> dict:
    """ENGRAM-cov: a NO, or a "last time" answer, becomes CAN'T TELL when at least `min_unseen` of the checked period
    (after the answered time, for "when") was not seen, and always when the question is about medicine (A0.17). A YES
    is never changed. "rule" says why: the unfilmed stretches, or "medicine"."""
    if answer["answer"] == "no":
        after = q.since
    elif answer["answer"] == "time":
        after = answer["t"] + 1.0
    else:
        return dict(answer, rule=None)
    gaps = coverage_gaps(q, rec, rows, flags, after=after)
    share = unseen_share(gaps, max(q.since, after), q.asked_at)
    if not gaps or share <= 0 or share < min_unseen:
        if q.topic == "medicine" and answer["answer"] == "no":
            return dict(answer, answer="cant_tell", rule="medicine")
        return dict(answer, rule=None)
    return dict(answer, answer="cant_tell", rule=[(round(x, 1), round(y, 1)) for x, y in gaps[:5]])


def on_its_day(answer: dict, q: Question, rows: list[dict], origin=CLOCK0) -> dict:
    """A clock time answered about a period of several days: the day named with it, otherwise the last day on which a
    diary line starts at that time, otherwise the last day on which it lies in the period."""
    n = several_days(q, origin)
    if answer["answer"] != "time" or not n:
        return answer
    inside = [t for t in (answer["t"] + 86400 * i for i in range(n)) if q.since - 60 <= t <= q.asked_at]
    named = [t for t in inside if (origin + timedelta(seconds=t)).strftime("%a") == answer.get("weekday")]
    lines = [t for t in inside if any(abs(r["t"] - t) < 1.0 for r in rows)]
    best = named or lines or inside
    return dict(answer, t=best[-1]) if best else answer


def engram(q: Question, rec: Recording, rows: list[dict], llm, text_embedder=None, cov: bool = False,
           flags: dict | None = None, k: int = MAX_ROWS, keyword_only: bool = False, origin=CLOCK0, day: str = "") -> dict:
    """rec: anything with off_intervals() (seconds after origin without footage), as evaluation.recording.Recording."""
    prompt, n = engram_prompt(q, rows, text_embedder, k, keyword_only, origin, day)
    raw = _llm(llm, prompt)
    out = diary_verdict({"raw": raw, "rows": n, **parse(raw, q.kind, origin), "rule": None})
    out = on_its_day(out, q, rows, origin)
    return with_coverage(q, out, rec, rows, flags) if cov else out
