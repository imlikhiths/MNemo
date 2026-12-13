# query/ask.py
# One way of answering, for the app and the paper (TODO A2). The app (../software/services/api/answers.py) calls ask()
# with its database; the evaluation calls it with a saved diary, for the questions people write (H1). Questions made
# by the evaluation's rules (kind and period known) go straight to coverage_qa.engram, the same code ask() uses below.
#
# A typed question has its typing slips corrected (only words that decide the answer), then goes one way:
#   count   "How many times did I open the fridge?"   counted from the diary lines, with the times. A language model
#           miscounts a long diary.
#   state   "Is the tap still on?" "Did I leave the stove on?" (how things are now, no "after 9:12"): the last
#           open / close / on / off of that object seen. "Did I close the fridge?" asks about an action: yes/no below
#   when    "When did I last eat?"                      the paper's Mnemo (query/coverage_qa.py): diary search, the
#   yesno   "Did I drink anything after 9:12?"          language model reads the diary, CAN'T TELL when at least 30% of
#                                                       the asked period was not filmed
#   what    "Where did I leave my glasses?"             diary search → language model, a short free answer
#
# Medicine: the camera almost never shows a tablet, so Mnemo never says a plain "No" about medicine (amendment A0.17).
# It says it can't tell and asks the person to look at the pill box. A count about medicine gets the same advice.
#
# The asked period is read by query/time_phrases.py (TODO A5): "after 9:12", "last night", "on Monday", "since lunch", ...;
# without one, today. A period that begins with the day starts with that day's first footage, as an evaluation session
# does (the camera is put on in the morning); a "no" then says when the camera came on if that was late. "Is the stove
# still on?" looks at the last 24 hours. "When did I last ...?" without a day: if not today, the last time in the 7 days
# before is named too.

import difflib
import re
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

from evaluation.questions import Question
from query.coverage_qa import MAX_ROWS, clock, engram, engram_context
from query.llm_qa import PROMPT as FREE_PROMPT, STOP, fmt_row, fmt_time, norm_tokens, retrieve
from query.time_phrases import TIME_WORDS, WEEKDAYS, Period, read

FREE_LINES = 20             # "where / what": a 4B model answered worse with ~50 lines than with ~20 (the app, Nov 2026)
_QUESTION_WORDS = {"close", "closed", "open", "opened", "turn", "turned", "switch", "switched", "times", "many", "often",
                   "pick", "picked", "put", "where", "when", "still", "leave", "left", "take", "took", "today",
                   "yesterday", "morning", "evening", "fridge", "freezer", "drawer", "cupboard", "door", "tap", "stove",
                   "oven", "microwave", "light", "dishwasher", "kettle", "glass", "bottle", "keys", "phone", "wallet",
                   *WEEKDAYS}
# never "corrected", and never what a word is corrected to: "after" is not a slip for "water", "wash" not for "was"
_PLAIN_WORDS = STOP | (TIME_WORDS - set(WEEKDAYS)) | {"after", "since", "before", "until", "during", "while", "then", "anything", "something",
                       "everything", "nothing", "first", "again", "drink", "drank", "eat", "ate", "eaten", "medicine",
                       "tablet", "tablets", "pill", "pills", "lunch", "breakfast", "dinner", "afternoon", "minutes",
                       "still", "about", "into", "onto", "over", "under", "back", "away", "there", "their"}
_OF = re.compile(r"\b(turn(?:ed)?|switch(?:ed)?)\s+of\b", re.I)
_COUNT = re.compile(r"\bhow (many|often)\b|\bnumber of times\b", re.I)
_ONOFF = re.compile(r"\b(on|off)\b", re.I)  # "turned on" ≠ "turned off" (norm_tokens drops "on" as a stop word)
_STATE_Q = re.compile(r"\b(close|closed|shut|turn(ed)? off|switch(ed)? off|turn(ed)? on|switch(ed)? on|open(ed)?|"
                      r"leave|left|still)\b", re.I)
_STATE = {"opens": "open", "closes": "closed", "turns on": "on", "turns off": "off"}
_LEAD = (r"^\W*(?:(?:hey|hi|ok|okay|so|and|please|mnemo)\W+)?"                     # "hey, ...", "Since 9:02, ..."
         r"(?:(?:since|after|before|until|between|from|at|around|in|during|on|over|last|earlier|today|yesterday|this|tonight)\b"
         r"(?:(?!\b(?:which|what|where|who|whose|how|when)\b)[^?]){0,45}?\W+)?")      # not "In which drawer did I ..."
_WHEN_Q = re.compile(_LEAD + r"(when|(?:(?:at|around|about)\s+)*what time)\b", re.I)
_YESNO_Q = re.compile(_LEAD + r"(did|do|does|have|has|had|is|was|are|were|am|can|could|will)\b", re.I)
_NOW_Q = re.compile(r"\b(still|left|leave|now)\b|" + _LEAD + r"(is|are)\b", re.I)    # about how things are now
_MEDICINE = re.compile(r"\b(medicines?|medications?|meds|tablets?|pills?|capsules?|vitamins?|antibiotics?|painkillers?|"
                       r"aspirin|paracetamol|insulin|inhaler|doses?|cough syrup)\b", re.I)
_NOT_MEDICINE = re.compile(r"\b(dish ?washer|dish ?washing|washing|washing machine|detergent|cleaning|coffee)\s+"
                           r"(tablets?|capsules?|pills?)\b", re.I)
PILL_BOX = "I rarely see a tablet being taken, so please check the pill box."
LATE_START = 10             # the camera came on at 10:00 or later: a "no" about the day says so
LOOK_BACK = timedelta(days=7)
_VERDICT = re.compile(r"^[\s*\-#>\"']*(YES|NO|CAN'?T TELL|CANNOT TELL|CAN NOT TELL|\d{1,2}:\d{2}(?::\d{2})?)\b[\s.,:;!\-–—]*",
                      re.I)


@dataclass
class Diary:
    """What answering needs. rows: diary lines with ts_start / ts_end (clock times), verb, object, where, place.
    footage: [(start, end)] clock times with a camera on, or None when unknown (then everything counts as filmed)."""
    rows: list[dict]
    footage: list[tuple[datetime, datetime]] | None = None

    def seconds(self, origin: datetime) -> "Seconds":
        rows = [dict(r, t=(r["ts_start"] - origin).total_seconds(), t_end=(r["ts_end"] - origin).total_seconds())
                for r in self.rows]
        on = None if self.footage is None else sorted(((a - origin).total_seconds(), (b - origin).total_seconds())
                                                       for a, b in self.footage)
        return Seconds(rows, on)


@dataclass
class Seconds:
    """The diary in seconds after an origin, with off_intervals() as evaluation.recording.Recording has it."""
    rows: list[dict]
    on: list[tuple[float, float]] | None

    def off_intervals(self) -> list[tuple[float, float]]:
        if self.on is None:
            return []
        out, last = [], -1e12
        for a, b in self.on:
            if a > last:
                out.append((last, a))
            last = max(last, b)
        return out + [(last, 1e12)]


# ── typing slips ──

def _verb_words() -> set[str]:
    """Every word of the diary writer's verbs and their plain forms ("washes" → washes, wash)."""
    from modules.vlm_logger import VERBS
    words = set(re.findall(r"[a-z]+", VERBS.lower()))
    return words | {w[:-2] for w in words if w.endswith("es")} | {w[:-1] for w in words if w.endswith("s")}


def tidy_question(question: str, diary_words: set[str]) -> str:
    """Correct typing slips in words that decide the answer; every other word is left as it was typed."""
    q = _OF.sub(r"\1 off", question)
    vocab = _QUESTION_WORDS | {w for w in diary_words if len(w) > 2 and w not in _PLAIN_WORDS}   # not "and" of "bread and butter"
    keep = vocab | _PLAIN_WORDS | _verb_words()

    def fix(m: re.Match) -> str:
        w = m.group(0)
        if len(w) < 4 or w.lower() in keep:
            return w
        near = [v for v in vocab if one_slip(w.lower(), v)]          # a typing slip is one keystroke
        close = difflib.get_close_matches(w.lower(), near, n=1, cutoff=0.8)
        return close[0] if close else w
    return re.sub(r"[A-Za-z]+", fix, q)


def one_slip(a: str, b: str) -> bool:
    """One letter wrong, missing or extra, or two neighbours swapped."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        d = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        return len(d) == 1 or (len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]])
    short, long_ = sorted((a, b), key=len)
    if long_ == short + "s":                                       # "hand" / "hands" is grammar, not a slip
        return False
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def about_medicine(question: str) -> bool:
    """The question is about taking medicine, also with a typing slip ("medicin"). Dishwasher tablets are not medicine."""
    q = _NOT_MEDICINE.sub(" ", question)
    return bool(_MEDICINE.search(q)) or any(one_slip(w, m) for w in re.findall(r"[a-z]+", q.lower())
                                            for m in ("medicine", "medication"))


# ── the asked period ──

def asked_period(question: str, now: datetime, footage: list[tuple[datetime, datetime]] | None,
                 rows: list[dict] = ()) -> tuple[Period, datetime | None]:
    """The period the question asks about → (period, when the camera came on if that moved its start). rows: the
    diary, whose eating lines place "after lunch"."""
    eaten = [(r["ts_start"], r["ts_end"]) for r in rows if (r.get("verb") or "").strip() == "eats"]
    p = read(question, now, eaten)
    if p.from_morning and footage:
        first = [max(a, p.start) for a, b in sorted(footage) if b > p.start and a < p.end]
        if first and first[0].date() == p.start.date() and first[0] > p.start:
            return replace(p, start=first[0]), first[0]
    return p, None


def period(question: str, now: datetime, footage: list[tuple[datetime, datetime]] | None,
           rows: list[dict] = ()) -> tuple[datetime, datetime, str]:
    """(start, end, words for it) of the asked period."""
    p, _ = asked_period(question, now, footage, rows)
    return p.start, p.end, p.words


def day_words(t: datetime, now: datetime | None) -> str:
    """"" for today, " yesterday", " on Monday (7 December)"."""
    if now is None or t.date() == now.date():
        return ""
    if t.date() == (now - timedelta(days=1)).date():
        return " yesterday"
    return f" on {t:%A} ({t.day} {t:%B})"


def dated(rows: list[dict], now: datetime) -> list[str]:
    """Diary lines for the language model, with their day unless all are from today."""
    today = all(r["ts_start"].date() == now.date() for r in rows)
    return [("" if today else f"{r['ts_start']:%a %d %b} ") + fmt_row(r) for r in rows]


# ── the five ways ──

def kind_of(question: str) -> str:
    """count | when | yesno | what (the state route is tried before yesno, see ask)."""
    if _COUNT.search(question):
        return "count"
    if _WHEN_Q.search(question):
        return "when"
    return "yesno" if _YESNO_Q.search(question) else "what"


_IRREGULAR = {"threw": "throw", "thrown": "throw", "wore": "wear", "worn": "wear", "knives": "knife"}


def stems(text: str | None) -> set[str]:
    """norm_tokens, with every form of a word made the same: "closes", "close", "closed" and "closing" → "clos".
    (Only for counting: norm_tokens itself also feeds the diary search, which is validated as it is.)"""
    words = " ".join(_IRREGULAR.get(w, w) for w in re.findall(r"[a-z]+", (text or "").lower()))
    out = set()
    for w in norm_tokens(words):
        w = w[:-1] if w.endswith("e") and len(w) > 3 else w
        out.add(w[:-1] if len(w) > 3 and w[-1] == w[-2] else w)
    return out


def matches(row: dict, q: set[str], question: str = "") -> bool:
    """The diary line does what the question asks: its object is named and its verb is the asked one. q: stems(question)."""
    obj, verb = stems(row.get("object")), stems(row.get("verb"))
    if not obj or not verb or not obj <= q:
        return False
    if not (verb - {"up", "down", "off", "on"}) & q:
        return False
    onoff = {m.lower() for m in _ONOFF.findall(row.get("verb") or "")}
    return onoff <= {m.lower() for m in _ONOFF.findall(question)}


def count_answer(question: str, rows: list[dict], words: str) -> dict | None:
    """None when the question is not a count, or nothing in the diary matches it (then the model answers)."""
    if not _COUNT.search(question):
        return None
    q = stems(question)
    hits = [r for r in rows if r.get("verb") and matches(r, q, question)]
    hits = [r for r in hits if r["verb"] == "takes medicine"] or hits      # not also the line that picked the tablet up
    if not hits:
        return None
    what = f"{hits[0]['verb']} {hits[0]['object']}"
    many = len({r["ts_start"].date() for r in hits}) > 1
    times = ", ".join((f"{r['ts_start']:%a} " if many else "") + r["ts_start"].strftime("%I:%M:%S %p").lstrip("0")
                      for r in hits[:10]) + (" …" if len(hits) > 10 else "")
    n = len(hits)
    return {"answer": f"{n} time{'s' if n != 1 else ''} {words} ({what}): at {times}.", "lines": hits, "mode": "count"}


def object_states(rows: list[dict]) -> dict[str, tuple[str, datetime]]:
    """{object: (last state, time)} from diary rows: the last open / close / on / off of each object."""
    from modules.vlm_logger import canon_state_object
    out = {}
    for r in sorted(rows, key=lambda r: r["ts_start"]):
        state = _STATE.get((r.get("verb") or "").strip())
        c = canon_state_object(r.get("object")) if state else None
        if c:
            name = c[0] + (" power" if c[1] == "both" and state in ("on", "off") else "")
            out[name] = (state, r["ts_end"])
    return out


def state_answer(question: str, rows: list[dict], now: datetime | None = None) -> dict | None:
    """'Did I close the fridge?' / 'Is the tap still on?': the last open / close / on / off of that object in the
    diary. None when the question names no tracked object or nothing is known."""
    from modules.vlm_logger import canon_state_object
    if not _STATE_Q.search(question):
        return None
    c = canon_state_object(question)
    if c is None:
        return None
    rows = [r for r in rows if r.get("verb")]
    states = object_states(rows)
    power = bool(re.search(r"\b(on|off)\b", question, re.I)) and c[1] in ("on", "both")
    key = c[0] + (" power" if power and c[1] == "both" else "")
    if key not in states:
        return None
    state, _ = states[key]
    name = c[0]
    verb = {"open": "open", "closed": "close", "on": "turn on", "off": "turn off"}[state]
    done = {"open": "opened", "closed": "closed", "on": "turned on", "off": "turned off"}[state]
    lines = [r for r in rows if canon_state_object(r.get("object")) and canon_state_object(r["object"])[0] == name]
    last = [r for r in lines if (r.get("verb") or "").strip() in ("opens", "closes", "turns on", "turns off")][-1]
    t = last["ts_start"].strftime("%I:%M:%S %p").lstrip("0") + day_words(last["ts_start"], now)   # when it started
    asks_closed = bool(re.search(r"\b(close|closed|shut|turn(ed)? off|switch(ed)? off)\b", question, re.I))
    if state in ("closed", "off"):
        text = f"{'Yes' if asks_closed else 'No'}: you {done} the {name} at {t} (the last thing I saw it do)."
    else:
        undo = "close" if state == "open" else "turn off"
        text = (f"{'Not that I saw' if asks_closed else 'Probably yes'}: I saw you {verb} the {name} at {t}, and I did not "
                f"see you {undo} it after that. It may still be {state.upper()}.")
    return {"answer": text, "lines": lines[-5:], "mode": "state", "verdict": "yes" if text.startswith(("Yes", "Probably yes")) else "no"}


def say(r: dict, origin: datetime, now: datetime | None = None, came_on: datetime | None = None) -> str:
    """The paper's Mnemo answer in words for the person: its verdict first, then the model's own sentence. came_on: when
    the camera came on that day, said with a "no" when it was late."""
    when = lambda t: f"{clock(t, origin)}{day_words(origin + timedelta(seconds=t), now)}"
    rest = _VERDICT.sub("", r.get("raw") or "", count=1).strip()
    if r["answer"] == "cant_tell":
        if r.get("rule") == "medicine":
            return f"I can't tell: I did not see it. {PILL_BOX}"
        if r.get("rule"):
            days = {(origin + timedelta(seconds=t)).date() for gap in r["rule"][:2] for t in gap}
            at = lambda t: (origin + timedelta(seconds=t)).strftime("%H:%M" if len(days) == 1 else "%a %H:%M")
            gaps = "; ".join(f"{at(a)} to {at(b)}" for a, b in r["rule"][:2])
            if "t" in r:                                                   # seen, but a later time may be missed
                return (f"I can't tell if it was the last time: I saw it at {when(r['t'])}, but the camera was off for "
                        f"part of the time after that ({gaps}).")
            return f"I can't tell: the camera was off for part of that time ({gaps})."
        return "I can't tell from what I saw. " + rest
    if r["answer"] == "time":
        return f"At {when(r['t'])}. " + rest
    if r["answer"] == "yes":
        return "Yes. " + rest
    late = f" (the camera came on at {came_on:%H:%M})" if came_on and came_on.hour >= LATE_START else ""
    return f"No, I did not see that{late}. " + rest


def ask(question: str, diary: Diary, llm=None, now: datetime | None = None, text_embedder=None) -> dict:
    """A typed question → {"answer": words for the person, "lines": the diary lines it rests on, "mode": count |
    state | engram | free | search | none, "read_as": the question with typing slips corrected (when changed),
    "verdict": the paper's verdict for yes/no and "when" (yes | no | cant_tell | time)}."""
    now = now or datetime.now()
    words = {w for r in diary.rows for w in re.findall(r"[a-z]+", (r.get("object") or "").lower())}
    q = tidy_question(question, words)
    medicine = about_medicine(q)
    p, came_on = asked_period(q, now, diary.footage, diary.rows)
    rows = rows_between(diary, p.start, p.end)
    recent = rows if p.said else rows_between(diary, now - timedelta(days=1), now)      # the stove may be on since last night
    kind = kind_of(q)
    out = count_answer(q, rows, p.words) if kind == "count" else None
    if out is None and kind in ("count", "yesno") and _NOW_Q.search(q) and not p.open_start:
        out = state_answer(q, recent, now)              # "is the tap still on?"; "did I turn it on?" is an action
    if out is None and kind in ("yesno", "when") and llm is not None:
        out = engram_answer(q, kind, p, came_on, diary, llm, now, text_embedder, medicine)
        if kind == "when" and not p.said and out["verdict"] in ("no", "cant_tell") and not out.pop("seen"):
            out = earlier(q, out, diary, llm, now, text_embedder)
        out.pop("seen", None)
    if out is None and kind == "yesno" and llm is None:
        out = state_answer(q, rows, now)                # no language model: "did I close the fridge?" from the diary
    if out is None:
        out = free_answer(q, rows, p.words, diary, now, llm, text_embedder)
    if medicine and kind != "what" and out["mode"] != "state" and out.get("verdict") != "yes" and PILL_BOX not in out["answer"]:
        out["answer"] = out["answer"].rstrip() + " " + PILL_BOX         # a count or a "last time" can miss a tablet too
    if q != question:
        out["read_as"] = q
    return out


def rows_between(diary: Diary, start: datetime, end: datetime) -> list[dict]:
    return [r for r in diary.rows if r["ts_end"] >= start and r["ts_start"] < end]


def engram_answer(q: str, kind: str, p: Period, came_on: datetime | None, diary: Diary, llm, now: datetime, text_embedder,
                  medicine: bool, cov: bool = True) -> dict:
    """Yes/no and "when": the paper's Mnemo (query/coverage_qa.py) about the period p. "seen": it gives a time."""
    origin = p.start.replace(hour=0, minute=0, second=0, microsecond=0)
    end = p.end - timedelta(seconds=1) if p.end == p.end.replace(hour=0, minute=0, second=0, microsecond=0) else p.end
    sec = diary.seconds(origin)
    qq = Question("ask", "", "medicine" if medicine else "", "", kind, q, (end - origin).total_seconds(),
                  (p.start - origin).total_seconds(), "")
    r = engram(qq, sec, sec.rows, llm, text_embedder, cov=cov, origin=origin, day=day_words(p.start, now).strip())
    _, hits = engram_context(qq, sec.rows, text_embedder, MAX_ROWS)
    return {"answer": say(r, origin, now, came_on), "lines": hits[:5], "mode": "engram", "verdict": r["answer"],
            "rule": r["rule"], "seen": origin + timedelta(seconds=r["t"]) if "t" in r else None}


def earlier(q: str, out: dict, diary: Diary, llm, now: datetime, text_embedder) -> dict:
    """"When did I last ...?", not seen today: the last time in the 7 days before, said after today's answer. The
    verdict stays today's."""
    day0 = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if not any(r.get("verb") for r in rows_between(diary, day0 - LOOK_BACK, day0)):
        return out
    before = engram_answer(q, "when", Period(day0 - LOOK_BACK, day0, "the 7 days before"), None, diary, llm, now, text_embedder,
                           False, cov=False)
    if before["verdict"] != "time":
        return out
    t = before["seen"]
    return dict(out, answer=f"{out['answer'].rstrip()} Before today, I last saw it at {t:%H:%M:%S}{day_words(t, now)}.",
                lines=(before["lines"] + out["lines"])[:5])


def free_answer(question: str, rows: list[dict], words: str, diary: Diary, now: datetime, llm=None,
                text_embedder=None) -> dict:
    """'Where did I leave my glasses?': the diary lines search finds, and the model answers in a few words. Without
    a language model, the matching lines themselves."""
    if not rows and words == "today":                     # nothing today: look back a week
        words, start = "the last 7 days", now - LOOK_BACK
        rows = [r for r in diary.rows if r["ts_end"] >= start and r["ts_start"] < now]
    if not rows:
        return {"answer": f"I have no records for {words}.", "lines": [], "mode": "none"}
    if llm is None:
        hits = retrieve(rows, question)
        if not hits:
            return {"answer": f"I didn't see that in my records ({len(rows)} entries {words}).", "lines": [], "mode": "search"}
        top = sorted(hits[:5], key=lambda r: r["ts_start"])
        text = "Matching records:\n" + "\n".join(
            f"- {fmt_time(r['ts_start'])}{day_words(r['ts_start'], now)}: {' '.join(x for x in (r['verb'], r['object']) if x)}"
            + (f" ({r['where'] or r['place']})" if (r.get('where') or r.get('place')) else "") for r in top)
        return {"answer": text, "lines": top, "mode": "search"}
    from search.rank import hybrid
    origin = rows[0]["ts_start"]
    cand = [dict(r, t=(r["ts_start"] - origin).total_seconds(), t_end=(r["ts_end"] - origin).total_seconds())
            for r in rows if r.get("verb") or r.get("seen")]                  # as search.engine.Searcher
    hits = hybrid(text=text_embedder)(cand, question, FREE_LINES) if cand else []
    context = sorted(hits or rows[-FREE_LINES:], key=lambda r: r["ts_start"])
    prompt = FREE_PROMPT.format(period=words, log="\n".join(dated(context, now)), question=question)
    return {"answer": llm.chat(prompt).strip(), "lines": context, "mode": "free"}
