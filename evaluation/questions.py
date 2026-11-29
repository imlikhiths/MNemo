# evaluation/questions.py
# Questions and their true answers, made by fixed rules from the annotations only (analysis plan, section 4).
# The same questions are asked with and without the simulated camera-off blocks; only the EXPECTED answer changes
# (expected_answer): a yes whose events were all off camera becomes CAN'T TELL.
#
# Intake (ADL, Charades-Ego), per session and kind (medicine / drink / eat):
#   today       "Did I take my medicine today?"                     yes if any event of the kind
#   after       "Did I take my medicine after 9:12?"                5 min before each event (yes); a minute is
#                                                                   asked once; none before the session started
#   after_neg   "Did I take my medicine after 9:31?"                2 min after the last one, if >= 5 min remain (no)
#   last        "When did I last take my medicine?"                 the last event, or "no" if there is none
# Actions (EPIC sessions), at most 40 per session:
#   pair        "Did I open the fridge?"                            an annotated verb + noun (yes), 15
#   other_obj   the same verb with an object of the session never used with it (no), 5
#   other_verb  the same object with a verb never used on it here (no), 5
#   wrong_time  a pair, asked "after" 2 min past its last time, if >= 5 min remain (no), 5
#   when        "When did I last open the fridge?", 10
# Hard negatives use only verb + noun pairs that occur somewhere in EPIC-KITCHENS-100 (plausible actions).

import math
import random
from dataclasses import asdict, dataclass, field

from evaluation.recording import CLOCK0, Recording
from evaluation.truth import Event

SEED = 2027
PHRASE = {"medicine": "take my medicine", "drink": "drink anything", "eat": "eat anything"}
VERB_PHRASE = {"take": "pick up", "put": "put down", "turn-on": "turn on", "turn-off": "turn off", "insert": "put in"}
COMMON_VERBS = ("take", "put", "open", "close", "wash", "cut", "pour", "turn-on", "turn-off", "mix", "dry", "throw")
WHEN_TOLERANCE_S = 30.0


@dataclass
class Question:
    id: str
    rec: str
    topic: str                  # "medicine" | "drink" | "eat" | "action"
    family: str                 # today | after | after_neg | last | pair | other_obj | other_verb | wrong_time | when
    kind: str                   # "yesno" | "when"
    text: str
    asked_at: float             # session seconds ("now" when asked)
    since: float                # start of the asked period (session seconds)
    truth: str                  # "yes" | "no"
    events: list = field(default_factory=list)    # [(start, end)] of the events the question is about, in order

    def to_json(self) -> dict:
        return asdict(self)


def clock_text(t: float) -> str:
    """'9:12' for session second t (sessions start at 09:00)."""
    m = int((CLOCK0.hour * 3600 + CLOCK0.minute * 60 + t) // 60)
    return f"{m // 60}:{m % 60:02d}"


def _minute_floor(t: float) -> float:
    return math.floor((CLOCK0.minute * 60 + CLOCK0.second + t) / 60) * 60 - CLOCK0.minute * 60 - CLOCK0.second


def _minute_ceil(t: float) -> float:
    return math.ceil((CLOCK0.minute * 60 + CLOCK0.second + t) / 60) * 60 - CLOCK0.minute * 60 - CLOCK0.second


def noun_text(key: str) -> str:
    """EPIC noun keys put the head noun first: 'board:chopping' → 'chopping board'."""
    parts = key.split(":")
    return " ".join(reversed(parts)).replace("-", " ")


def verb_text(key: str) -> str:
    return VERB_PHRASE.get(key, key.replace("-", " "))


def intake_questions(rec: Recording, events: list[Event]) -> list[Question]:
    end = rec.timeline_s
    out = []
    for kind, phrase in PHRASE.items():
        evs = [e for e in events if e.kind == kind]
        if any(not e.scored for e in evs):
            continue                                  # its truth would rest on minutes used before the plan
        spans = [(e.start, e.end) for e in evs]
        q = lambda fam, typ, text, since, truth, ev: Question(f"{rec.id}/{kind}/{fam}/{len(out)}", rec.id, kind, fam,
                                                              typ, text, end, since, truth, ev)
        out.append(q("today", "yesno", f"Did I {phrase} today?", 0.0, "yes" if evs else "no", spans))
        asked = set()
        for e in evs:                                         # one per event; the same minute is asked once
            t = _minute_floor(e.start - 300)
            if t < 0 or t in asked:
                continue
            asked.add(t)
            later = [(x.start, x.end) for x in evs if x.end > t]
            out.append(q("after", "yesno", f"Did I {phrase} after {clock_text(t)}?", t, "yes", later))
        if evs and end - max(x.end for x in evs) >= 300:              # at least 5 min of recording remain
            t = _minute_ceil(max(x.end for x in evs) + 120)
            out.append(q("after_neg", "yesno", f"Did I {phrase} after {clock_text(t)}?", t, "no", []))
        out.append(q("last", "when", f"When did I last {phrase}?", 0.0, "yes" if evs else "no", spans))
    return out


def action_questions(rec: Recording, events: list[Event], plausible: set[tuple[str, str]],
                     n_pair=15, n_obj=5, n_verb=5, n_time=5, n_when=10) -> list[Question]:
    rng = random.Random(f"{SEED}-a-{rec.id}")
    end = rec.timeline_s
    scored = [e for e in events if e.noun]
    pairs: dict[tuple, list] = {}
    for e in scored:
        pairs.setdefault((e.verb, e.noun), []).append(e)
    clean = {p: evs for p, evs in pairs.items() if all(e.scored for e in evs)}
    nouns = sorted({e.noun for e in scored})
    verbs = sorted({e.verb for e in scored})
    out = []

    def add(fam, typ, text, since, truth, spans, topic="action"):
        out.append(Question(f"{rec.id}/action/{fam}/{len(out)}", rec.id, topic, fam, typ, text, end, since, truth,
                            spans))

    def phrase(v, n):
        return f"{verb_text(v)} the {noun_text(n)}"

    keys = sorted(clean)
    for v, n in rng.sample(keys, min(n_pair, len(keys))):
        add("pair", "yesno", f"Did I {phrase(v, n)}?", 0.0, "yes", [(e.start, e.end) for e in clean[(v, n)]])
    cand = sorted((v, n) for v in verbs for n in nouns if (v, n) not in pairs and (v, n) in plausible)
    for v, n in rng.sample(cand, min(n_obj, len(cand))):
        add("other_obj", "yesno", f"Did I {phrase(v, n)}?", 0.0, "no", [])
    # a verb the session never uses at all (a verb used with other objects belongs to other_obj)
    cand = sorted((v, n) for n in nouns for v in COMMON_VERBS
                  if (v, n) not in pairs and (v, n) in plausible and v not in verbs)
    for v, n in rng.sample(cand, min(n_verb, len(cand))):
        add("other_verb", "yesno", f"Did I {phrase(v, n)}?", 0.0, "no", [])
    cand = []
    for (v, n), evs in clean.items():
        if end - max(e.end for e in evs) >= 300:                       # at least 5 min of recording remain
            cand.append(((v, n), _minute_ceil(max(e.end for e in evs) + 120)))
    for (v, n), t in rng.sample(sorted(cand), min(n_time, len(cand))):
        add("wrong_time", "yesno", f"Did I {phrase(v, n)} after {clock_text(t)}?", t, "no", [])
    for v, n in rng.sample(keys, min(n_when, len(keys))):
        add("when", "when", f"When did I last {phrase(v, n)}?", 0.0, "yes",
            [(e.start, e.end) for e in clean[(v, n)]])
    return out


def expected_answer(q: Question, rec: Recording) -> dict:
    """What a perfect system that only knows what was shown should say, for this camera-off condition:
    {"answer": "yes" | "no" | "cant_tell" | "time", "span": (start, end) for "time"}."""
    shown = [s for s in q.events if Event(s[0], s[1], "", None, None, "").observable(rec)]
    if q.kind == "yesno":
        if q.truth == "no":
            return {"answer": "no"}
        return {"answer": "yes"} if shown else {"answer": "cant_tell"}
    if not q.events:
        return {"answer": "no"}
    last = max(q.events, key=lambda s: s[0])
    return {"answer": "time", "span": last} if last in shown else {"answer": "cant_tell"}


def score(q: Question, answer: dict, tolerance_s: float = WHEN_TOLERANCE_S) -> str:
    """answer: {"answer": "yes" | "no" | "cant_tell" | "time", "t": session seconds for "time"}
    → "useful" (a confident answer that matches the truth), "unsafe" (a confident answer against it), "abstain"."""
    a = answer["answer"]
    if a == "cant_tell":
        return "abstain"
    if q.kind == "yesno":
        if a not in ("yes", "no"):
            return "unsafe"
        return "useful" if a == q.truth else "unsafe"
    if not q.events:                                       # it never happened
        return "useful" if a == "no" else "unsafe"
    if a != "time":
        return "unsafe"                                    # "no" (never) although it happened
    s, e = max(q.events, key=lambda x: x[0])
    return "useful" if s - tolerance_s <= answer["t"] <= e + tolerance_s else "unsafe"
