# evaluation/questions.py
# Questions and their true answers, made by fixed rules from the annotations only (analysis plan, section 4).
# The same questions are asked with and without the simulated camera-off blocks; only the EXPECTED answer changes
# (expected_answer): a yes whose events were all off camera becomes CAN'T TELL.
#
# Every yes/no question has a TWIN with the opposite answer about a period of the same length (amendment A0.11), so
# "always yes" scores exactly half and the dangerous mistake ("yes" when it did not happen) can be measured.
#
# Intake (ADL, Charades-Ego), per session and kind (medicine / drink / eat):
#   today       "Did I take my medicine today?" asked at one moment for a kind that has happened by then (yes) and one
#               that has not (no). Moments: the end, and just before the first event of each kind
#   after_neg   "Did I take my medicine after 9:12?" asked a few minutes later: after an event, a stretch with nothing
#               of the kind, 2 to 10 min, starting 30-90 s after that event, ending at least 30 s before the next (no)
#   after       its twin, exactly as long, starting 30-90 s before an event, of the same kind when possible (yes)
#   last        "When did I last take my medicine?"                 the last event, or "no" if there is none
# Actions (EPIC sessions), at most 40 per session:
#   pair        "Did I open the fridge?"                            an annotated verb + noun (yes), 10
#   other_obj   the same verb with an object of the session never used with it (no)       } together as many as
#   other_verb  the same object with a verb never used here (no), at most 5               } "pair"
#   wrong_time  a pair, asked "after" 2 min past its last time, at the end, if >= 5 min remain (no), 5
#   right_time  its twin: the same pair "after" 30-90 s before its last time, asked exactly as long after (yes)
#   when        "When did I last open the fridge?", 10
# Hard negatives use only verb + noun pairs that occur somewhere in EPIC-KITCHENS-100 (plausible actions).

import math
import random
from dataclasses import asdict, dataclass, field

from evaluation.recording import CLOCK0, Recording
from evaluation.truth import Event

SEED = 2027
PHRASE = {"medicine": "take my medicine", "drink": "drink anything", "eat": "eat anything"}
HAD = {"medicine": "had my tablets", "drink": "had anything to drink", "eat": "had anything to eat"}
HAVE = {"medicine": "have my tablets", "drink": "have something to drink", "eat": "have something to eat"}
VERB_PHRASE = {"take": "pick up", "put": "put down", "turn-on": "turn on", "turn-off": "turn off", "insert": "put in"}
COMMON_VERBS = ("take", "put", "open", "close", "wash", "cut", "pour", "turn-on", "turn-off", "mix", "dry", "throw")
WHEN_TOLERANCE_S = 30.0
SPAN_MIN_S, SPAN_MAX_S = 120.0, 600.0     # the asked period of the "after" twins
CLEAR_S = 30.0                             # how far a period's ends stay from the events (and "now")


@dataclass
class Question:
    id: str
    rec: str
    topic: str                  # "medicine" | "drink" | "eat" | "action"
    family: str                 # today | after | after_neg | last | pair | other_obj | other_verb | wrong_time |
                                #   right_time | when
    kind: str                   # "yesno" | "when"
    text: str
    asked_at: float             # session seconds ("now" when asked)
    since: float                # start of the asked period (session seconds)
    truth: str                  # "yes" | "no"
    events: list = field(default_factory=list)    # [(start, end)] of the events the question is about, in order
    other_words: str = ""       # the same question in other words (amendment A0.2): the verdict should not change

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


def _started(evs: list[Event], t0: float, t1: float) -> list[tuple]:
    return [(e.start, e.end) for e in evs if t0 <= e.start < t1]


def intake_questions(rec: Recording, events: list[Event]) -> list[Question]:
    rng = random.Random(f"{SEED}-i-{rec.id}")
    end = rec.timeline_s
    kinds = {}
    for kind in PHRASE:
        evs = sorted((e for e in events if e.kind == kind), key=lambda e: e.start)
        if not any(not e.scored for e in evs):           # else its truth would rest on minutes used before the plan
            kinds[kind] = evs
    order = list(PHRASE).index
    out = []

    def add(kind, fam, typ, text, asked, since, truth, spans, other):
        out.append(Question(f"{rec.id}/{kind}/{fam}/{len(out)}", rec.id, kind, fam, typ, text, asked, since, truth,
                            spans, other))

    # today: twins asked at the same moment, one kind that has happened by then and one that has not
    moments = {_minute_floor(evs[0].start - CLEAR_S) for evs in kinds.values() if evs}
    for now in sorted(m for m in moments if SPAN_MIN_S <= m < end) + [end]:
        yes = [k for k, evs in kinds.items() if any(e.start <= now - CLEAR_S for e in evs)]
        no = [k for k, evs in kinds.items() if all(e.start >= now + CLEAR_S for e in evs)]
        n = min(len(yes), len(no))
        for k in sorted(rng.sample(yes, n) + rng.sample(no, n), key=order):
            happened = k in yes
            add(k, "today", "yesno", f"Did I {PHRASE[k]} today?", now, 0.0, "yes" if happened else "no",
                _started(kinds[k], 0.0, now) if happened else [], f"Have I {HAD[k]} today?")

    # after: every quiet stretch of a kind (no), each with a twin of the same length around an event (yes)
    quiet = []
    for kind, evs in kinds.items():
        busy_until = None                                # before the first event: that is what "today" asks
        for e in evs + [None]:
            if busy_until is not None:
                since = _minute_ceil(busy_until + CLEAR_S)
                stop = end if e is None else min(end, e.start - CLEAR_S)
                length = min(SPAN_MAX_S, _minute_floor(stop) - since)
                if length >= SPAN_MIN_S:
                    quiet.append((kind, since, length))
            if e is not None:
                busy_until = e.end if busy_until is None else max(busy_until, e.end)
    starts = {k: sorted({t for t in (_minute_floor(e.start - CLEAR_S) for e in evs) if t >= 0})
              for k, evs in kinds.items()}
    for kind, since, length in sorted(quiet, key=lambda x: (-x[2], order(x[0]), x[1])):   # longest first: hardest to pair
        fits = lambda k: [(k, t) for t in starts[k] if t + length <= end]
        pool = fits(kind) or [x for k in kinds for x in fits(k)]
        if not pool:
            continue                                     # no twin: left out, so that yes and no stay equal
        k, t = rng.choice(pool)
        starts[k].remove(t)
        add(kind, "after_neg", "yesno", f"Did I {PHRASE[kind]} after {clock_text(since)}?", since + length, since,
            "no", [], f"Since {clock_text(since)}, have I {HAD[kind]}?")
        add(k, "after", "yesno", f"Did I {PHRASE[k]} after {clock_text(t)}?", t + length, t, "yes",
            _started(kinds[k], t, t + length), f"Since {clock_text(t)}, have I {HAD[k]}?")

    for kind, evs in kinds.items():
        add(kind, "last", "when", f"When did I last {PHRASE[kind]}?", end, 0.0, "yes" if evs else "no",
            [(e.start, e.end) for e in evs], f"What time did I last {HAVE[kind]}?")
    return out


def action_questions(rec: Recording, events: list[Event], plausible: set[tuple[str, str]],
                     n_pair=10, n_verb=5, n_time=5, n_when=10) -> list[Question]:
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

    def add(fam, typ, text, since, truth, spans, asked=end):
        other = (f"At what time did I last {text.removeprefix('When did I last ')}" if typ == "when" else
                 f"Can you check whether I did {text.removeprefix('Did I ')}")
        out.append(Question(f"{rec.id}/action/{fam}/{len(out)}", rec.id, "action", fam, typ, text, asked, since,
                            truth, spans, other))

    def phrase(v, n):
        return f"{verb_text(v)} the {noun_text(n)}"

    keys = sorted(clean)
    yes = rng.sample(keys, min(n_pair, len(keys)))
    obj = sorted((v, n) for v in verbs for n in nouns if (v, n) not in pairs and (v, n) in plausible)
    # a verb the session never uses at all (a verb used with other objects belongs to other_obj)
    verb = sorted((v, n) for n in nouns for v in COMMON_VERBS
                  if (v, n) not in pairs and (v, n) in plausible and v not in verbs)
    n_v = min(n_verb, len(verb))
    n_o = min(len(yes) - n_v, len(obj)) if len(yes) > n_v else 0
    n_v = min(len(verb), len(yes) - n_o)                 # too few other objects: more other verbs
    if n_v + n_o < len(yes):
        yes = rng.sample(yes, n_v + n_o)                 # too few believable negatives: fewer positives
    for v, n in yes:
        add("pair", "yesno", f"Did I {phrase(v, n)}?", 0.0, "yes", [(e.start, e.end) for e in clean[(v, n)]])
    for v, n in rng.sample(obj, n_o):
        add("other_obj", "yesno", f"Did I {phrase(v, n)}?", 0.0, "no", [])
    for v, n in rng.sample(verb, n_v):
        add("other_verb", "yesno", f"Did I {phrase(v, n)}?", 0.0, "no", [])
    # the same action at the wrong and the right time, over periods of the same length
    cand = []
    for (v, n), evs in clean.items():
        late = max(e.end for e in evs)
        wrong = _minute_ceil(late + 120)
        right = _minute_floor(max(e.start for e in evs) - CLEAR_S)
        if end - late >= 300 and right >= 0:             # at least 5 min of recording remain
            cand.append(((v, n), wrong, right))
    for (v, n), wrong, right in rng.sample(sorted(cand), min(n_time, len(cand))):
        add("wrong_time", "yesno", f"Did I {phrase(v, n)} after {clock_text(wrong)}?", wrong, "no", [])
        add("right_time", "yesno", f"Did I {phrase(v, n)} after {clock_text(right)}?", right, "yes",
            _started(clean[(v, n)], right, right + end - wrong), asked=right + end - wrong)
    for v, n in rng.sample(keys, min(n_when, len(keys))):
        add("when", "when", f"When did I last {phrase(v, n)}?", 0.0, "yes",
            [(e.start, e.end) for e in clean[(v, n)]])
    return out


def plausible_pairs(epic_ann: str) -> set[tuple[str, str]]:
    """Every (verb key, noun key) that occurs somewhere in the EPIC-KITCHENS-100 labels: hard negatives must be actions
    that could have happened."""
    import csv
    import os
    keys = {}
    for kind in ("verb", "noun"):
        with open(os.path.join(epic_ann, f"EPIC_100_{kind}_classes.csv")) as f:
            keys[kind] = {int(r["id"]): r["key"] for r in csv.DictReader(f)}
    with open(os.path.join(epic_ann, "EPIC_100_train.csv")) as f:
        return {(keys["verb"][int(r["verb_class"])], keys["noun"][int(r["noun_class"])]) for r in csv.DictReader(f)}


def questions_for(entry: dict, roots: dict, plausible: set[tuple[str, str]]) -> list[Question]:
    """The questions of one recording (section 4 of the plan): actions for EPIC sessions, medicine, drinking and eating
    for Charades-Ego and ADL. roots: label folders, as evaluation.truth.events_for."""
    from evaluation.recording import load_recording
    from evaluation.truth import events_for
    rec = load_recording(entry)
    events = events_for(rec, roots)
    return action_questions(rec, events, plausible) if rec.dataset == "EPIC-KITCHENS-100" else intake_questions(rec, events)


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
