# modules/vlm_logger.py
# STAGE 1: video → action log, using a vision-language model (VLM).
#
# Every VLM_WINDOW_S seconds, VLM_FRAMES frames go to the VLM with one question: "what does the
# camera wearer do with their hands?". The answer is parsed into rows
#   time | verb | object | place | where-it-ended-up
# and stored as TEXT in the activities table. Frames stay in RAM only (privacy, as before).
# Unlike the pick/put pipeline this is not limited to a fixed list of actions or objects.
#
# Two additions on top of plain captioning:
#   - OBJECT STATES: the VLM also reports whether the fridge/door/drawer/... is open or closed and
#     whether the tap/stove/light is on or off. A change between two described windows becomes a log
#     row ("closes fridge"), even when the VLM never wrote the action itself. Open/close and on/off
#     are exactly what a person with memory problems worries about, and what plain captions miss.
#   - INTERACTION TRIGGER: an optional per-window call/skip mask (modules/hoi_gate.py) so the VLM only
#     runs where the hands interact with something.
#   - STATE CHECK: the VLM reports "open"/"on" readily but almost never says "closed" (1 of 120 windows on
#     EPIC). So while the memory believes something is open/on, the next prompts explicitly ask for its
#     state; "closes fridge" is then seen instead of guessed, and alerts are verified, not stale.
#   - LOOP STOP: the VLM sometimes repeats one line over and over (27% of rows, 32% of VLM time on EPIC);
#     generation stops at the first repeated line or after VLM_MAX_ACTIONS actions.
# The raw VLM answer of every window is kept in memory (ActionLogger.windows), so the log can be
# rebuilt with other settings (no states, other gate threshold) without calling the VLM again.

import json
import os
import re
import time
from datetime import datetime, timedelta

import cv2
import numpy as np

import config as C

_INTRO = """These {n} frames cover {sec:.0f} seconds of video from a camera worn on the chest of the user \
(first-person view). Hands in the lower part of the image are the user's own hands.

List what the USER does with their hands or body in these {sec:.0f} seconds, for example: picks up, \
puts down, opens, closes, turns on, turns off, pours, eats, drinks, washes, cuts, wipes, presses, \
types, takes medicine. Ignore what other people do.

"""

PROMPT = _INTRO + """Answer with JSON only, in exactly this form:
{{"place": "<room or surface in view, e.g. kitchen counter>", "actions": [{{"verb": "<one verb>", "object": "<the object>", "where": "<where the object is or ends up, if visible>"}}]}}

If the user does nothing with their hands, use "actions": []. Do not invent objects you cannot see."""

PROMPT_STATES = _INTRO + """Answer with JSON only, in exactly this form:
{{"place": "<room or surface in view, e.g. kitchen counter>", "actions": [{{"verb": "<one verb>", "object": "<the object>", "where": "<where the object is or ends up, if visible>"}}], "states": [{{"object": "<name>", "state": "<open|closed|on|off>"}}]}}

"states": for each of these that is visible in the LAST frame, its state at that moment: fridge, freezer, \
oven, microwave, dishwasher, washing machine, door, drawer, cupboard (open or closed); tap, stove, light, \
tv (on or off). Leave out things you cannot see.
If the user does nothing with their hands, use "actions": []. Do not invent objects you cannot see."""

# v2 (VLM_FORMAT = "lines"): short lines instead of JSON (the VLM's time goes into WRITING, so fewer
# tokens = faster) and a fixed verb list, because free verbs ("moves plate", "transfers rice") neither
# answer "where did I put ...?" nor match annotations.
VERBS = ("picks up, puts down, opens, closes, turns on, turns off, pours, cuts, washes, wipes, stirs, eats, "
         "drinks, takes medicine, wears, takes off, presses, types, throws away")
_LINES_HEAD = """These {n} frames cover {sec:.0f} seconds of video from a camera worn on the chest of the user \
(first-person view). Hands in the lower part of the image are the user's own hands.

Report what the USER does with their hands or body in these {sec:.0f} seconds. Ignore what other people do.

Answer in exactly this format and nothing else:
PLACE: <room or surface in view, e.g. kitchen counter>
"""
_DID_LINE = "DID: <verb> | <object> | <where the object is or ends up, or ->\n"
_LINES_RULES = """
DID lines: one per action, in time order, at most """ + str(C.VLM_MAX_ACTIONS) + """, never the same line twice. \
The verb MUST be one of: """ + VERBS + """. Use the closest one (moving something to a new place = picks up, then \
puts down). No DID line if the user does nothing with their hands."""
_LINES_STATE_RULES = """
STATE lines: one for each of these that is visible in the LAST frame, with its state at that moment: fridge, \
freezer, oven, microwave, dishwasher, washing machine, door, drawer, cupboard (open or closed); tap, stove, light, \
tv (on or off)."""
_CHECK = """
CHECK: the user may have left these open or on: {objects}. For EACH of them write a STATE line \
(open/closed or on/off) as seen in the LAST frame, or "= not visible" if it is not in view."""
# SEEN line (VLM_SEEN, prompts lines-v4/v5, rejected): the objects in view, as the LAST line, generation stops
# right after it (loop_or_full). On Ego4D the diary named the asked-about object for only 38% of questions, because
# objects the user only LOOKS at were never written down; but with a SEEN line the model wrote half as many STATE
# lines and became 55% slower, so image search covers seen objects instead.
_SEEN_LINE = "SEEN: <objects in view, comma-separated>\n"
_SEEN_RULES = ("\nSEEN line (always the last line): at most " + str(C.VLM_MAX_SEEN) + " other objects you can "
               "clearly see (not people), the most noticeable first.")
_PIPES = "\nWrite every DID line with the two | separators exactly as shown."


# v6 (lines-v6, 2026-11-11): the camera can be anywhere, not only in a kitchen. On 13 non-kitchen Ego4D clips the
# v3 prompt (above) turned raking, pressing a button or rinsing a mat into "picks up ... / puts down ...", because the
# verb had to come from a fixed list ("use the closest one"); it reported a tap and a fridge outdoors, because STATE
# lines were asked "for each of" a list of kitchen appliances; and it named unknown things with a confident wrong
# word. v6: any action verb in one form (presses, rakes); picks up / puts down only for really lifting / setting down
# (so "where did I put X?" still works); opens / closes / turns on / turns off kept exact (state memory); a general
# name when unsure; STATE lines only for things clearly visible.
_V6_HEAD = """These {n} frames cover {sec:.0f} seconds of video from a camera worn on the chest of the user \
(first-person view). Hands in the lower part of the image are the user's own hands. The video can come from \
anywhere: a home, a workplace, a shop or outdoors.

Report what the USER does with their hands or body in these {sec:.0f} seconds. Ignore what other people do.

Answer in exactly this format and nothing else:
PLACE: <where the user is, e.g. living room, bedroom, garage, garden, office desk, shop, kitchen>
"""
_V6_RULES = """
DID lines: one per action, in time order, at most """ + str(C.VLM_MAX_ACTIONS) + """, never the same line twice.
- verb: the action itself, in this form: presses, rakes, folds, ties, sprays, sweeps, types on, scrolls, plugs in, \
hangs up, cuts, pours, wipes, washes. Use "picks up" and "puts down" ONLY when an object is lifted from or set down \
on a surface. For doors, lids, drawers, switches and taps use exactly: opens, closes, turns on, turns off.
- object: as specific as you are sure of. If you are not sure what it is, write a general name (tool, cloth, \
container, device, paper, bag) instead of guessing.
No DID line if the user does nothing with their hands. Holding something without doing anything with it is not an \
action."""
_V6_STATE_RULES = """
STATE lines: only for doors, drawers, cupboards, appliances, taps or lights that are clearly visible in the LAST \
frame, with their state at that moment. No STATE line for anything that is not in view."""


def v6_prompts() -> tuple[str, str]:
    actions = _V6_HEAD + _DID_LINE + _V6_RULES + _PIPES + "\nDo not invent objects you cannot see."
    states = (_V6_HEAD + "STATE: <object> = <open|closed|on|off>\n" + _DID_LINE + _V6_STATE_RULES + _V6_RULES
              + _PIPES + "\nDo not invent objects you cannot see.")
    return actions, states


def lines_prompts(seen: bool = C.VLM_SEEN) -> tuple[str, str]:
    """(actions only, actions + states) prompt templates; seen=False gives exactly the lines-v3 prompts."""
    sl, sr, pp = (_SEEN_LINE, _SEEN_RULES, _PIPES) if seen else ("", "", "")
    actions = _LINES_HEAD + _DID_LINE + sl + _LINES_RULES + pp + sr + "\nDo not invent objects you cannot see."
    states = (_LINES_HEAD + "STATE: <object> = <open|closed|on|off>\n" + _DID_LINE + sl + _LINES_STATE_RULES
              + _LINES_RULES + pp + sr + "\nDo not invent objects you cannot see.")
    return actions, states


PROMPT_LINES, PROMPT_LINES_STATES = lines_prompts()


def build_prompt(n: int, sec: float, track_states: bool = True, check: list[str] | None = None,
                 version: str | None = None) -> str:
    """version: a prompt version (default C.VLM_PROMPT_VERSION); "lines-v6" is the any-place prompt."""
    version = version or C.VLM_PROMPT_VERSION
    if C.VLM_FORMAT != "lines" and version != "lines-v6":
        return (PROMPT_STATES if track_states else PROMPT).format(n=n, sec=sec)
    v6 = version == "lines-v6"
    actions, states = v6_prompts() if v6 else lines_prompts(C.VLM_SEEN)
    if not track_states:
        return actions.format(n=n, sec=sec)
    p = states.format(n=n, sec=sec)
    if check:
        c = _CHECK.format(objects=", ".join(check))
        # before the SEEN rule: generation stops after the SEEN line, so the check must be answered earlier
        p = p.replace(_SEEN_RULES, c + _SEEN_RULES) if C.VLM_SEEN and not v6 else p + c
    return p


def loop_or_full(text: str, max_actions: int = C.VLM_MAX_ACTIONS) -> bool:
    """Stop generating? True once a complete DID line repeats an earlier one, max_actions is reached, or the
    (last) SEEN line is complete."""
    lines = [l.strip().lower() for l in text.split("\n")[:-1]]          # complete lines only
    did = [l for l in lines if l.startswith("did")]
    seen_done = C.VLM_SEEN and any(l.startswith("seen") for l in lines)
    return len(did) >= max_actions or len(did) != len(set(did)) or seen_done

ASK_VIDEO = """These {n} frames cover {sec:.0f} seconds of video from a camera worn on the chest of the user \
(first-person view). Hands in the lower part of the image are the user's own hands.

QUESTION: {question}
Answer in one short sentence, starting with "Yes" or "No"."""

ASK_TIME = """These {n} frames are spread evenly over {sec:.0f} seconds of video from a camera worn by the user \
(first-person view). Hands in the lower part of the image are the user's own hands.

QUESTION: {question}
At what time in the video can the answer be seen? Reply with the number of seconds from the start only."""

# ── object states ──
# Canonical names, most specific first ("fridge door" is the fridge, not a door).
_STATE_OBJECTS = [
    ("freezer", ("freezer",), "open"), ("fridge", ("fridge", "refrigerator"), "open"),
    ("dishwasher", ("dishwasher",), "both"), ("washing machine", ("washing machine", "washer"), "both"),
    ("microwave", ("microwave",), "both"), ("oven", ("oven",), "both"),
    ("drawer", ("drawer",), "open"), ("cupboard", ("cupboard", "cabinet", "closet", "wardrobe"), "open"),
    ("tap", ("tap", "faucet", "sink tap"), "on"), ("stove", ("stove", "hob", "burner", "cooktop", "gas"), "on"),
    ("tv", ("tv", "television"), "on"), ("light", ("light", "lamp"), "on"),
    ("door", ("door",), "open"),
]
_STATE_VALUE = {"open": "open", "opened": "open", "ajar": "open", "closed": "closed", "close": "closed",
                "shut": "closed", "on": "on", "running": "on", "lit": "on", "off": "off"}
_STATE_VERB = {"open": "opens", "closed": "closes", "on": "turns on", "off": "turns off"}


def canon_state_object(name: str | None) -> tuple[str, str] | None:
    """'Fridge door' → ('fridge', 'open'): canonical object and its kind ('open' = open/closed, 'on' = on/off,
    'both' = an appliance with a door and a power state)."""
    n = f" {(name or '').lower()} "
    for key, words, kind in _STATE_OBJECTS:
        if any(re.search(rf"\b{re.escape(w)}s?\b", n) for w in words):
            return key, kind
    return None


def canon_state(obj: str | None, state: str | None) -> tuple[str, str] | None:
    """('Refrigerator', 'Opened') → ('fridge', 'open'); ('oven', 'on') → ('oven power', 'on');
    None if unknown or mismatched (a door that is 'on')."""
    co = canon_state_object(obj)
    st = _STATE_VALUE.get((state or "").strip().lower())
    if not co or not st:
        return None
    key, kind = co
    door = st in ("open", "closed")
    if kind == "both":
        return (key, st) if door else (f"{key} power", st)
    if (kind == "open") != door:
        return None
    return key, st


def state_object_name(key: str) -> str:
    return key.removesuffix(" power")


class StateTracker:
    """Remembers the last seen state of each object; a change becomes an action row."""

    def __init__(self):
        self.last: dict[str, tuple[str, datetime]] = {}

    def update(self, states: list[dict], ts: datetime) -> list[dict]:
        """states: [{"object", "state"}] seen at the end of the window ending at ts → derived actions."""
        out = []
        for s in states:
            c = canon_state(s.get("object"), s.get("state"))
            if not c:
                continue
            key, st = c
            prev = self.last.get(key)
            if prev and prev[0] != st:
                out.append({"verb": _STATE_VERB[st], "object": state_object_name(key), "where": None,
                            "state_change": f"{key}: {prev[0]} → {st}"})
            self.last[key] = (st, ts)
        return out

    def to_check(self, ts: datetime, max_age_s: float = C.STATE_CHECK_MAX_AGE_S, k: int = 3) -> list[str]:
        """Objects believed open/on (seen in the last max_age_s), most recent first: ask the VLM about them."""
        act = [(t, key) for key, (st, t) in self.last.items()
               if st in ("open", "on") and (ts - t).total_seconds() <= max_age_s]
        out = []
        for _, key in sorted(act, key=lambda x: x[0], reverse=True):     # stable: ties keep report order
            name = state_object_name(key) + (" (on or off)" if key.endswith(" power") else "")
            if name not in out:
                out.append(name)
        return out[:k]

    def current(self) -> dict[str, tuple[str, datetime]]:
        return dict(self.last)


def _same_action(a: dict, b: dict) -> bool:
    """Does derived action a repeat something the VLM already wrote in b? ('opens', 'fridge door') vs ('opens', 'fridge')."""
    va, vb = (a.get("verb") or "").split()[:1], (b.get("verb") or "").split()[:1]
    if not va or va != vb:
        return False
    if (a.get("verb") or "").startswith("turn") and (a.get("verb") != b.get("verb")):
        return False
    ca = canon_state_object(a.get("object"))
    cb = canon_state_object(b.get("object"))
    return bool(ca and cb and ca[0] == cb[0])


# ── parsing ──

def _clean(x) -> str | None:
    return str(x or "").strip().lower() or None


_NONE = {"", "-", "->", "none", "n/a", "unknown", "null"}


# Verbs of the fixed list (longest first, so "picks up" wins over "picks"), plus common extras the model uses.
_KNOWN_VERBS = sorted({v.strip() for v in VERBS.split(",")} | {"takes out", "puts away", "puts in", "takes", "holds"},
                      key=len, reverse=True)


_IRREGULAR = {"do": "does", "go": "goes", "have": "has"}


def canon_verb(verb: str) -> str:
    """One form for every verb, so the same action is counted the same way: "press" / "presses" → "presses",
    "rake" → "rakes", "carry" → "carries". Verbs already in that form are kept."""
    words = verb.split()
    if not words or verb in _KNOWN_VERBS:
        return verb
    w = words[0]
    if w.endswith("ing") or w.endswith("ed") or (w.endswith("s") and not w.endswith("ss")):
        return verb
    if w in _IRREGULAR:
        w = _IRREGULAR[w]
    elif w.endswith(("s", "sh", "ch", "x", "z", "o")):
        w += "es"
    elif w.endswith("y") and len(w) > 1 and w[-2] not in "aeiou":
        w = w[:-1] + "ies"
    else:
        w += "s"
    return " ".join([w] + words[1:])


# ── DID lines ──
# Asked for: "verb | object | where". What Qwen also writes (14,331 real lines of the prompt test):
#   picks up | plastic bag -> kitchen counter                  the place after an arrow
#   picks up | cup | table -> puts down | cup | sink           several actions in a row
#   picks up bottle -> fridge, pours bottle -> pot             plain text
#   picks up | box | floor -> holds it                         what the hand does meanwhile: not an action
#   closes cupboard -> cupboard = closed                       a state inside a DID line
# One rule covers them all: after an arrow, a verb starts the next action and anything else is a place.

# First words of the verbs that can follow an arrow: the fixed list plus those Qwen uses on its own.
_NEXT_VERBS = {v.split()[0] for v in _KNOWN_VERBS} | set(
    "adjusts bends carries covers drops flips folds leans lifts moves places pulls pushes puts reaches removes rinses "
    "rubs scoops scrolls shakes sits sprays spreads squeezes stands steps sweeps touches turns twists unscrews uses "
    "walks watches writes".split())
_PARTICLES = {"up", "down", "away", "forward", "back", "around", "out", "together"}     # "walks away": one verb
_VERB_PREPS = {("looks", "at"), ("types", "on"), ("writes", "on"), ("writes", "in"), ("plugs", "in")}
_PREP = (r"(?:on top of|in front of|next to|away from|out of|on|in|into|onto|to|toward|towards|from|at|inside|under|near|"
         r"behind|beside|above|over|through|across|against)")
_PREP_ONLY = re.compile(_PREP)
_PLACE_FIRST = re.compile(rf"(?:{_PREP}|with)\b")                           # "to kitchen", "with left hand"
_PLACE_INSIDE = re.compile(rf"(.+?)\s+(?:back\s+)?({_PREP}\s+.+)")          # "water into glass"
_NOT_A_PLACE = re.compile(r"with\b.*|it\b.*|holds?\b.*|open|closed|on|off|same place|not visible|"
                          r"(?:(?:in|on|to|into|from) )?(?:the )?(?:(?:left|right|both|other|user'?s?) )?"
                          r"(?:hands?|mouth|air|body|fingers?)")

# The camera and the hands move all the time: "moves | camera left", "moves | hands" say nothing about the user's day.
_IDLE = re.compile(r"(?:moves|pans|adjusts|holds|raises|rests|places) (?:(?:the|left|right|both|user'?s?) )*"
                   r"(?:camera|hands?|arms?|fingers?|legs?|foot|feet|head|body)"
                   r"(?: (?:up|down|left|right|around|along|forward|back|away|over|across|to|towards?|from)\b.*)?")


class _Action:
    """One action of a DID line while the line is read. field: what the next "|" field is (1 object, 2 and more place)."""

    def __init__(self, verb: str, before: "_Action | None"):
        self.verb, self.object, self.places, self.field = verb, None, [], 1
        self.last_object = before and (before.object or before.last_object)      # "... | cup -> puts it down": it = the cup
        self.real = before is None or verb != "holds"                            # "... -> holds it" is not an action

    def name(self, text: str, plain: bool = False):
        """The object. plain: from plain text, where the place follows the object ("water into glass")."""
        self.field = 2
        if _PLACE_FIRST.match(text):
            self.places.append(text)
            return
        m = _PLACE_INSIDE.fullmatch(text) if plain else None
        if m:
            text = m.group(1)
            self.places.append(m.group(2))
        if text in ("it", "them"):
            text = self.last_object
        self.object = ", ".join(x for x in (self.object, text) if x) or None      # "plates, cups" is one object

    def row(self) -> dict:
        obj = self.object or (self.last_object if self.verb in _KNOWN_VERBS else None)     # "... -> puts down"
        places = []
        for p in self.places:
            if places and _PREP_ONLY.fullmatch(places[-1]):                        # "holds | cracker | on | plate"
                places[-1] += " " + p
            else:
                places.append(p)
        places = [re.sub(r"^(?:from|to|into) (?:the )?", "", p) for p in places if not _NOT_A_PLACE.fullmatch(p)]
        places = [p for p in places if p and p != obj and not _PREP_ONLY.fullmatch(p)]
        where = None
        if places:                                            # "floor -> table": picked up FROM the first, put ON the last
            where = places[0] if self.verb.split()[0] in ("picks", "takes", "removes") else places[-1]
        return {"verb": canon_verb(self.verb), "object": obj, "where": where}


def _split_verb(text: str, after_arrow: bool) -> tuple[str, str] | None:
    """"puts down cup" → ("puts down", "cup"); after an arrow only when it starts with a verb, else None (a place)."""
    w = text.split()
    if after_arrow and w[0] not in _NEXT_VERBS:
        return None
    if len(w) > 2 and f"{w[0]} {w[-1]}" in _KNOWN_VERBS:                            # "puts food down"
        return f"{w[0]} {w[-1]}", " ".join(w[1:-1])
    known = next((v for v in _KNOWN_VERBS if text == v or text.startswith(v + " ")), None)
    n = len(known.split()) if known else 1
    while n < len(w) and w[n] in _PARTICLES:
        n += 1
    if n < len(w) and (w[n - 1], w[n]) in _VERB_PREPS:
        n += 1
    return " ".join(w[:n]), " ".join(w[n:])


def _did_actions(body: str) -> list[dict]:
    """One DID line → its actions [{verb, object, where}]."""
    first, *more = re.split(r"(?:->\s*)?\bDID\s*:", body, flags=re.I)                # "... -> DID: holds | pen": a new line
    body = " ".join(first.lower().split())
    acts: list[_Action] = []
    sep = None
    for tok in re.split(r"(->|\|)" if "|" in body else r"(->|,)", body):
        tok = tok.strip()
        if tok in ("->", "|", ","):
            if sep == tok == "|" and acts:                    # "walks | | kitchen": an empty field
                acts[-1].field += 1
            sep = tok
            continue
        cur = acts[-1] if acts else None
        if tok in _NONE or "=" in tok or tok == "not visible":
            if sep == "|" and cur:
                cur.field += 1
        else:
            may_start = cur is None or sep != "|" or cur.field > 2
            verb = _split_verb(tok, after_arrow=cur is not None) if may_start else None
            if verb:
                cur = _Action(verb[0], cur)
                acts.append(cur)
                if verb[1]:
                    cur.name(verb[1], plain=True)
            elif sep == "," or cur.field == 1 and (sep == "|" or cur.verb in _KNOWN_VERBS):
                cur.name(tok)                                 # also "picks up -> bottle -> counter"
            else:
                cur.places.append(tok)
                cur.field = 3
        sep = None
    rows = [a.row() for a in acts if a.real] + [a for m in more for a in _did_actions(m)]
    return [r for r in rows if not _IDLE.fullmatch(f"{r['verb']} {r['object']}")]


def _parse_lines(text: str, out: dict) -> dict:
    for line in text.splitlines():
        m = re.match(r"\s*[-*]?\s*(PLACE|SEEN|DID|STATE)\s*:\s*(.*)", line, re.I)
        if not m:
            continue
        kind, body = m.group(1).upper(), m.group(2).strip()
        if kind == "PLACE":
            out["place"] = None if body.lower() in _NONE else body
        elif kind == "SEEN":
            for x in re.split(r"[,;]", body):
                x = x.strip().strip(".").lower()
                if x not in _NONE and x not in out["seen"] and len(out["seen"]) < C.VLM_MAX_SEEN:
                    out["seen"].append(x)
        elif kind == "DID":
            out["actions"] += _did_actions(body)
        else:
            sm = re.match(r"(.+?)\s*[=:]\s*([A-Za-z]+)\s*$", body)
            if sm:
                out["states"].append({"object": sm.group(1).strip().lower(), "state": sm.group(2).lower()})
    return out


def _what(a: dict) -> tuple:
    """What makes two lines the same action: verb and object, or the place when there is no object ("walks")."""
    return a["verb"], a["object"] or a["where"]


def _dedupe(out: dict) -> dict:
    """The same action twice in one window is a generation loop, not two actions: keep the first."""
    seen, acts = set(), []
    for a in out["actions"]:
        key = _what(a)
        if key not in seen:
            seen.add(key)
            acts.append(a)
    out["actions"] = acts[:C.VLM_MAX_ACTIONS]
    return out


def parse_output(text: str) -> dict:
    """Extract {"place", "seen": [objects], "actions": [{verb, object, where}], "states": [{object, state}], "raw"} from
    model text: the line format or v1 JSON. Tolerates code fences, extra words and answers cut off
    mid-way; never raises."""
    return _dedupe(_parse_any(text))


def _parse_any(text: str) -> dict:
    out = {"place": None, "seen": [], "actions": [], "states": [], "raw": text.strip()}
    if re.search(r"^\s*[-*]?\s*(PLACE|SEEN|DID|STATE)\s*:", text, re.I | re.M):
        return _parse_lines(text, out)
    m = re.search(r"\{.*\}", text, re.S)
    d = None
    if m:
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            d = None
    if isinstance(d, dict):
        place = d.get("place")
        out["place"] = (str(place).strip() or None) if place else None
        actions, states = d.get("actions") or [], d.get("states") or []
    else:
        # broken/cut-off JSON: keep every complete {...} item that has a verb or a state
        pm = re.search(r'"place"\s*:\s*"([^"]*)"', text)
        out["place"] = (pm.group(1).strip() or None) if pm else None
        actions, states = [], []
        for item in re.findall(r"\{[^{}]*\}", text):
            try:
                x = json.loads(item)
            except json.JSONDecodeError:
                continue
            if isinstance(x, dict) and "verb" in x:
                actions.append(x)
            elif isinstance(x, dict) and "state" in x:
                states.append(x)
    for a in actions if isinstance(actions, list) else []:
        if not isinstance(a, dict) or not a.get("verb"):
            continue
        out["actions"].append({"verb": _clean(a.get("verb")), "object": _clean(a.get("object")),
                               "where": _clean(a.get("where"))})
    for s in states if isinstance(states, list) else []:
        if isinstance(s, dict) and s.get("object") and s.get("state"):
            out["states"].append({"object": _clean(s["object"]), "state": _clean(s["state"])})
    return out


# ── the model ──

def video_batch(clips: list[tuple[list[np.ndarray], float, str]]) -> tuple[list, list, list]:
    """clips: [(BGR frames, seconds they cover, prompt)] → (chats, videos, metadata), exactly as Qwen gets them: an even
    number of frames (the model pairs frames in time), C.VLM_FRAME_W pixels wide, RGB. Our own diary writer is trained
    on the same (writer/train.py)."""
    chats, videos, meta = [], [], []
    for frames, seconds, prompt in clips:
        if len(frames) % 2:
            frames = frames + [frames[-1]]
        h, w = frames[0].shape[:2]
        size = (C.VLM_FRAME_W, round(h * C.VLM_FRAME_W / w))
        videos.append(np.stack([cv2.cvtColor(cv2.resize(f, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                                for f in frames]))
        meta.append({"total_num_frames": len(frames), "fps": len(frames) / max(seconds, 1e-3),
                     "frames_indices": list(range(len(frames)))})
        chats.append([{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}])
    return chats, videos, meta


def adapter_fingerprint(folder: str) -> str:
    """The first 12 hex digits of the sha256 of an adapter's weights: two different writers never share cached answers."""
    import hashlib
    with open(os.path.join(folder, "adapter_model.safetensors"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def memory_saving_attention():
    """GPUs older than the A100 (the T4 too) have no fast attention kernel for grouped keys. For a single prompt
    transformers asks for one anyway, and PyTorch then builds the whole word-by-word table: 32 x n x n numbers, 16 GB
    for 16,000 words (the answering run of 5 Dec ran out of memory this way). With the keys repeated, PyTorch's
    memory-saving kernel runs instead, as it already does for padded batches. Same answers, memory grows with n only."""
    import transformers.integrations.sdpa_attention as sdpa
    sdpa.use_gqa_in_sdpa = lambda attention_mask, key: False


class VLMDescriber:
    """Wraps a Hugging Face vision-language model (Qwen3-VL by default)."""

    def __init__(self, model_id: str = C.VLM_MODEL, model=None, processor=None, device: str | None = None,
                 track_states: bool = C.VLM_TRACK_STATES, adapter: str | None = None):
        """adapter: folder of a LoRA adapter (our own diary writer, writer/train.py), merged into the model."""
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.track_states = track_states
        version = C.MODEL_VERSIONS.get(model_id)                                # None: the newest
        self.processor = processor or AutoProcessor.from_pretrained(model_id, revision=version)
        cuda = torch.cuda.is_available()
        if cuda and torch.cuda.get_device_capability()[0] < 8:
            memory_saving_attention()
        if model is None:
            # float16 on GPU (the T4 has no bfloat16 support); float32 on CPU
            model = AutoModelForImageTextToText.from_pretrained(
                model_id, revision=version, dtype=torch.float16 if cuda else torch.float32,
                device_map="auto" if cuda else None)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        self.model_id = model_id + (f"+lora-{adapter_fingerprint(adapter)}" if adapter else "")   # cache key
        self.model = model.eval()
        self.device = next(self.model.parameters()).device

    def _generate(self, chats: list[list[dict]], videos=None, metadata=None, max_new_tokens=C.VLM_MAX_NEW_TOKENS,
                  stop_on_loop: bool = False) -> list[str]:
        """One answer per chat, all written at the same time: a GPU needs little longer for several than for one."""
        from transformers import StoppingCriteria, StoppingCriteriaList
        from transformers.video_utils import VideoMetadata
        kwargs = dict(text=[self.processor.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                            for c in chats], return_tensors="pt", padding=True, padding_side="left")
        if videos is not None:
            kwargs.update(videos=videos, do_sample_frames=False,
                          video_metadata=[VideoMetadata(**m) for m in metadata])
        inputs = self.processor(**kwargs).to(self.device)
        n0, proc, torch = inputs["input_ids"].shape[1], self.processor, self.torch

        class _Loop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                texts = proc.batch_decode(input_ids[:, n0:], skip_special_tokens=True)
                return torch.tensor([loop_or_full(t) for t in texts], device=input_ids.device)

        extra = {"stopping_criteria": StoppingCriteriaList([_Loop()])} if stop_on_loop else {}
        try:
            with torch.no_grad():
                out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, **extra)
        except torch.cuda.OutOfMemoryError:
            if len(chats) == 1:
                raise
            print(f"  {len(chats)} at once do not fit on the GPU: answering them in two halves", flush=True)
            out = None
        if out is None:                                       # outside "except", so that the failed try is freed first
            del inputs
            torch.cuda.empty_cache()
            h = len(chats) // 2
            return [a for x in (slice(None, h), slice(h, None)) for a in self._generate(
                chats[x], videos and videos[x], metadata and metadata[x], max_new_tokens, stop_on_loop)]
        return self.processor.batch_decode(out[:, n0:], skip_special_tokens=True)

    def video_calls(self, clips: list[tuple[list[np.ndarray], float, str]], max_new_tokens=C.VLM_MAX_NEW_TOKENS,
                    stop_on_loop: bool = C.VLM_FORMAT == "lines") -> list[str]:
        """clips: [(frames, seconds they cover, prompt)] → one answer each."""
        chats, videos, meta = video_batch(clips)
        return self._generate(chats, videos, meta, max_new_tokens, stop_on_loop)

    def _video_call(self, frames_bgr: list[np.ndarray], seconds: float, prompt_fn, max_new_tokens,
                    stop_on_loop: bool = False) -> str:
        n = len(frames_bgr) + len(frames_bgr) % 2
        return self.video_calls([(frames_bgr, seconds, prompt_fn(n))], max_new_tokens, stop_on_loop)[0]

    def describe(self, frames_bgr: list[np.ndarray], seconds: float, check: list[str] | None = None,
                 version: str | None = None) -> str:
        """frames_bgr: evenly spaced frames covering `seconds` of video. check: objects whose state must be
        reported (StateTracker.to_check). version: prompt version (default C.VLM_PROMPT_VERSION)."""
        return self._video_call(frames_bgr, seconds,
                                lambda n: build_prompt(n, seconds, self.track_states, check, version),
                                C.VLM_MAX_NEW_TOKENS, stop_on_loop=C.VLM_FORMAT == "lines")

    def ask_video(self, frames_bgr: list[np.ndarray], seconds: float, question: str) -> str:
        """Ask a question directly about the frames (the no-memory baseline in the QA benchmark)."""
        return self._video_call(frames_bgr, seconds,
                                lambda n: ASK_VIDEO.format(n=n, sec=seconds, question=question), 60)

    def ask_time(self, frames_bgr: list[np.ndarray], seconds: float, question: str) -> str:
        """Ask WHEN the answer is visible (the no-memory baseline in the Ego4D NLQ test)."""
        return self._video_call(frames_bgr, seconds,
                                lambda n: ASK_TIME.format(n=n, sec=seconds, question=question), 20)

    def chat(self, prompt: str, max_new_tokens: int = 300) -> str:
        """Text-only question (used by stage 2 to answer from the log)."""
        return self.chats([prompt], max_new_tokens)[0]

    def chats(self, prompts: list[str], max_new_tokens: int = 300) -> list[str]:
        """Several text-only questions, answered at the same time."""
        return [a.strip() for a in self._generate([[{"role": "user", "content": [{"type": "text", "text": p}]}]
                                                    for p in prompts], max_new_tokens=max_new_tokens)]

    def look(self, images_bgr: list[np.ndarray], labels: list[str], prompt: str, max_new_tokens: int = 60) -> str:
        """Pictures, each after its label (for example its clock time), then the prompt: the VLM asked directly."""
        from PIL import Image
        content, images = [], []
        for im, label in zip(images_bgr, labels, strict=True):
            h, w = im.shape[:2]
            im = cv2.resize(im, (C.VLM_FRAME_W, round(h * C.VLM_FRAME_W / w)), interpolation=cv2.INTER_AREA)
            images.append(Image.fromarray(np.ascontiguousarray(im[:, :, ::-1])))
            content += [{"type": "text", "text": label}, {"type": "image"}]
        content.append({"type": "text", "text": prompt})
        text = self.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                  add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, return_tensors="pt").to(self.device)
        n0 = inputs["input_ids"].shape[1]
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.decode(out[0, n0:], skip_special_tokens=True).strip()


# ── the logger ──

class ActionLogger:
    """Runs the describer over a video and writes activity rows to the store."""

    def __init__(self, describer, store=None, window_s: float = C.VLM_WINDOW_S, frames: int = C.VLM_FRAMES,
                 track_states: bool = C.VLM_TRACK_STATES, embedder=None):
        """embedder: optional modules.landmarks.ClipEmbedder; then every window, described or skipped, gets an
        image fingerprint rec["fp"] (CLIP vector of its middle frame) for image search (search/), also written to
        the store when there is one."""
        self.describer = describer
        self.embedder = embedder
        self.store = store
        self.window_s = window_s
        self.frames = frames
        self.track_states = track_states
        self.windows: list[dict] = []          # raw VLM answer per window (for replay())
        self.tracker = StateTracker()

    def run(self, source, start_time: datetime | None = None, verbose: bool = True,
            max_seconds: float | None = None, call: np.ndarray | None = None,
            scores: np.ndarray | None = None) -> tuple[list[dict], dict]:
        """call: optional bool per window (from hoi_gate.gate_decisions); False = skip the VLM there.
        scores: optional trigger score per window, only printed."""
        from modules.video_source import get_frames
        start_time = start_time or datetime.now()
        fps = self.frames / self.window_s
        rows, window, t_run, busy = [], [], time.time(), 0.0
        self.windows, self.tracker = [], StateTracker()
        last_t = 0.0
        for frame in get_frames(source, start_time, fps=fps):
            if max_seconds is not None and frame.t >= max_seconds:
                break
            window.append(frame)
            last_t = frame.t
            if len(window) == self.frames:
                busy += self._window(window, rows, verbose, call, scores)
                window = []
        if len(window) >= 2:                                  # leftover tail of the video
            busy += self._window(window, rows, verbose, call, scores)
        video_s = last_t + 1.0 / fps
        n_called = sum(w["called"] for w in self.windows)
        stats = {"windows": len(self.windows), "vlm_calls": n_called, "video_seconds": round(video_s, 1),
                 "model_seconds": round(busy, 1), "wall_seconds": round(time.time() - t_run, 1),
                 # < 1.0 means faster than real time
                 "real_time_factor": round(busy / video_s, 2) if video_s else None,
                 "rows": len(rows)}
        return rows, stats

    def _window(self, window, rows, verbose, call, scores) -> float:
        k = len(self.windows)
        seconds = window[-1].t - window[0].t + self.window_s / self.frames
        rec = {"k": k, "t": window[0].t, "ts": window[0].ts, "seconds": seconds, "text": None, "dt": 0.0,
               "called": True}
        if self.embedder is not None:
            t0 = time.time()
            rec["fp"] = self.embedder.embed([window[len(window) // 2].image])[0]
            rec["fp_dt"] = time.time() - t0
            if self.store is not None:                  # the diary file keeps it for search/ (no image is kept)
                self.store.add_fingerprint(window[0].ts, window[0].ts + timedelta(seconds=seconds), rec["fp"],
                                           self.embedder.model_id)
        if call is not None and k < len(call) and not call[k]:
            rec["called"] = False
            self.windows.append(rec)
            if verbose:
                sc = f" (trigger {scores[k]:.2f})" if scores is not None and k < len(scores) else ""
                print(f"  [{window[0].t:6.1f}s]  --  | skipped: no hand interaction{sc}", flush=True)
            return 0.0
        check = self.tracker.to_check(window[0].ts) if self.track_states else []
        rec["check"] = check
        t0 = time.time()
        frames = [f.image for f in window]
        # describers without the check option (tests, older code) are called the old way
        rec["text"] = (self.describer.describe(frames, seconds, check=check) if check
                       else self.describer.describe(frames, seconds))
        rec["dt"] = time.time() - t0
        self.windows.append(rec)
        new, parsed = ingest(rec, rows, self.tracker if self.track_states else None, self.store)
        if verbose:
            acts = "; ".join(f"{r['verb']} {r['object'] or ''}".strip() + (" [state]" if r.get("source") == "state" else "")
                             for r in new if r["verb"]) or "-"
            st = " ".join(f"{c[0]}={c[1]}" for c in (canon_state(x["object"], x["state"]) for x in parsed["states"]) if c)
            print(f"  [{window[0].t:6.1f}s] {rec['dt']:4.1f}s | place: {parsed['place'] or '?':18s} | {acts}"
                  + (f"  | states: {st}" if st else ""), flush=True)
        return rec["dt"]


def ingest(rec: dict, rows: list[dict], tracker: StateTracker | None, store=None) -> tuple[list[dict], dict]:
    """One described window → new rows appended to `rows` (and the store). Shared by run() and replay()."""
    parsed = parse_output(rec["text"] or "")
    ts0, ts1 = rec["ts"], rec["ts"] + timedelta(seconds=rec["seconds"])
    actions = [dict(a, source="vlm") for a in parsed["actions"]]
    if tracker is not None:
        for d in tracker.update(parsed["states"], ts1):
            if not any(_same_action(d, a) for a in actions):
                actions.append(dict(d, source="state"))
    new = []
    for a in actions or [{"verb": None, "object": None, "where": None, "source": "vlm"}]:
        row = {"ts_start": ts0, "ts_end": ts1, "verb": a["verb"], "object": a["object"],
               "where": a["where"], "place": parsed["place"], "seen": ", ".join(parsed["seen"]) or None,
               "raw": a.get("state_change") or parsed["raw"], "t": rec["t"], "t_end": rec["t"] + rec["seconds"],
               "source": a["source"]}
        # same action continuing from the previous window → extend it instead of a new row
        prev = rows[-1] if rows else None
        if (prev and row["verb"] and _what(prev) == _what(row)
                and (row["ts_start"] - prev["ts_end"]).total_seconds() <= 1.0):
            prev["ts_end"], prev["t_end"] = ts1, row["t_end"]
            prev["seen"] = _union(prev.get("seen"), row["seen"])
            if store is not None and "id" in prev:
                store.extend_activity(prev["id"], ts1, prev["seen"])
            continue
        if store is not None:
            row["id"] = store.add_activity(row, source=row["source"])
        rows.append(row)
        new.append(row)
    return new, parsed


def _union(a: str | None, b: str | None) -> str | None:
    """'cup, kettle' + 'kettle, tap' → 'cup, kettle, tap'."""
    items = [x for x in (a or "").split(", ") + (b or "").split(", ") if x]
    return ", ".join(dict.fromkeys(items)) or None


def replay(windows: list[dict], call: np.ndarray | None = None, track_states: bool = True,
           store=None) -> list[dict]:
    """Rebuild the log from saved raw answers, as if only windows with call[k] had been described."""
    rows, tracker = [], (StateTracker() if track_states else None)
    for rec in windows:
        if rec["text"] is None or (call is not None and not call[rec["k"]]):
            continue
        ingest(rec, rows, tracker, store)
    return rows
