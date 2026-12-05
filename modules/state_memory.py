# modules/state_memory.py
# Is the fridge open right now? Is the tap still on? One probability per object.
#
#   memory = StateMemory()
#   memory.update(t, parsed)          # after every described window: t = its end in seconds, parsed = parse_output(...)
#   memory.chance("fridge", t)        # 0.03: almost certainly closed
#
# Two things are put together, as in a two-state Markov model:
#   - How long things stay open. In 22 other kitchens a fridge is open for 8 seconds and a stove is on for 9 minutes. So
#     without news a belief fades back to what is usual, and a closing that nobody saw is forgotten by itself.
#   - What the description of a window says: an action ("opens | fridge"), a state ("tap = on") or nothing at all. How
#     much each of these really tells is counted on the validation people.
# Both are measured by evaluation/fit_state_memory.py and kept in state_memory.json, with the probability from which a
# group of objects counts as open. The diary's lines about changes come from what Qwen reports (modules/vlm_logger.py).

import json
import math
import os

from modules.vlm_logger import canon_state

PARAMS_FILE = os.path.join(os.path.dirname(__file__), "state_memory.json")
ACTIONS = {"opens": "open", "closes": "closed", "turns on": "on", "turns off": "off"}


def group(key: str) -> str:
    """Objects that share one table of how much a description tells about them."""
    return "tap" if key == "tap" else "power" if key in ("stove", "light", "tv") or key.endswith(" power") else "door"


def said(parsed: dict) -> dict[str, str]:
    """What one description says about each object: "opens" or "closes" (an action; also on and off), else "open" or
    "closed" (a STATE line). The last one counts, and an action says more than a state."""
    out = {}
    for s in parsed["states"]:
        c = canon_state(s["object"], s["state"])
        if c:
            out[c[0]] = "open" if c[1] in ("open", "on") else "closed"
    for a in parsed["actions"]:
        c = canon_state(a["object"], ACTIONS.get(a["verb"] or ""))
        if c:
            out[c[0]] = "opens" if c[1] in ("open", "on") else "closes"
    return out


class StateMemory:
    def __init__(self, params: dict | None = None):
        if params is None:
            with open(PARAMS_FILE) as f:
                params = json.load(f)
        self.habits, self.tells = params["habits"], params["tells"]
        self.thresholds = params.get("thresholds", {})
        self.last: dict[str, tuple[float, float]] = {}                     # object: (probability, when)

    def chance(self, key: str, t: float) -> float:
        """The probability that the object is open or switched on at time t."""
        h = self.habits.get(key, self.habits["door"])
        closing, opening = 1 / h["open_s"], h["per_hour"] / 3600
        usual = opening / (closing + opening)
        p, when = self.last.get(key, (usual, t))
        return usual + (p - usual) * math.exp(-(closing + opening) * max(0.0, t - when))

    def is_open(self, key: str, t: float) -> bool:
        """The memory's yes or no: open (or switched on) when the probability reaches the threshold of the object's group,
        chosen on validation videos."""
        return self.chance(key, t) >= self.thresholds.get(group(key), 0.5)

    def update(self, t: float, parsed: dict):
        """One described window that ended at t."""
        news = said(parsed)
        for key in self.habits.keys() | news.keys():
            p = self.chance(key, t)
            odds = p / (1 - p) * self.tells[group(key)][news.get(key, "nothing")]
            self.last[key] = (odds / (1 + odds), t)
