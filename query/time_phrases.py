# query/time_phrases.py
# Which stretch of time a question asks about (TODO A5): "after 9:12", "last night", "on Monday", "between 9 and 10",
# "half an hour ago", "since lunch". Plain rules, no model: the same question always gets the same stretch.
#
#   p = read("Did I drink anything after 9:12?", now)      → Period(start, end, words="after 09:12", said=True, ...)
#
# WHAT THE WORDS MEAN (also the table for people who write down the exact times of phrases, TODO H4)
#   today                    00:00 until now                       yesterday, on Monday      that whole day
#   this morning             04:00 to 12:00                        this week                 since Monday 00:00
#   this afternoon           12:00 to 17:00                        last week                 Monday to Sunday before
#   this evening             17:00 to 24:00                        last 3 days               since 3 x 24 hours ago
#   tonight, last night      17:00 to 04:00 the next day           the weekend               Saturday and Sunday
#   breakfast  05:00 to 11:00      lunch  11:30 to 15:00           dinner, supper            18:00 to 22:00
#   yesterday after dinner   until 04:00 the next day, as the night
#   after / before lunch     when the diary shows eating in the lunch hours, from its end / until its start;
#                            otherwise from the start / until the end of the lunch hours
#   at 9:12                  5 minutes before to 5 minutes after;  at 9, at 9:00, around 9:12      15 minutes each way
#   10 minutes ago           15 to 5 minutes ago (half each way);  2 hours ago               30 minutes each way
#   Nothing is ever after "now". A day's name means the last such day before today.
#   "after 9" without am or pm: the last time it was 9 o'clock ("after 9" at 22:00 is 21:00, at 20:00 it is 9:00).
#   On another day ("yesterday at 9") 7 to 11 are in the morning, 12 is noon, 1 to 6 are in the afternoon.
# When a phrase is vague the wider stretch is taken: a stretch that is too short makes Mnemo say "no" to something that
# did happen, and every answer names the time, so the person sees when it was.

import re
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

PARTS = {"morning": (4, 12), "afternoon": (12, 17), "evening": (17, 24), "night": (17, 28)}         # hours of the day
MEALS = {"breakfast": (5, 11), "lunch": (11.5, 15), "dinner": (18, 22)}
SAME_MEAL = timedelta(minutes=20)                       # eating lines closer than this belong to one meal
AROUND, AT = timedelta(minutes=15), timedelta(minutes=5)

NUMBERS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())} | {
    "fifteen": 15, "twenty": 20, "twenty-five": 25, "thirty": 30, "forty": 40, "forty-five": 45, "fifty": 50, "sixty": 60}
WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
MONTHS = "january february march april may june july august september october november december".split()
# words of time phrases: never "corrected" as typing slips (query/ask.py)
TIME_WORDS = {*NUMBERS, *WEEKDAYS, *MONTHS, "noon", "midday", "midnight", "night", "tonight", "overnight", "weekend", "week",
              "weeks", "month", "months", "hour", "hours", "half", "quarter", "past", "last", "minute", "minutes", "days",
              "earlier", "recently", "lately", "supper", "lunchtime", "dinnertime", "between", "around", "till", "early", "late"}


@dataclass(frozen=True)
class Period:
    start: datetime
    end: datetime
    words: str                 # for the answer: "after 09:12", "yesterday", "last night"
    said: bool = True          # False: the question names no time, and "today" is assumed
    from_morning: bool = False  # it begins with the day: the camera is put on in the morning (query/ask.py)
    open_start: bool = False   # "after" / "since": something that happened, not how things are now

    @property
    def days(self) -> int:
        """How many calendar days it touches."""
        return (max(self.start, self.end - timedelta(seconds=1)).date() - self.start.date()).days + 1


# ── the question in plain time words ──

_HOUR_END = (r"(?=\s*(?:$|[?.,;!)\-–]|(?:today|yesterday|this|last|on|in|at|and|to|till|until|or|did|do|have|has|had|is|was|"
             r"were|are|am|i|what|when|where|who|how|before|after|DAY|TONIGHT|LASTNIGHT)\b))")
_T = r"(\d{1,2}:\d{2}(?::\d{2})?(?:am|pm)?|\d{1,2}(?:am|pm)|\d{1,2}" + _HOUR_END + r")"
_AMPM_WORDS = r"(\d(?:am|pm)?)\s+(?:in the\s+(morning|afternoon|evening)|at\s+(night))\b"


def plain(question: str) -> str:
    """Lower case, numbers as digits, spoken clock times as H:MM, "9 p.m." as 9pm. Only for reading the time."""
    q = " ".join(question.lower().replace("’", "'").split()).replace("one by one", "")
    q = re.sub(r"\b(" + "|".join(sorted(NUMBERS, key=len, reverse=True)) + r")\b", lambda m: str(NUMBERS[m[1]]), q)
    for a, b in ((r"\b(?:an|1) hour and a half\b", "90 minutes"), (r"\b(?:a |the )?half (?:an |a )?hour\b", "30 minutes"),
                 (r"\b(?:a )?quarter of an hour\b", "15 minutes"), (r"\b(?:a )?couple(?: of)?(?= (?:minute|hour|day|week))", "2"),
                 (r"\b(?:a )?few minutes\b", "10 minutes"), (r"\b(?:a )?few(?= (?:hour|day|week))", "3"),
                 (r"\b(?:an|a)(?= (?:minute|hour|day|week)s? ago\b)", "1"),
                 (r"\b(last|past)(?= (?:minute|hour)\b)", r"\1 1"), (r"\bpast (?=(?:day|week|month)\b)", "past 1 "),
                 (r"\b(?:12 )?(?:noon|midday)\b", "12:00pm"), (r"\b(?:12 )?midnight\b", "12:00am"),
                 (r"\b(\d{1,2})[.](\d{2})\b", r"\1:\2"),
                 (r"\b(\d{1,2}(?::\d{2})?)\s*([ap])\.?\s?m\b\.?", r"\1\2m"),
                 (r"\b(\d{1,2})\s*o'?\s?clock\b", r"\1:00")):
        q = re.sub(a, b, q)
    past = lambda h, mi: f"{h}:{mi:02d}"
    q = re.sub(r"\bhalf (?:past )?(\d{1,2})(?::00)?\b(?! (?:minute|hour))", lambda m: past(int(m[1]), 30), q)
    q = re.sub(r"\b(?:a )?quarter past (\d{1,2})(?::00)?\b", lambda m: past(int(m[1]), 15), q)
    q = re.sub(r"\b(?:a )?quarter to (\d{1,2})(?::00)?\b", lambda m: past((int(m[1]) - 2) % 12 + 1, 45), q)
    q = re.sub(r"\b(\d{1,2}) (?:minutes )?past (\d{1,2})(?::00)?\b(?! (?:minute|hour|day))", lambda m: past(int(m[2]), int(m[1])), q)
    q = re.sub(r"\b((?:at|after|since|before|until|till|by|around|about) )(\d{1,2}) to (\d{1,2})(?::00)?\b"
               r"|\b(\d{1,2}) minutes to (\d{1,2})(?::00)?\b",
               lambda m: (m[1] or "") + past((int(m[3] or m[5]) - 2) % 12 + 1, 60 - int(m[2] or m[4])), q)

    def ampm(m):                                                        # "8 in the evening", "2 at night"
        if m[1][-1] == "m":
            return m[1]
        h = int(re.search(r"(\d{1,2})(?::\d{2})?$", q[:m.end(1)])[1])
        late = m[2] in ("afternoon", "evening") or (m[3] and 5 <= h <= 11)
        return m[1] + ("pm" if late else "am")
    return re.sub(_AMPM_WORDS, ampm, q)


# ── days ──

def _day_of(q: str, now: datetime) -> tuple[str, datetime | None, str]:
    """The day the question names → (question with DAY in its place, that day's midnight or None, words for it)."""
    day0 = now.replace(hour=0, minute=0, second=0, microsecond=0)

    def put(pattern, day, words):
        return re.sub(pattern, "DAY", q, count=1), day, words
    last_week = re.search(r"\blast week\b", q)
    if re.search(r"\b(?:the )?day before yesterday\b", q):
        return put(r"\b(?:the )?day before yesterday\b", day0 - timedelta(days=2), "the day before yesterday")
    if re.search(r"\byesterday\b", q):
        return put(r"\byesterday(?:'s)?\b", day0 - timedelta(days=1), "yesterday")
    m = re.search(r"\b(\d{1,3}) (day|week)s? ago\b", q)
    if m:
        day = day0 - timedelta(days=int(m[1]) * (7 if m[2] == "week" else 1))
        return put(re.escape(m[0]), day, f"on {day:%A} ({day.day} {day:%B})")
    m = re.search(r"\b(?:(?:on|last|this) )*(" + "|".join(WEEKDAYS) + r")(?:'s)?\b", q)
    if m:
        i = WEEKDAYS.index(m[1])
        if last_week:
            day = day0 - timedelta(days=day0.weekday() + 7 - i)
            q = re.sub(r"\s*\b(?:of )?last week\b", "", q)
        else:
            back = (day0.weekday() - i) % 7
            day = day0 - timedelta(days=back if back or "this" in m[0] else 7)
        return put(re.escape(m[0]), day, f"on {day:%A} ({day.day} {day:%B})")
    month = "(" + "|".join(f"{x}|{x[:3]}" for x in MONTHS) + ")"
    for pattern, d, mo, y in ((rf"\b(?:on )?(?:the )?(\d{{1,2}})(?:st|nd|rd|th)? (?:of )?{month}\b(?:,? (\d{{4}}))?", 1, 2, 3),
                              (rf"\b(?:on )?{month} (?:the )?(\d{{1,2}})(?:st|nd|rd|th)?\b(?!:)(?:,? (\d{{4}}))?", 2, 1, 3),
                              (r"\bon (\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b", 1, 2, 3),
                              (r"\bon (?:the )?(\d{1,2})(?:st|nd|rd|th)\b" + _HOUR_END, 1, None, None)):
        m = re.search(pattern, q)
        if m:
            named = m[mo] if mo else None
            n = None if named is None else int(named) if named.isdigit() else [x[:3] for x in MONTHS].index(named[:3]) + 1
            day = _date(int(m[d]), n, int(m[y]) if y and m[y] else None, day0)
            if day:
                return put(re.escape(m[0]), day, f"on {day.day} {day:%B}")
    if re.search(r"\btoday\b", q):
        return put(r"\btoday(?:'s)?\b", day0, "today")
    return q, None, "today"


def _date(d: int, month: int | None, year: int | None, day0: datetime) -> datetime | None:
    """The last such date that is not in the future."""
    for back in range(13):
        y, m = (year, month) if year else (day0.year - back, month) if month else \
            ((day0.year * 12 + day0.month - 1 - back) // 12, (day0.month - 1 - back) % 12 + 1)
        try:
            day = day0.replace(year=y, month=m, day=d)
        except ValueError:
            if year:
                return None
            continue
        if day <= day0 or year:
            return day
    return None


# ── clock times ──

def _hours(text: str) -> tuple[list[float], bool] | None:
    """A clock time as seconds of the day: one value, or the morning and the evening one when it can be both."""
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?(am|pm)?", text.strip())
    h, mi, s = int(m[1]), int(m[2] or 0), int(m[3] or 0)
    if h > 24 or mi > 59 or s > 59 or (m[4] and not 1 <= h <= 12):
        return None
    rest = mi * 60 + s
    if m[4]:
        return [(h % 12 + (12 if m[4] == "pm" else 0)) * 3600 + rest], True
    if h >= 13 or h == 0 or m[1].startswith("0"):
        return [h * 3600 + rest], True
    return [h % 12 * 3600 + rest, (h % 12 + 12) * 3600 + rest], False


def _clock(text: str, now: datetime, day: datetime | None, part: tuple | None) -> datetime | None:
    """The moment a clock time means (see the table above)."""
    got = _hours(text)
    if got is None:
        return None
    options, exact = got
    day0 = now.replace(hour=0, minute=0, second=0, microsecond=0)
    at = lambda d, s: d + timedelta(seconds=s)
    if part:                                                            # "last night after 11", "this morning at 9"
        inside = [t for s in options for t in (at(part[2], s), at(part[2], s + 86400)) if part[0] <= t <= part[1]]
        if inside:
            return inside[0]
    if day is not None and day != day0:
        if exact:
            return at(day, options[0])
        return at(day, options[1] if int(re.match(r"\d+", text)[0]) in (12, 1, 2, 3, 4, 5, 6) else options[0])
    past = [t for s in options for t in ((at(day0, s),) if day is not None else (at(day0, s), at(day0 - timedelta(days=1), s)))
            if t <= now]
    return max(past) if past else at(day0, options[0])


def _next(text: str, after: datetime) -> datetime | None:
    """The first time after `after` that the clock shows this ("from 11 to 2")."""
    got = _hours(text)
    if got is None:
        return None
    d = after.replace(hour=0, minute=0, second=0, microsecond=0)
    return min(t for s in got[0] for t in (d + timedelta(seconds=s), d + timedelta(seconds=s + 86400)) if t > after)


# ── the question's period ──

_MEAL = r"(breakfast|lunch|dinner|supper)(?:\s?time)?\b"
_MEAL_REL = re.compile(r"\b(after|since|before|until|till|by|during|at|over|around)\s+"
                       r"(?:(?:my|the|having|eating|i had|i ate|DAY|TODAY)\s+)*" + _MEAL)
_MEAL_HAD = re.compile(r"\b(?:have|had|having|eat|ate|eaten|eating|finish|finished|skip|skipped|miss|missed|DAY)\s+"
                       r"(?:(?:my|any|some|the|a|DAY)\s+)*" + _MEAL)
_MEAL_FOR = re.compile(r"\b(?:eat|ate|eaten|have|had|drink|drank)\b(?! i\b)(?: \w+){0,3} (for)\s+(?:(?:my|the|DAY)\s+)*" + _MEAL)
_PART = re.compile(r"\b(?:this|in the|during the|over the|through the|since the|until the|late|early|late in the|early in the|"
                   r"all|DAY|DAY in the|DAY at)\s+(morning|afternoon|evening|night)\b")


def read(question: str, now: datetime, eaten: list[tuple[datetime, datetime]] = ()) -> Period:
    """The period a question asks about. eaten: (start, end) of the diary's eating lines, for "after lunch"."""
    day0 = now.replace(hour=0, minute=0, second=0, microsecond=0)
    today = Period(day0, now, "today", said=False, from_morning=True)
    p = _read(plain(question), now, day0, eaten)
    if p is None:
        return today
    p = replace(p, end=min(p.end, now))
    return p if p.start < p.end else replace(today, said=True)


def _read(q: str, now: datetime, day0: datetime, eaten) -> Period | None:
    d = lambda n: timedelta(days=n)
    since = bool(re.search(r"\bsince\b", q))

    # several days
    if re.search(r"\b(?:yesterday (?:or|and) today|today (?:or|and) yesterday)\b", q):
        return Period(day0 - d(1), now, "yesterday and today", from_morning=True)
    m = re.search(r"\b(?:last|past|previous) (\d{1,3})\s*(second|sec|minute|min|hour|hr|day|week|month)s?\b", q)
    if m:
        n, unit = int(m[1]), {"sec": "second", "min": "minute", "hr": "hour"}.get(m[2], m[2])
        length = {"second": timedelta(seconds=n), "minute": timedelta(minutes=n), "hour": timedelta(hours=n), "day": d(n),
                  "week": d(7 * n), "month": d(30 * n)}[unit]
        return Period(now - length, now, f"in the last {f'{n} ' if n != 1 else ''}{unit}{'s' if n != 1 else ''}", open_start=True)
    days = "(" + "|".join(WEEKDAYS) + ")"
    m = re.search(rf"\b(?:between|from) {days} (?:and|to|until|till) {days}\b", q)
    if m:
        _, b, _ = _day_of(m[2], now)
        a = b - d((WEEKDAYS.index(m[2]) - WEEKDAYS.index(m[1])) % 7)
        return Period(a, b + d(1), f"between {a:%A} and {b:%A}", from_morning=True)
    if re.search(r"\bthis week\b", q) and re.search(r"\blast week\b", q):
        return Period(day0 - d(day0.weekday() + 7), now, "this week and last week", from_morning=True)
    if not re.search(rf"\b{days}\b", q):
        monday = day0 - d(day0.weekday())
        first = day0.replace(day=1)
        before = (first - d(1)).replace(day=1)
        saturday = day0 - d((day0.weekday() - 5) % 7)
        if day0.weekday() >= 5 and "last weekend" in q:
            saturday -= d(7)
        for pattern, a, b, words in ((r"\b(?:so far )?this week\b", monday, now, "this week"),
                                     (r"\blast week\b", monday - d(7), monday, "last week"),
                                     (r"\bthis month\b", first, now, "this month"),
                                     (r"\blast month\b", before, first, "last month"),
                                     (r"\bweekend\b", saturday, saturday + d(2), "at the weekend"),
                                     (r"\b(?:recently|lately|the other day|these days)\b", now - d(7), now, "in the last 7 days")):
            if re.search(pattern, q):
                return Period(a, now if since else b, ("since " if since else "") + words.removeprefix("at "), from_morning=True)

    # minutes and hours ago
    m = re.search(r"\b(since |after |from )?(?:about |around |some )?(\d{1,3})\s*(minute|min|hour|hr)s? ago\b", q)
    if m:
        n, hours = int(m[2]), m[3] in ("hour", "hr")
        t = now - (timedelta(hours=n) if hours else timedelta(minutes=n))
        words = f"{n} {'hour' if hours else 'minute'}{'s' if n != 1 else ''} ago"
        if m[1]:
            return Period(t, now, f"since {words}", open_start=True)
        each = timedelta(minutes=30) if hours else timedelta(minutes=n / 2)
        return Period(t - each, t + each, f"about {words}")
    if re.search(r"\b(?:just now|a moment ago|moments ago|a second ago)\b", q):
        return Period(now - timedelta(minutes=5), now, "in the last 5 minutes")

    # the day, and the part of the day
    q = re.sub(r"\blast night\b|\byesterday night\b", "LASTNIGHT", q)
    q = re.sub(r"\b(?:overnight|during the night|in the night|at night)\b", "LASTNIGHT",
               q) if not re.search(r"\b(?:yesterday|today|" + "|".join(WEEKDAYS) + r")\b", q) else q
    q = re.sub(r"\btonight\b", "TONIGHT", q)
    q, day, said = _day_of(q, now)
    base = day if day is not None else day0
    part = None
    if "LASTNIGHT" in q or "TONIGHT" in q:
        late = now.hour < PARTS["night"][1] - 24                        # after midnight, this night began yesterday
        base = day0 - d(1) if "LASTNIGHT" in q or late else day0
        part, said = _part("night", base), "last night" if "LASTNIGHT" in q else "tonight"
    else:
        m = _PART.search(q)
        if m:
            if day is None and _part(m[1], base)[0] >= now:                 # "in the evening", asked before noon
                base -= d(1)
            part = _part(m[1], base)
            said = (f"this {m[1]}" if base == day0 and m[1] != "night" else "tonight" if base == day0 else
                    _with_part(said, m[1]) if day is not None else "last night" if m[1] == "night" else f"yesterday {m[1]}")
    named = day is not None or part is not None
    begin, stop = (part[0], part[1]) if part else (base, base + d(1))
    also = f" {said}" if named and said != "today" else ""
    morning = not part or part[0].hour == PARTS["morning"][0]

    # clock times
    clock = lambda text: _clock(text, now, day, part)
    m = re.search(r"\b(?:between|from)\s+" + _T + r"\s*(?:and|to|till|until|-|–)\s*" + _T, q) or \
        re.search(r"(?<![\d/:])" + _T + r"\s*(?:-|–|to|till|until)\s*" + _T, q)
    if m and (m[0][0] in "bf" or re.search(r"[:m]", m[1] + m[2])):                  # "cut it 2 to 3" is not a time
        a, b = _between(m[1], m[2], clock)
        if a and b:
            return Period(a, b, f"between {a:%H:%M} and {b:%H:%M}{also}")
    m = re.search(r"\b(after|since|from|past)\s+(?:about |around )?" + _T, q)
    if m and (m[1] in ("after", "since") or re.search(r"[:m]", m[2]) or
              re.match(r" (?:on(?:wards?)?|(?:un)?till? now|to now)\b", q[m.end():])):
        a = clock(m[2])
        if a:
            stop = now if not named or m[1] == "since" or base == day0 and not part else stop
            m2 = re.search(r"\b(?:before|until|till)\s+" + _T, q)
            b = _next(m2[1], a) if m2 else None
            if b:
                return Period(a, b, f"between {a:%H:%M} and {b:%H:%M}{also}")
            return Period(a, stop, f"after {a:%H:%M}{also}", open_start=True)
    m = re.search(r"\b(?:before|until|till|by)\s+(?:about |around )?" + _T, q)
    if m:
        b = clock(m[1])
        if b:
            if b > now or b < begin:                                      # "before 9" at 8:30: until now
                return Period(begin, min(now, stop), f"before {m[1]}{also}", from_morning=morning)
            return Period(begin, b, f"before {b:%H:%M}{also}", from_morning=morning)
    m = re.search(r"\b(at|around|about|near)\s+(?:about |around |exactly )?" + _T, q)
    if m:
        a = clock(m[2])
        if a:
            each = AT if m[1] == "at" and a.minute and not re.search(r"\bat (?:about|around) ", q) else AROUND
            return Period(a - each, a + each, f"around {a:%H:%M}{also}")

    # meals
    m = _MEAL_REL.search(q) or _MEAL_FOR.search(q)
    had = None if m or re.search(r"\blast (?:have|had|eat|ate)\b", q) else _MEAL_HAD.search(q)      # not "when did I last have lunch?"
    if m or had:
        meal = "dinner" if (m[2] if m else had[1]) == "supper" else m[2] if m else had[1]
        a, b = (base + timedelta(hours=h) for h in MEALS[meal])
        if a >= now and day is None and m:                                  # "for dinner", asked in the morning: yesterday's
            base, a, b, also = base - d(1), a - d(1), b - d(1), " yesterday"
        if a < now:
            sat = _sitting(eaten, a, b)
            rel = m[1] if m else "during"
            end = now if rel == "since" or base == day0 else base + timedelta(hours=PARTS["night"][1])
            if rel in ("after", "since"):
                return Period(sat[1] if sat else a, end, f"after {meal}{also}", open_start=True)
            if rel in ("before", "until", "till", "by"):
                return Period(base, sat[0] if sat else b, f"before {meal}{also}", from_morning=True)
            return Period(a, b, f"at {meal} time{also}")

    # a day or a part of it
    if not named:
        return None
    if since:
        return Period(begin, now, f"since {said.removeprefix('on ')}", from_morning=morning, open_start=True)
    if re.search(r"\bafter DAY\b(?! (?:morning|afternoon|evening|night))", q) and base < day0:
        return Period(base + d(1), now, f"after {said.removeprefix('on ')}", from_morning=True, open_start=True)
    return Period(begin, stop, said, from_morning=morning)


def _with_part(day: str, part: str) -> str:
    """"on Monday (7 December)", "night" → "on Monday night (7 December)"."""
    name, bracket, rest = day.partition(" (")
    return f"{name} {part}{bracket}{rest}"


def _part(name: str, day: datetime) -> tuple[datetime, datetime, datetime]:
    a, b = PARTS[name]
    return day + timedelta(hours=a), day + timedelta(hours=b), day


def _between(a: str, b: str, clock) -> tuple[datetime | None, datetime | None]:
    """"from 11 to 2", "between 9 and 10 pm": am / pm said once counts for both when that makes sense."""
    ha, hb = _hours(a), _hours(b)
    if ha is None or hb is None:
        return None, None
    if b[-1] == "m" and not ha[1]:                                          # "9 and 10 pm", but "11 and 1 pm"
        near = [s for s in ha[0] if s < hb[0][0]]
        if near:
            a = f"{int(max(near)) // 3600:02d}:{int(max(near)) % 3600 // 60:02d}"
    start = clock(a)
    return start, _next(b, start) if start else None


def _sitting(eaten, a: datetime, b: datetime) -> tuple[datetime, datetime] | None:
    """The meal the diary shows between a and b: the longest run of eating lines."""
    runs: list[list] = []
    for s, e in sorted((s, e) for s, e in eaten if a <= s < b):
        if runs and s - runs[-1][1] <= SAME_MEAL:
            runs[-1][1] = max(runs[-1][1], e)
        else:
            runs.append([s, e])
    best = max(runs, key=lambda r: r[1] - r[0], default=None)
    return (best[0], best[1]) if best else None
