# query/time_phrases.py: the stretch of time a question asks about (TODO A5). The expected times were worked out by hand
# from the table at the top of the module, before the code was run on them.
from datetime import datetime, timedelta

import pytest

from query.time_phrases import plain, read

NOW = datetime(2026, 12, 12, 15, 30)          # a Saturday


def at(text: str, now: datetime = NOW) -> datetime:
    """"9:12" that day, "-1 21:00" the day before, "+" = now."""
    if text == "+":
        return now
    day, _, clock = text.rpartition(" ")
    h, m = map(int, clock.split(":"))
    return now.replace(hour=0, minute=0, second=0) + timedelta(days=int(day or 0), hours=h, minutes=m)


CASES = [
    # no time named, and whole days
    ("Did I lock the door?", "0:00", "+"),
    ("Have I had my tablets today?", "0:00", "+"),
    ("What did I do yesterday?", "-1 0:00", "0:00"),
    ("What did I eat the day before yesterday?", "-2 0:00", "-1 0:00"),
    ("Did I go out 3 days ago?", "-3 0:00", "-2 0:00"),
    ("Did I water the plants on Monday?", "-5 0:00", "-4 0:00"),                     # Monday 7 December
    ("Did I water the plants last Friday?", "-1 0:00", "0:00"),
    ("What did I cook on Saturday?", "-7 0:00", "-6 0:00"),                          # asked on a Saturday: the one before
    ("What did I cook this Saturday?", "0:00", "+"),
    ("Did I wash the car on Tuesday last week?", "-11 0:00", "-10 0:00"),            # week of 30 November: 1 December
    ("Did I cook on 10 December?", "-2 0:00", "-1 0:00"),
    ("Did I cook on December 10th?", "-2 0:00", "-1 0:00"),
    ("Did I cook on the 10th?", "-2 0:00", "-1 0:00"),
    ("Did I cook on 10/12?", "-2 0:00", "-1 0:00"),                                  # day first
    ("Have I eaten fish this week?", "-5 0:00", "+"),
    ("Have I eaten fish last week?", "-12 0:00", "-5 0:00"),
    ("Did I clean the oven in the past week?", "-7 15:30", "+"),
    ("Did I clean the oven in the last 3 days?", "-3 15:30", "+"),
    ("Did I call anyone since yesterday?", "-1 0:00", "+"),
    ("Since Monday, have I watered the plants?", "-5 0:00", "+"),
    # after / since a clock time
    ("Did I drink anything after 9:12?", "9:12", "+"),
    ("Since 9:12, have I had my tablets?", "9:12", "+"),
    ("Did I eat after 2 pm?", "14:00", "+"),
    ("Did I eat after 2?", "14:00", "+"),
    ("Did I eat after 9?", "9:00", "+"),                                              # 21:00 has not come yet
    ("Did I eat after 13:05?", "13:05", "+"),
    ("Did I eat after 9 p.m.?", "-1 21:00", "+"),                                     # it was last 9 pm yesterday
    ("Did I eat after half past nine?", "9:30", "+"),
    ("Did I eat after quarter to ten?", "9:45", "+"),
    ("Did I eat after ten past nine?", "9:10", "+"),
    ("Did I drink since 9 o'clock?", "9:00", "+"),
    ("Did I drink since noon?", "12:00", "+"),
    ("Did I eat after 5 pm yesterday?", "-1 17:00", "0:00"),
    ("Did I eat since 5 pm yesterday?", "-1 17:00", "+"),
    ("Did I eat on Monday after 3?", "-5 15:00", "-4 0:00"),
    ("Did I open the door after 11 last night?", "-1 23:00", "4:00"),
    # before, between, at
    ("Did I take anything before 9:12?", "0:00", "9:12"),
    ("Was the stove on until 10?", "0:00", "10:00"),
    ("Did I drink before noon?", "0:00", "12:00"),
    ("Did I drink before 5?", "0:00", "5:00"),                                        # 17:00 has not come yet
    ("Did I drink between 9 and 10:30?", "9:00", "10:30"),
    ("What did I do from 11 to 2?", "11:00", "14:00"),
    ("What did I do between 1 and 2 pm?", "13:00", "14:00"),
    ("What did I do between 11 and 1 pm?", "11:00", "13:00"),
    ("Did I eat between 8 and 9 yesterday evening?", "-1 20:00", "-1 21:00"),
    ("What did I do at 9:12?", "9:07", "9:17"),
    ("What did I do at 9?", "8:45", "9:15"),
    ("What was I doing around 9:12?", "8:57", "9:27"),
    ("What did I do at 8 in the evening?", "-1 19:45", "-1 20:15"),
    # parts of the day
    ("Did I take my medicine this morning?", "4:00", "12:00"),
    ("What did I do this afternoon?", "12:00", "+"),
    ("Did I take my medicine yesterday morning?", "-1 4:00", "-1 12:00"),
    ("What did I eat yesterday evening?", "-1 17:00", "0:00"),
    ("Did I lock the door last night?", "-1 17:00", "4:00"),
    ("Did I get up during the night?", "-1 17:00", "4:00"),
    ("Did I cook in the evening?", "-1 17:00", "0:00"),                               # asked at 15:30: yesterday's
    ("Did I wash up on Monday night?", "-5 17:00", "-4 4:00"),
    ("Have I eaten since this morning?", "4:00", "+"),
    ("What did I do on Thursday night?", "-2 17:00", "-1 4:00"),
    # found by trying other phrases, 12 December
    ("Did I eat anything from 9 till now?", "9:00", "+"),
    ("Did I water the plants between Monday and Wednesday?", "-5 0:00", "-2 0:00"),
    ("Did I cook this week or last week?", "-12 0:00", "+"),
    ("Did I see anyone last weekend?", "-7 0:00", "-5 0:00"),                          # asked on a Saturday
    ("Did I see anyone at the weekend?", "0:00", "+"),
    # minutes and hours back
    ("Did I drink in the last 2 hours?", "13:30", "+"),
    ("Did I drink in the last hour?", "14:30", "+"),
    ("Did I drink in the past half hour?", "15:00", "+"),
    ("Did I drink in the last couple of hours?", "13:30", "+"),
    ("What did I do 10 minutes ago?", "15:15", "15:25"),
    ("What did I do two hours ago?", "13:00", "14:00"),
    ("What did I do half an hour ago?", "14:45", "15:15"),
    ("Have I had a drink since an hour ago?", "14:30", "+"),
    ("What did I do just now?", "15:25", "+"),
    # meals, when the diary shows no eating
    ("Did I take my tablets after lunch?", "11:30", "+"),
    ("Did I take my tablets before breakfast?", "0:00", "11:00"),
    ("What did I eat for breakfast?", "5:00", "11:00"),
    ("What did I have for dinner?", "-1 18:00", "-1 22:00"),                          # asked at 15:30: yesterday's
    ("What did I eat at lunch yesterday?", "-1 11:30", "-1 15:00"),
    ("Did I have lunch?", "11:30", "15:00"),
]


@pytest.mark.parametrize("question,start,end", CASES, ids=[c[0] for c in CASES])
def test_the_period(question, start, end):
    p = read(question, NOW)
    assert (p.start, p.end) == (at(start), at(end)), p


def test_there_are_at_least_60_questions():
    assert len(CASES) >= 60


NO_TIME = ["Did I wash the cups one by one?", "Did I add 1/2 cup of sugar?", "Did I put it on the 2nd shelf?", "Did I take 2 tablets?",
           "Did I set the table for dinner?", "Did I drink after 2 cups of tea?", "Did I move water from one to the other?",
           "How many times did I open the fridge?", "When did I last wash my hands?", "Where is my morning coffee?",
           "Did I cut it 2 to 3 times?", "May I have water?", "When did I last have lunch?", "Did I have dinner?"]                  # at 15:30: not yet


@pytest.mark.parametrize("question", NO_TIME)
def test_not_a_time(question):
    p = read(question, NOW)
    assert (p.start, p.end, p.said, p.words) == (at("0:00"), NOW, False, "today"), p


def test_at_other_times_of_the_day():
    def span(question, *clock):
        now = NOW.replace(hour=clock[0], minute=clock[1])
        p = read(question, now)
        assert p.start < p.end <= now
        return p.start, p.end
    day = NOW.replace(hour=0, minute=0)
    h = lambda x: day + timedelta(hours=x)
    assert span("Did I eat after 9?", 22, 0) == (h(21), h(22))                          # the last time it was 9
    assert span("Did I eat after 9?", 20, 0) == (h(9), h(20))
    assert span("Did I eat after 5?", 19, 0) == (h(17), h(19))
    assert span("Did I eat before 9?", 8, 30) == (h(0), h(8.5))                         # 9 has not come: until now
    assert span("Did I eat after 9 pm?", 8, 0) == (h(-3), h(8))
    assert span("Did I lock up tonight?", 23, 0) == (h(17), h(23))
    assert span("Did I lock up tonight?", 1, 30) == (h(-7), h(1.5))                     # after midnight: the same night
    assert span("Did I lock up last night?", 1, 30) == (h(-7), h(1.5))
    assert span("Did I eat this evening?", 19, 0) == (h(17), h(19))
    assert span("Did I have lunch?", 10, 0) == (h(0), h(10))                            # no lunch yet: today
    assert span("Did I take my tablets after dinner?", 9, 0) == (h(-6), h(4))           # last night's dinner


def test_after_and_before_a_meal_the_diary_shows():
    eats = [(at("11:40"), at("11:41")), (at("12:30"), at("12:31")), (at("12:40"), at("12:50")), (at("14:50"), at("14:51"))]
    p = read("Did I take my tablets after lunch?", NOW, eats)
    assert (p.start, p.end) == (at("12:50"), NOW) and p.open_start                       # the longest run of eating lines
    p = read("Did I wash my hands before lunch?", NOW, eats)
    assert (p.start, p.end) == (at("0:00"), at("12:30"))
    p = read("What did I eat for lunch?", NOW, eats)
    assert (p.start, p.end) == (at("11:30"), at("15:00"))


def test_words_for_the_answer_and_days():
    w = lambda q: read(q, NOW).words
    assert w("Did I drink after 9:12?") == "after 09:12" and w("Did I drink last night?") == "last night"
    assert w("What did I do on Monday?") == "on Monday (7 December)" and w("Since Monday, did I cook?") == "since Monday (7 December)"
    assert w("Did I eat after 5 pm yesterday?") == "after 17:00 yesterday" and w("What did I do yesterday?") == "yesterday"
    assert w("What did I do on Thursday night?") == "on Thursday night (10 December)"
    assert w("Did I drink in the last 2 hours?") == "in the last 2 hours" and w("in the last hour?") == "in the last hour"
    assert read("What did I do yesterday?", NOW).days == 1 and read("last night?", NOW).days == 2
    assert read("Have I eaten fish this week?", NOW).days == 6
    assert plain("at a quarter to one") == "at 12:45" and plain("after 9.30 a.m.") == "after 9:30am"


def test_every_question_of_the_paper_reads_as_written():
    """"after H:MM", asked within 12 hours: exactly that minute (the evaluation's own questions)."""
    start = NOW.replace(hour=9, minute=0)
    for since in range(0, 180):
        t = start + timedelta(minutes=since)
        now = t + timedelta(minutes=5)
        for q in (f"Did I drink anything after {t.hour}:{t:%M}?", f"Since {t.hour}:{t:%M}, have I had my tablets?"):
            p = read(q, now)
            assert (p.start, p.end) == (t, now), q
