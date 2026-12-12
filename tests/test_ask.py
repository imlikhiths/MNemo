# query/ask.py: one way of answering for the app and the paper (TODO A2).
from datetime import datetime, timedelta

from evaluation.questions import Question
from evaluation.recording import CLOCK0
from query.ask import PILL_BOX, Diary, about_medicine, ask, count_answer, kind_of, period, state_answer, tidy_question
from query.coverage_qa import engram_prompt

DAY = datetime(2026, 12, 12)


def _row(h, m, s, verb, obj, secs=4, where=None):
    t = DAY.replace(hour=h, minute=m, second=s)
    return {"ts_start": t, "ts_end": t + timedelta(seconds=secs), "verb": verb, "object": obj, "where": where,
            "place": "kitchen", "seen": obj}


class LLM:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def chat(self, prompt, max_new_tokens=60):
        self.prompts.append(prompt)
        return self.reply


ROWS = [_row(9, 5, 0, "opens", "fridge"), _row(9, 6, 0, "drinks", "water"), _row(9, 7, 0, "closes", "fridge"),
        _row(9, 10, 0, "turns on", "tap"), _row(9, 10, 30, "turns off", "tap"), _row(9, 20, 0, "turns on", "tap"),
        _row(9, 21, 0, "turns off", "tap"), _row(9, 25, 0, "picks up", "cup"), _row(9, 30, 0, "opens", "drawer")]
ON = [(DAY.replace(hour=9), DAY.replace(hour=10))]


def test_kinds():
    assert kind_of("How many times did I open the fridge?") == "count"
    assert kind_of("When did I last eat anything?") == "when" and kind_of("hey, when did I drink?") == "when"
    assert kind_of("Did I drink anything after 9:12?") == "yesno" and kind_of("Is the tap still on?") == "yesno"
    assert kind_of("Where did I leave my glasses?") == "what"


def test_period_after_a_time_and_a_day_from_its_first_footage():
    now = DAY.replace(hour=9, minute=40)
    assert period("Did I drink anything after 9:12?", now, ON)[:2] == (DAY.replace(hour=9, minute=12), now)
    assert period("did I eat since 2 pm?", DAY.replace(hour=15), ON)[0] == DAY.replace(hour=14)
    assert period("Did I drink anything today?", now, ON)[0] == DAY.replace(hour=9)    # the camera came on at 9:00
    assert period("Did I drink anything today?", now, None)[0] == DAY                  # footage unknown: midnight


def test_yes_no_goes_through_the_papers_mnemo_with_the_camera_off_rule():
    now = DAY.replace(hour=9, minute=40)
    llm = LLM("CAN'T TELL. The log does not mention eating.")
    r = ask("Did I eat anything after 9:12?", Diary(ROWS, ON), llm, now)
    assert r["mode"] == "engram" and r["verdict"] == "no"                   # its own CAN'T TELL is a NO (A0.15)
    assert r["answer"].startswith("No, I did not see that. The log does not mention eating.")
    assert "LOG (09:12:00 to 09:40:00)" in llm.prompts[0]
    off = [(DAY.replace(hour=9), DAY.replace(hour=9, minute=20))]           # filmed 9:00-9:20 only: 71% not filmed
    r = ask("Did I eat anything after 9:12?", Diary(ROWS, off), LLM("NO"), now)
    assert r["verdict"] == "cant_tell" and r["answer"].startswith("I can't tell: the camera was off") and "09:20" in r["answer"]
    r = ask("When did I last drink anything?", Diary(ROWS, ON), LLM("09:06:00 - you drank water"), now)
    assert r["verdict"] == "time" and r["answer"].startswith("At 09:06:00. you drank water")


def test_the_app_and_the_paper_send_the_same_prompt():
    # the evaluation's question about the same moment, in session seconds from 09:00 (CLOCK0)
    day0 = CLOCK0.replace(hour=0)
    rows = [dict(r, ts_start=r["ts_start"].replace(year=CLOCK0.year, month=CLOCK0.month, day=CLOCK0.day),
                 ts_end=r["ts_end"].replace(year=CLOCK0.year, month=CLOCK0.month, day=CLOCK0.day)) for r in ROWS]
    for r in rows:
        r["t"], r["t_end"] = (r["ts_start"] - CLOCK0).total_seconds(), (r["ts_end"] - CLOCK0).total_seconds()
    for text, since in (("Did I drink anything after 9:12?", 12 * 60), ("Did I drink anything today?", 0),
                        ("When did I last eat anything?", 0)):
        kind = "when" if text.startswith("When") else "yesno"
        q = Question("q", "s", "drink", "after", kind, text, 40 * 60, since, "no")
        paper, _ = engram_prompt(q, rows, None)
        llm = LLM("NO")
        ask(text, Diary(rows, [(CLOCK0, CLOCK0 + timedelta(hours=1))]), llm, day0.replace(hour=9, minute=40))
        assert llm.prompts == [paper], text


def test_count_answers():
    now = DAY.replace(hour=9, minute=40)
    assert count_answer("how many times did I turn off the tap?", ROWS, "today")["answer"].startswith("2 times")
    assert count_answer("how many times did I turn on the tap?", ROWS, "today")["answer"].startswith("2 times")
    assert count_answer("hey how many times did i pick the cup", ROWS, "today")["answer"].startswith("1 time ")
    assert count_answer("how often did I open the fridge", ROWS, "today")["answer"].startswith("1 time ")
    assert count_answer("how many times did I eat?", ROWS, "today") is None           # nothing matches
    assert ask("how many times did I turn off the tap?", Diary(ROWS, ON), None, now)["mode"] == "count"


def test_state_answers():
    a = state_answer("did I close the fridge?", ROWS)
    assert a["answer"].startswith("Yes: you closed the fridge") and a["verdict"] == "yes"
    assert state_answer("is the drawer still open?", ROWS)["answer"].startswith("Probably yes")
    assert state_answer("did I turn off the tap?", ROWS)["verdict"] == "yes"
    assert state_answer("did I close the oven?", ROWS) is None                       # nothing known about the oven
    assert state_answer("where did I put the cup?", ROWS) is None                    # not a state question
    r = ask("is the frige still open?", Diary(ROWS, ON), LLM("NO"), DAY.replace(hour=9, minute=40))
    assert r["mode"] == "state" and r["read_as"] == "is the fridge still open?"


def test_where_and_what_get_a_short_free_answer_and_no_model_lists_the_lines():
    now = DAY.replace(hour=9, minute=40)
    llm = LLM("You put the cup down in the kitchen at 9:25 AM.")
    r = ask("Where is my cup?", Diary(ROWS, ON), llm, now)
    assert r["mode"] == "free" and "cup" in llm.prompts[0] and "I didn't see that in my records" in llm.prompts[0]
    r = ask("Did I eat anything after 9:12?", Diary(ROWS, ON), None, now)            # no language model: the lines
    assert r["mode"] == "search"


def test_typing_slips():
    words = {"fridge", "glass", "tap", "kettle", "drawer", "measuring", "cup"}
    assert tidy_question("did i close my fridgeg", words) == "did i close my fridge"
    assert tidy_question("Did i turn of the tap", words) == "Did i turn off the tap"
    assert tidy_question("How many tmes did i pick my glass", words) == "How many times did i pick my glass"
    for q in ("Did I close the drawer?", "what did i do after lunch", "Where did I put the measuring cup?",
              "Did I wash the cup after 9:12?", "Did I peel the potato?", "Did I dry the hand?"):
        assert tidy_question(q, words | {"water", "peeler", "was", "hands", "and"}) == q        # "after" is no slip for "water"


def test_routes_for_wordings_the_paper_uses():
    assert kind_of("Since 9:02, have I had my tablets?") == "yesno"
    assert kind_of("Today, what time did I last eat?") == "when"
    now = DAY.replace(hour=9, minute=40)
    assert ask("Did I turn on the tap after 9:15?", Diary(ROWS, ON), LLM("YES"), now)["mode"] == "engram"   # an action
    assert ask("Did I close the fridge?", Diary(ROWS, ON), LLM("YES"), now)["mode"] == "engram"
    assert ask("Is the tap still on?", Diary(ROWS, ON), LLM("YES"), now)["mode"] == "state"                 # now


def test_which_questions_are_about_medicine():
    for q in ("Did I take my medicine today?", "Have I had my tablets since 9:12?", "did i take my medicin", "Did I have my pills?",
              "When was my last dose?", "Did I take my vitamins?"):
        assert about_medicine(q), q
    for q in ("Did I put the dishwasher tablet in?", "Did I wipe the table?", "Did I drink anything?", "Did I pour the syrup?",
              "Did I put a coffee capsule in the machine?", "Did I fill the kettle?"):
        assert not about_medicine(q), q


def test_mnemo_never_says_a_plain_no_about_medicine():
    now = DAY.replace(hour=9, minute=40)
    for said in ("NO. The log does not mention any tablet.", "CAN'T TELL."):
        r = ask("Did I take my medicine today?", Diary(ROWS, ON), LLM(said), now)
        assert r["verdict"] == "cant_tell" and r["rule"] == "medicine"
        assert r["answer"].startswith("I can't tell") and r["answer"].count(PILL_BOX) == 1
    r = ask("When did I last take my tablets?", Diary(ROWS, ON), LLM("09:05:00 - you took a tablet"), now)
    assert r["verdict"] == "time" and r["answer"].endswith(PILL_BOX)                   # a later one may be missed
    yes = ask("Did I take my medicine today?", Diary(ROWS, ON), LLM("YES. At 09:05:00."), now)
    assert yes["verdict"] == "yes" and PILL_BOX not in yes["answer"]
    pill = ROWS + [_row(9, 30, 50, "picks up", "tablet"), _row(9, 31, 0, "takes medicine", "tablet")]       # one dose, not two
    n = ask("How many times did I take my tablets today?", Diary(pill, ON), None, now)
    assert n["mode"] == "count" and n["answer"].startswith("1 time") and n["answer"].endswith(PILL_BOX)
    assert PILL_BOX in ask("Did I take my medicine today?", Diary(ROWS, ON), None, now)["answer"]      # no language model
    where = ask("Where did I leave my tablets?", Diary(ROWS, ON), LLM("On the table."), now)
    assert where["answer"] == "On the table."


def test_counting_matches_every_form_of_the_verb():
    rows = [_row(9, 1, 0, "closes", "fridge"), _row(9, 2, 0, "wipes", "table"), _row(9, 3, 0, "throws away", "box"),
            _row(9, 4, 0, "presses", "button"), _row(9, 5, 0, "stirs", "soup"), _row(9, 6, 0, "washes", "glass"),
            _row(9, 7, 0, "closes", "drawer"), _row(9, 8, 0, "opens", "fridge")]
    for q in ("How many times did I close the fridge?", "How many times have I closed the fridge?", "How often did I wipe the table?",
              "How many times did I wash the glasses?", "How many times was I wiping the table?", "How many times did I throw away a box?",
              "How many times have I pressed the button?", "How many times have I stirred the soup?"):
        a = count_answer(q, rows, "today")
        assert a and len(a["lines"]) == 1, q
