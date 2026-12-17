# evaluation/typed.py
# The questions people write (TODO H1): asked as a person would type them, by every system, and scored (amendment A3).
#
#   python -m evaluation.typed jobs        evaluation/jobs/test-typed.json from evaluation/sets/human_questions.json
#
# The writers' file (evaluation/human/kit.py) gives per home recording 10 questions: 3 "it happened", 3 "it did not
# happen", 2 "when" (with the true time) and 2 "where / what / how many" (with the true answer in words), each in two
# wordings. The job file for the GPU holds only the wordings; the answers stay in the writers' file.
#
# Every system reads the same two things from the words, with the rules Mnemo uses in the app (query/ask.py):
#   the kind     kind_of: yes/no, "when", a count, or where / what
#   the period   asked_period: "after 9:12", "this morning", ...; without one, the whole recording ("today")
# and answers in its own way:
#   Mnemo (engram, engram-chosen)   query/ask.ask on its diary, exactly as the app (A0.16); both wordings
#   captions (llovi)                yes/no and "when": the prompt of the rule questions; a count or where / what: the
#                                   app's free-answer prompt (query/llm_qa.PROMPT) over the caption lines of the period
#   pictures (direct)               yes/no and "when": the prompt of the rule questions; a count or where / what: the same
#                                   pictures with a request for a short answer in words
# A meal named in the period ("after lunch") is placed by the system's own diary lines; the pictures have none, so for
# them such a question asks about the whole recording.
#
# Scoring (evaluation/final_analysis.py): when a system answers a yes/no question with yes / no / can't tell, or a "when"
# question with a time / never / can't tell, it is scored like the rule questions against the writer's answer and time
# (30 s). Any other answer, and every answer to a where / what question, is judged by two people (A0.2, TODO H5).

import argparse
import json
import os
import time
from datetime import timedelta

from evaluation.questions import Question
from evaluation.recording import CLOCK0, Recording
from evaluation.sets import SETS_DIR

PEOPLE_FILE = os.path.join(SETS_DIR, "human_questions.json")
JOBS_FILE = os.path.join(os.path.dirname(SETS_DIR), "jobs", "test-typed.json")
SYSTEMS = ["engram", "engram-chosen", "llovi", "direct"]
FREE = ("count", "what")                       # kinds answered in words
AS_KIND = {"yes": "yesno", "no": "yesno", "when": "when", "what": "what"}     # the writer's kind → ours
DIRECT_FREE = """Answer in 1-3 short sentences using ONLY the frames. Say the clock time (and the place, if you can see \
it). If the frames do not answer the question, say exactly: "I can't tell." Do not guess."""


def at(t: float):
    return CLOCK0 + timedelta(seconds=t)


def people_questions(path: str = PEOPLE_FILE) -> dict[str, list[dict]]:
    """{recording id: [question with an "id"]}, in the writers' order."""
    with open(path) as f:
        data = json.load(f)
    return {rec: [dict(q, id=f"{rec}/people/{i}") for i, q in enumerate(qs)] for rec, qs in sorted(data.items())}


def truth(item: dict, rec: Recording) -> Question:
    """The writer's question as a Question with its true answer: yes/no and "when" as the rule questions are scored
    (events = the writer's time); where / what keeps kind "what" and is judged by people."""
    from query.ask import about_medicine
    kind = AS_KIND[item["kind"]]
    events = [] if item["kind"] == "no" or item.get("from") is None else [(float(item["from"]), float(item["to"]))]
    return Question(item["id"], rec.id, "medicine" if about_medicine(item["question"]) else "people", "people", kind,
                    item["question"], rec.timeline_s, 0.0, "no" if item["kind"] == "no" else "yes", events,
                    item.get("other_words", ""))


def as_diary(rows: list[dict], rec: Recording):
    """Diary lines in session seconds → query.ask.Diary in clock time, with the footage the app would know."""
    from query.ask import Diary
    return Diary([dict(r, ts_start=at(r["t"]), ts_end=at(r["t_end"])) for r in rows],
                 [(at(p.at), at(p.at + p.length)) for p in rec.visible])


def read_question(qid: str, text: str, rec: Recording, rows: list[dict] = ()) -> tuple[str, Question]:
    """→ (kind as query.ask reads it, the Question a comparison system answers: the asked period in session seconds).
    rows: the system's own diary lines (session seconds), or none."""
    from query.ask import asked_period, kind_of
    diary = as_diary(list(rows), rec)
    p, _ = asked_period(text, at(rec.timeline_s), diary.footage, diary.rows)
    inside = lambda t: min(max(0.0, t), rec.timeline_s)       # a period outside the recording leaves nothing to look at
    since, until = inside((p.start - CLOCK0).total_seconds()), inside((p.end - CLOCK0).total_seconds())
    kind = kind_of(text)
    q = Question(qid, rec.id, "people", "people", kind if kind in ("yesno", "when") else "what", text, until,
                 min(since, until), "")
    return kind, q


def verdict_of(out: dict) -> dict:
    """query.ask's answer → the verdict the scorer reads: yes | no | cant_tell | time (with "t") | free."""
    from query.coverage_qa import parse
    v = out.get("verdict")
    if v is None:
        return {"answer": "free", "parsed": True}
    if v == "time":
        words = out["answer"]
        r = parse(words[3:] if words.startswith("At ") else words, "when")
        return r if r["answer"] == "time" else {"answer": "free", "parsed": False}
    return {"answer": v, "parsed": True}


def answer_mnemo(items: list[dict], rec: Recording, rows: list[dict], model, embedder) -> list[dict]:
    """Mnemo through query/ask.py, as the app answers: each question in both wordings."""
    from query.ask import ask
    diary, out = as_diary(rows, rec), []
    for q in items:
        for w, text in enumerate([q["text"], q.get("other_words")] if q.get("other_words") else [q["text"]]):
            t0 = time.time()
            a = ask(text, diary, model, at(rec.timeline_s), embedder)
            out.append({"id": q["id"], "wording": w, "words": a["answer"], "mode": a["mode"], "read_as": a.get("read_as"),
                        "seconds": round(time.time() - t0, 2), **verdict_of(a)})
    return out


def free_captions(q: Question, rows: list[dict], model, max_chars: int) -> tuple[str, int]:
    """A count or where / what from the caption lines of the period, with the app's free-answer prompt."""
    from query.coverage_qa import clock, period_rows
    from query.llm_qa import PROMPT, fmt_row
    lines, size = [], 0
    for r in reversed(sorted(period_rows(rows, q.since, q.asked_at), key=lambda r: r["t"])):
        line = fmt_row(r)
        if size + len(line) + 1 > max_chars:
            break
        lines.append(line)
        size += len(line) + 1
    prompt = PROMPT.format(period=f"{clock(q.since)} to {clock(q.asked_at)}", log="\n".join(reversed(lines)) or
                           "(nothing recorded)", question=q.text)
    return model.chats([prompt], max_new_tokens=100)[0].strip(), len(prompt)


def free_pictures(q: Question, shots, model, at_most: int) -> tuple[str, int]:
    """A count or where / what from the pictures of the period, as many as a yes/no question gets."""
    from evaluation.qa_baselines import _DIRECT_INTRO, PICTURES, PICTURES_UPRIGHT
    from query.coverage_qa import clock
    fs = shots.between(q.since, q.asked_at, min(PICTURES, at_most))
    if any(im.shape[0] > im.shape[1] for _, im in fs) and at_most > PICTURES_UPRIGHT:
        fs = shots.between(q.since, q.asked_at, PICTURES_UPRIGHT)
    if not fs:
        return "I can't tell.", 0
    prompt = f"{_DIRECT_INTRO.format(n=len(fs))}\n\nQUESTION: {q.text}\n\n{DIRECT_FREE}"
    return model.look([im for _, im in fs], [f"[{clock(t)}]" for t, _ in fs], prompt, max_new_tokens=100).strip(), len(fs)


def make_jobs(people: dict[str, list[dict]]) -> list[dict]:
    """One job per home recording, without camera-off time; only the wordings, never the answers."""
    from evaluation.jobs import load_set
    recs = {s["id"]: s for s in load_set("adl_sessions") if s["role"] == "test"}
    unknown = sorted(set(people) - set(recs))
    if unknown:
        raise ValueError(f"not test home recordings: {unknown}")
    return [{"rec": recs[r], "gaps": False, "typed": True, "model": "Qwen/Qwen3-VL-4B-Instruct",
             "questions": [{"id": q["id"], "text": q["question"], "other_words": q.get("other_words", "")} for q in qs]}
            for r, qs in people.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["jobs"])
    ap.add_argument("--people", default=PEOPLE_FILE)
    ap.add_argument("--out", default=JOBS_FILE)
    a = ap.parse_args()
    jobs = make_jobs(people_questions(a.people))
    with open(a.out, "w") as f:
        json.dump({"stage": "test-typed", "kind": "answers", "systems": SYSTEMS, "jobs": jobs}, f)
    print(f"{sum(len(j['questions']) for j in jobs)} typed questions on {len(jobs)} recordings → {a.out}")


if __name__ == "__main__":
    main()
