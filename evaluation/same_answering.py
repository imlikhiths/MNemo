# evaluation/same_answering.py
# TODO A2 (validation only): a question typed into query/ask.py, as in the app, is answered exactly as the paper's Mnemo
# answers it (amendment A0.16).
#
#   python -m evaluation.same_answering <validation answering run> --diaries <validation diary run>
#
# Every validation question is typed in both wordings, with and without camera-off time, about the saved diary. Two
# things must be equal: the prompt the language model gets, and, with the model's saved reply, the final verdict.
# Nothing is written. Run it again after every change of the answering code.

import argparse
import dataclasses
import json
import os
from datetime import timedelta

from evaluation.diary_runner import diary_rows
from evaluation.jobs import rec_id
from evaluation.questions import plausible_pairs, questions_for
from evaluation.recording import CLOCK0, load_recording
from query.ask import Diary, ask
from query.coverage_qa import engram


class Saved:
    """Stands in for the language model: keeps the prompt and gives the saved reply."""

    def __init__(self, reply: str):
        self.reply, self.prompt = reply, None

    def chat(self, prompt, max_new_tokens=60):
        self.prompt = prompt
        return self.reply


def typed(question, text: str, reply: str, rec, rows: list[dict], embedder) -> tuple[Saved, dict]:
    """The question typed at its moment, with the diary and the footage as the app has them."""
    at = lambda t: CLOCK0 + timedelta(seconds=t)
    diary = Diary([dict(r, ts_start=at(r["t"]), ts_end=at(r["t_end"])) for r in rows],
                  [(at(p.at), at(p.at + p.length)) for p in rec.visible])
    llm = Saved(reply)
    return llm, ask(text, diary, llm, at(question.asked_at), embedder)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="validation answering run (answers/engram/)")
    ap.add_argument("--diaries", required=True, help="validation diary run (diaries/states/)")
    ap.add_argument("--epic-ann", default="data/demo")
    ap.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    a = ap.parse_args()
    from modules.text_embed import TextEmbedder
    embedder = TextEmbedder(device="cpu")
    roots = {"epic_ann": a.epic_ann, "charades_ann": a.charades_ann}
    plausible = plausible_pairs(roots["epic_ann"])
    n, prompts, verdicts = 0, 0, 0
    folder = os.path.join(a.root, "answers", "engram")
    for name in sorted(os.listdir(folder)):
        with open(os.path.join(folder, name)) as f:
            d = json.load(f)
        truth = {q.id: q for q in questions_for(d["job"]["rec"], roots, plausible)}
        rec = load_recording(d["job"]["rec"], gaps=d["job"]["gaps"])
        with open(os.path.join(a.diaries, "diaries", "states", f"{rec_id(d['job']['rec'])}__nogap.json")) as f:
            rows = diary_rows(json.load(f))
        if d["job"]["gaps"]:
            rows = [r for r in rows if not any(r["t"] < b and x < r["t_end"] for x, b in rec.off_intervals())]
        for x in d["answers"]:
            q = truth[x["id"]]
            q = dataclasses.replace(q, text=q.other_words if x.get("wording") else q.text)
            paper_llm = Saved(x["raw"])
            paper = engram(q, rec, rows, paper_llm, embedder, cov=True)
            app_llm, app = typed(q, q.text, x["raw"], rec, rows, embedder)
            n += 1
            prompts += app_llm.prompt == paper_llm.prompt
            verdicts += app.get("verdict") == paper["answer"]
            if app_llm.prompt != paper_llm.prompt or app.get("verdict") != paper["answer"]:
                print(f"DIFFERENT {d['job']['rec'].get('id', name)}: {q.text} | paper {paper['answer']}, typed {app.get('verdict')}"
                      f" ({app['mode']}) {app.get('read_as', '')}", flush=True)
    print(f"{n} typed validation questions: the paper's prompt for {prompts}, the paper's verdict for {verdicts}")
    raise SystemExit(0 if n and prompts == verdicts == n else 1)


if __name__ == "__main__":
    main()
