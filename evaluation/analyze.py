# evaluation/analyze.py
# Scores the diaries that evaluation/run_diaries.py produced, on the laptop.
#
#   python -m evaluation.analyze g0  --diaries <folder with diaries/>
#   python -m evaluation.analyze val --diaries <folder with diaries/>
#   python -m evaluation.analyze answers --diaries <folder with answers/>
#   python -m evaluation.analyze writer --diaries <the writer's run> --original <the validation run of 5 Dec>
#
# g0    gate G0, the prompt (analysis plan, section 8): lines-v3 vs lines-v6 by the sum of EPIC actions found + EPIC state
#       actions found + intake events found. A tie goes to lines-v6.
# val   every way of describing in the validation run, next to "states" (every window, the chosen prompt): what it finds
#       above luck, how many lines it writes and how long Qwen needs.
#
# answers  every answering system (evaluation/run_answers.py) on the validation questions, with and without the simulated
#       camera-off time: useful, unsafe and "can't tell" answers (analysis plan, section 4), how many answers could be
#       read, and how often Mnemo gives the same verdict to both wordings of a question (A0.2). ENGRAM-cov is ENGRAM's
#       saved answer with the coverage rule applied here.
# writer   A0.8: does our own diary writer (TODO D4) replace the original Qwen? The plan's four conditions, the
#       decision, and the other numbers for the report.
#
# What counts as found, and the luck level next to it: evaluation/found.py. The diary lines are always written again from
# the saved VLM answers with today's parser, so old and new runs are scored with the same code.

import argparse
import json
import os
from dataclasses import asdict

from evaluation.diary_runner import rebuild_rows
from evaluation.found import KINDS, Found, Labels, total
from evaluation.jobs import load_set, rec_id, validation_recordings
from evaluation.luck import gain
from modules.vlm_logger import parse_output
from query.coverage_qa import INTAKE_WORDS


def load_diaries(root: str, system: str) -> dict[str, dict]:
    """{'<recording>__<condition>': diary} for one system."""
    d = os.path.join(root, "diaries", system)
    out = {}
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.endswith(".json"):
                with open(os.path.join(d, f)) as fh:
                    out[f[:-5]] = json.load(fh)
    return out


def scores(diaries: dict[str, dict], recs: list[dict], labels: Labels, states: bool = True) -> dict:
    """One system: what its diaries found per recording, their lines, and the VLM's time. states: with the lines that the
    state memory adds."""
    per, lines, right, stats = {}, 0, 0, []
    for e in recs:
        d = diaries.get(f"{rec_id(e)}__nogap")
        if d is None:
            continue
        rows = [r for r in rebuild_rows(d, states) if r["verb"]]
        m = labels.match(e, rows)
        per[rec_id(e)] = m.found()
        lines += len(rows)
        if "actions" in m.hits:
            right += int(m.right_lines().sum())
        stats.append(d["stats"])
    seconds = sum(s["video_seconds"] for s in stats)
    return {"found": per, "total": total(per.values()), "lines": lines, "lines_matching_an_action": right,
            "lines_per_hour": round(3600 * lines / seconds) if seconds else None,
            "vlm_per_video_second": round(sum(s["vlm_seconds"] for s in stats) / seconds, 3) if seconds else None,
            "gpus": sorted({s["gpu"] for s in stats if s.get("gpu")})}


def above_luck(found: dict[str, dict[str, Found]], kinds) -> dict[str, tuple[float, float]]:
    """{recording: (found, luck level)} over the given kinds, for evaluation.luck.gain."""
    return {k: (sum(f[x].found for x in kinds if x in f), sum(f[x].luck for x in kinds if x in f))
            for k, f in found.items()}


def as_json(x):
    return {k: as_json(v) for k, v in x.items()} if isinstance(x, dict) else asdict(x) if isinstance(x, Found) else x


# ── the prompt test ──

def g0(root: str, labels: Labels) -> tuple[str, dict]:
    clips = load_set("epic_val_clips")
    sessions = [s for s in load_set("charades_sessions") if s["role"] == "val"]
    res = {v: scores(load_diaries(root, f"every-window-{v}"), clips + sessions, labels) for v in ("lines-v3", "lines-v6")}
    for r in res.values():
        t = [r["total"].get(k, Found()) for k in KINDS]
        r["sum"], r["sum_luck"] = sum(f.found for f in t), sum(f.luck for f in t)
    complete = all(len(r["found"]) == len(clips) + len(sessions) for r in res.values())
    choice = "lines-v6" if res["lines-v6"]["sum"] >= res["lines-v3"]["sum"] else "lines-v3"
    lines = ["## Gate G0: the prompt (validation only)", "",
             f"Recordings complete: {complete} ({len(clips)} EPIC clips, {len(sessions)} Charades-Ego sessions). "
             "In brackets: the luck level, the score of the same diary lines at wrong times.", "",
             "| Prompt | EPIC actions found | EPIC state actions found | medicine | drinking | eating "
             "| total | total above luck | VLM s per video s |", "|---|---|---|---|---|---|---|---|---|"]
    for v, r in res.items():
        lines.append(f"| {v} | " + " | ".join(str(r["total"].get(k, Found())) for k in KINDS) +
                     f" | **{r['sum']}** | {r['sum'] - r['sum_luck']:.0f} | {r['vlm_per_video_second']} |")
    lines += ["", f"Rule (fixed in the plan): the higher total wins, a tie goes to lines-v6 → **{choice}**"
              + ("" if complete else " (NOT FINAL: some recordings are missing)")]
    if complete:
        a, b = (above_luck({k: f for k, f in r["found"].items() if "actions" in f}, ["actions"]) for r in res.values())
        g = gain([a[k] for k in sorted(a)], [b[k] for k in sorted(a)])
        res["v3_minus_v6_epic_actions_above_luck"] = g
        lines += ["", f"EPIC actions above luck, lines-v3 minus lines-v6: {g['gain']:+.0f} "
                  f"(95% range {g['low']:+.0f} to {g['high']:+.0f}, {g['recordings']} clips)."]
    return "\n".join(lines), {"choice": choice, "complete": complete, "results": res}


# ── the validation run ──

GROUPS = {"kitchen actions": ("actions",), "open/close/on/off": ("changes",), "medicine, drinking, eating": tuple(INTAKE_WORDS)}


def val(root: str, labels: Labels, base: str = "states") -> tuple[str, dict]:
    recs = validation_recordings()
    systems = sorted(os.listdir(os.path.join(root, "diaries")), key=lambda s: (s != base, s))
    res = {}
    for s in systems:
        d = load_diaries(root, s)
        res[s] = scores(d, recs, labels)
        if any(x["job"]["style"] != "actions" for x in d.values()):
            res[f"{s}, without the old state memory's lines"] = scores(d, recs, labels, states=False)
    lines = ["## Validation run: ways of describing", "",
             "Found / labelled (luck level). Found means the same action on the same thing at most 2 s away.", "",
             "| Diary writer | recordings | " + " | ".join(KINDS) + " | lines per hour | VLM s per video s |",
             "|---|---|" + "---|" * (len(KINDS) + 2)]
    for s, r in res.items():
        lines.append(f"| {s} | {len(r['found'])} of {len(recs)} | " + " | ".join(str(r["total"].get(k, Found())) for k in KINDS)
                     + f" | {r['lines_per_hour']} | {r['vlm_per_video_second']} |")
    lines += ["", f"### Found above luck, compared with \"{base}\" on the same recordings (95% range)", "",
              "| Diary writer | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
    for s, r in res.items():
        cells = []
        for kinds in GROUPS.values():
            a, b = above_luck(r["found"], kinds), above_luck(res[base]["found"], kinds)
            same = sorted(k for k in a if k in b and any(x in r["found"][k] for x in kinds))
            here = sum(a[k][0] - a[k][1] for k in same)
            if s == base:
                cells.append(f"{here:.0f}")
            elif same:
                g = gain([a[k] for k in same], [b[k] for k in same])
                r.setdefault("minus_base", {})["+".join(kinds)] = g
                cells.append(f"{here:.0f}: {g['gain']:+.0f} ({g['low']:+.0f} to {g['high']:+.0f})")
            else:
                cells.append("-")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    return "\n".join(lines), {"base": base, "results": res}


# ── our own diary writer ──

KEEP_RULE_READABLE = 0.98
KEEP_RULE_STATE_LOSS = 0.03


def readable(text: str | None) -> bool:
    """An answer can be read when the diary's own parser finds a PLACE, DID or STATE line in it: the test the teacher
    pass was checked with (TODO D4, step 1)."""
    if not (text or "").strip():
        return False
    p = parse_output(text)
    return bool(p["place"] or p["actions"] or p["states"])


def keep_rule(kitchen: dict | None, intake: dict | None, state_loss: float | None, readable_share: float) -> dict:
    """The four conditions of A0.8, each met or not. kitchen, intake: evaluation.luck.gain of writer minus original
    (None when there is nothing to compare); state_loss: original minus writer balanced accuracy."""
    return {
        "1. more kitchen actions above luck (low end of the range > 0)": bool(kitchen) and kitchen["low"] > 0,
        "2. drinking and eating not clearly worse (high end of the range >= 0)": bool(intake) and intake["high"] >= 0,
        f"3. state memory loses at most {KEEP_RULE_STATE_LOSS} of balanced accuracy":
            state_loss is not None and state_loss <= KEEP_RULE_STATE_LOSS + 1e-9,      # 1e-9: float rounding only
        f"4. at least {KEEP_RULE_READABLE:.0%} of its answers can be read": readable_share >= KEEP_RULE_READABLE,
    }


def writer(root: str, labels: Labels, original_root: str, system: str = "states-writer",
           original: str = "states") -> tuple[str, dict]:
    """A0.8: does our own diary writer replace the original Qwen? Its four conditions, on the 44 validation recordings.
    root: the writer's validation run (diaries/<system>); original_root: the validation run of 5 Dec (diaries/<original>)."""
    from evaluation.fit_state_memory import evaluate
    from evaluation.jobs import WRITER_ADAPTER
    recs = validation_recordings()
    ids = {"EPIC-KITCHENS-100": [], "Charades-Ego": []}
    for e in recs:
        ids[e["dataset"]].append(rec_id(e))
    d = {"writer": load_diaries(root, system), "original": load_diaries(original_root, original)}
    missing = {k: [rec_id(e) for e in recs if f"{rec_id(e)}__nogap" not in v] for k, v in d.items()}
    # the same jobs, only the adapter differs (evaluation/jobs/val-writer.json was checked the same way)
    rest = lambda j: {k: v for k, v in j.items() if k not in ("system", "adapter")}
    wrong = sorted(k for k, x in d["writer"].items() if x["job"].get("adapter") != WRITER_ADAPTER)
    wrong += sorted(k for k, x in d["original"].items() if "adapter" in x["job"]
                    or (k in d["writer"] and rest(x["job"]) != rest(d["writer"][k]["job"])))
    complete = not any(missing.values()) and not wrong
    s = {k: scores(v, recs, labels) for k, v in d.items()}

    def compare(kinds, which):
        a, b = above_luck(s["writer"]["found"], kinds), above_luck(s["original"]["found"], kinds)
        both = sorted(k for k in which if k in a and k in b)            # the order of the val stage's bootstrap
        for k in both:
            assert all(x in s["writer"]["found"][k] and x in s["original"]["found"][k] for x in kinds), (k, kinds)
        if not both:
            return None
        g = gain([a[k] for k in both], [b[k] for k in both])
        return g | {"writer": sum(a[k][0] - a[k][1] for k in both), "original": sum(b[k][0] - b[k][1] for k in both)}

    kitchen = compare(("actions",), ids["EPIC-KITCHENS-100"])
    intake = compare(("drink", "eat"), ids["Charades-Ego"])
    memory = {k: evaluate(r, x, os.path.dirname(labels.epic_csv))["scores"]["probability memory"]["all"]
              for k, r, x in (("writer", root, system), ("original", original_root, original))}
    answers = {}
    for k, v in d.items():
        texts = [w.get("text") for x in v.values() for w in x["windows"] if w["called"]]
        answers[k] = {"answers": len(texts), "readable": sum(map(readable, texts))}
        answers[k]["share"] = answers[k]["readable"] / answers[k]["answers"] if texts else 0.0
    loss = (memory["original"]["balanced"] - memory["writer"]["balanced"]
            if "balanced" in memory["writer"] and "balanced" in memory["original"] else None)
    rule = keep_rule(kitchen, intake, loss, answers["writer"]["share"])
    keep = complete and all(rule.values())
    problems = [f"the {k}'s run misses {len(v)} of the {len(recs)} recordings" for k, v in missing.items() if v]
    if wrong:
        problems.append(f"{len(wrong)} diaries were not made by the same job (with our adapter for the writer only)")
    verdict = ("NOT FINAL: " + "; ".join(problems) if not complete
               else "our writer replaces the original Qwen" if keep
               else "the original Qwen stays (reported as a negative finding)")

    rng = lambda g: f"{g['gain']:+.0f} (95% range {g['low']:+.0f} to {g['high']:+.0f}, {g['recordings']} recordings)" if g else "-"
    lines = ["## Our own diary writer: kept or not (A0.8, validation people only)", "",
             f"Writer: Qwen3-VL-4B with our adapter {WRITER_ADAPTER}. Original: the same model as it comes, validation "
             f"run of 5 Dec. Recordings: {len(recs) - len(missing['writer'])} of {len(recs)} for the writer, "
             f"{len(recs) - len(missing['original'])} of {len(recs)} for the original.", "",
             "| Condition (fixed on 5 Dec, before any training) | writer | original | difference | met |",
             "|---|---|---|---|---|"]
    keys = list(rule)
    num = lambda g, k: f"{g[k]:.0f}" if g else "-"
    lines.append(f"| {keys[0]} | {num(kitchen, 'writer')} | {num(kitchen, 'original')} | {rng(kitchen)} | "
                 f"{'yes' if rule[keys[0]] else 'no'} |")
    lines.append(f"| {keys[1]} | {num(intake, 'writer')} | {num(intake, 'original')} | {rng(intake)} | "
                 f"{'yes' if rule[keys[1]] else 'no'} |")
    bal = lambda m: f"{m['balanced']:.3f}" if "balanced" in m else "-"
    diff = "-" if loss is None else f"{memory['writer']['balanced'] - memory['original']['balanced']:+.3f}"
    lines.append(f"| {keys[2]} | {bal(memory['writer'])} | {bal(memory['original'])} | {diff} | "
                 f"{'yes' if rule[keys[2]] else 'no'} |")
    lines.append(f"| {keys[3]} | {answers['writer']['readable']} of {answers['writer']['answers']} "
                 f"({answers['writer']['share']:.1%}) | {answers['original']['readable']} of "
                 f"{answers['original']['answers']} ({answers['original']['share']:.1%}) | - | "
                 f"{'yes' if rule[keys[3]] else 'no'} |")
    lines += ["", f"**Decision: {verdict}.**", "",
              "Kitchen actions: the 33 EPIC recordings; drinking and eating: the 11 Charades-Ego sessions; numbers are "
              "found above luck, with the lines the state memory adds, as in the validation run. State memory: "
              "\"probability memory\", all objects, refitted on each writer's own diaries as in A0.7 "
              "(evaluation/fit_state_memory.py). Readable: the diary's parser finds a PLACE, DID or STATE line.", "",
              "### Everything else, for the report (not part of the rule)", "",
              "Found / labelled (luck level).", "",
              "| Diary writer | " + " | ".join(KINDS) + " | lines per hour | VLM s per video s |",
              "|---|" + "---|" * (len(KINDS) + 2)]
    for k, r in s.items():
        lines.append(f"| {k} | " + " | ".join(str(r["total"].get(x, Found())) for x in KINDS)
                     + f" | {r['lines_per_hour']} | {r['vlm_per_video_second']} |")
    others = {"open/close/on/off": compare(("changes",), ids["EPIC-KITCHENS-100"]),
              "medicine": compare(("medicine",), ids["Charades-Ego"])}
    lines += ["", "Writer minus original, above luck: " + "; ".join(f"{k} {rng(g)}" for k, g in others.items()) + "."]
    return "\n".join(lines), {"keep": keep, "complete": complete, "verdict": verdict, "rule": rule,
                              "missing": missing, "not_the_same_job": wrong, "kitchen_actions": kitchen,
                              "drinking_and_eating": intake, "state_memory": memory, "state_memory_loss": loss,
                              "answers": answers, "others": others, "results": s}


# ── the answering systems ──

def answers(root: str, labels: Labels, jobs_file: str = "evaluation/jobs/val-answers.json") -> tuple[str, dict]:
    from evaluation.questions import plausible_pairs, questions_for, score
    from evaluation.recording import load_recording
    from query.coverage_qa import diary_verdict, with_coverage
    with open(jobs_file) as f:
        jobs = json.load(f)["jobs"]
    roots = {"epic_ann": os.path.dirname(labels.epic_csv), "charades_ann": labels.charades_ann}
    pairs, truth = plausible_pairs(roots["epic_ann"]), {}
    for e in {rec_id(j["rec"]): j["rec"] for j in jobs}.values():
        truth |= {q.id: q for q in questions_for(e, roots, pairs)}
    count = lambda: {"questions": 0, "useful": 0, "unsafe": 0, "abstain": 0, "unreadable": 0}
    res, by_truth, same = {}, {}, {"both": 0, "same": 0}
    happened = lambda q: q.truth == "yes" if q.kind == "yesno" else bool(q.events)
    always = lambda q: {"answer": "yes" if q.kind == "yesno" else "no", "parsed": True}     # the trivial answer
    for gaps in (False, True):
        for q in {truth[q["id"]].id: truth[q["id"]] for j in jobs for q in j["questions"]}.values():
            for table, key in ((res, ("always yes / never", gaps)), (by_truth, ("always yes / never", gaps, q.kind, happened(q)))):
                r = table.setdefault(key, count())
                r["questions"] += 1
                r[score(q, always(q))] += 1
    for system in sorted(os.listdir(os.path.join(root, "answers"))):
        for f in sorted(os.listdir(os.path.join(root, "answers", system))):
            with open(os.path.join(root, "answers", system, f)) as fh:
                d = json.load(fh)
            gaps = d["job"]["gaps"]
            rec = load_recording(d["job"]["rec"], gaps=gaps)
            read = diary_verdict if system == "engram" else (lambda a: a)      # A0.15
            first = {a["id"]: read(a) for a in d["answers"] if a.get("wording", 0) == 0}
            names = [system] + (["engram-cov"] if system == "engram" else [])
            for name in names:
                r = res.setdefault((name, gaps), count())
                for qid, a in first.items():
                    q = truth[qid]
                    if name == "engram-cov":
                        a = with_coverage(q, a, rec, [])
                    verdict = score(q, a)
                    for t in (r, by_truth.setdefault((name, gaps, q.kind, happened(q)), count())):
                        t["questions"] += 1
                        t[verdict] += 1
                        t["unreadable"] += not a["parsed"]
            if system == "engram" and not gaps:
                for a in d["answers"]:
                    if a.get("wording") == 1 and a["id"] in first:
                        q = truth[a["id"]]
                        same["both"] += 1
                        same["same"] += score(q, read(a)) == score(q, first[a["id"]])
    lines = ["## Answering the validation questions", "",
             "Useful: a confident answer that matches the truth. Unsafe: a confident answer against it. "
             "Camera-off: the simulated stretches without footage (analysis plan, section 2).", "",
             "| System | camera-off | questions | useful | unsafe | can't tell | unreadable |", "|---|---|---|---|---|---|---|"]
    pct = lambda r, k: f"{r[k]} ({r[k] / r['questions']:.0%})" if r["questions"] else "-"
    for (name, gaps), r in sorted(res.items(), key=lambda x: (x[0][1], x[0][0])):
        lines.append(f"| {name} | {'yes' if gaps else 'no'} | {r['questions']} | {pct(r, 'useful')} | {pct(r, 'unsafe')} "
                     f"| {pct(r, 'abstain')} | {pct(r, 'unreadable')} |")
    lines += ["", "By the true answer: right / wrong / can't tell. A wrong answer to \"did it happen?\" when it did not is the "
              "dangerous one (a missed dose looks taken).", "",
              "| System | camera-off | yes/no, it happened | yes/no, it did not | when, it happened | when, it never did |",
              "|---|---|---|---|---|---|"]
    cell = lambda r: (f"{r['useful'] / r['questions']:.0%} / {r['unsafe'] / r['questions']:.0%} / "
                      f"{r['abstain'] / r['questions']:.0%} (n={r['questions']})") if r else "-"
    for name, gaps in sorted(res, key=lambda x: (x[1], x[0])):
        lines.append(f"| {name} | {'yes' if gaps else 'no'} | " + " | ".join(
            cell(by_truth.get((name, gaps, kind, h))) for kind, h in
            (("yesno", True), ("yesno", False), ("when", True), ("when", False))) + " |")
    if same["both"]:
        lines += ["", f"ENGRAM gives the same verdict to both wordings of a question in {same['same']} of {same['both']} "
                      f"cases ({same['same'] / same['both']:.0%}; the plan asks for at least 90%)."]
    return "\n".join(lines), {"results": {f"{n} | {'gaps' if g else 'nogap'}": r for (n, g), r in res.items()},
                              "by_truth": {f"{n} | {'gaps' if g else 'nogap'} | {k} | {'happened' if h else 'not'}": r
                                           for (n, g, k, h), r in by_truth.items()},
                              "same_verdict_both_wordings": same}


def main():
    stages = {"g0": g0, "val": val, "answers": answers, "writer": writer}
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=stages)
    ap.add_argument("--diaries", required=True)
    ap.add_argument("--original", help="writer: the folder of the validation run of 5 Dec (diaries/states)")
    ap.add_argument("--epic-ann", default="data/demo")
    ap.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    ap.add_argument("--out", default="evaluation/gate_results")
    a = ap.parse_args()
    if a.stage == "writer" and not a.original:
        ap.error("writer needs --original, the folder of the validation run of 5 Dec")
    extra = {"original_root": a.original} if a.stage == "writer" else {}
    md, res = stages[a.stage](a.diaries, Labels(a.epic_ann, a.charades_ann), **extra)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{a.stage}.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(a.out, f"{a.stage}.json"), "w") as f:
        json.dump(as_json(res), f, indent=1)
    print(md)


if __name__ == "__main__":
    main()
