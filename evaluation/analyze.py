# evaluation/analyze.py
# Scores the diaries that evaluation/run_diaries.py produced, on the laptop.
#
#   python -m evaluation.analyze g0 --diaries <folder with diaries/> [--out evaluation/gate_results]
#
# g0 (gate G0, analysis plan section 8): lines-v3 vs lines-v6 by the sum of
#   EPIC actions found + EPIC state actions found (validation clips; EPIC verb + noun class within ±2 s, the draft's
#   matching: evaluation.log_accuracy) + intake events found (validation Charades-Ego sessions: a diary row about
#   that kind of intake overlapping the event ±2 s). A tie goes to lines-v6.
#
# Every "found" number is shown with its luck level (evaluation/luck.py). The diary lines are always written again from
# the saved VLM answers with today's parser, so old and new runs are scored with the same code.

import argparse
import json
import os

from evaluation.diary_runner import rebuild_rows
from evaluation.luck import gain, luck_level
from query.coverage_qa import INTAKE_WORDS
from query.llm_qa import norm_tokens

TOL_S = 2.0


def load_diaries(root: str, system: str) -> dict[str, dict]:
    """{'<recording>__<condition>': diary} for one system."""
    d = os.path.join(root, "diaries", system)
    out = {}
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.endswith(".json"):
                with open(os.path.join(d, f)) as fh:
                    diary = json.load(fh)
                out[f[:-5]] = dict(diary, rows=rebuild_rows(diary))
    return out


def epic_clip_scores(diaries: dict, entries: list[dict], ann_csv: str, vocab) -> dict:
    """Actions and state actions found on EPIC clips, with their luck levels. per_clip: {clip: [[found, luck], [state
    found, state luck]]}, for comparing two systems on the same clips."""
    from evaluation.log_accuracy import load_truth, merge_scores, score_log
    scores, per_clip = [], {}
    for e in entries:
        key = f"epic_{e['name']}__nogap"
        if key not in diaries:
            continue
        truth = load_truth(ann_csv, e["video"], e["start"], e["length"])
        rows = diaries[key]["rows"]

        def both(rs):
            s = score_log([dict(r) for r in rs], truth, vocab)
            return s["found"], s["state_found"]
        luck = luck_level(rows, e["length"], both)
        s = score_log([dict(r) for r in rows], truth, vocab)
        scores.append({k: v for k, v in s.items() if k not in ("per_truth", "unmatched")})
        per_clip[key] = [[s["found"], float(luck[0])], [s["state_found"], float(luck[1])]]
    if not scores:
        return {"clips": 0}
    m = merge_scores(scores)
    return {"clips": len(scores), "found": m["found"], "found_luck": sum(x[0][1] for x in per_clip.values()),
            "true_actions": m["true_actions"], "state_found": m["state_found"],
            "state_luck": sum(x[1][1] for x in per_clip.values()), "state_true": m["state_true"],
            "lines": m["log_rows"], "precision": m["precision"], "per_clip": per_clip}


def intake_found(rows: list[dict], events) -> tuple[int, int]:
    found = 0
    for e in events:
        words = INTAKE_WORDS[e.kind]
        found += any(norm_tokens(f"{r.get('verb') or ''} {r.get('object') or ''}") & words
                     for r in rows if r["t"] - TOL_S <= e.end and r["t_end"] + TOL_S >= e.start)
    return found, len(events)


def charades_intake_scores(diaries: dict, entries: list[dict], charades_ann: str) -> dict:
    from model.train_small import _rec_meta
    from evaluation.truth import charades_events
    by_kind = {k: {"found": 0, "luck": 0.0, "events": 0} for k in INTAKE_WORDS}
    n = 0
    for e in entries:
        key = f"{e['id']}__nogap"
        if key not in diaries:
            continue
        n += 1
        rows = diaries[key]["rows"]
        events = charades_events(_rec_meta(e), charades_ann)
        for kind, r in by_kind.items():
            evs = [x for x in events if x.kind == kind]
            r["found"] += intake_found(rows, evs)[0]
            r["events"] += len(evs)
            r["luck"] += float(luck_level(rows, e["timeline_s"], lambda rs: intake_found(rs, evs)[0])[0])
    total = {k: sum(v[k] for v in by_kind.values()) for k in ("found", "luck", "events")}
    return {"sessions": n, **by_kind, **total}


def g0(diary_root: str, epic_ann: str, charades_ann: str) -> tuple[str, dict]:
    from evaluation.log_accuracy import EpicVocab
    from evaluation.jobs import load_set
    vocab = EpicVocab(os.path.join(epic_ann, "EPIC_100_verb_classes.csv"),
                      os.path.join(epic_ann, "EPIC_100_noun_classes.csv"))
    clips = load_set("epic_val_clips")
    sessions = [s for s in load_set("charades_sessions") if s["role"] == "val"]
    res = {}
    for v in ("lines-v3", "lines-v6"):
        d = load_diaries(diary_root, f"every-window-{v}")
        ep = epic_clip_scores(d, clips, os.path.join(epic_ann, "EPIC_100_train.csv"), vocab)
        ch = charades_intake_scores(d, sessions, charades_ann)
        calls = [x["stats"] for x in d.values()]
        res[v] = {"epic": ep, "charades": ch, "total": ep.get("found", 0) + ep.get("state_found", 0) + ch["found"],
                  "total_luck": ep.get("found_luck", 0) + ep.get("state_luck", 0) + ch["luck"],
                  "vlm_per_video_second": round(sum(s["vlm_seconds"] for s in calls) /
                                                max(1e-9, sum(s["video_seconds"] for s in calls)), 3)}
    complete = all(res[v]["epic"].get("clips") == len(clips) and res[v]["charades"]["sessions"] == len(sessions)
                   for v in res)
    choice = "lines-v6" if res["lines-v6"]["total"] >= res["lines-v3"]["total"] else "lines-v3"
    lines = ["## Gate G0: the prompt (validation only)", "",
             f"Recordings complete: {complete} ({len(clips)} EPIC clips, {len(sessions)} Charades-Ego sessions). "
             "In brackets: the luck level, the score of the same diary lines at wrong times.", "",
             "| Prompt | EPIC actions found | EPIC state actions found | medicine | drinking | eating "
             "| total | total above luck | VLM s per video s |", "|---|---|---|---|---|---|---|---|---|"]
    for v, r in res.items():
        ep, ch = r["epic"], r["charades"]
        kinds = " | ".join(f"{ch[k]['found']}/{ch[k]['events']} ({ch[k]['luck']:.0f})" for k in INTAKE_WORDS)
        lines.append(f"| {v} | {ep.get('found')}/{ep.get('true_actions')} ({ep.get('found_luck', 0):.0f}) "
                     f"| {ep.get('state_found')}/{ep.get('state_true')} ({ep.get('state_luck', 0):.0f}) | {kinds} "
                     f"| **{r['total']}** | {r['total'] - r['total_luck']:.0f} | {r['vlm_per_video_second']} |")
    lines += ["", f"Rule (fixed in the plan): the higher total wins, a tie goes to lines-v6 → **{choice}**"
              + ("" if complete else " (NOT FINAL: some recordings are missing)")]
    if complete:
        a, b = (res[v]["epic"]["per_clip"] for v in ("lines-v3", "lines-v6"))
        g = gain([a[k][0] for k in sorted(a)], [b[k][0] for k in sorted(a)])
        res["v3_minus_v6_epic_actions_above_luck"] = g
        lines += ["", f"EPIC actions above luck, lines-v3 minus lines-v6: {g['gain']:+.0f} "
                  f"(95% range {g['low']:+.0f} to {g['high']:+.0f}, {g['recordings']} clips)."]
    return "\n".join(lines), {"choice": choice, "complete": complete, "results": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["g0"])
    ap.add_argument("--diaries", required=True)
    ap.add_argument("--epic-ann", default="data/demo")
    ap.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    ap.add_argument("--out", default="evaluation/gate_results")
    a = ap.parse_args()
    md, res = g0(a.diaries, a.epic_ann, a.charades_ann)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{a.stage}.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(a.out, f"{a.stage}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(md)


if __name__ == "__main__":
    main()
