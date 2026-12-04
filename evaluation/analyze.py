# evaluation/analyze.py
# Scores the diaries that evaluation/run_diaries.py produced, on the laptop.
#
#   python -m evaluation.analyze g0  --diaries <folder with diaries/>
#   python -m evaluation.analyze val --diaries <folder with diaries/>
#
# g0    gate G0, the prompt (analysis plan, section 8): lines-v3 vs lines-v6 by the sum of EPIC actions found + EPIC state
#       actions found + intake events found. A tie goes to lines-v6.
# val   every way of describing in the validation run, next to "states" (every window, the chosen prompt): what it finds
#       above luck, how many lines it writes and how long Qwen needs.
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


def main():
    stages = {"g0": g0, "val": val}
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=stages)
    ap.add_argument("--diaries", required=True)
    ap.add_argument("--epic-ann", default="data/demo")
    ap.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    ap.add_argument("--out", default="evaluation/gate_results")
    a = ap.parse_args()
    md, res = stages[a.stage](a.diaries, Labels(a.epic_ann, a.charades_ann))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{a.stage}.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(a.out, f"{a.stage}.json"), "w") as f:
        json.dump(as_json(res), f, indent=1)
    print(md)


if __name__ == "__main__":
    main()
