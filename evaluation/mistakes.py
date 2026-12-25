# evaluation/mistakes.py
# S4: typical mistakes per action verb, per object noun, per intake kind, and concrete missed examples.
#
#   python -m evaluation.mistakes --diaries RUN [RUN ...] --jobs evaluation/jobs/val.json \
#       --chosen-jobs evaluation/jobs/val-rehearsal.json --out evaluation/gate_results/mistakes_val.md
#
# Uses the exact matching logic of evaluation/found.py (same EPIC verb + noun class within ±2 s; intake words
# within ±2 s) on the rebuilt rows of each diary. Reports every system variant (states, engram-chosen, captions).

import argparse
import json
import os
from collections import Counter, defaultdict

from evaluation.diary_runner import rebuild_rows
from evaluation.found import Labels
from evaluation.log_accuracy import TOL_S
from query.coverage_qa import INTAKE_WORDS
from query.llm_qa import norm_tokens


def _diary_snippet(rows: list[dict], start: float, end: float, tol_s: float = TOL_S) -> str:
    """Short summary of what the diary wrote overlapping [start, end]."""
    hits = [f"{r.get('verb', '')} {r.get('object', '')}".strip()
            for r in rows if float(r["t"]) - tol_s <= end and float(r["t_end"]) + tol_s >= start]
    hits = [h for h in hits if h]
    return "; ".join(hits[:3]) if hits else "(nothing recorded)"


def analyze_recordings(diary_roots: list[str], jobs: list[dict], labels: Labels, chosen: dict[str, set[int]],
                       max_examples: int = 10) -> dict:
    """Collect per-verb, per-noun, per-intake recall and sample missed moments per system."""
    from evaluation.final_analysis import read_runs
    from evaluation.jobs import rec_id
    runs = {s: read_runs(diary_roots, "diaries", s) for s in ("states", "captions")}
    out = {}
    seen = set()
    for j in jobs:
        entry = j["rec"]
        if j["system"] not in ("states", "captions"):
            continue
        if not (j.get("model", "").endswith("4B-Instruct") and j.get("frames", 8) == 8):
            continue
        rid = rec_id(entry)
        if (j["system"], rid) in seen:
            continue
        seen.add((j["system"], rid))
        d = runs[j["system"]].get(f"{rid}__nogap.json")
        if d is None:
            continue
        all_rows = [r for r in rebuild_rows(d, states=(j["system"] == "states")) if r.get("verb")]
        variants = [(j["system"], all_rows)]
        if j["system"] == "states" and rid in chosen:
            keep_t = {round(w["t"], 3) for w in d.get("windows", []) if w.get("called") and w.get("k") in chosen[rid]}
            variants.append(("engram-chosen", [r for r in all_rows if round(float(r["t"]), 3) in keep_t]))
        moments = labels.moments(entry)
        epic = entry["dataset"] == "EPIC-KITCHENS-100"
        for sys_name, rows in variants:
            bucket = out.setdefault(sys_name, {
                "verbs": defaultdict(lambda: [0, 0]),
                "nouns": defaultdict(lambda: [0, 0]),
                "intake": defaultdict(lambda: [0, 0]),
                "examples": [],
            })
            if epic:
                means = [(labels.vocab.verb_class(r.get("verb")), labels.vocab.noun_classes(r.get("object")),
                          float(r["t"]), float(r["t_end"])) for r in rows]
                for a, b, g in moments:
                    vkey = labels.vocab.verb_key.get(g["verb_class"], str(g["verb_class"]))
                    raw_noun = g.get("noun")
                    if raw_noun is None or isinstance(raw_noun, int) or str(raw_noun).isdigit():
                        nid = int(raw_noun) if raw_noun is not None and str(raw_noun).isdigit() else next(iter(g["nouns"]), None)
                        nkey = labels.vocab.noun_key.get(nid, str(nid)) if nid is not None else "?"
                    else:
                        nkey = str(raw_noun)
                    found = any(v == g["verb_class"] and bool(n & g["nouns"]) and t0 - TOL_S <= b and t1 + TOL_S >= a
                                for v, n, t0, t1 in means)
                    bucket["verbs"][vkey][1] += 1
                    bucket["verbs"][vkey][0] += int(found)
                    bucket["nouns"][nkey][1] += 1
                    bucket["nouns"][nkey][0] += int(found)
                    if not found and len(bucket["examples"]) < max_examples:
                        bucket["examples"].append((rid, round(a, 1), f"{vkey} {nkey}", _diary_snippet(rows, a, b)))
            else:
                means = [(norm_tokens(f"{r.get('verb') or ''} {r.get('object') or ''}"),
                          float(r["t"]), float(r["t_end"])) for r in rows]
                for a, b, kind in moments:
                    found = any(bool(toks & INTAKE_WORDS[kind]) and t0 - TOL_S <= b and t1 + TOL_S >= a
                                for toks, t0, t1 in means)
                    bucket["intake"][kind][1] += 1
                    bucket["intake"][kind][0] += int(found)
                    if not found and len(bucket["examples"]) < max_examples:
                        bucket["examples"].append((rid, round(a, 1), str(kind), _diary_snippet(rows, a, b)))
    return out


def _top_table(title: str, stats: dict, limit: int = 15) -> list[str]:
    if not stats:
        return []
    rows = sorted(stats.items(), key=lambda kv: (-kv[1][1], kv[0]))[:limit]
    lines = [f"### {title}", "", "| Item | found | labelled | recall | missed |", "|---|---|---|---|---|"]
    for name, (f, n) in rows:
        lines.append(f"| {name} | {f} | {n} | {100 * f / n:.1f}% | {n - f} |")
    lines.append("")
    return lines


def report(data: dict) -> str:
    lines = [
        "# Typical mistakes breakdown (S4)",
        "",
        f"Matched using `evaluation/found.py` rules (±{TOL_S:.0f} s; EPIC verb+noun class or intake words). "
        "Note: raw recall without luck subtraction — use `val.md` / `final_analysis` for luck-corrected comparisons.",
        "",
    ]
    for sys_name in ("engram-chosen", "states", "captions"):
        if sys_name not in data:
            continue
        b = data[sys_name]
        lines += [f"## {sys_name}", ""]
        lines += _top_table("Intake kinds", b["intake"], limit=10)
        lines += _top_table("Kitchen verbs (top 15 by frequency)", b["verbs"], limit=15)
        lines += _top_table("Kitchen nouns (top 15 by frequency)", b["nouns"], limit=15)
        if b["examples"]:
            lines += ["### Example missed moments", "", "| Recording | Start (s) | True action | Diary wrote |", "|---|---|---|---|"]
            for rid, t0, true_act, snip in b["examples"]:
                lines.append(f"| {rid} | {t0:.1f} | {true_act} | {snip} |")
            lines.append("")
    return "\n".join(lines).strip() + "\n"


def main():
    from evaluation.jobs import rec_id
    ap = argparse.ArgumentParser()
    ap.add_argument("--diaries", nargs="+", required=True)
    ap.add_argument("--jobs", default="evaluation/jobs/test.json")
    ap.add_argument("--chosen-jobs", default="evaluation/jobs/test-answers.json")
    ap.add_argument("--epic-ann", default="data/demo")
    ap.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    ap.add_argument("--out")
    a = ap.parse_args()
    with open(a.jobs) as f:
        jobs = json.load(f)["jobs"]
    chosen = {}
    if a.chosen_jobs and os.path.exists(a.chosen_jobs):
        with open(a.chosen_jobs) as f:
            chosen = {rec_id(j["rec"]): set(j["chosen"]) for j in json.load(f)["jobs"] if not j.get("gaps") and "chosen" in j}
    labels = Labels(a.epic_ann, a.charades_ann)
    txt = report(analyze_recordings(a.diaries, jobs, labels, chosen))
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(txt)


if __name__ == "__main__":
    main()
