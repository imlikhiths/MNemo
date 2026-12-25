# evaluation/retrieval.py
# SE4: diary retrieval recall@5/10/20/40 (docs/evaluation_plan.md, section 5).
#
#   python -m evaluation.retrieval --diaries RUN [RUN ...] --answer-jobs evaluation/jobs/val-answers.json \
#       --out evaluation/gate_results/retrieval_val.md [--keyword-only]
#
# Evaluates every positive question (truth == "yes" with non-empty event intervals, no gaps) on each system's diary
# (states = Every window, engram-chosen, captions). A hit@K means at least one of the top-K retrieved rows in the
# question's period [since, asked_at] overlaps a true event widened by TOL_S (2 s). Compares keyword search against
# keyword + meaning hybrid search (search/rank.py, reciprocal rank fusion).

import argparse
import json
import os
from collections import defaultdict

from evaluation.log_accuracy import TOL_S
from query.coverage_qa import period_rows
from search.rank import hybrid, keyword_search

KS = (5, 10, 20, 40)


def hits_event(row: dict, events: list, tol_s: float = TOL_S) -> bool:
    """True if diary row [t, t_end] overlaps any true interval [a, b] widened by tol_s."""
    t0, t1 = float(row["t"]), float(row["t_end"])
    return any(t0 - tol_s <= float(b) and t1 + tol_s >= float(a) for a, b in events)


def recall_at_k(ranked: list[dict], events: list, ks=KS, tol_s: float = TOL_S) -> dict[int, int]:
    """{k: 0/1} indicating whether any of the top-k rows overlaps a true event."""
    first = next((i + 1 for i, r in enumerate(ranked) if hits_event(r, events, tol_s)), None)
    return {k: int(first is not None and first <= k) for k in ks}


def group(entry: dict) -> str:
    if entry["dataset"] == "EPIC-KITCHENS-100":
        return "kitchen sessions" if "parts" in entry else "kitchen clips"
    return {"Charades-Ego": "homes (Charades-Ego)", "ADL": "homes, chest camera (ADL)"}[entry["dataset"]]


def evaluate(diary_roots: list[str], jobs: list[dict], truth: dict | None = None, text_embedder=None, ks=KS) -> dict:
    """{(group, system, search): {"questions", "hits": {k: int}}}.
    `truth`: optional {question_id: Question} from evaluation.final_analysis.questions_of (required when job questions
    omit truth/events, as in the real job files)."""
    from evaluation.final_analysis import read_runs
    from evaluation.jobs import rec_id
    out = defaultdict(lambda: {"questions": 0, "hits": {k: 0 for k in ks}})
    runs = {s: read_runs(diary_roots, "diaries", s) for s in ("states", "captions")}
    hybrid_fn = hybrid(text=text_embedder) if text_embedder is not None else None
    max_k = max(ks)
    for j in jobs:
        if j.get("gaps"):
            continue
        pos_qs = []
        for q in j.get("questions", []):
            tq = truth.get(q["id"]) if truth is not None and "id" in q else None
            t_val = q["truth"] if "truth" in q else (tq.truth if tq is not None else None)
            events = q["events"] if "events" in q else (tq.events if tq is not None else None)
            if t_val == "yes" and events:
                pos_qs.append({"text": q["text"], "since": float(q["since"]), "asked_at": float(q["asked_at"]), "events": events})
        if not pos_qs:
            continue
        rid = rec_id(j["rec"])
        g = group(j["rec"])
        variants = []
        st = runs["states"].get(f"{rid}__nogap.json")
        if st:
            variants.append(("states", st.get("rows", [])))
            if "chosen" in j:
                keep_t = {round(w["t"], 3) for w in st.get("windows", []) if w.get("called") and w.get("k") in set(j["chosen"])}
                variants.append(("engram-chosen", [r for r in st.get("rows", []) if round(float(r["t"]), 3) in keep_t]))
        cap = runs["captions"].get(f"{rid}__nogap.json")
        if cap:
            variants.append(("captions", cap.get("rows", [])))
        for sys_name, rows in variants:
            for q in pos_qs:
                scoped = period_rows(rows, float(q["since"]), float(q["asked_at"]))
                kw = keyword_search(scoped, q["text"], k=max_k)
                rk = recall_at_k(kw, q["events"], ks=ks)
                slot = out[(g, sys_name, "keyword")]
                slot["questions"] += 1
                for k in ks:
                    slot["hits"][k] += rk[k]
                if hybrid_fn is not None:
                    hy = hybrid_fn(scoped, q["text"], k=max_k)
                    rh = recall_at_k(hy, q["events"], ks=ks)
                    hslot = out[(g, sys_name, "hybrid")]
                    hslot["questions"] += 1
                    for k in ks:
                        hslot["hits"][k] += rh[k]
    return dict(out)


def report(res: dict, ks=KS) -> str:
    cols = " | ".join(f"R@{k}" for k in ks)
    sep = " | ".join("---" for _ in ks)
    lines = [
        "# Diary retrieval recall (SE4)",
        "",
        "Positive questions (`truth == 'yes'` with annotated events, no camera-off gaps). "
        f"Hit@K = at least one of the top-K retrieved lines in the asked period overlaps a true event (±{TOL_S:.0f} s).",
        "",
        f"| Recordings | System | Search | questions | {cols} |",
        f"|---|---|---|---|{sep}|",
    ]
    for (g, s, method), r in sorted(res.items()):
        n = r["questions"]
        vals = " | ".join(f"{r['hits'][k]}/{n} ({100 * r['hits'][k] / n:.1f}%)" if n else "-" for k in ks)
        lines.append(f"| {g} | {s} | {method} | {n} | {vals} |")
    lines += ["", "Note: answer accuracy with 10/20/40/60/all retrieved rows requires GPU answering runs and is not computed here."]
    return "\n".join(lines) + "\n"


def main():
    from evaluation.final_analysis import questions_of
    ap = argparse.ArgumentParser()
    ap.add_argument("--diaries", nargs="+", required=True)
    ap.add_argument("--answer-jobs", default="evaluation/jobs/test-answers.json")
    ap.add_argument("--epic-ann", default="data/demo")
    ap.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    ap.add_argument("--adl-ann", default=os.path.expanduser("~/Documents/Engram/datasets/ADL/ADL_annotations"))
    ap.add_argument("--keyword-only", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    with open(a.answer_jobs) as f:
        jobs = json.load(f)["jobs"]
    ann = {"epic_ann": a.epic_ann, "charades_ann": a.charades_ann, "adl_ann": os.path.expanduser(a.adl_ann)}
    truth = questions_of(jobs, ann)
    text = None
    if not a.keyword_only:
        from modules.text_embed import TextEmbedder
        text = TextEmbedder()
    txt = report(evaluate(a.diaries, jobs, truth=truth, text_embedder=text))
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(txt)


if __name__ == "__main__":
    main()
