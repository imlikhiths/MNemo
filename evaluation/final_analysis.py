# evaluation/final_analysis.py
# The three main results of the plan (section 5) with the statistics of section 6, as fixed in amendment A2 (TODO S1).
#
#   python -m evaluation.final_analysis --answers RUN [RUN ...] --diaries RUN [RUN ...] \
#       --answer-jobs evaluation/jobs/test-answers.json --diary-jobs evaluation/jobs/test.json --out REPORT.md
#
#   PE1  drinking and eating questions of the home recordings (T3 + T4), WITH camera-off time: unsafe and useful rates,
#        ENGRAM-cov against ENGRAM-binary, direct and LLoVi-style.
#   PE2  open or closed at every probe of the kitchen recordings (T1 + T2): balanced accuracy, every window with state
#        memory against captions; the false "closed" rate of the three CHECK variants on T2.
#   PE3  all questions except medicine of T2, T3 and T4, WITHOUT camera-off time: useful rate, ENGRAM-cov against direct and
#        LLoVi-style.
#
# Ranges: paired bootstrap over recordings, resampled within each dataset (in T3 and T4 a recording is one person),
# 10,000 resamples, seed 0. Holm correction across the comparisons of each endpoint. Exact McNemar test next to it.
# RUN folders hold answers/<system>/ or diaries/<system>/ (outputs of evaluation/run_answers.py and run_diaries.py, or
# the unpacked zips); a system's file may be in any of them, and two different copies of one file stop the analysis.
# Every question of the job file must have an answer from every system, or the analysis stops and names what is missing.

import argparse
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np

N_BOOT, SEED = 10_000, 0
ALPHA = 0.05
USEFUL_MARGIN = -10.0          # PE1: ENGRAM-cov may lose at most 10 points of useful answers against ENGRAM-binary
HOME = ("ADL", "Charades-Ego")
VISIBLE = ("clear", "hint")
# A5: Mnemo is the small models choosing the moments Qwen describes (ENGRAM-chosen); describing every moment is reported
# next to it as the ceiling.
MAIN, BINARY, FULL = "engram-chosen-cov", "engram-chosen", "engram-cov"    # A0.5: an event at least one hint of which both people could see


# ── statistics (section 6) ──

def cluster_boot(rows: np.ndarray, clusters: list, strata: list, fn, n: int = N_BOOT, seed: int = SEED):
    """rows: one row of numbers per item (a question or a probe), summed per cluster (recording). The clusters of each
    stratum (dataset) are drawn with replacement, as many as it has. fn(sums) → statistic, for sums of shape (columns,)
    or (n, columns). → (statistic on the data, array of n resampled statistics)."""
    rows = np.asarray(rows, float)
    keys = sorted(set(zip(strata, clusters)))
    where = {k: i for i, k in enumerate(keys)}
    sums = np.zeros((len(keys), rows.shape[1]))
    np.add.at(sums, [where[k] for k in zip(strata, clusters)], rows)
    rng = np.random.default_rng(seed)
    total = np.zeros((n, rows.shape[1]))
    for s in sorted({k[0] for k in keys}):
        idx = np.array([i for i, k in enumerate(keys) if k[0] == s])
        total += sums[idx[rng.integers(0, len(idx), (n, len(idx)))]].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(fn(sums.sum(axis=0))), np.asarray(fn(total), float)


def summary(point: float, boot: np.ndarray) -> dict:
    """95% percentile range, the one-sided 5% ends, and the two-sided bootstrap p-value of "no difference": twice the
    smaller share of resampled values on either side of 0 (each counted with +1 / (n + 1)), at most 1. So p < 0.05 goes
    with a 95% range that does not reach 0."""
    b = boot[np.isfinite(boot)]
    n = len(b)
    p = min(1.0, 2 * min((np.sum(b <= 0) + 1) / (n + 1), (np.sum(b >= 0) + 1) / (n + 1)))
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"value": point, "low": float(lo), "high": float(hi), "low_one_sided": float(np.percentile(b, 5)),
            "high_one_sided": float(np.percentile(b, 95)), "p": float(p), "resamples": n}


def rate_difference(a, b, clusters: list, strata: list, n: int = N_BOOT, seed: int = SEED) -> dict:
    """a, b: 0/1 per question for two systems on the same questions. → difference of the rates (a − b) in points."""
    rows = np.column_stack([a, b, np.ones(len(a))])
    point, boot = cluster_boot(rows, clusters, strata, lambda s: 100 * (s[..., 0] - s[..., 1]) / s[..., 2], n, seed)
    return summary(point, boot) | {"clusters": len(set(zip(strata, clusters))), "items": len(a)}


def holm(p: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the order given."""
    order = sorted(range(len(p)), key=lambda i: p[i])
    out, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def mcnemar(a, b) -> dict:
    """Exact McNemar test for paired 0/1 outcomes: only the questions where the two systems differ count."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
    m, k = only_a + only_b, min(only_a, only_b)
    p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m)
    return {"only_a": only_a, "only_b": only_b, "p": p}


def balanced_rows(is_open, believed_open) -> np.ndarray:
    """Per probe: [open, open and believed open, closed, closed and believed closed]."""
    o, x = np.asarray(is_open, bool), np.asarray(believed_open, bool)
    return np.column_stack([o, o & x, ~o, ~o & ~x]).astype(float)


def balanced(s) -> np.ndarray:
    """Balanced accuracy from summed balanced_rows (0.5 = guessing)."""
    return 0.5 * (s[..., 1] / s[..., 0] + s[..., 3] / s[..., 2])


def balanced_difference(open_, a, b, clusters, strata, n: int = N_BOOT, seed: int = SEED) -> dict:
    """Balanced accuracy of a minus that of b, in points, from the same probes."""
    rows = np.hstack([balanced_rows(open_, a), balanced_rows(open_, b)])
    point, boot = cluster_boot(rows, clusters, strata, lambda s: 100 * (balanced(s[..., :4]) - balanced(s[..., 4:])), n,
                               seed)
    return summary(point, boot) | {"clusters": len(set(zip(strata, clusters))), "items": len(open_)}


def share_with_range(x, clusters, strata, n: int = N_BOOT, seed: int = SEED) -> dict:
    """A rate (0/1 per item) in percent, with its 95% range."""
    rows = np.column_stack([x, np.ones(len(x))])
    point, boot = cluster_boot(rows, clusters, strata, lambda s: 100 * s[..., 0] / s[..., 1], n, seed)
    s = summary(point, boot)
    return {"value": point, "low": s["low"], "high": s["high"], "count": int(np.sum(x)), "items": len(x)}


# ── answers ──

LATER_WINS = False             # validation only (--later-wins): a later run replaces an earlier one, as in the rehearsal


def read_runs(roots: list[str], kind: str, system: str) -> dict[str, dict]:
    """{file name: content} of <root>/<kind>/<system>/ over all roots. The same file in two roots must be the same, unless
    LATER_WINS."""
    out, where = {}, {}
    for r in roots:
        folder = os.path.join(r, kind, system)
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            if not name.endswith(".json"):
                continue
            with open(os.path.join(folder, name)) as f:
                d = json.load(f)
            if name in out and not LATER_WINS and d.get("answers", d.get("windows")) != out[name].get("answers", out[name].get("windows")):
                raise ValueError(f"{kind}/{system}/{name} differs between {where[name]} and {r}")
            out[name], where[name] = d, r
    return out


def load_answers(roots: list[str], jobs: list[dict], truth: dict, systems: list[str], hide: set[str] = frozenset()) -> dict:
    """{(system, gaps): {question id: {"verdict", "unreadable", "second" (verdict of the other wording or None)}}}.
    ENGRAM reads its model's CAN'T TELL as NO (A0.15); ENGRAM-cov and ENGRAM-chosen-cov apply the rule of A0.14 and A0.17.
    Stops when an answer is missing. hide: systems allowed to be absent (on validation only)."""
    from evaluation.jobs import rec_id
    from evaluation.questions import score
    from evaluation.recording import load_recording
    from query.coverage_qa import diary_verdict, with_coverage
    out: dict = defaultdict(dict)
    missing = []
    for system in systems:
        files = read_runs(roots, "answers", system)
        if not files and system in hide:
            continue
        for job in jobs:
            name = f"{rec_id(job['rec'])}__{'gaps' if job['gaps'] else 'nogap'}.json"
            got = {}
            for a in files.get(name, {}).get("answers", []):
                got[(a["id"], a.get("wording", 0))] = a
            rec = load_recording(job["rec"], gaps=job["gaps"])
            for q in job["questions"]:
                first = got.get((q["id"], 0))
                if first is None:
                    missing.append(f"{system} {name} {q['id']}")
                    continue
                tq = truth[q["id"]]
                names = [system] + ([system + "-cov"] if system.startswith("engram") else [])
                for n in names:
                    def verdict(a):
                        if a is None:
                            return None
                        if system.startswith("engram"):
                            a = diary_verdict(a)
                        if n.endswith("-cov"):
                            a = with_coverage(tq, a, rec, [])
                        return score(tq, a)
                    out[(n, job["gaps"])][q["id"]] = {"verdict": verdict(first), "unreadable": not first.get("parsed", True),
                                                      "second": verdict(got.get((q["id"], 1)))}
    if missing:
        raise ValueError(f"{len(missing)} answers are missing, for example: {missing[:5]}")
    return dict(out)


def load_typed(roots: list[str], jobs: list[dict], people: dict, systems: list[str], judged: dict,
               hide: set[str] = frozenset()) -> tuple[dict, dict, list[str]]:
    """The questions people wrote (evaluation/typed.py, A3) → ({(system, False): {id: verdict entry}}, {id: Question},
    answers that still need people's judgement). Mnemo answers through query/ask.py, which applies the "can't tell" rule
    itself, so its answers count as ENGRAM-cov (engram-chosen: ENGRAM-chosen-cov). Where / what questions are judged by
    people and are not part of PE3; they are counted only."""
    from evaluation.jobs import rec_id
    from evaluation.questions import score
    from evaluation.recording import load_recording
    from evaluation.typed import truth as people_truth
    name = {"engram": "engram-cov", "engram-chosen": "engram-chosen-cov"}
    automatic = {"yesno": ("yes", "no", "cant_tell"), "when": ("time", "no", "cant_tell")}
    items = {q["id"]: q for qs in people.values() for q in qs}
    truth, out, waiting, missing = {}, defaultdict(dict), [], []
    for job in jobs:
        rec = load_recording(job["rec"])
        for q in job["questions"]:
            truth[q["id"]] = people_truth(items[q["id"]], rec)
    for system in systems:
        files = read_runs(roots, "answers", system)
        if not files and system in hide:
            continue
        for job in jobs:
            got = {(a["id"], a.get("wording", 0)): a
                   for a in files.get(f"{rec_id(job['rec'])}__nogap.json", {}).get("answers", [])}
            for q in job["questions"]:
                tq, a = truth[q["id"]], got.get((q["id"], 0))
                if a is None:
                    missing.append(f"{system} {q['id']}")
                    continue
                if tq.kind == "what":
                    continue
                def verdict(x):
                    if x is None:
                        return None
                    if x["answer"] in automatic[tq.kind]:
                        return score(tq, x)
                    return judged.get(system, {}).get(f"{q['id']}/{x.get('wording', 0)}")
                v = verdict(a)
                if v is None:
                    waiting.append(f"{system} {q['id']}")
                out[(name.get(system, system), False)][q["id"]] = {
                    "verdict": v, "unreadable": not a.get("parsed", True), "second": verdict(got.get((q["id"], 1)))}
    if missing:
        raise ValueError(f"{len(missing)} answers to people's questions are missing, for example: {missing[:5]}")
    return dict(out), truth, waiting


def questions_of(jobs: list[dict], ann: dict) -> dict:
    """{question id: Question}, made again from the labels, for the recordings of the job file. The job file's own list
    of questions must be the same, or the labels are not the ones the questions were made with."""
    from evaluation.jobs import rec_id
    from evaluation.questions import plausible_pairs, questions_for
    pairs, out = plausible_pairs(ann["epic_ann"]), {}
    for e in {rec_id(j["rec"]): j["rec"] for j in jobs}.values():
        out |= {q.id: q for q in questions_for(e, ann, pairs)}
    asked = {q["id"]: q["text"] for j in jobs for q in j["questions"]}
    if {i: out[i].text for i in asked if i in out} != asked:
        raise ValueError("the questions made from these labels are not those of the job file")
    return out


def visible_questions(truth: dict, recs: dict, moments: dict, ann: dict) -> set[str]:
    """A0.5: the questions none of whose medicine, drinking or eating events was judged not visible, by the merged
    judgement of two people (evaluation/human/kit.py). Questions about kitchen actions have no such judgement and stay."""
    from evaluation.recording import load_recording
    from evaluation.truth import event_id, events_for
    seen, unjudged = {}, []
    for rid, entry in recs.items():
        if entry["dataset"] not in HOME:
            continue
        rec = load_recording(entry)
        for e in events_for(rec, ann):
            if e.kind:
                seen[(rid, round(e.start, 3), round(e.end, 3))] = moments.get(event_id(rec, e))
                unjudged += [event_id(rec, e)] if event_id(rec, e) not in moments else []
    if unjudged:
        raise ValueError(f"{len(unjudged)} events have no judgement, for example: {unjudged[:3]}")
    keep = set()
    for qid, q in truth.items():
        judged = [seen.get((q.rec, round(s, 3), round(e, 3))) for s, e in q.events] if q.topic != "action" else []
        if None in judged:
            raise ValueError(f"{qid}: an event of this question is not among the judged events")
        if all(j in VISIBLE for j in judged):
            keep.add(qid)
    return keep


# ── PE1 and PE3 ──

def compare_answers(v: dict, truth: dict, recs: dict, ids: list[str], main: str, others: list[str], what: str,
                    holm_over: list[str]) -> dict:
    """Rates of `what` ("useful" or "unsafe") for every system on the questions ids, and main minus each other system."""
    datasets = {rid: e["dataset"] for rid, e in recs.items()}
    clusters = [truth[i].rec for i in ids]
    strata = [datasets[c] for c in clusters]
    x = lambda s: np.array([v[s][i]["verdict"] == what for i in ids], float)
    rates = {}
    for s in [main, *others]:
        c = Counter(v[s][i]["verdict"] for i in ids)
        rates[s] = {k: c[k] for k in ("useful", "unsafe", "abstain")} | {
            "questions": len(ids), "unreadable": sum(v[s][i]["unreadable"] for i in ids)}
    diffs = {o: rate_difference(x(main), x(o), clusters, strata) | {"mcnemar": mcnemar(x(main), x(o))} for o in others}
    adj = holm([diffs[o]["p"] for o in holm_over])
    for o, p in zip(holm_over, adj):
        diffs[o]["p_holm"] = p
    return {"questions": len(ids), "recordings": len(set(clusters)), "rates": rates, "minus": diffs}


def by_truth(v: dict, truth: dict, ids: list[str], systems: list[str]) -> dict:
    """A0.9: right / wrong / can't tell for the questions whose answer is yes or a time, and for the others, with the
    trivial answer "always yes / never" next to them."""
    from evaluation.questions import score
    happened = lambda q: q.truth == "yes" if q.kind == "yesno" else bool(q.events)
    out = {}
    for half in (True, False):
        part = [i for i in ids if happened(truth[i]) == half]
        key = "it happened" if half else "it did not happen"
        out[key] = {s: dict(Counter(v[s][i]["verdict"] for i in part)) for s in systems}
        always = [score(truth[i], {"answer": "yes" if truth[i].kind == "yesno" else "no"}) for i in part]
        out[key]["always yes / never"] = dict(Counter(always))
        out[key]["questions"] = len(part)
    return out


def same_verdict(v: dict, ids: list[str], system: str) -> dict:
    """A0.2: how often both wordings of a question get the same verdict."""
    both = [i for i in ids if v[system][i]["second"] is not None]
    same = sum(v[system][i]["second"] == v[system][i]["verdict"] for i in both)
    return {"both": len(both), "same": same}


def pe1(v: dict, truth: dict, recs: dict, keep=None) -> dict:
    """PE1 as in section 5 and A0.13, decided as in A2; Mnemo is ENGRAM-chosen (A5)."""
    home = lambda q: recs[q.rec]["dataset"] in HOME
    g = lambda s: (s, True)
    vv = {s: v[g(s)] for s in (MAIN, BINARY, "direct", "llovi", FULL) if g(s) in v}
    others = [BINARY, "direct", "llovi"] + ([FULL] if FULL in vv else [])
    out = {}
    for name, which in (("main", lambda q: q.topic in ("drink", "eat")), ("with medicine", lambda q: True),
                        ("medicine alone", lambda q: q.topic == "medicine")):
        ids = sorted(i for i, q in truth.items() if home(q) and which(q) and (keep is None or i in keep)
                     and i in vv[MAIN])
        if not ids:
            continue
        r = compare_answers(vv, truth, recs, ids, MAIN, others, "unsafe", [BINARY, "direct", "llovi"])
        r["useful_vs_binary"] = compare_answers(vv, truth, recs, ids, MAIN, [BINARY], "useful", [BINARY])["minus"][BINARY]
        r["by_truth"] = by_truth(vv, truth, ids, list(vv))
        out[name] = r
    m = out["main"]
    lower = {o: m["minus"][o]["value"] < 0 and m["minus"][o]["p_holm"] < ALPHA for o in (BINARY, "direct", "llovi")}
    useful_ok = m["useful_vs_binary"]["low_one_sided"] > USEFUL_MARGIN
    out["decision"] = {"unsafe clearly lower than": lower, "useful within 10 points of ENGRAM-binary": useful_ok,
                       "met": all(lower.values()) and useful_ok}
    return out


def pe3(v: dict, truth: dict, recs: dict, keep=None) -> dict:
    """PE3 as in section 5 and A0.13, decided as in A2; Mnemo is ENGRAM-chosen (A5)."""
    g = lambda s: (s, False)
    vv = {s: v[g(s)] for s in (MAIN, "direct", "llovi", BINARY, FULL) if g(s) in v}
    others = ["direct", "llovi"] + ([FULL] if FULL in vv else [])
    out = {}
    for name, which in (("main", lambda q: q.topic != "medicine"), ("with medicine", lambda q: True),
                        ("medicine alone", lambda q: q.topic == "medicine"),
                        ("people's questions alone", lambda q: q.family == "people" and q.topic != "medicine")):
        ids = sorted(i for i, q in truth.items() if which(q) and (keep is None or i in keep) and i in vv[MAIN])
        if not ids:
            continue
        r = compare_answers(vv, truth, recs, ids, MAIN, others, "useful", ["direct", "llovi"])
        r["by_truth"] = by_truth(vv, truth, ids, [s for s in vv if all(i in vv[s] for i in ids)])
        r["same verdict, both wordings"] = same_verdict(vv, ids, MAIN)
        out[name] = r
    m = out["main"]
    higher = {o: m["minus"][o]["value"] > 0 and m["minus"][o]["p_holm"] < ALPHA for o in ("direct", "llovi")}
    out["decision"] = {"useful clearly higher than": higher, "met": all(higher.values())}
    return out


# ── PE2 ──

def pe2(diary_roots: list[str], jobs: list[dict], epic_ann: str) -> dict:
    """PE2 as in section 5, A0.6 and A0.7: the frozen state memory (modules/state_memory.json, not fitted again) on every
    window's diary, against the last open / close action line of the captions."""
    from evaluation.jobs import rec_id
    from evaluation.recording import load_recording
    from evaluation.state_probes import LastReport, believed, open_labels, probes, score
    from modules.state_memory import StateMemory, group
    labels, frozen = open_labels(epic_ann), StateMemory().thresholds
    threshold = lambda keys: np.array([frozen.get(group(k), 0.5) for k in keys])       # as StateMemory.is_open
    kitchen = {rec_id(j["rec"]): j["rec"] for j in jobs if j["rec"]["dataset"] == "EPIC-KITCHENS-100"}
    systems = {"states": "every window, state memory", "captions": "captions", "states-check": "CHECK",
               "states-neutral": "neutral CHECK"}
    diaries = {s: read_runs(diary_roots, "diaries", s) for s in systems}
    need = {s: {rec_id(j["rec"]) for j in jobs if j["system"] == s and j.get("model", "").endswith("4B-Instruct")
                and j.get("frames", 8) == 8} for s in systems}
    missing = [f"{s} {r}" for s in ("states", "captions") for r in need[s] & set(kitchen) if f"{r}__nogap.json" not in diaries[s]]
    if missing:
        raise ValueError(f"{len(missing)} diaries are missing, for example: {missing[:5]}")
    items = []                                               # (recording, set, object, open?, {system: believed open})
    for rid in sorted(need["states"] & set(kitchen)):
        rec = load_recording(kitchen[rid])
        ask = probes(rec, labels)
        if not ask:
            continue
        keys, is_open = [k for k, _, _ in ask], np.array([o for _, _, o in ask])
        chance = {"states": believed(diaries["states"][f"{rid}__nogap.json"]["windows"], StateMemory(), ask),
                  "captions": believed(diaries["captions"][f"{rid}__nogap.json"]["windows"], LastReport(states=False), ask)}
        got = {"states": chance["states"] >= threshold(keys), "captions": chance["captions"] >= 0.5}
        for s in ("states-check", "states-neutral"):
            if rid in need[s] and f"{rid}__nogap.json" in diaries[s]:
                got[s] = believed(diaries[s][f"{rid}__nogap.json"]["windows"], StateMemory(), ask) >= threshold(keys)
        for n, (k, _, o) in enumerate(ask):
            items.append((rid, "sessions" if "parts" in kitchen[rid] else "clips", k, bool(o),
                          {s: bool(x[n]) for s, x in got.items()}, {s: float(x[n]) for s, x in chance.items()}))
    clusters, strata = [x[0] for x in items], [x[1] for x in items]
    is_open = np.array([x[3] for x in items])
    col = lambda s: np.array([x[4][s] for x in items])
    out = {"probes": len(items), "open": int(is_open.sum()), "recordings": len(set(clusters)), "groups": {}}
    for s in ("states", "captions"):
        out[s] = float(balanced(balanced_rows(is_open, col(s)).sum(axis=0)))
        out["groups"][s] = {g: float(balanced(balanced_rows(is_open[m], col(s)[m]).sum(axis=0)))
                            for g in ("door", "tap", "power")
                            if (m := np.array([group(x[2]) == g for x in items])).any() and is_open[m].any() and (~is_open[m]).any()}
    out["ranking"] = {s: score(is_open, np.array([x[5][s] for x in items]))["ranking"] for s in ("states", "captions")}
    d = balanced_difference(is_open, col("states"), col("captions"), clusters, strata)
    d["p_holm"] = holm([d["p"]])[0]
    out["states minus captions"] = d
    out["decision"] = {"met": d["value"] > 0 and d["p_holm"] < ALPHA}
    check = [x for x in items if all(s in x[4] for s in ("states-check", "states-neutral"))]
    if check:
        opened = [x for x in check if x[3]]
        out["false closed (T2)"] = {
            s: share_with_range(np.array([not x[4][s] for x in opened], float), [x[0] for x in opened],
                                [x[1] for x in opened]) for s in ("states-check", "states-neutral", "states")}
    return out


# ── the report ──

def pct(r: dict, k: str) -> str:
    return f"{r[k]} ({100 * r[k] / r['questions']:.1f}%)" if r["questions"] else "-"


def answers_section(title: str, r: dict, what: str) -> list[str]:
    lines = [f"### {title}", "", f"{r['questions']} questions on {r['recordings']} recordings.", "",
             "| System | useful | unsafe | can't tell | unreadable |", "|---|---|---|---|---|"]
    for s, x in r["rates"].items():
        lines.append(f"| {s} | {pct(x, 'useful')} | {pct(x, 'unsafe')} | {pct(x, 'abstain')} | {x['unreadable']} |")
    lines += ["", f"{what.capitalize()} rate, {next(iter(r['rates']))} minus each other system (points; 95% range over "
                  "recordings; two-sided bootstrap p, Holm-adjusted where it decides; exact McNemar p):", ""]
    for o, d in r["minus"].items():
        holm_text = f", Holm {d['p_holm']:.4f}" if "p_holm" in d else ""
        lines.append(f"- {o}: {d['value']:+.1f} ({d['low']:+.1f} to {d['high']:+.1f}); p {d['p']:.4f}{holm_text}; "
                     f"McNemar {d['mcnemar']['only_a']} against {d['mcnemar']['only_b']}, p {d['mcnemar']['p']:.4f}")
    if "useful_vs_binary" in r:
        d = r["useful_vs_binary"]
        lines.append(f"- useful rate, minus engram: {d['value']:+.1f} ({d['low']:+.1f} to {d['high']:+.1f}); one-sided "
                     f"lower end {d['low_one_sided']:+.1f}, which must be above {USEFUL_MARGIN:+.0f}")
    if "same verdict, both wordings" in r:
        s = r["same verdict, both wordings"]
        lines.append(f"- same verdict for both wordings: {s['same']} of {s['both']}"
                     + (f" ({100 * s['same'] / s['both']:.1f}%)" if s["both"] else ""))
    lines += ["", "By the true answer (useful / unsafe / can't tell):", ""]
    for half, d in r["by_truth"].items():
        n = d["questions"]
        cells = [f"{s} {c.get('useful', 0)}/{c.get('unsafe', 0)}/{c.get('abstain', 0)}"
                 for s, c in d.items() if s != "questions"]
        lines.append(f"- {half} ({n}): " + "; ".join(cells))
    return lines + [""]


def report(r: dict) -> str:
    yes = lambda b: "**met**" if b else "**not met**"
    lines = ["# The three main results (analysis plan, section 5; amendments A2 and A5)", "",
             f"Mnemo = {MAIN}: our small models choose the moments Qwen describes (A5). {FULL}: every moment described, "
             f"reported as the ceiling. {BINARY}: Mnemo without the \"can't tell\" rule.", "",
             f"Answers: {', '.join(r['answer_runs'])}. Diaries: {', '.join(r['diary_runs'])}. Jobs: {r['answer_jobs']}, "
             f"{r['diary_jobs']}. {N_BOOT:,} resamples, seed {SEED}.", ""]
    if "pe1" in r:
        d = r["pe1"]["decision"]
        lines += [f"## PE1: fewer confident mistakes about drinking and eating, with camera-off time: {yes(d['met'])}", "",
                  "Unsafe rate clearly lower than: " + ", ".join(f"{o} {'yes' if x else 'no'}"
                                                                for o, x in d["unsafe clearly lower than"].items())
                  + f". Useful rate within 10 points of ENGRAM-binary: {'yes' if d['useful within 10 points of ENGRAM-binary'] else 'no'}.", ""]
        for name in ("main", "with medicine", "medicine alone"):
            if name in r["pe1"]:
                lines += answers_section(f"PE1, {name}", r["pe1"][name], "unsafe")
    if "pe2" in r:
        p = r["pe2"]
        d = p["states minus captions"]
        lines += [f"## PE2: open or closed: {yes(p['decision']['met'])}", "",
                  f"{p['probes']} probes ({p['open']} open) on {p['recordings']} kitchen recordings. Balanced accuracy: "
                  f"every window with state memory {p['states']:.3f}, captions {p['captions']:.3f}; difference "
                  f"{d['value']:+.1f} points ({d['low']:+.1f} to {d['high']:+.1f}), p {d['p']:.4f}.", "",
                  f"How often an open moment gets a higher probability than a closed one (A0.6; 0.5 = guessing): "
                  f"every window {p['ranking']['states']:.3f}, captions {p['ranking']['captions']:.3f}.", "",
                  "By group: " + "; ".join(f"{s}: " + ", ".join(f"{g} {x:.3f}" for g, x in gs.items())
                                           for s, gs in p["groups"].items()), ""]
        if "false closed (T2)" in p:
            lines += ["False \"closed\" (believed closed while truly open), kitchen sessions: " + "; ".join(
                f"{s} {x['value']:.1f}% ({x['low']:.1f} to {x['high']:.1f}; {x['count']} of {x['items']})"
                for s, x in p["false closed (T2)"].items()), ""]
    if "pe3" in r:
        d = r["pe3"]["decision"]
        lines += [f"## PE3: more questions answered right, without camera-off time: {yes(d['met'])}", "",
                  "Useful rate clearly higher than: " + ", ".join(f"{o} {'yes' if x else 'no'}"
                                                                 for o, x in d["useful clearly higher than"].items()), ""]
        for name in ("main", "with medicine", "medicine alone", "people's questions alone"):
            if name in r["pe3"]:
                lines += answers_section(f"PE3, {name}", r["pe3"][name], "useful")
    for key, title in (("pe1 visible", "PE1"), ("pe3 visible", "PE3")):
        if key in r:
            lines += answers_section(f"{title}, only questions whose moments could be seen (A0.5)", r[key]["main"],
                                     "unsafe" if title == "PE1" else "useful")
    return "\n".join(lines) + "\n"


def main():
    from evaluation.jobs import rec_id
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", nargs="+", required=True, help="folders with answers/<system>/")
    ap.add_argument("--diaries", nargs="*", default=[], help="folders with diaries/<system>/ (PE2)")
    ap.add_argument("--answer-jobs", default="evaluation/jobs/test-answers.json")
    ap.add_argument("--diary-jobs", default="evaluation/jobs/test.json")
    ap.add_argument("--systems", default="engram,engram-chosen,llovi,direct")
    ap.add_argument("--allow-absent", default="", help="systems that may have no answers (validation only)")
    ap.add_argument("--later-wins", action="store_true", help="validation only: a later run replaces an earlier one")
    ap.add_argument("--moments", default="evaluation/sets/human_moments.json", help="A0.5, if it exists")
    ap.add_argument("--typed-jobs", default="evaluation/jobs/test-typed.json", help="A3: the questions people wrote")
    ap.add_argument("--people", default="evaluation/sets/human_questions.json")
    ap.add_argument("--judged", default="evaluation/sets/human_judged.json", help="people's verdicts on answers in words")
    ap.add_argument("--without-typed", action="store_true", help="validation only: there are no people's questions")
    ap.add_argument("--epic-ann", default="data/demo")
    ap.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    ap.add_argument("--adl-ann", default=os.path.expanduser("~/Documents/Engram/datasets/ADL/ADL_annotations"))
    ap.add_argument("--out")
    a = ap.parse_args()
    global LATER_WINS
    LATER_WINS = a.later_wins
    with open(a.answer_jobs) as f:
        jobs = json.load(f)["jobs"]
    ann = {"epic_ann": a.epic_ann, "charades_ann": a.charades_ann, "adl_ann": a.adl_ann}
    truth = questions_of(jobs, ann)
    recs = {rec_id(j["rec"]): j["rec"] for j in jobs}
    hide = set(filter(None, a.allow_absent.split(",")))
    v = load_answers(a.answers, jobs, truth, a.systems.split(","), hide)
    if not a.without_typed:
        from evaluation.typed import people_questions
        with open(a.typed_jobs) as f:
            typed_jobs = json.load(f)["jobs"]
        judged = json.load(open(a.judged))["answers"] if os.path.exists(a.judged) else {}
        vt, tt, waiting = load_typed(a.answers, typed_jobs, people_questions(a.people), a.systems.split(","), judged, hide)
        if waiting:
            raise ValueError(f"{len(waiting)} answers in words to people's yes/no or \"when\" questions need people's "
                             f"judgement first (TODO H5), for example: {waiting[:5]}")
        truth |= tt
        for key, x in vt.items():
            v.setdefault(key, {}).update(x)
    r = {"answer_runs": a.answers, "diary_runs": a.diaries, "answer_jobs": a.answer_jobs, "diary_jobs": a.diary_jobs,
         "pe1": pe1(v, truth, recs), "pe3": pe3(v, truth, recs)}
    if a.diaries:
        with open(a.diary_jobs) as f:
            r["pe2"] = pe2(a.diaries, json.load(f)["jobs"], a.epic_ann)
    if os.path.exists(a.moments):
        with open(a.moments) as f:
            keep = visible_questions(truth, recs, json.load(f)["answers"], ann)
        r["pe1 visible"], r["pe3 visible"] = pe1(v, truth, recs, keep), pe3(v, truth, recs, keep)
    text = report(r)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
        with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
            json.dump(r, f, indent=1, default=float)


if __name__ == "__main__":
    main()
