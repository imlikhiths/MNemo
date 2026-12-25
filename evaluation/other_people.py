# evaluation/other_people.py
# SE9: share of diary rows that describe another person (fixed word list), docs/evaluation_plan.md section 5.
#
#   python -m evaluation.other_people --diaries RUN [RUN ...] --jobs evaluation/jobs/val.json \
#       --chosen-jobs evaluation/jobs/val-rehearsal.json --out evaluation/gate_results/other_people_val.md
#
# Checks each diary row's text (verb, object, where, place, raw) against a fixed, whole-word list of terms referring
# to another person (never first-person "I"/"me"/"my"). Reported per dataset group and system, including engram-chosen.

import argparse
import json
import os
import re
from collections import defaultdict

# Fixed word list for other-person mentions (case-insensitive whole-word match).
OTHER_PERSON_WORDS = (
    "person", "people", "someone", "somebody", "anyone", "anybody",
    "man", "men", "woman", "women", "boy", "boys", "girl", "girls",
    "child", "children", "kid", "kids", "baby", "toddler",
    "partner", "spouse", "husband", "wife", "friend", "friends",
    "guest", "guests", "visitor", "visitors", "roommate", "housemate",
    "family", "mother", "father", "mom", "dad", "sister", "brother",
    "daughter", "son", "caregiver", "nurse", "doctor", "worker",
    "he", "she", "him", "her", "his", "hers", "they", "them", "their",
    "bystander", "stranger", "caller", "other", "another",
)

# Phrases that mention "other"/"another" about objects rather than people are noisy; restrict matching to clear
# person terms while keeping the list fixed and transparent.
PERSON_TERMS = tuple(w for w in OTHER_PERSON_WORDS if w not in ("other", "another"))
_PATTERN = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in PERSON_TERMS) + r")\b", re.IGNORECASE)
_OTHER_PERSON_PHRASE = re.compile(r"\b(?:other|another)\s+(?:person|people|man|woman|child|kid|individual)\b", re.IGNORECASE)


def row_text(row: dict) -> str:
    """Text checked for another-person mentions: structured fields only (verb, object, where, place)."""
    parts = [row.get("verb"), row.get("object"), row.get("where"), row.get("place")]
    return " ".join(str(p).strip() for p in parts if p and str(p).strip() not in ("-", "->", "unknown"))


def mentions_other_person(row: dict) -> bool:
    """True if a diary row mentions another person according to the fixed word list."""
    text = row_text(row)
    return bool(_PATTERN.search(text) or _OTHER_PERSON_PHRASE.search(text))


def group(entry: dict) -> str:
    if entry["dataset"] == "EPIC-KITCHENS-100":
        return "kitchen sessions" if "parts" in entry else "kitchen clips"
    return {"Charades-Ego": "homes (Charades-Ego)", "ADL": "homes, chest camera (ADL)"}[entry["dataset"]]


def measure(diary_roots: list[str], jobs: list[dict], chosen: dict[str, set[int]]) -> dict:
    """{(group, system): {"rows", "other", "recordings", "examples"}}."""
    from evaluation.final_analysis import read_runs
    from evaluation.jobs import rec_id
    out = defaultdict(lambda: {"rows": 0, "other": 0, "recordings": 0, "examples": []})
    systems = sorted({j["system"] for j in jobs})
    runs = {s: read_runs(diary_roots, "diaries", s) for s in systems}
    for j in jobs:
        rid = rec_id(j["rec"])
        d = runs[j["system"]].get(f"{rid}__nogap.json")
        if d is None:
            continue
        variants = [(j["system"], d.get("rows", []))]
        if j["system"] == "states" and j.get("model", "").endswith("4B-Instruct") and j.get("frames", 8) == 8 and rid in chosen:
            keep_t = {round(w["t"], 3) for w in d.get("windows", []) if w.get("called") and w.get("k") in chosen[rid]}
            variants.append(("engram-chosen", [r for r in d.get("rows", []) if round(float(r["t"]), 3) in keep_t]))
        for name, rows in variants:
            rec_out = out[(group(j["rec"]), name)]
            rec_out["recordings"] += 1
            for r in rows:
                rec_out["rows"] += 1
                if mentions_other_person(r):
                    rec_out["other"] += 1
                    txt = row_text(r)
                    if len(rec_out["examples"]) < 3 and txt not in rec_out["examples"]:
                        rec_out["examples"].append(txt)
    return dict(out)


def report(m: dict) -> str:
    lines = [
        "# Other people in the diary (SE9)",
        "",
        "Share of diary rows whose structured fields (`verb`, `object`, `where`, `place`) match the fixed "
        "other-person word list in `evaluation/other_people.py`.",
        "",
        "| Recordings | System | recordings | rows | other-person rows | share | examples |",
        "|---|---|---|---|---|---|---|",
    ]
    for (g, s), r in sorted(m.items()):
        share = f"{100 * r['other'] / r['rows']:.2f}%" if r["rows"] else "-"
        ex = "; ".join(r["examples"]) if r["examples"] else "-"
        lines.append(f"| {g} | {s} | {r['recordings']} | {r['rows']} | {r['other']} | {share} | {ex} |")
    return "\n".join(lines) + "\n"


def main():
    from evaluation.jobs import rec_id
    ap = argparse.ArgumentParser()
    ap.add_argument("--diaries", nargs="+", required=True)
    ap.add_argument("--jobs", default="evaluation/jobs/test.json")
    ap.add_argument("--chosen-jobs", default="evaluation/jobs/test-answers.json")
    ap.add_argument("--out")
    a = ap.parse_args()
    with open(a.jobs) as f:
        jobs = json.load(f)["jobs"]
    chosen = {}
    if a.chosen_jobs and os.path.exists(a.chosen_jobs):
        with open(a.chosen_jobs) as f:
            chosen = {rec_id(j["rec"]): set(j["chosen"]) for j in json.load(f)["jobs"] if not j.get("gaps") and "chosen" in j}
    text = report(measure(a.diaries, jobs, chosen))
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
