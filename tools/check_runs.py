# tools/check_runs.py
# Is a GPU run complete? Lists which jobs of a job file have no output yet in the downloaded run folders, and stops if
# two copies of one output differ. It never shows or scores what a diary or an answer says: it only checks that the
# files exist, can be read, and that copies are identical. So it is safe to use on the final test before the analysis.
#
#   python -m tools.check_runs diaries --jobs evaluation/jobs/test.json --runs RUN [RUN ...]
#   python -m tools.check_runs answers --jobs evaluation/jobs/test-answers.json --runs RUN [RUN ...]
#
# RUN: an unpacked notebook output that holds diaries/<system>/… or answers/<system>/… (several accounts: give them all).
# Exit code 0 when every job has exactly one good output, 1 otherwise.

import argparse
import hashlib
import json
import os
import sys

from evaluation.jobs import rec_id


def wanted(kind: str, spec: dict) -> list[str]:
    """Relative paths of every output the job file asks for."""
    out = []
    for j in spec["jobs"]:
        name = f"{rec_id(j['rec'])}__{'gaps' if j['gaps'] else 'nogap'}.json"
        systems = [j["system"]] if kind == "diaries" else spec.get("systems", [])
        out += [os.path.join(kind, s, name) for s in systems]
    return sorted(set(out))


def check(kind: str, spec: dict, runs: list[str]) -> tuple[list[str], list[str], list[str]]:
    """→ (missing, broken or differing, found) relative paths."""
    missing, bad, found = [], [], []
    for rel in wanted(kind, spec):
        copies = [os.path.join(r, rel) for r in runs if os.path.exists(os.path.join(r, rel))]
        if not copies:
            missing.append(rel)
            continue
        digests = set()
        for c in copies:
            try:
                with open(c, "rb") as f:
                    raw = f.read()
                d = json.loads(raw)
                if "job" not in d or (kind == "answers" and "answers" not in d) or (kind == "diaries" and "windows" not in d):
                    raise ValueError("not an output of the runner")
            except (ValueError, OSError) as e:
                bad.append(f"{c}: cannot be read ({type(e).__name__})")
                continue
            digests.add(hashlib.sha256(json.dumps(d.get("answers", d.get("windows")), sort_keys=True).encode()).hexdigest())
        if len(digests) > 1:
            bad.append(f"{rel}: {len(copies)} copies that differ")
        elif digests:
            found.append(rel)
    return missing, bad, found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["diaries", "answers"])
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    with open(a.jobs) as f:
        spec = json.load(f)
    missing, bad, found = check(a.kind, spec, a.runs)
    total = len(missing) + len(bad) + len(found)
    print(f"{len(found)} of {len(wanted(a.kind, spec))} outputs are there and readable")
    for x in bad[:20]:
        print("  PROBLEM", x)
    for x in missing[:20]:
        print("  MISSING", x)
    if len(missing) > 20:
        print(f"  … and {len(missing) - 20} more missing")
    print("COMPLETE" if not missing and not bad and total else "NOT COMPLETE: run the notebook once more with its own "
          "output attached; finished outputs are kept")
    sys.exit(0 if not missing and not bad else 1)


if __name__ == "__main__":
    main()
