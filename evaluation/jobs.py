# evaluation/jobs.py
# Job files for evaluation/run_diaries.py, written on the laptop from the frozen sets (and, for gated systems, the
# window decisions of evaluation/selectors.py).
#
#   python -m evaluation.jobs g0 --out evaluation/jobs/g0.json      validation, gate G0: every window, lines-v3 vs lines-v6
#
# A job: {"rec": set entry, "gaps": bool, "system": name, "style": prompt style, "call": {k: bool} | null,
#         "model": VLM id, "frames": frames per window, "version": prompt version}

import argparse
import json
import os

import config as C
from evaluation.sets import SETS_DIR

MODEL_4B = "Qwen/Qwen3-VL-4B-Instruct"
MODEL_2B = "Qwen/Qwen3-VL-2B-Instruct"


def load_set(name: str) -> list[dict]:
    with open(os.path.join(SETS_DIR, f"{name}.json")) as f:
        return json.load(f)


def validation_recordings() -> list[dict]:
    return (load_set("epic_val_clips") + [s for s in load_set("epic_sessions") if s["role"] == "val"]
            + [s for s in load_set("charades_sessions") if s["role"] == "val"])


def job(rec: dict, system: str, style: str, version: str, call=None, gaps=False, model=MODEL_4B,
        frames=C.VLM_FRAMES) -> dict:
    return {"rec": rec, "gaps": gaps, "system": system, "style": style, "call": call, "model": model,
            "frames": frames, "version": version}


def g0_jobs() -> list[dict]:
    """Gate G0 (the prompt): every window, state memory with CHECK, lines-v3 and lines-v6, on the validation EPIC
    clips and the validation Charades-Ego sessions (analysis plan, section 8)."""
    recs = load_set("epic_val_clips") + [s for s in load_set("charades_sessions") if s["role"] == "val"]
    return [job(r, f"every-window-{v}", "states", v) for r in recs for v in ("lines-v3", "lines-v6")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["g0"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = {"g0": g0_jobs}[a.stage]()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"stage": a.stage, "jobs": jobs}, f)
    recs = {j["rec"].get("id") or j["rec"].get("name") for j in jobs}
    print(f"{a.stage}: {len(jobs)} jobs on {len(recs)} recordings → {a.out}")


if __name__ == "__main__":
    main()
