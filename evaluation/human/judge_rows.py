# evaluation/human/judge_rows.py
# TODO H3 (SE5): 300 diary lines judged blind by two people (docs/evaluation_plan.md, section 7).
#
#   python -m evaluation.human.judge_rows sheet --diaries RUN [RUN ...] --jobs evaluation/jobs/test.json \
#       --chosen-jobs evaluation/jobs/test-answers.json --roots ROOTS.json --out FOLDER --key KEY.json
#   python -m evaluation.human.judge_rows merge rows_a.json rows_b.json --key KEY.json [--tiebreak rows_c.json]
#
# "sheet" samples 100 diary lines each from engram-chosen, states (Every window) and captions across T1 (EPIC clips)
# and T3 (ADL homes), fixed seed 0. It cuts the 4-second video for each line into FOLDER/clips/ (never into git) and
# writes FOLDER/rows.html with the system's name hidden in random order. KEY.json links hidden ids back to the system:
# keep it away from the judges. Each judge saves rows_<name>.json.
# "merge" checks both files, prints Cohen's kappa (kit.kappa) and per-system counts, and saves
# evaluation/sets/human_rows.json. If --tiebreak is given, the third judge settles every disagreement.
# No verdict is ever invented.

import argparse
import collections
import hashlib
import json
import os
import random
import shutil
import subprocess

from evaluation.human.kit import HERE, kappa
from evaluation.sets import SETS_DIR

SYSTEMS = ("engram-chosen", "states", "captions")
LABELS = ("correct", "unannotated", "near_miss", "invented")
DEFAULT_PER_SYSTEM = 100
DEFAULT_TARGET = os.path.join(SETS_DIR, "human_rows.json")


def clock(t: float) -> str:
    t = int(t) + 9 * 3600                                     # recordings start at 09:00:00
    return f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}"


def format_row(r: dict) -> str:
    """One diary row as a plain readable line, e.g. 'opens fridge (kitchen)'."""
    parts = [str(r.get("verb") or "").strip(), str(r.get("object") or "").strip()]
    text = " ".join(p for p in parts if p)
    where = r.get("where")
    if where and str(where).strip() not in ("", "-", "->", "unknown"):
        text += f" ({str(where).strip()})"
    elif r.get("place") and str(r["place"]).strip() not in ("", "-", "unknown"):
        text += f" [{str(r['place']).strip()}]"
    return text or str(r.get("raw") or "").strip()


def is_t1_or_t3(entry: dict) -> bool:
    """True for T1 (EPIC one-minute clips) and T3 (ADL home recordings)."""
    if entry.get("dataset") == "ADL":
        return True
    return entry.get("dataset") == "EPIC-KITCHENS-100" and "parts" not in entry


def video_slice(rec, t: float, t_end: float, roots: dict) -> tuple[str, float, float]:
    """Locate (source video path, start_s in file, duration_s) for session interval [t, t_end]."""
    mid = (t + t_end) / 2.0
    part = next((p for p in rec.parts if p.at <= mid < p.at + p.length), rec.parts[-1])
    if rec.dataset == "ADL":
        path = os.path.join(roots["adl"], part.video if part.video.endswith(".MP4") else f"{part.person}.MP4")
    elif rec.dataset == "Charades-Ego":
        path = os.path.join(roots["charades"], f"{part.video}.mp4")
    else:
        path = os.path.join(roots["epic"], f"{part.video}.MP4")
    start = max(0.0, part.file_from + (t - part.at))
    dur = max(0.5, min(t_end - t, part.file_to - start))
    return path, start, dur


def cut_clip(src: str, start: float, dur: float, dst: str) -> None:
    """Cut a short browser-playable mp4 clip with ffmpeg."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", src,
         "-t", f"{dur:.2f}", "-an", "-vf", "scale=640:-2",
         "-c:v", "libx264", "-preset", "fast", "-crf", "26", "-movflags", "+faststart", dst],
        check=True,
    )


def collect_candidates(diary_roots: list[str], jobs: list[dict], chosen: dict[str, set[int]],
                       include_all_sets: bool = False) -> dict[str, list[dict]]:
    """Gather candidate diary lines per system: {system: [{rec_entry, rec_id, t, t_end, line, set}]}."""
    from evaluation.final_analysis import read_runs
    from evaluation.jobs import rec_id
    out = {s: [] for s in SYSTEMS}
    states_runs = read_runs(diary_roots, "diaries", "states")
    captions_runs = read_runs(diary_roots, "diaries", "captions")
    seen_rec = set()
    for j in jobs:
        entry = j["rec"]
        if not include_all_sets and not is_t1_or_t3(entry):
            continue
        rid = rec_id(entry)
        is_main_4b = j.get("model", "").endswith("4B-Instruct") and j.get("frames", 8) == 8
        if j["system"] == "states" and is_main_4b and ("states", rid) not in seen_rec:
            seen_rec.add(("states", rid))
            d = states_runs.get(f"{rid}__nogap.json")
            if d:
                keep_t = {round(w["t"], 3) for w in d.get("windows", []) if w.get("called") and w.get("k") in chosen.get(rid, set())}
                set_tag = "T3" if entry["dataset"] == "ADL" else "T1" if entry["dataset"] == "EPIC-KITCHENS-100" else entry["dataset"]
                for r in d.get("rows", []):
                    line = format_row(r)
                    if not line:
                        continue
                    item = {"rec_entry": entry, "rec_id": rid, "set": set_tag,
                            "t": float(r["t"]), "t_end": float(r["t_end"]), "line": line}
                    out["states"].append(item)
                    if rid in chosen and round(float(r["t"]), 3) in keep_t:
                        out["engram-chosen"].append(item)
        elif j["system"] == "captions" and is_main_4b and ("captions", rid) not in seen_rec:
            seen_rec.add(("captions", rid))
            d = captions_runs.get(f"{rid}__nogap.json")
            if d:
                set_tag = "T3" if entry["dataset"] == "ADL" else "T1" if entry["dataset"] == "EPIC-KITCHENS-100" else entry["dataset"]
                for r in d.get("rows", []):
                    line = format_row(r)
                    if not line:
                        continue
                    out["captions"].append({"rec_entry": entry, "rec_id": rid, "set": set_tag,
                                            "t": float(r["t"]), "t_end": float(r["t_end"]), "line": line})
    return out


def sample_and_hide(candidates: dict[str, list[dict]], per_system: int = DEFAULT_PER_SYSTEM,
                    seed: int = 0) -> tuple[list[dict], dict[str, dict]]:
    """Sample `per_system` rows per system (fixed seed), hide system names, shuffle."""
    rng = random.Random(seed)
    picked = []
    for sys_name in SYSTEMS:
        pool = list(candidates.get(sys_name, []))
        if len(pool) < per_system:
            raise ValueError(f"{sys_name}: only {len(pool)} candidate rows, need {per_system}")
        for it in rng.sample(pool, per_system):
            picked.append((sys_name, it))
    key, shown = {}, []
    for idx, (sys_name, it) in enumerate(picked):
        raw_id = f"{sys_name}|{it['rec_id']}|{it['t']:.2f}|{idx}"
        h = hashlib.sha1(raw_id.encode()).hexdigest()[:12]
        key[h] = {"system": sys_name, "recording": it["rec_id"], "set": it["set"],
                  "t": it["t"], "t_end": it["t_end"], "line": it["line"]}
        shown.append({"id": h, "clip": f"clips/{h}.mp4", "time": f"{clock(it['t'])}–{clock(it['t_end'])}",
                      "line": it["line"], "_rec_entry": it["rec_entry"], "_t": it["t"], "_t_end": it["t_end"]})
    rng.shuffle(shown)
    return shown, key


def build_sheet(diary_roots: list[str], jobs_file: str, chosen_jobs: str | None, out: str, key_file: str,
                roots: dict | None = None, per_system: int = DEFAULT_PER_SYSTEM, seed: int = 0,
                skip_clips: bool = False, include_all_sets: bool = False) -> int:
    """Create the blind judging folder and private KEY.json. Returns the number of cards."""
    from evaluation.jobs import rec_id
    from evaluation.recording import load_recording
    with open(jobs_file) as f:
        jobs = json.load(f)["jobs"]
    chosen = {}
    if chosen_jobs and os.path.exists(chosen_jobs):
        with open(chosen_jobs) as f:
            chosen = {rec_id(j["rec"]): set(j["chosen"]) for j in json.load(f)["jobs"] if not j.get("gaps") and "chosen" in j}
    cands = collect_candidates(diary_roots, jobs, chosen, include_all_sets=include_all_sets)
    shown, key = sample_and_hide(cands, per_system=per_system, seed=seed)
    os.makedirs(out, exist_ok=True)
    public = []
    for card in shown:
        if not skip_clips:
            if not roots:
                raise ValueError("--roots is required unless --skip-clips is set")
            rec = load_recording(card["_rec_entry"])
            src, start, dur = video_slice(rec, card["_t"], card["_t_end"], roots)
            cut_clip(src, start, dur, os.path.join(out, card["clip"]))
        public.append({k: card[k] for k in ("id", "clip", "time", "line")})
    with open(os.path.join(out, "items.js"), "w") as f:
        f.write(f"const ITEMS = {json.dumps(public)};\n")
    for name in ("common.js", "style.css"):
        shutil.copy(os.path.join(HERE, name), os.path.join(out, name))
    shutil.copy(os.path.join(HERE, "rows.html"), os.path.join(out, "rows.html"))
    os.makedirs(os.path.dirname(os.path.abspath(key_file)), exist_ok=True)
    with open(key_file, "w") as f:
        json.dump(key, f, indent=1)
    return len(public)


def merge(files: list[dict], key: dict[str, dict], tiebreak: dict | None = None) -> tuple[dict, list[str], list[str]]:
    """Merge two blind row-judging files (and optional third-judge tiebreak). Nothing is written here."""
    problems, summary = [], []
    if len(files) != 2:
        return {}, [f"{len(files)} files: two people must judge every row"], []
    for d in files:
        who = str(d.get("name") or "?")
        a = d.get("answers") if d.get("task") == "rows" else None
        if not isinstance(a, dict):
            problems.append(f"{who}: not a file saved by rows.html")
            continue
        missing, extra = sorted(set(key) - set(a)), sorted(set(a) - set(key))
        problems += [f"{who}: {len(missing)} of {len(key)} rows not judged"] if missing else []
        problems += [f"{who}: {len(extra)} unknown rows"] if extra else []
        bad = [i for i, v in a.items() if i in key and v not in LABELS]
        problems += [f"{who}: {len(bad)} judgements are not allowed words"] if bad else []
    if problems:
        return {}, problems, summary
    x, y = (d["answers"] for d in files)
    ids = sorted(key)
    same = sum(x[i] == y[i] for i in ids)
    k = kappa(x, y, LABELS)
    disagreed = [i for i in ids if x[i] != y[i]]
    summary.append(f"{len(ids)} rows: {same} judged the same ({100 * same / len(ids):.1f}%), Cohen's kappa {k:.2f}")
    summary.append(f"{len(disagreed)} disagreements")
    tb = None
    if tiebreak is not None:
        tb_who = str(tiebreak.get("name") or "?")
        tb = tiebreak.get("answers") if tiebreak.get("task") == "rows" else None
        if not isinstance(tb, dict):
            return {}, [f"{tb_who}: tiebreak is not a file saved by rows.html"], summary
        miss_tb = [i for i in disagreed if i not in tb]
        bad_tb = [i for i in disagreed if i in tb and tb[i] not in LABELS]
        if miss_tb:
            problems.append(f"{tb_who}: {len(miss_tb)} disagreements missing from tiebreak")
        if bad_tb:
            problems.append(f"{tb_who}: {len(bad_tb)} tiebreak judgements are not allowed words")
        if problems:
            return {}, problems, summary
    merged = {}
    counts = {s: collections.Counter() for s in SYSTEMS}
    for i in ids:
        if x[i] == y[i]:
            v = x[i]
        elif tb is not None:
            v = tb[i]
        else:
            v = "disputed"
        merged[i] = v
        counts[key[i]["system"]][v] += 1
    for s in SYSTEMS:
        if sum(counts[s].values()):
            summary.append(f"  {s}: " + ", ".join(f"{lbl} {counts[s][lbl]}" for lbl in LABELS + ("disputed",) if counts[s][lbl]))
    out = {
        "people": [d.get("name") for d in files],
        "tiebreak": tiebreak.get("name") if tiebreak else None,
        "kappa": round(k, 3),
        "agreement": round(same / len(ids), 4),
        "disagreements": disagreed,
        "counts": {s: dict(counts[s]) for s in SYSTEMS},
        "labels": merged,
    }
    return out, problems, summary


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--diaries", nargs="+", required=True)
    s.add_argument("--jobs", default="evaluation/jobs/test.json")
    s.add_argument("--chosen-jobs", default="evaluation/jobs/test-answers.json")
    s.add_argument("--roots", help="JSON with epic/charades/adl video dirs")
    s.add_argument("--out", required=True)
    s.add_argument("--key", required=True, help="keep this file away from the judges")
    s.add_argument("--per-system", type=int, default=DEFAULT_PER_SYSTEM)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--skip-clips", action="store_true")
    s.add_argument("--all-sets", action="store_true", help="dry-run option: include non-T1/T3 sets")
    m = sub.add_parser("merge")
    m.add_argument("files", nargs=2)
    m.add_argument("--key", required=True)
    m.add_argument("--tiebreak")
    m.add_argument("--target", default=DEFAULT_TARGET)
    a = ap.parse_args()
    if a.what == "sheet":
        roots = json.load(open(os.path.expanduser(a.roots))) if a.roots else None
        n = build_sheet(a.diaries, a.jobs, a.chosen_jobs, os.path.expanduser(a.out), os.path.expanduser(a.key),
                        roots=roots, per_system=a.per_system, seed=a.seed,
                        skip_clips=a.skip_clips, include_all_sets=a.all_sets)
        print(f"{n} diary lines to judge → {a.out} (send the folder; keep {a.key} yourself)")
        return
    files = [json.load(open(p)) for p in a.files]
    key = json.load(open(os.path.expanduser(a.key)))
    tb = json.load(open(a.tiebreak)) if a.tiebreak else None
    out, problems, summary = merge(files, key, tiebreak=tb)
    print("\n".join(summary + problems) or "nothing to merge")
    if problems:
        raise SystemExit("nothing was saved: fix the files first")
    os.makedirs(os.path.dirname(os.path.abspath(a.target)), exist_ok=True)
    with open(a.target, "w") as f:
        json.dump(out, f, indent=1)
    print("→", a.target)


if __name__ == "__main__":
    main()
