# tools/fetch_epic_sets.py
# Fetch every EPIC-KITCHENS-100 piece of the evaluation (evaluation/sets/*.json), shrunk on the fly to 640 px and
# 10 fps (tools.fetch_epic_windows.fetch: HTTP range requests, so only the needed part is read).
#
#   python -m tools.fetch_epic_sets --data <folder with EPIC_100_video_info.csv + epic_55_splits.csv> --out <folder>
#
# Output:
#   <out>/clips/<video>_w<start>.mp4      test + validation clips (60 s)
#   <out>/sessions/<video>_e<end>.mp4     session parts (from 0 s to <end> s of the video)
#   <out>/train/<video>_w<start>.mp4      HOI-TCN v2 training pieces (60 s)
# Finished files are skipped, so the command can be re-run to resume.

import argparse
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from evaluation.sets import SETS_DIR
from tools.fetch_epic_windows import fetch, video_url



def part_name(part: dict) -> str:
    """Session part file name; parts always start at 0 s."""
    assert part["from_s"] == 0.0, part
    return f"{part['video']}_e{part['to_s']:.2f}"


def jobs(sets_dir: str = SETS_DIR) -> list[tuple[str, str, float, float]]:
    """[(sub-folder, name, start, length)] for every EPIC piece in the frozen sets, without duplicates."""
    def load(name):
        with open(os.path.join(sets_dir, f"{name}.json")) as f:
            return json.load(f)
    out = {}
    for c in load("epic_test_clips") + load("epic_val_clips"):
        out[("clips", c["name"])] = (c["video"], c["start"], c["length"])
    for s in load("epic_sessions"):
        for p in s["parts"]:
            out[("sessions", part_name(p))] = (p["video"], p["from_s"], p["to_s"] - p["from_s"])
    for c in load("epic_train_pieces"):
        out[("train", c["name"])] = (c["video"], c["start"], c["length"])
    return [(sub, name, video, start, length) for (sub, name), (video, start, length) in sorted(out.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with epic_55_splits.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4, help="pieces at a time (the server drops connections when "
                                                          "too many are open)")
    ap.add_argument("--passes", type=int, default=3, help="passes over the pieces that failed")
    ap.add_argument("--only", choices=["clips", "sessions", "train"], default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N pieces of each kind (for a test)")
    a = ap.parse_args()
    with open(os.path.join(a.data, "epic_55_splits.csv")) as f:
        split55 = {r["video_id"]: r["split"] for r in csv.DictReader(f)}
    for sub in ("clips", "sessions", "train"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    t_start = time.time()
    failed = []
    wanted = [j for j in jobs() if a.only is None or j[0] == a.only]
    if a.limit:
        wanted = [j for sub in ("clips", "sessions", "train") for j in [x for x in wanted if x[0] == sub][:a.limit]]
    for p in range(1, a.passes + 1):
        todo = [j for j in wanted if not os.path.exists(os.path.join(a.out, j[0], j[1] + ".mp4"))]
        if not todo:
            break
        if p > 1:
            print(f"pass {p}: retrying {len(todo)} pieces after a 2-minute pause", flush=True)
            time.sleep(120)
        print(f"pass {p}: {len(todo)} pieces to fetch ({sum(j[4] for j in todo) / 60:.0f} min of video), "
              f"{a.workers} at a time", flush=True)
        done, failed = 0, []
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(fetch, video_url(video, split55), start, length,
                              os.path.join(a.out, sub, name + ".mp4"), 3600): (sub, name)
                    for sub, name, video, start, length in todo}
            for fut in as_completed(futs):
                if fut.result():
                    done += 1
                else:
                    failed.append("/".join(futs[fut]))
                if (done + len(failed)) % 25 == 0:
                    print(f"  {done + len(failed)}/{len(todo)} | {(time.time() - t_start) / 60:.0f} min | "
                          f"failed {len(failed)}", flush=True)
        print(f"pass {p}: {done} fetched, {len(failed)} failed", flush=True)
    with open(os.path.join(a.out, "missing.txt"), "w") as f:
        f.write("\n".join(sorted(failed)) + ("\n" if failed else ""))
    total = {sub: len([j for j in wanted if j[0] == sub]) for sub in ("clips", "sessions", "train")}
    have = {sub: len([f for f in os.listdir(os.path.join(a.out, sub)) if f.endswith(".mp4") and ".part" not in f])
            for sub in total}
    print(f"have {have} of {total}; still missing: {len(failed)} (listed in missing.txt)", flush=True)


if __name__ == "__main__":
    main()
