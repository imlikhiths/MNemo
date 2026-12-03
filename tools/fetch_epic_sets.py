# tools/fetch_epic_sets.py
# Fetch the EPIC-KITCHENS-100 pieces of the evaluation (evaluation/sets/*.json), shrunk on the fly to 640 px and
# 10 fps (tools.fetch_epic_windows.fetch: HTTP range requests, so only the needed part is read).
#
# EPIC only offers full-HD originals, about 1.5 MB per second of video, from a server that is slow and drops
# connections. So the work is cut up:
#   --part val | test | train     what is needed first (val: 2.0 h of video; test: 5.6 h; train: 8.7 h)
#   --accounts N --account i      pieces shared over several Kaggle accounts running at the same time
#                                 (balanced by length; a piece always stays on one account)
#   1-minute chunks               a session part of up to 30 min is fetched as 1-minute chunks and joined
#                                 afterwards, so a dropped connection costs one minute, not the whole part
#   --deadline-min                no new chunk starts after this; what is done is kept (Kaggle stops at 12 h)
#
#   python -m tools.fetch_epic_sets --data <folder with epic_55_splits.csv> --out <folder>/epic --part val
#
# Output (finished files are skipped, so a run can continue an earlier one):
#   <out>/clips/<video>_w<start>.mp4      test + validation clips (60 s)
#   <out>/sessions/<video>_e<end>.mp4     session parts (from 0 s to <end> s of the video)
#   <out>/train/<video>_w<start>.mp4      HOI-TCN v2 training pieces (60 s)
#   <out>/chunks/...                      chunks of session parts not joined yet
#   <out>/missing.txt                     pieces of this share that are not complete

import argparse
import csv
import json
import math
import os
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from evaluation.sets import SETS_DIR
from tools.fetch_epic_windows import duration, fetch, video_url

CHUNK_S = 60.0
MIN_LAST_CHUNK_S = 5.0          # a shorter remainder is added to the chunk before it


def part_name(part: dict) -> str:
    """Session part file name; parts always start at 0 s."""
    assert part["from_s"] == 0.0, part
    return f"{part['video']}_e{part['to_s']:.2f}"


def pieces(sets_dir: str = SETS_DIR) -> list[dict]:
    """Every EPIC piece of the frozen sets, once: {sub, name, video, start, length, part}."""
    def load(name):
        with open(os.path.join(sets_dir, f"{name}.json")) as f:
            return json.load(f)
    out = {}
    for c in load("epic_test_clips") + load("epic_val_clips"):
        out[("clips", c["name"])] = (c["video"], c["start"], c["length"], c["role"])
    for s in load("epic_sessions"):
        for p in s["parts"]:
            out[("sessions", part_name(p))] = (p["video"], p["from_s"], p["to_s"] - p["from_s"], s["role"])
    for c in load("epic_train_pieces"):
        out[("train", c["name"])] = (c["video"], c["start"], c["length"], "train")
    return [{"sub": sub, "name": name, "video": v, "start": s, "length": n, "part": role}
            for (sub, name), (v, s, n, role) in sorted(out.items())]


def jobs(sets_dir: str = SETS_DIR) -> list[tuple]:
    """[(sub-folder, name, video, start, length)] for every piece (kept for older callers)."""
    return [(p["sub"], p["name"], p["video"], p["start"], p["length"]) for p in pieces(sets_dir)]


def link_pieces(src: str, dest: str) -> int:
    """Find the pieces anywhere under src (Kaggle mounts a notebook's output as folders, as an unpacked zip, or as a
    zip) and link them into dest/clips, dest/sessions, dest/train. Returns how many pieces dest now has."""
    import zipfile
    want = {p["name"] + ".mp4": p["sub"] for p in pieces()}
    for sub in ("clips", "sessions", "train"):
        os.makedirs(os.path.join(dest, sub), exist_ok=True)
    zips = []
    for root, _, files in os.walk(src, followlinks=True):
        for f in files:
            if f in want and not os.path.exists(os.path.join(dest, want[f], f)):
                os.symlink(os.path.join(root, f), os.path.join(dest, want[f], f))
            elif f.startswith("epic_") and f.endswith(".zip"):
                zips.append(os.path.join(root, f))
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                f = os.path.basename(n)
                if f in want and not os.path.exists(os.path.join(dest, want[f], f)):
                    with zf.open(n) as a, open(os.path.join(dest, want[f], f), "wb") as b:
                        while chunk := a.read(1 << 20):
                            b.write(chunk)
    return sum(os.path.exists(os.path.join(dest, sub, f)) for f, sub in want.items())


def chunks_of(p: dict) -> list[dict]:
    """1-minute chunks of a piece. A piece of one chunk is written straight to its final file."""
    n = max(1, math.ceil(p["length"] / CHUNK_S - 1e-9))
    if n > 1 and p["length"] - (n - 1) * CHUNK_S < MIN_LAST_CHUNK_S:
        n -= 1
    out = []
    for i in range(n):
        s = i * CHUNK_S
        length = (p["length"] - s) if i == n - 1 else CHUNK_S
        rel = f"{p['sub']}/{p['name']}.mp4" if n == 1 else f"chunks/{p['sub']}/{p['name']}__c{i:03d}.mp4"
        out.append({"i": i, "n": n, "start": p["start"] + s, "length": length, "rel": rel})
    return out


def share(ps: list[dict], accounts: int, account: int) -> list[dict]:
    """Pieces for one account: longest first to the least-loaded account (deterministic)."""
    load, mine = [0.0] * accounts, []
    for p in sorted(ps, key=lambda p: (-p["length"], p["sub"], p["name"])):
        a = min(range(accounts), key=lambda k: (load[k], k))
        load[a] += p["length"]
        if a == account:
            mine.append(p)
    return sorted(mine, key=lambda p: (p["sub"], p["name"]))


def final_path(out: str, p: dict) -> str:
    return os.path.join(out, p["sub"], p["name"] + ".mp4")


def join(out: str, p: dict) -> bool:
    """Join the chunks of a piece when they are all there; checks the joined length. True when the piece is done."""
    if os.path.exists(final_path(out, p)):
        return True
    cs = chunks_of(p)
    if len(cs) == 1 or not all(os.path.exists(os.path.join(out, c["rel"])) for c in cs):
        return False
    lst = final_path(out, p) + ".list.txt"
    with open(lst, "w") as f:
        for c in cs:
            f.write(f"file '{os.path.abspath(os.path.join(out, c['rel']))}'\n")
    tmp = final_path(out, p) + ".part.mp4"
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", tmp],
                       capture_output=True, text=True)
    os.remove(lst)
    if r.returncode != 0 or abs(duration(tmp) - p["length"]) > 1.5:
        print(f"    joining {p['name']} failed ({r.stderr.strip()[-200:] or f'length {duration(tmp):.1f} s'})", flush=True)
        if os.path.exists(tmp):
            os.remove(tmp)
        return False
    os.replace(tmp, final_path(out, p))
    for c in cs:
        os.remove(os.path.join(out, c["rel"]))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with epic_55_splits.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", choices=["val", "test", "train", "all"], default="all")
    ap.add_argument("--accounts", type=int, default=1)
    ap.add_argument("--account", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--deadline-min", type=float, default=600.0, help="no new chunk starts after this many minutes")
    ap.add_argument("--chunk-timeout", type=int, default=900, help="seconds for one attempt at one 1-minute chunk")
    ap.add_argument("--limit", type=int, default=None, help="only the first N pieces (for a test)")
    a = ap.parse_args()
    with open(os.path.join(a.data, "epic_55_splits.csv")) as f:
        split55 = {r["video_id"]: r["split"] for r in csv.DictReader(f)}
    ps = [p for p in pieces() if a.part == "all" or p["part"] == a.part]
    mine = share(ps, a.accounts, a.account)[:a.limit]
    for p in mine:
        for c in chunks_of(p):
            os.makedirs(os.path.dirname(os.path.join(a.out, c["rel"])), exist_ok=True)
        join(a.out, p)                                          # chunks copied from an earlier run
    todo = [(p, c) for p in mine if not os.path.exists(final_path(a.out, p))
            for c in chunks_of(p) if not os.path.exists(os.path.join(a.out, c["rel"]))]
    total_min = sum(c["length"] for _, c in todo) / 60
    print(f"part {a.part}, account {a.account + 1} of {a.accounts}: {len(mine)} pieces "
          f"({sum(p['length'] for p in mine) / 3600:.1f} h of video); to fetch now: {len(todo)} one-minute chunks "
          f"({total_min:.0f} min of video), {a.workers} at a time", flush=True)
    t0, last_print, done_min, failed = time.time(), time.time(), 0.0, []
    pending, queue = {}, list(todo)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        while queue or pending:
            while queue and len(pending) < a.workers and (time.time() - t0) / 60 < a.deadline_min:
                p, c = queue.pop(0)
                fut = ex.submit(fetch, video_url(p["video"], split55), c["start"], c["length"],
                                os.path.join(a.out, c["rel"]), a.chunk_timeout, 3)
                pending[fut] = (p, c)
            if not pending:
                break                                           # deadline reached, nothing running
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                p, c = pending.pop(fut)
                if fut.result():
                    done_min += c["length"] / 60
                    join(a.out, p)
                else:
                    failed.append(c["rel"])
            if time.time() - last_print > 120 or not (queue or pending):
                el = (time.time() - t0) / 60
                rate = done_min / el if el else 0.0
                left = sum(c["length"] for _, c in queue) / 60 + sum(c["length"] for _, c in pending.values()) / 60
                print(f"progress after {el:.0f} min: {done_min:.0f} of {total_min:.0f} min of video fetched "
                      f"({rate:.2f} video-min per min), {len(failed)} chunks failed"
                      + (f", about {left / rate:.0f} min left" if rate > 0 else ""), flush=True)
                last_print = time.time()
    if queue:
        print(f"DEADLINE: {len(queue)} chunks not started; run once more with this output as input", flush=True)
    missing = [p["sub"] + "/" + p["name"] for p in mine if not os.path.exists(final_path(a.out, p))]
    with open(os.path.join(a.out, "missing.txt"), "w") as f:
        f.write("\n".join(missing) + ("\n" if missing else ""))
    print(f"complete pieces: {len(mine) - len(missing)} of {len(mine)}; missing: {len(missing)} (missing.txt)",
          flush=True)


if __name__ == "__main__":
    main()
