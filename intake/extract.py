# intake/extract.py
# Videos → per-frame intake features + labels, one .npz per video: <out>/<split>/<subject>__<id>.npz
#   feats (T, 110), times (T,), y (T, 2) [drinking, eating], segments, subject, scene
# Hands / objects / camera motion exactly as at run time (modules/perception.py), at config.INTAKE_FPS.
# Finished videos are skipped, so a stopped run continues; --shard i/n splits the work across processes.
#
#   python -m intake.extract --ann data/charades_ann/CharadesEgo --videos <folder with ID.mp4> --out data/intake
#   python -m intake.extract ... --list > needed.txt        (only print the video ids of the plan)

import argparse
import faulthandler
import glob
import json
import os
import time

import numpy as np

import config as C
from intake.charades import frame_labels, plan, summary
from intake.features import FEATURE_DIM, IntakeFeatures


def video_features(path: str, perception, fx: IntakeFeatures, fps: float = C.INTAKE_FPS):
    from modules.video_source import get_frames
    perception.reset()
    fx.reset()
    feats, times = [], []
    for frame in get_frames(path, fps=fps):
        feats.append(fx(perception(frame)))
        times.append(frame.t)
    return (np.stack(feats) if feats else np.zeros((0, FEATURE_DIM), np.float32)), np.array(times, np.float32)


def find_videos(root: str) -> dict[str, str]:
    return {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(root, "**", "*.mp4"), recursive=True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True, help="folder with the Charades-Ego CSV files")
    ap.add_argument("--videos", help="folder with the videos (searched recursively for <id>.mp4)")
    ap.add_argument("--out", default=os.path.join(C.ROOT, "data", "intake"))
    ap.add_argument("--negatives", type=float, default=0.6)
    ap.add_argument("--shard", default="0/1", help="i/n: this process does every n-th video starting at i")
    ap.add_argument("--list", action="store_true", help="print the planned video ids and stop")
    ap.add_argument("--limit", type=int, default=None, help="only the first N videos of this shard (for a test)")
    a = ap.parse_args()
    faulthandler.enable()                     # a crash inside MediaPipe / OpenCV / torch still prints where

    videos = plan(a.ann, a.negatives)
    if a.list:
        print("\n".join(v["id"] for v in videos))
        return
    print(summary(videos), flush=True)
    i, n = map(int, a.shard.split("/"))
    from modules.perception import Perception
    perception = Perception(any_object=True, own_hands_only=False)   # public videos: any hand, any COCO object
    fx = IntakeFeatures()
    files = find_videos(a.videos)
    todo = videos[i::n][:a.limit]
    print(f"shard {a.shard}: {len(todo)} videos, {sum(v['id'] in files for v in todo)} of them found under {a.videos}",
          flush=True)
    t_start, done, missing = time.time(), 0, 0
    for k, v in enumerate(todo, 1):
        out = os.path.join(a.out, v["split"], f"{v['subject']}__{v['id']}.npz")
        if os.path.exists(out):
            continue
        if v["id"] not in files:
            missing += 1
            continue
        t0 = time.time()
        if done < 3:
            print(f"  starting {v['id']} ({files[v['id']]})", flush=True)
        feats, times = video_features(files[v["id"]], perception, fx)
        if not len(times):
            print(f"  [{k}/{len(todo)}] {v['id']}: unreadable, skipped", flush=True)
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez_compressed(out, feats=feats, times=times, y=frame_labels(times, v["segments"]),
                            segments=json.dumps(v["segments"]), subject=v["subject"], scene=v["scene"])
        done += 1
        if done % 25 == 1:
            el = time.time() - t_start
            print(f"  [{k}/{len(todo)}] {v['id']}: {len(times)} frames in {time.time() - t0:.1f}s | "
                  f"{done} done, ~{el / done * (len(todo) - k) / 60:.0f} min left", flush=True)
    print(f"shard {a.shard}: {done} extracted, {missing} videos not found", flush=True)


if __name__ == "__main__":
    main()
