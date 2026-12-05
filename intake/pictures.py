# intake/pictures.py
# Picture features for the intake detector: what the whole picture looks like, twice a second (CLIP ViT-B/32, the
# activation it was trained with, whole frame squashed to 224 x 224). Hand features see almost nothing in Charades-Ego,
# because a hand is in view in only 13 to 19% of the frames (TODO.md, I1).
#
#   python -m intake.pictures --videos <folder with the videos> --order <list.json> --out <folder> --workers 6
#
# One file per video, <out>/<video>.npz: t (seconds), vec (512 numbers per picture, length 1, float16). Finished
# videos are skipped, so a stopped run continues. On a laptop it pauses while the battery is low and not charging.

import argparse
import glob
import json
import os
import time

import numpy as np

FPS = 2.0
ARCH, WEIGHTS = "ViT-B-32-quickgelu", "openai"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def battery_low() -> bool:
    try:
        with open("/sys/class/power_supply/AC/online") as f:
            if f.read().strip() == "1":
                return False
        with open("/sys/class/power_supply/BAT0/capacity") as f:
            return int(f.read()) < 25
    except OSError:                                              # not a laptop
        return False


def pictures(path: str, fps: float = FPS) -> tuple[np.ndarray, np.ndarray]:
    """(times, pictures ready for CLIP) of one video."""
    import cv2
    cap = cv2.VideoCapture(path)
    src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    nxt, j, ims, ts = 0.0, 0, [], []
    while cap.grab():
        t = j / src
        j += 1
        if t + 1e-6 < nxt:
            continue
        nxt += 1 / fps
        ok, im = cap.retrieve()
        if not ok:
            break
        im = cv2.cvtColor(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        ims.append(((im.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))
        ts.append(t)
    cap.release()
    return np.array(ts, np.float32), np.stack(ims) if ims else np.zeros((0, 3, 224, 224), np.float32)


def encode(model, ims: np.ndarray, batch: int = 32) -> np.ndarray:
    import torch
    out = []
    with torch.no_grad():
        for b in range(0, len(ims), batch):
            f = model.encode_image(torch.from_numpy(ims[b:b + batch]))
            out.append((f / f.norm(dim=-1, keepdim=True)).numpy())
    return np.concatenate(out).astype(np.float16) if out else np.zeros((0, 512), np.float16)


def work(videos: list[str], out: str, threads: int = 2, log=print):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import cv2
    import open_clip
    import torch
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    model = open_clip.create_model(ARCH, pretrained=WEIGHTS).eval()
    t0, done = time.time(), 0
    for k, v in enumerate(videos):
        dst = os.path.join(out, os.path.basename(v).rsplit(".", 1)[0] + ".npz")
        if os.path.exists(dst):
            continue
        while battery_low():
            time.sleep(60)
        t, ims = pictures(v)
        np.savez(dst + ".part.npz", t=t, vec=encode(model, ims))
        os.replace(dst + ".part.npz", dst)
        done += len(t)
        if k % 25 == 0:
            log(f"{k}/{len(videos)} videos, {done / (time.time() - t0):.0f} pictures/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", help="JSON list of video names: these, in this order (default: every video found)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--worker", type=int, default=None, help="(internal) this process's number")
    a = ap.parse_args()
    files = {os.path.basename(p).rsplit(".", 1)[0]: p for ext in ("mp4", "MP4")
             for p in glob.glob(os.path.join(a.videos, "**", f"*.{ext}"), recursive=True)}
    names = json.load(open(a.order)) if a.order else sorted(files)
    videos = [files[n] for n in names if n in files]
    os.makedirs(a.out, exist_ok=True)
    if a.worker is not None:
        work(videos[a.worker::a.workers], a.out, log=lambda m: print(f"{a.worker}: {m}", flush=True))
        return
    import subprocess
    import sys
    procs = [subprocess.Popen([sys.executable, "-m", "intake.pictures", "--videos", a.videos, "--out", a.out,
                               "--workers", str(a.workers), "--worker", str(i)] + (["--order", a.order] if a.order else []))
             for i in range(a.workers)]
    codes = [p.wait() for p in procs]
    left = sum(not os.path.exists(os.path.join(a.out, n + ".npz")) for n in names if n in files)
    print(f"done: {len(videos) - left} of {len(videos)} videos have pictures; exit codes {codes}")
    sys.exit(1 if left or any(codes) else 0)


if __name__ == "__main__":
    main()
