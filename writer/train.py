# writer/train.py
# Our own diary writer: a LoRA adapter for Qwen3-VL, trained on the targets of writer/data.py. Settings: evaluation plan,
# amendment A0.8; nothing else is tried.
#
#   python -m writer.train frames --targets targets.jsonl --roots roots.json --out FRAMES --workers 4
#   torchrun --nproc_per_node 2 -m writer.train fit --targets targets.jsonl --frames FRAMES --out OUT
#
# frames  the pictures of every training window, cut by the diary's own reader (evaluation.recording.windows), 448 wide,
#         kept as JPEG: the GPUs never wait for videos. A stopped run continues. The recordings come from the job list
#         of the teacher pass (evaluation/jobs/writer-teacher.json, the same as writer.data.training_recordings), so
#         no label file is needed on Kaggle.
# fit     Qwen gets exactly what the diary gives it (modules.vlm_logger.video_batch, the diary's prompt) and learns to
#         write the target; only the answer is learned. 2% of the recordings are never trained on: their loss is only
#         watched. A run that stops (Kaggle's time limit) continues from its last checkpoint.
# --model tiny: a small random model of the same design, for trying everything on a laptop in seconds.

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import time

import numpy as np

import config as C

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
VERSION, STYLE = "lines-v3", "states-nocheck"                 # the diary's prompt (evaluation/jobs.py, val and test)
RANK, ALPHA, DROPOUT = 16, 32, 0.05
LORA_LAYERS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
LR, WARMUP, WINDOWS_PER_STEP, SEED, CLIP = 1e-4, 0.03, 8, 0, 1.0
DEV_SHARE, CHECKPOINT_EVERY, LOG_EVERY = 0.02, 100, 10


# ── the pictures of the training windows ──

def cut(job: tuple) -> str:
    """One recording: the frames of the windows that have a target, as JPEG, in <out>/<rec>.npz."""
    import cv2

    from evaluation.recording import WINDOW_S, load_recording, windows
    entry, roots, ks, out = job
    from evaluation.jobs import rec_id
    path = os.path.join(out, rec_id(entry) + ".npz")
    if os.path.exists(path):
        return "kept"
    jpeg, offsets, kk, nn = [], [0], [], []
    for k, fs in windows(load_recording(entry, roots), fps=C.VLM_FRAMES / WINDOW_S):
        if k not in ks:
            continue
        for f in fs:
            h, w = f.image.shape[:2]
            im = cv2.resize(f.image, (C.VLM_FRAME_W, round(h * C.VLM_FRAME_W / w)), interpolation=cv2.INTER_AREA)
            buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            jpeg.append(buf)
            offsets.append(offsets[-1] + len(buf))
        kk.append(k)
        nn.append(len(fs))
    np.savez(path + ".part.npz", jpeg=np.frombuffer(b"".join(jpeg), np.uint8), offsets=np.array(offsets, np.int64),
             k=np.array(kk, np.int64), n=np.array(nn, np.int64))
    os.replace(path + ".part.npz", path)
    return "cut"


def frames_of(npz, k: int) -> list:
    """The BGR frames of window k from a file made by cut()."""
    import cv2
    i = int(np.flatnonzero(npz["k"] == k)[0])
    first = int(npz["n"][:i].sum())
    o = npz["offsets"]
    return [cv2.imdecode(npz["jpeg"][o[j]:o[j + 1]], cv2.IMREAD_COLOR) for j in range(first, first + int(npz["n"][i]))]


# ── one training example ──

def read_targets(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def encode(processor, frames: list, seconds: float, target: str) -> dict:
    """Model inputs for one window with the target as Qwen's answer, and where the answer is ("answer": positions).
    The prompt part is exactly what the diary sends."""
    import torch
    from transformers.video_utils import VideoMetadata

    from evaluation.diary_runner import prompt_text
    from modules.vlm_logger import video_batch
    prompt = prompt_text(STYLE, len(frames) + len(frames) % 2, seconds, [], VERSION)
    chats, videos, meta = video_batch([(frames, seconds, prompt)])
    chat = chats[0] + [{"role": "assistant", "content": [{"type": "text", "text": target}]}]
    inputs = processor(text=[processor.apply_chat_template(chat, tokenize=False)], videos=videos, do_sample_frames=False,
                       video_metadata=[VideoMetadata(**meta[0])], return_tensors="pt")
    answer = processor.tokenizer(target + "<|im_end|>", add_special_tokens=False)["input_ids"]
    ids = inputs["input_ids"][0]
    end = len(ids) - 1                                        # the line break after <|im_end|> is not learned
    assert ids[end - len(answer):end].tolist() == answer, "the answer is not at the end of the chat"
    return dict(inputs, answer=torch.arange(end - len(answer), end))


def answer_loss(model, inputs: dict):
    """Cross-entropy of the answer tokens only. Logits are made just for the positions that predict them."""
    import torch.nn.functional as F
    inputs = dict(inputs)
    pos = inputs.pop("answer")
    out = model(**inputs, logits_to_keep=pos - 1)
    return F.cross_entropy(out.logits[0].float(), inputs["input_ids"][0, pos])


class Windows:
    """Training examples, read from the frame files on demand (DataLoader workers)."""

    def __init__(self, items: list[dict], frames: str, processor):
        self.items, self.frames, self.processor, self._open = items, frames, processor, {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x = self.items[i]
        if x["rec"] not in self._open:
            if len(self._open) > 64:
                self._open.clear()
            self._open[x["rec"]] = dict(np.load(os.path.join(self.frames, x["rec"] + ".npz")))
        return encode(self.processor, frames_of(self._open[x["rec"]], x["k"]), x["seconds"], x["target"])


def split(items: list[dict]) -> tuple[list[dict], list[dict]]:
    """(training windows, watched-only windows): 2% of the recordings, chosen with the seed, are never trained on."""
    recs = sorted({x["rec"] for x in items})
    dev = set(random.Random(SEED).sample(recs, max(1, round(DEV_SHARE * len(recs)))))
    return [x for x in items if x["rec"] not in dev], [x for x in items if x["rec"] in dev]


# ── the model ──

def tiny_model():
    """A random Qwen3-VL with the real design but tiny sizes (laptop dry runs only)."""
    from transformers import AutoConfig, AutoModelForImageTextToText
    cfg = AutoConfig.from_pretrained(MODEL)
    t, v = cfg.text_config, cfg.vision_config
    t.update({"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
              "num_key_value_heads": 2, "head_dim": 16})
    t.rope_scaling = dict(t.rope_scaling, mrope_section=[4, 2, 2])
    v.update({"depth": 2, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 64,
              "deepstack_visual_indexes": [1]})
    return AutoModelForImageTextToText.from_config(cfg)


def lora_model(model_id: str, device):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    from modules.vlm_logger import memory_saving_attention
    cuda = device.type == "cuda"
    if model_id == "tiny":
        model = tiny_model()
    else:
        # straight onto this process's own GPU (torchrun shows every GPU to every process)
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.float16 if cuda else torch.float32,
                                                            device_map={"": device} if cuda else None)
    if cuda and torch.cuda.get_device_capability(device)[0] < 8:
        memory_saving_attention()
    model.to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return get_peft_model(model, LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=DROPOUT, target_modules=LORA_LAYERS))


def schedule(step: int, total: int) -> float:
    warm = max(1, round(WARMUP * total))
    return step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


# ── training ──

def fit(a):
    import torch
    import torch.distributed as dist
    from peft import set_peft_model_state_dict
    from peft.utils import get_peft_model_state_dict
    from transformers import AutoProcessor

    from tools.version import made_with
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{rank}" if cuda else "cpu")
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    if cuda:
        torch.cuda.set_device(device)
    say = (lambda m: print(m, flush=True)) if rank == 0 else (lambda m: None)
    torch.manual_seed(SEED)
    items = read_targets(a.targets)
    with open(a.targets, "rb") as f:
        fingerprint = hashlib.sha256(f.read()).hexdigest()[:12]
    train, dev = split(items)
    order = list(range(len(train)))
    random.Random(SEED).shuffle(order)
    total = len(order) // WINDOWS_PER_STEP if a.max_steps is None else min(a.max_steps, len(order) // WINDOWS_PER_STEP)
    order = order[:total * WINDOWS_PER_STEP]
    accum = WINDOWS_PER_STEP // world
    mine = [train[i] for i in order[rank::world]]                  # every GPU gets as many windows: none waits
    say(f"{len(items)} windows (targets {fingerprint}): {len(train)} to learn from, {len(dev)} of {len({x['rec'] for x in dev})} "
        f"recordings only watched | {total} steps of {WINDOWS_PER_STEP} windows on {world} GPU(s)")

    processor = AutoProcessor.from_pretrained(MODEL)
    model = lora_model(a.model, device)
    if rank == 0:
        model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: schedule(s, total))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    ckpt, step = os.path.join(a.out, "checkpoint"), 0
    if os.path.exists(os.path.join(ckpt, "state.pt")):
        state = torch.load(os.path.join(ckpt, "state.pt"), map_location=device, weights_only=False)
        set_peft_model_state_dict(model, state["adapter"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        step = state["step"]
        say(f"continuing after step {step}")
    net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank] if cuda else None) if world > 1 else model
    data = torch.utils.data.DataLoader(torch.utils.data.Subset(Windows(mine, a.frames, processor),
                                                               range(step * accum, len(mine))),
                                       batch_size=None, shuffle=False, num_workers=a.workers)

    def save_checkpoint():
        if rank == 0:
            os.makedirs(ckpt, exist_ok=True)
            torch.save({"adapter": get_peft_model_state_dict(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "step": step}, os.path.join(ckpt, "state.part"))
            os.replace(os.path.join(ckpt, "state.part"), os.path.join(ckpt, "state.pt"))
        if world > 1:
            dist.barrier()

    def dev_loss() -> float:
        model.eval()
        got = torch.zeros(2, device=device)
        with torch.no_grad(), torch.autocast(device.type, torch.float16, enabled=cuda):
            for x in dev[rank::world]:
                ex = {k: v.to(device) for k, v in encode(processor, frames_of(
                    np.load(os.path.join(a.frames, x["rec"] + ".npz")), x["k"]), x["seconds"], x["target"]).items()}
                got += torch.stack([answer_loss(model, ex).detach().float(), torch.tensor(1.0, device=device)])
        if world > 1:
            dist.all_reduce(got)
        model.train()
        return round(float(got[0] / got[1]), 4)

    log_path, t_start = os.path.join(a.out, "train_log.jsonl"), time.time()
    os.makedirs(a.out, exist_ok=True)
    watched = {}
    if step == 0:
        watched["before"] = dev_loss()
    elif os.path.exists(os.path.join(a.out, "summary.json")):              # a continued run: from the first run
        with open(os.path.join(a.out, "summary.json")) as f:
            watched = json.load(f).get("watched_loss", {})
    say(f"loss of the watched-only windows before training: {watched.get('before')}")
    model.train()
    losses, t_step, stopped = [], time.time(), False
    for i, ex in enumerate(data):
        ex = {k: v.to(device) for k, v in ex.items()}
        last = (i + 1) % accum == 0
        # the GPUs share their gradients only once per step, after the last window of it
        with contextlib.nullcontext() if world == 1 or last else net.no_sync():
            with torch.autocast(device.type, torch.float16, enabled=cuda):
                loss = answer_loss(net, ex)
            scaler.scale(loss / accum).backward()
        losses.append(float(loss.detach()))
        if not last:
            continue
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, CLIP)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        step += 1
        if step % LOG_EVERY == 0 or step == total:
            spent = time.time() - t_step
            rec = {"step": step, "of": total, "loss": round(sum(losses) / len(losses), 4), "lr": sched.get_last_lr()[0],
                   "s_per_step": round(spent / LOG_EVERY, 2)}
            say(f"step {step}/{total} loss {rec['loss']:.4f} lr {rec['lr']:.2e} | {rec['s_per_step']} s/step, "
                f"{(total - step) * rec['s_per_step'] / 60:.0f} min left")
            if rank == 0:
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            losses, t_step = [], time.time()
        if step % CHECKPOINT_EVERY == 0:
            save_checkpoint()
        flag = torch.tensor(float(a.deadline_min is not None and (time.time() - t_start) / 60 > a.deadline_min),
                            device=device)
        if world > 1:
            dist.broadcast(flag, 0)                              # every GPU stops at the same step
        if flag.item():
            stopped = True
            break
    save_checkpoint()
    finished = step >= total and not stopped
    if finished:
        watched["after"] = dev_loss()
        if rank == 0:
            model.save_pretrained(os.path.join(a.out, "adapter"))
    if rank == 0:
        with open(os.path.join(a.out, "summary.json"), "w") as f:
            json.dump({"finished": finished, "steps": step, "of": total, "targets": fingerprint, "model": a.model,
                       "windows": {"train": len(train), "watched_only": len(dev)}, "watched_loss": watched,
                       "settings": {"rank": RANK, "alpha": ALPHA, "dropout": DROPOUT, "layers": LORA_LAYERS, "lr": LR,
                                    "warmup": WARMUP, "windows_per_step": WINDOWS_PER_STEP, "seed": SEED, "clip": CLIP,
                                    "prompt": [STYLE, VERSION], "gpus": world},
                       "made_with": made_with()}, f, indent=1)
    say("ALL DONE: adapter saved" if finished else f"NOT COMPLETE: stopped after step {step} of {total}; run once more")
    if world > 1:
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    fr = sub.add_parser("frames")
    fr.add_argument("--targets", required=True)
    fr.add_argument("--roots", required=True)
    fr.add_argument("--out", required=True)
    fr.add_argument("--workers", type=int, default=4)
    fr.add_argument("--jobs", default=os.path.join(C.ROOT, "evaluation", "jobs", "writer-teacher.json"))
    ft = sub.add_parser("fit")
    ft.add_argument("--targets", required=True)
    ft.add_argument("--frames", required=True)
    ft.add_argument("--out", required=True)
    ft.add_argument("--model", default=MODEL, help="'tiny': a small random model, for laptop dry runs")
    ft.add_argument("--workers", type=int, default=3)
    ft.add_argument("--max-steps", type=int, default=None, help="dry runs only")
    ft.add_argument("--deadline-min", type=float, default=None)
    a = ap.parse_args()
    if a.what == "fit":
        fit(a)
        return
    from multiprocessing import Pool

    from evaluation.jobs import rec_id
    with open(a.roots) as f:
        roots = json.load(f)
    with open(a.jobs) as f:
        entries = list({rec_id(j["rec"]): j["rec"] for j in json.load(f)["jobs"]}.values())
    ks: dict[str, set] = {}
    for x in read_targets(a.targets):
        ks.setdefault(x["rec"], set()).add(x["k"])
    missing = set(ks) - {rec_id(e) for e in entries}
    assert not missing, f"{len(missing)} target recordings are not in {a.jobs}, e.g. {sorted(missing)[:3]}"
    jobs = [(e, roots, ks[rec_id(e)], a.out) for e in entries if rec_id(e) in ks]
    os.makedirs(a.out, exist_ok=True)
    t0, done = time.time(), 0
    with Pool(a.workers) as pool:
        for done, _ in enumerate(pool.imap_unordered(cut, jobs), 1):
            if done % 100 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} recordings cut, {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
