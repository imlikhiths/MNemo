# model/small_tcn.py
# Mnemo's small models v2 (docs/evaluation_plan.md, section 3). Same backbone as HOI-TCN (model/architecture.py):
# one encoder per feature group, a 1x1 projection, four causal residual blocks (kernel 3, dilations 1-2-4-8,
# receptive field 61 frames ≈ 12 s at 5 fps). New: several SIGMOID heads, each saying "an action of this type is
# happening in this frame" (occupancy of the annotated segments). A window's score is the max over its frames and
# heads, which is exactly what the trigger asks: is there something to describe here?
#
#   HOI-TCN v2   EPIC-KITCHENS-100 train people, heads: pickput (take / put), state (open / close / turn-on / off)
#   intake       Charades-Ego train people, heads: medicine (c129), drink (c106), eat (c156, c065);
#                110-d features (intake.features: + what kind of thing is near the hand)
#
# Causal: the same model runs live, and a camera-off gap simply restarts it (evaluation.selectors.model_scores).

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.architecture import TemporalBlock

GROUP_WIDTH = {"hands": 64, "object": 32, "ego": 8, "kind": 8, "pictures": 64}


class SmallTCN(nn.Module):
    def __init__(self, groups: dict, heads: list[str], hidden: int = 96, kernel: int = 3, dilations=(1, 2, 4, 8),
                 dropout: float = 0.2, group_dropout: float = 0.1):
        """groups: {name: (start, stop)} slices of the feature vector (hands must be one of them)."""
        super().__init__()
        self.groups = {k: tuple(v) for k, v in groups.items()}
        self.heads = list(heads)
        self.kernel, self.dilations, self.group_dropout = kernel, tuple(dilations), group_dropout
        self.feature_dim = max(b for _, b in self.groups.values())
        self.enc = nn.ModuleDict({k: nn.Sequential(nn.Linear(b - a, GROUP_WIDTH[k]), nn.GELU())
                                  for k, (a, b) in self.groups.items()})
        self.proj = nn.Conv1d(sum(GROUP_WIDTH[k] for k in self.groups), hidden, 1)
        self.blocks = nn.ModuleList(TemporalBlock(hidden, kernel, d, dropout) for d in self.dilations)
        self.out = nn.Conv1d(hidden, len(self.heads), 1)
        self.hparams = {"groups": self.groups, "heads": self.heads, "hidden": hidden, "kernel": kernel,
                        "dilations": self.dilations, "dropout": dropout, "group_dropout": group_dropout}

    @property
    def receptive_field(self) -> int:
        return 1 + 2 * (self.kernel - 1) * sum(self.dilations)

    def forward(self, x: torch.Tensor, drop_groups: tuple = ()) -> torch.Tensor:
        """x: (B, T, D) → logits (B, T, heads)."""
        assert x.shape[-1] == self.feature_dim, (x.shape, self.feature_dim)
        parts = []
        for name, (a, b) in self.groups.items():
            xi = x[..., a:b]
            if name in drop_groups:
                xi = torch.zeros_like(xi)
            elif self.training and self.group_dropout > 0 and name not in ("hands", "pictures"):     # never the main input
                keep = (torch.rand(x.shape[0], 1, 1, device=x.device) > self.group_dropout).float()
                xi = xi * keep
            parts.append(self.enc[name](xi))
        h = self.proj(torch.cat(parts, dim=-1).transpose(1, 2))
        for blk in self.blocks:
            h = blk(h)
        return self.out(h).transpose(1, 2)

    @torch.no_grad()
    def predict(self, feats: np.ndarray) -> np.ndarray:
        """(T, D) → (T, heads) probabilities, one causal pass (a fresh start)."""
        self.eval()
        if len(feats) == 0:
            return np.zeros((0, len(self.heads)), np.float32)
        x = torch.from_numpy(np.asarray(feats, np.float32)).unsqueeze(0)
        return torch.sigmoid(self(x)[0]).numpy()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def save(model: SmallTCN, path: str, **extra):
    torch.save({"state": model.state_dict(), "hparams": model.hparams, **extra}, path)


def load(path: str) -> SmallTCN:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = SmallTCN(**ck["hparams"])
    m.load_state_dict(ck["state"])
    m.eval()
    m.meta = {k: v for k, v in ck.items() if k not in ("state", "hparams")}
    return m


# ── training ──

def crops(items: list[tuple[np.ndarray, np.ndarray]], window: int, n: int, rng: np.random.Generator,
          pos_share: float = 0.5):
    """n random crops of `window` frames; about pos_share of them contain a positive frame (positives are rare)."""
    pos_starts, all_starts = [], []
    for i, (f, y) in enumerate(items):
        T = len(f)
        starts = np.arange(max(1, T - window + 1))
        all_starts += [(i, s) for s in starts[:: max(1, window // 4)]]
        if y.any():
            idx = np.flatnonzero(y.any(axis=1))
            for p in idx[:: max(1, len(idx) // 20)]:
                s = int(np.clip(p - rng.integers(0, window), 0, max(0, T - window)))
                pos_starts.append((i, s))
    out = []
    for _ in range(n):
        pool = pos_starts if pos_starts and rng.random() < pos_share else all_starts
        i, s = pool[rng.integers(len(pool))]
        f, y = items[i]
        xf, yf = f[s:s + window], y[s:s + window]
        pad = window - len(xf)
        if pad > 0:                                 # short video: pad at the START (causal: the model sees zeros)
            xf = np.concatenate([np.zeros((pad, f.shape[1]), np.float32), xf])
            yf = np.concatenate([np.zeros((pad, y.shape[1]), np.float32), yf])
        m = np.concatenate([np.zeros(pad, np.float32), np.ones(window - pad, np.float32)])
        out.append((xf, yf, m))
    x, y, m = (np.stack(z) for z in zip(*out))
    return torch.from_numpy(x).float(), torch.from_numpy(y).float(), torch.from_numpy(m).float()


def window_ap(model: SmallTCN, items: list, times: list, window_s: float = 4.0) -> dict:
    """Average precision per head at the WINDOW level (the trigger's unit): window positive if any frame is."""
    from sklearn.metrics import average_precision_score
    scores, labels = [[] for _ in model.heads], [[] for _ in model.heads]
    for (f, y), t in zip(items, times):
        p = model.predict(f)
        k = (np.asarray(t) // window_s).astype(int)
        for w in np.unique(k):
            sel = k == w
            for h in range(len(model.heads)):
                scores[h].append(float(p[sel, h].max()))
                labels[h].append(int(y[sel, h].max() > 0))
    out = {}
    for h, name in enumerate(model.heads):
        out[name] = float(average_precision_score(labels[h], scores[h])) if sum(labels[h]) else float("nan")
    any_s = np.max(np.array(scores), axis=0)
    any_y = np.max(np.array(labels), axis=0)
    out["any"] = float(average_precision_score(any_y, any_s)) if any_y.sum() else float("nan")
    out["mean"] = float(np.nanmean([out[n] for n in model.heads]))
    return out


def window_chance(items: list, times: list, heads: list, window_s: float = 4.0) -> dict:
    """What window_ap gives a score that knows nothing: the share of positive windows, over the same windows."""
    labels = [[] for _ in heads]
    for (f, y), t in zip(items, times):
        k = (np.asarray(t) // window_s).astype(int)
        for w in np.unique(k):
            sel = k == w
            for h in range(len(heads)):
                labels[h].append(int(y[sel, h].max() > 0))
    lab = np.array(labels)
    out = {name: float(lab[h].mean()) if lab[h].sum() else float("nan") for h, name in enumerate(heads)}
    out["any"] = float(lab.max(axis=0).mean()) if lab.max(axis=0).sum() else float("nan")
    out["mean"] = float(np.nanmean([out[n] for n in heads]))
    return out


def train(train_items, val_items, val_times, groups, heads, seed=0, epochs=40, window=64, batch=32,
          steps_per_epoch=125, lr=1e-3, weight_decay=1e-3, patience=10, log=print):
    """→ (best model by validation mean window AP, history)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SmallTCN(groups, heads)
    pos = np.concatenate([y for _, y in train_items]).mean(axis=0)
    pos_weight = torch.tensor(np.sqrt((1 - pos) / np.maximum(pos, 1e-4)), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, bad, hist = -1.0, None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for _ in range(steps_per_epoch):
            x, y, m = crops(train_items, window, batch, rng)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction="none")
            loss = (loss.mean(-1) * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        sched.step()
        ap = window_ap(model, val_items, val_times)
        hist.append({"epoch": ep, "loss": tot / steps_per_epoch, **ap})
        log(f"  seed {seed} ep {ep:2d} loss {tot / steps_per_epoch:.4f} | val window AP "
            + " ".join(f"{k} {v:.3f}" for k, v in ap.items()))
        if ap["mean"] > best:
            best, bad = ap["mean"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, hist
