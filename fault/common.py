"""Shared pieces of the two fault-branch training stages."""
import os
import numpy as np
import torch
import torch.nn.functional as F

from .flatten import LEVELS

W = 10                                                    # stage 1 input: +-10 levels (= +-40 samples)
CENTER = [j for j in range(W, len(LEVELS) - W) if -96 <= LEVELS[j] <= 100]   # 50 center levels, -96..+100 samples
J0, J1 = CENTER[0], CENTER[-1] + 1
EVAL_LEVELS = [-48, -24, -8, 8, 40, 80]
QS = np.logspace(-7, 0, 281)                              # quantile table of the stage-1 logits (per volume)


class Stacks:
    """Lazily opened memory maps of a prep_dir (safe to pass to DataLoader workers)."""
    keys = ("a", "i", "v", "ya", "yb")

    def __init__(self, root, extra=()):
        self.root, self.extra = root, tuple(extra)
        with open(os.path.join(root, "names.txt"), encoding="utf-8") as f:
            self.names = [ln.strip() for ln in f if ln.strip()]
        self._m = None

    def __getitem__(self, k):
        if self._m is None:
            self._m = {q: np.load(os.path.join(self.root, f"{q}.npy"), mmap_mode="r") for q in self.keys + self.extra}
        return self._m[k]

    def __getstate__(self):
        return {"root": self.root, "extra": self.extra, "names": self.names, "_m": None}

    def index(self, list_file):
        with open(list_file, encoding="utf-8") as f:
            want = [ln.strip() for ln in f if ln.strip()]
        pos = {n: i for i, n in enumerate(self.names)}
        missing = [n for n in want if n not in pos]
        assert not missing, f"not in {self.root}/names.txt: {missing[:5]}"
        return [pos[n] for n in want]

    def valid_fraction(self):
        """(N, 70) fraction of valid pixels per volume and level (estimated on every 8th trace)."""
        v = self["v"]
        return np.asarray([[v[i, j, ::8, ::8].mean() for j in range(v.shape[1])] for i in range(v.shape[0])])


def fault_loss(logit, y, ignore):
    """Cross-entropy with weight 2 on fault pixels plus a soft Dice loss, both over the non-ignored pixels."""
    keep = 1 - ignore
    w = torch.where(y == 1, 2.0, 1.0) * keep
    ce = (F.cross_entropy(logit, y, reduction="none") * w).sum() / w.sum().clamp_min(1)
    p = torch.softmax(logit, 1)[:, 1] * keep
    g = (y == 1).float() * keep
    return ce + 1 - (2 * (p * g).sum() + 1) / (p.sum() + g.sum() + 1)


def seed_everything(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
