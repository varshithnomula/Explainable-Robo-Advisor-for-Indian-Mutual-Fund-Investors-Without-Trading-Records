"""CatBoostNN (Hu, Kang, Xue, Zhu 2025), compact tabular version.

  1. CatBoost teacher with K trees, split into k groups of consecutive trees.
  2. Stage A: for each group, learn leaf embeddings so that sum(embeddings of the leaves a row falls in)
     reproduces the group's raw tree output (distillation target, Eq. 9/11 in the paper).
  3. Stage B: k small networks map [scaled numeric inputs, ordered target statistics of the categoricals]
     to the group embeddings (MSE) and, through a linear head, to the logit (BCE):  alpha*BCE + beta*MSE.
     Ordered target statistics use a fresh random permutation per group and epoch, so no row sees its own label.
  4. Online: only BCE, SGD with step C / sqrt(t) (a convex step, so average regret shrinks).

Differences from the paper's setup (state them in the report): categorical columns are few here, the teacher
is small (K trees), and online batches encode categoricals from past statistics only (no within-batch ordering).
Requires PyTorch (CPU build is enough).
"""
import copy

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
    HAS_TORCH = True
    torch.set_num_threads(2)
except Exception: 
    torch = nn = None
    HAS_TORCH = False

from catboost import CatBoostClassifier, Pool


def require_torch():
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for CatBoostNN. Install the CPU build: "
                          "python -m pip install torch --index-url https://download.pytorch.org/whl/cpu")


class TSState:
    """Running target statistics per categorical level (used at inference and across online batches)."""

    def __init__(self, cards, a=1.0):
        self.a = a
        self.sum = [np.zeros(c) for c in cards]
        self.cnt = [np.zeros(c) for c in cards]
        self.tot, self.n = 0.0, 0.0

    @property
    def prior(self):
        return self.tot / self.n if self.n > 0 else 0.5

    def update(self, cats, y):
        for j in range(cats.shape[1]):
            ok = cats[:, j] >= 0
            np.add.at(self.sum[j], cats[ok, j], y[ok])
            np.add.at(self.cnt[j], cats[ok, j], 1)
        self.tot += float(y.sum())
        self.n += len(y)

    def encode(self, cats):
        p = self.prior
        out = np.empty(cats.shape, np.float32)
        for j in range(cats.shape[1]):
            c = cats[:, j]
            ok = c >= 0
            v = np.full(len(c), p)
            v[ok] = (self.sum[j][c[ok]] + self.a * p) / (self.cnt[j][c[ok]] + self.a)   # unseen level -> prior
            out[:, j] = v
        return out


def ordered_ts(cats, y, perm, a=1.0):
    """Ordered target statistics: each row is encoded from the rows BEFORE it in the permutation."""
    n, c = cats.shape
    prior = float(y.mean()) if n else 0.5
    out = np.empty((n, c), np.float32)
    yy = y[perm].astype(np.float64)
    for j in range(c):
        df = pd.DataFrame({"c": cats[perm, j], "y": yy})
        g = df.groupby("c")["y"]
        s = g.cumsum() - df["y"]
        k = g.cumcount()
        out[perm, j] = ((s + a * prior) / (k + a)).to_numpy(np.float32)
    return out


if HAS_TORCH:
    class GroupNet(nn.Module):
        def __init__(self, d, m):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, m))
            self.head = nn.Linear(m, 1)

        def forward(self, x):
            h = self.net(x)
            return h, self.head(h).squeeze(-1)


class CatBoostNN:
    name = "CatBoostNN"

    def __init__(self, cat_names=(), K=60, depth=5, tree_lr=0.1, k=3, m=16, seed=0):
        require_torch()
        self.cat_names = list(cat_names)
        self.K, self.depth, self.tree_lr, self.k, self.m, self.seed = K, depth, tree_lr, k, m, seed
        self.L = 2 ** depth
        self.t_online = 0

    # ---- input handling -------------------------------------------------------------------
    def _codes(self, df):
        out = np.full((len(df), len(self.cat_names)), -1, np.int64)
        for j, name in enumerate(self.cat_names):
            out[:, j] = df[name].astype(str).map(self.maps[j]).fillna(-1).astype(np.int64).to_numpy()
        return out

    def _cont(self, df):
        x = df[self.cont_names].astype(float).fillna(pd.Series(self.medians)).to_numpy(np.float32)
        return x

    def _frame(self, df):
        f = pd.DataFrame(self._cont(df), columns=self.cont_names, index=df.index)
        for name in self.cat_names:
            f[name] = df[name].astype(str)
        return f

    def _scaled(self, df):
        return ((self._cont(df) - self.mu) / self.sd).astype(np.float32)

    def _pool(self, df):
        return Pool(self._frame(df), cat_features=self.cat_names or None)

    # ---- offline ----------------------------------------------------------------------------
    def fit(self, df, y, epochs=6, bs=1024, alpha=1.0, beta=1.0, lr=1e-3, emb_epochs=6, log=None):
        torch.manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)
        y = np.asarray(y, np.float32)
        self.cont_names = [c for c in df.columns if c not in self.cat_names]
        self.medians = df[self.cont_names].astype(float).median().to_dict()
        c0 = self._cont(df)
        self.mu, self.sd = c0.mean(0), c0.std(0) + 1e-6
        self.levels = [sorted(df[n].astype(str).unique()) for n in self.cat_names]
        self.maps = [{v: i for i, v in enumerate(lv)} for lv in self.levels]
        self.cards = [len(lv) for lv in self.levels]
        cats = self._codes(df)

        self.teacher = CatBoostClassifier(iterations=self.K, depth=self.depth, learning_rate=self.tree_lr,
                                          random_seed=self.seed, verbose=0, thread_count=2,
                                          cat_features=self.cat_names or None)
        self.teacher.fit(self._frame(df), y.astype(int))
        pool = self._pool(df)
        leaves = np.asarray(self.teacher.calc_leaf_indexes(pool), dtype=np.int64)
        edges = np.linspace(0, self.K, self.k + 1).astype(int)
        self.groups = list(zip(edges[:-1], edges[1:]))

        # stage A: leaf embeddings
        embs, H, self.stageA_r2 = [], [], []
        for a, b in self.groups:
            gl = torch.from_numpy(leaves[:, a:b] + (np.arange(b - a) * self.L)[None, :])
            tgt = torch.from_numpy(self.teacher.predict(pool, prediction_type="RawFormulaVal",
                                                        ntree_start=a, ntree_end=b).astype(np.float32))
            emb = nn.EmbeddingBag(self.L * (b - a), self.m, mode="sum")
            nn.init.normal_(emb.weight, 0.0, 0.05)
            head = nn.Linear(self.m, 1)
            opt = torch.optim.Adam(list(emb.parameters()) + list(head.parameters()), lr=1e-2)
            for _ in range(emb_epochs):
                perm = torch.randperm(len(tgt))
                for i in range(0, len(tgt), 4096):
                    j = perm[i:i + 4096]
                    loss = nn.functional.mse_loss(head(emb(gl[j])).squeeze(-1), tgt[j])
                    opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                res = head(emb(gl)).squeeze(-1) - tgt
                self.stageA_r2.append(float(1 - res.var() / tgt.var().clamp_min(1e-9)))
                H.append(emb(gl))
            embs.append((emb, head))

        # stage B: k networks
        xc = self._scaled(df)
        d = xc.shape[1] + len(self.cat_names)
        self.nets = nn.ModuleList([GroupNet(d, self.m) for _ in self.groups])
        for g in range(self.k):
            self.nets[g].head.load_state_dict(embs[g][1].state_dict())
        opt = torch.optim.Adam(self.nets.parameters(), lr=lr)
        yt = torch.from_numpy(y)
        n = len(df)
        self.state = TSState(self.cards)
        for ep in range(epochs):
            Xs = [torch.from_numpy(np.hstack([xc, ordered_ts(cats, y, self.rng.permutation(n))])) if self.cat_names
                  else torch.from_numpy(xc) for _ in range(self.k)]
            order = torch.from_numpy(self.rng.permutation(n))
            tot = 0.0
            for i in range(0, n, bs):
                b = order[i:i + bs]
                logit, emb_loss = 0.0, 0.0
                for g in range(self.k):
                    h, yg = self.nets[g](Xs[g][b])
                    logit = logit + yg
                    emb_loss = emb_loss + nn.functional.mse_loss(h, H[g][b])
                loss = alpha * nn.functional.binary_cross_entropy_with_logits(logit, yt[b]) + beta * emb_loss
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(b)
            if log:
                log(f"  [CatBoostNN] epoch {ep + 1}/{epochs} loss {tot / n:.4f}")
        self.state.update(cats, y)
        return self

    # ---- inference ----------------------------------------------------------------------------
    def _x(self, df):
        xc = self._scaled(df)
        if self.cat_names:
            xc = np.hstack([xc, self.state.encode(self._codes(df))])
        return torch.from_numpy(xc.astype(np.float32))

    def logits(self, df):
        X = self._x(df)
        with torch.no_grad():
            return sum(self.nets[g](X)[1] for g in range(self.k)).numpy()

    def predict_proba(self, df):
        return 1 / (1 + np.exp(-np.clip(self.logits(df), -30, 30)))

    def teacher_proba(self, df):
        return self.teacher.predict_proba(self._pool(df))[:, 1]

    # ---- online (Eq. 17, Theorem 2: eta_t = C / sqrt(t)) -----------------------------------------
    def online_update(self, df, y, C=0.5, bs=256, passes=2):
        y = np.asarray(y, np.float32)
        X = self._x(df)                       # categoricals encoded from PAST statistics only
        yt = torch.from_numpy(y)
        opt = torch.optim.SGD(self.nets.parameters(), lr=C)
        backup = copy.deepcopy(self.nets.state_dict())
        self.last_update_ok = True
        for _ in range(passes):
            order = torch.from_numpy(self.rng.permutation(len(df)))
            for i in range(0, len(df), bs):
                b = order[i:i + bs]
                self.t_online += 1
                for gr in opt.param_groups:
                    gr["lr"] = C / np.sqrt(self.t_online)
                logit = sum(self.nets[g](X[b])[1] for g in range(self.k))
                loss = nn.functional.binary_cross_entropy_with_logits(logit, yt[b])
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.nets.parameters(), 5.0)   # safeguard against a too-large C
                opt.step()
                if not torch.isfinite(loss):
                    self.nets.load_state_dict(backup)                   # revert: never keep a diverged model
                    self.last_update_ok = False
                    return self
        if any(not torch.isfinite(p).all() for p in self.nets.parameters()):
            self.nets.load_state_dict(backup)
            self.last_update_ok = False
            return self
        if self.cat_names:
            self.state.update(self._codes(df), y)
        return self

    # ---- explanation ---------------------------------------------------------------------------
    def shap(self, df):
        """TreeSHAP contributions (log-odds) of the CatBoost teacher, one column per input."""
        f = self._frame(df)
        sv = self.teacher.get_feature_importance(Pool(f, cat_features=self.cat_names or None), type="ShapValues")
        return pd.DataFrame(sv[:, :-1], columns=f.columns, index=df.index)
