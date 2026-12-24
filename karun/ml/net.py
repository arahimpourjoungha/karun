"""A small multimodal sequence model that tolerates missing modalities.

Architecture (a few thousand parameters; seconds per fit on a CPU)::

    modality m: lags t-L..t-1 of its within-person deviations + observed mask
        -> GRU_m -> h_m (d)  + modality embedding
    fusion: attention pooling over the modalities present that row
        (:class:`wnirs.ml.models.MaskedPool`, which ignores masked inputs)
    head:   [fused, person embedding, person means / schedule / ages]
        -> MLP -> tomorrow's deviation from the person's running target mean

Choices, and why:

* **One encoder per modality.** Modalities have different feature counts,
  noise levels and missingness; separate encoders let a missing wristband
  day remove one input instead of corrupting a concatenated vector.
* **Modality dropout.** During training each modality is hidden at random
  (``modality_dropout``) so the fusion learns to predict from any subset;
  at test time a modality that is absent, or deliberately removed with
  ``predict(..., drop=...)``, is masked rather than imputed.
* **Deviation target.** The head predicts the deviation of the target from
  the person's running mean, so the network spends its capacity on
  within-person dynamics; the person mean is added back.
* **Person embeddings with person dropout.** Each training subject gets an
  embedding; with probability ``person_dropout`` a row uses the shared
  "unknown person" embedding instead, which is what a held-out subject gets
  and what :meth:`SequenceModel.personalize` starts fine-tuning from.
* **Early stopping on each training subject's latest rows**, so the stopping
  epoch is chosen forward in time, as the evaluation is.

With tens of rows per person and hundreds pooled, this model is not
expected to beat a well-regularised linear model on linear dynamics; its
value is robustness to missing modalities and the capacity for non-linear
couplings when they exist. The simulator benchmarks show both.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .dataset import HISTORY, Dataset, feature_info

STATIC_KINDS = ("between", "known", "age")


def _torch():
    from ..errors import require_extra
    require_extra("torch", "ml", "SequenceModel")
    import torch
    from torch import nn
    from wnirs.ml.models import MaskedPool
    return torch, nn, MaskedPool


def _build_net(dims: list[tuple[int, int]], n_static: int, n_people: int, d: int, d_person: int, hidden: int,
               dropout: float, linear_skip: bool):
    torch, nn, MaskedPool = _torch()

    class MultimodalNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoders = nn.ModuleList([nn.GRU(2 * f, d, batch_first=True) for f, _ in dims])
            self.modality = nn.Parameter(0.1 * torch.randn(len(dims), d))
            self.pool = MaskedPool(d)
            self.person = nn.Embedding(n_people + 1, d_person)
            nn.init.zeros_(self.person.weight)
            self.head = nn.Sequential(nn.Linear(d + d_person + n_static, hidden), nn.ReLU(), nn.Dropout(dropout),
                                      nn.Linear(hidden, 1))
            self.linear = nn.Linear(sum(2 * f * n_lags for f, n_lags in dims) + n_static, 1) if linear_skip else None

        def forward(self, seqs, present, static, person):
            h = torch.stack([enc(x)[1][-1] for enc, x in zip(self.encoders, seqs)], dim=1) + self.modality
            fused = self.pool(h[..., None], present)
            out = self.head(torch.cat([fused, self.person(person), static], dim=1)).squeeze(-1)
            if self.linear is not None:
                flat = [(x * p[:, None, None]).flatten(1) for x, p in zip(seqs, present.T.float())]
                out = out + self.linear(torch.cat(flat + [static], dim=1)).squeeze(-1)
            return out

    return MultimodalNet()


@dataclass
class SequenceModel:
    """Pooled multimodal GRU-fusion forecaster (see module docstring).

    Parameters
    ----------
    modalities : tuple of str, optional
        Modalities to use (default all); the target's running mean is always used.
    d, d_person, hidden : int
        Modality embedding size, person embedding size, head width.
    modality_dropout, person_dropout, dropout : float
    epochs, lr, weight_decay, patience : training settings (full batch, AdamW).
    val_fraction : float
        Latest fraction of each training subject's rows used for early stopping.
    finetune_steps, finetune_lr, finetune_l2 : personalisation settings: only
        the person's embedding is optimised, with an L2 pull towards the
        unknown-person embedding (``finetune_l2``) as shrinkage.
    seed : int
    """
    modalities: tuple[str, ...] | None = None
    d: int = 8
    d_person: int = 4
    hidden: int = 16
    modality_dropout: float = 0.15
    person_dropout: float = 0.1
    dropout: float = 0.0
    linear_skip: bool = True
    epochs: int = 300
    lr: float = 1e-2
    weight_decay: float = 1e-3
    patience: int = 30
    val_fraction: float = 0.2
    finetune_steps: int = 60
    finetune_lr: float = 0.05
    finetune_l2: float = 1.0
    seed: int = 0
    idiographic: bool = field(default=False, init=False)

    # ---- layout -------------------------------------------------------------------------------------------
    def features(self, ds: Dataset) -> list[str]:
        info = ds.info
        self.target_mean_ = f"{HISTORY}:{ds.target}[pmean]"
        if self.modalities is not None:
            info = info[info.modality.isin(self.modalities) | (info.feature == self.target_mean_)]
        seq = info[(info.kind == "within") & (info.modality != "design")]
        static = info[info.kind.isin(STATIC_KINDS) & ((info.kind != "between") | (info.modality == HISTORY))]
        if self.target_mean_ not in set(info.feature):
            raise ValueError(f"the dataset has no {self.target_mean_!r}; the model predicts deviations from it")
        self.layout_ = pd.concat([seq, static]).drop_duplicates("feature").reset_index(drop=True)
        return list(self.layout_["feature"])

    def clone(self) -> "SequenceModel":
        return copy.deepcopy(self)

    def _blocks(self, X: pd.DataFrame):
        lay = getattr(self, "layout_", None)
        if lay is None or set(lay.feature) != set(X.columns):
            lay = self.layout_ = feature_info(list(X.columns))
        if getattr(self, "target_mean_", None) not in X:
            hits = [c for c in X.columns if c.startswith(f"{HISTORY}:") and c.endswith("[pmean]")]
            if len(hits) != 1:
                raise ValueError("the model predicts deviations from the target's running mean "
                                 f"('{HISTORY}:<target>[pmean]'); found {hits}")
            self.target_mean_ = hits[0]
        within = lay[lay.kind == "within"]
        self.modalities_ = sorted(within.modality.unique())
        self.seq_ = []
        for m in self.modalities_:
            w = within[within.modality == m]
            sources = sorted(w.source.unique())
            lags = sorted(w.lag.unique(), reverse=True)            # oldest first
            grid = {(r.source, r.lag): r.feature for r in w.itertuples()}
            self.seq_.append((sources, lags, grid))
        self.static_ = list(lay.loc[lay.kind.isin(STATIC_KINDS), "feature"])

    @staticmethod
    def _grid(X: pd.DataFrame, sources: list[str], lags: list[int], grid: dict) -> np.ndarray:
        V = np.full((len(X), len(lags), len(sources)), np.nan)
        for j, lag in enumerate(lags):
            for k, src in enumerate(sources):
                f = grid.get((src, lag))
                if f is not None and f in X:
                    V[:, j, k] = X[f].to_numpy(float)
        return V

    def _tensors(self, X: pd.DataFrame, drop: tuple[str, ...] = ()):
        torch, _, _ = _torch()
        seqs, present = [], []
        for m, (sources, lags, grid) in zip(self.modalities_, self.seq_):
            V = self._grid(X, sources, lags, grid)
            mu, sd = self.seq_stats_[m]
            Z = (V - mu) / sd
            M = np.isfinite(Z)
            if m in drop:
                M[:] = False
            seqs.append(torch.tensor(np.concatenate([np.where(M, Z, 0.0), M.astype(float)], -1),
                                     dtype=torch.float32))
            present.append(M.any(axis=(1, 2)))
        S = self.static_prep_.transform(X[self.static_].to_numpy(float)) if self.static_ else np.zeros((len(X), 0))
        return (seqs, torch.tensor(np.stack(present, 1)), torch.tensor(S, dtype=torch.float32))

    # ---- fitting ------------------------------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y: np.ndarray, subjects: np.ndarray) -> "SequenceModel":
        torch, _, _ = _torch()
        from wnirs.ml.train import seed_everything
        from .models import _Prep
        seed_everything(self.seed)
        self._blocks(X)
        self.seq_stats_ = {}
        for m, (sources, lags, grid) in zip(self.modalities_, self.seq_):
            V = self._grid(X, sources, lags, grid)                 # rows x lags x sources
            with np.errstate(invalid="ignore"):
                mu = np.nanmean(V, axis=(0, 1)) if V.size else np.zeros(len(sources))
                sd = np.nanstd(V, axis=(0, 1)) if V.size else np.ones(len(sources))
            self.seq_stats_[m] = (np.where(np.isfinite(mu), mu, 0.0),
                                  np.where(np.isfinite(sd) & (sd > 0), sd, 1.0))
        self.static_prep_ = _Prep().fit(X[self.static_].to_numpy(float)) if self.static_ else None
        base = self._base(X)
        dev = y - base
        self.y_sd_ = float(np.std(dev)) or 1.0
        people = sorted(set(map(str, subjects)))
        self.people_ = {p: i + 1 for i, p in enumerate(people)}
        pid = np.array([self.people_[str(s)] for s in subjects])

        seqs, present, static = self._tensors(X)
        t = torch.tensor(dev / self.y_sd_, dtype=torch.float32)
        val = self._val_mask(subjects)
        self.net_ = _build_net([(len(s), len(lg)) for s, lg, _ in self.seq_], static.shape[1], len(people),
                               self.d, self.d_person, self.hidden, self.dropout, self.linear_skip)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        tr = torch.tensor(~val)
        vl = torch.tensor(val)
        pid_t = torch.tensor(pid)
        best, best_state, wait = np.inf, None, 0
        for _ in range(self.epochs):
            self.net_.train()
            keep = present & (torch.rand(present.shape) > self.modality_dropout)
            p_in = torch.where(torch.rand(len(pid)) < self.person_dropout, torch.zeros_like(pid_t), pid_t)
            opt.zero_grad()
            loss = ((self.net_(seqs, keep, static, p_in) - t)[tr] ** 2).mean()
            loss.backward()
            opt.step()
            if vl.any():
                self.net_.eval()
                with torch.no_grad():
                    v = float(((self.net_(seqs, present, static, pid_t) - t)[vl] ** 2).mean())
                if v < best - 1e-6:
                    best, best_state, wait = v, copy.deepcopy(self.net_.state_dict()), 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.net_.eval()
        return self

    def _val_mask(self, subjects: np.ndarray) -> np.ndarray:
        """The latest ``val_fraction`` of each subject's rows (rows arrive sorted by day within subject)."""
        s = pd.Series(np.asarray(subjects))
        pos = s.groupby(s).cumcount()
        n = s.map(s.value_counts())
        return ((pos >= np.ceil(n * (1 - self.val_fraction))) & (n >= 10)).to_numpy()

    def _base(self, X: pd.DataFrame) -> np.ndarray:
        b = X[self.target_mean_].to_numpy(float)
        return np.where(np.isfinite(b), b, np.nanmean(b) if np.isfinite(b).any() else 0.0)

    def _person_ids(self, subjects: np.ndarray) -> np.ndarray:
        return np.array([self.people_.get(str(s), 0) for s in subjects])

    def predict(self, X: pd.DataFrame, subjects: np.ndarray, drop: tuple[str, ...] = ()) -> np.ndarray:
        """Forecasts; ``drop`` masks whole modalities at test time (no retraining)."""
        torch, _, _ = _torch()
        seqs, present, static = self._tensors(X, tuple(drop))
        with torch.no_grad():
            out = self.net_(seqs, present, static, torch.tensor(self._person_ids(subjects))).numpy()
        return self._base(X) + self.y_sd_ * out

    def personalize(self, X: pd.DataFrame, y: np.ndarray, subjects: np.ndarray) -> "SequenceModel":
        """Fine-tune the embedding of each person in ``subjects`` on their rows; nothing else changes."""
        torch, nn, _ = _torch()
        seqs, present, static = self._tensors(X)
        t = torch.tensor((y - self._base(X)) / self.y_sd_, dtype=torch.float32)
        W = self.net_.person.weight.data
        for s in sorted(set(map(str, subjects))):
            if s not in self.people_:
                self.people_[s] = W.shape[0]
                W = torch.cat([W, W[:1].clone()], 0)
        self.net_.person = nn.Embedding.from_pretrained(W.clone(), freeze=True)
        prior = W[0].clone()
        with torch.no_grad():
            h = torch.stack([enc(x)[1][-1] for enc, x in zip(self.net_.encoders, seqs)], 1) + self.net_.modality
            fused = self.net_.pool(h[..., None], present)
        for s in sorted(set(map(str, subjects))):
            m = torch.tensor(np.asarray([str(v) == s for v in subjects]))
            e = W[self.people_[s]].clone().requires_grad_(True)
            opt = torch.optim.Adam([e], lr=self.finetune_lr)
            for _ in range(self.finetune_steps):
                opt.zero_grad()
                emb = e.expand(int(m.sum()), -1)
                out = self.net_.head(torch.cat([fused[m], emb, static[m]], 1)).squeeze(-1)
                loss = ((out - t[m]) ** 2).mean() + self.finetune_l2 * ((e - prior) ** 2).sum() / int(m.sum())
                loss.backward()
                opt.step()
            self.net_.person.weight.data[self.people_[s]] = e.detach()
        return self
