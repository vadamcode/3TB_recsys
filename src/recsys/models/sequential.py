from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recsys.data import Dataset, Split
from recsys.models.base import Recommender, mask_seen
from recsys import metrics


class RelativeBias(nn.Module):
    def __init__(self, max_len: int, num_buckets: int = 128):
        super().__init__()
        self.max_len = max_len
        self.num_buckets = num_buckets
        self.pos_w = nn.Parameter(torch.empty(2 * max_len - 1).normal_(0, 0.02))
        self.ts_w = nn.Parameter(torch.empty(num_buckets + 1).normal_(0, 0.02))

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        n = times.size(1)
        idx = torch.arange(n, device=times.device)
        rel = idx[None, :] - idx[:, None] + self.max_len - 1
        pos_bias = self.pos_w[rel]
        dt = (times[:, :, None] - times[:, None, :]).abs().clamp(min=1).float()
        buckets = (torch.log(dt) / 0.301).long().clamp(0, self.num_buckets)
        return pos_bias[None] + self.ts_w[buckets]


class HSTULayer(nn.Module):
    def __init__(self, dim: int, heads: int, d_qk: int, d_v: int, max_len: int, dropout: float):
        super().__init__()
        self.heads, self.d_qk, self.d_v, self.max_len = heads, d_qk, d_v, max_len
        self.norm_in = nn.LayerNorm(dim)
        self.uvqk = nn.Linear(dim, heads * (2 * d_v + 2 * d_qk))
        self.norm_attn = nn.LayerNorm(heads * d_v)
        self.out = nn.Linear(heads * d_v, dim)
        self.bias = RelativeBias(max_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, times: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        h = F.silu(self.uvqk(self.norm_in(x)))
        u, v, q, k = torch.split(h, [self.heads * self.d_v, self.heads * self.d_v,
                                     self.heads * self.d_qk, self.heads * self.d_qk], dim=-1)
        q = q.view(b, n, self.heads, self.d_qk).transpose(1, 2)
        k = k.view(b, n, self.heads, self.d_qk).transpose(1, 2)
        v = v.view(b, n, self.heads, self.d_v).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) + self.bias(times)[:, None]
        attn = F.silu(scores) / self.max_len
        attn = attn * mask[:, None]
        o = (attn @ v).transpose(1, 2).reshape(b, n, self.heads * self.d_v)
        return x + self.out(self.dropout(self.norm_attn(o) * u))


class SASRecLayer(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, times: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        n = x.size(1)
        causal = torch.ones(n, n, dtype=torch.bool, device=x.device).triu(1)
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, attn_mask=causal, need_weights=False)
        x = x + self.dropout(a)
        return x + self.dropout(self.ffn(self.norm2(x)))


class SequenceEncoder(nn.Module):
    def __init__(self, n_items: int, arch: str, dim: int, layers: int, heads: int, max_len: int, dropout: float):
        super().__init__()
        self.arch, self.dim, self.max_len = arch, dim, max_len
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.dropout = nn.Dropout(dropout)
        if arch == "hstu":
            d = max(dim // heads, 8)
            self.layers = nn.ModuleList([HSTULayer(dim, heads, d, d, max_len, dropout) for _ in range(layers)])
        else:
            self.layers = nn.ModuleList([SASRecLayer(dim, heads, dropout) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(dim) if arch == "sasrec" else nn.Identity()
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def forward(self, items: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        n = items.size(1)
        pad = items > 0
        x = self.item_emb(items) * math.sqrt(self.dim) + self.pos_emb.weight[-n:][None]
        x = self.dropout(x) * pad[..., None]
        causal = torch.ones(n, n, device=items.device).tril()
        mask = causal[None] * pad[:, None, :].float()
        for layer in self.layers:
            x = layer(x, times, mask) * pad[..., None]
        return F.normalize(self.final_norm(x), dim=-1)

    def item_table(self) -> torch.Tensor:
        return F.normalize(self.item_emb.weight, dim=-1)


def _pad_left(seqs: list[np.ndarray], length: int) -> np.ndarray:
    out = np.zeros((len(seqs), length), dtype=np.int64)
    for i, s in enumerate(seqs):
        s = s[-length:]
        if len(s):
            out[i, -len(s):] = s
    return out


class SequentialRecommender(Recommender):
    family = "modern"

    def __init__(self, arch: str = "hstu", dim: int = 50, layers: int = 2, heads: int = 1, max_len: int = 200,
                 dropout: float = 0.2, lr: float = 1e-3, weight_decay: float = 0.0, batch_size: int = 128,
                 epochs: int = 100, negatives: int = 0, temperature: float = 0.05, eval_every: int = 5,
                 patience: int = 4, seed: int = 42, threads: int | None = None, verbose: bool = True):
        self.arch = arch
        self.name = arch if layers <= 2 else f"{arch}_large"
        self.label = {"hstu": "HSTU generative recommender (Meta)", "sasrec": "SASRec transformer"}[arch]
        if layers > 2:
            self.label += " - large"
        self.description = {
            "hstu": "Hierarchical Sequential Transduction Unit: pointwise SiLU attention with relative time and "
                    "position bias, trained to generate the next action (Zhai et al., 2024; Meta production).",
            "sasrec": "Self-attentive sequential recommender, the standard transformer baseline (Kang and McAuley, 2018).",
        }[arch]
        self.config = dict(dim=dim, layers=layers, heads=heads, max_len=max_len, dropout=dropout)
        self.lr, self.weight_decay, self.batch_size = lr, weight_decay, batch_size
        self.epochs, self.negatives, self.temperature = epochs, negatives, temperature
        self.eval_every, self.patience, self.seed, self.threads, self.verbose = eval_every, patience, seed, threads, verbose
        self.history_: list[dict] = []

    def _batch(self, histories, times):
        n = min(self.config["max_len"], max(1, max(len(h) for h in histories)))
        return (torch.from_numpy(_pad_left(histories, n)), torch.from_numpy(_pad_left(times, n)))

    def fit(self, ds: Dataset, split: Split, valid: Split | None = None, resume: bool = False) -> "SequentialRecommender":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        if self.threads:
            torch.set_num_threads(self.threads)
        self.n_items_ = ds.n_items
        if not (resume and hasattr(self, "model_")):
            self.model_ = SequenceEncoder(ds.n_items, self.arch, **self.config)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, betas=(0.9, 0.98), weight_decay=self.weight_decay)
        n = self.config["max_len"]
        seqs = [h for h in split.histories if len(h) >= 2]
        tss = [t for h, t in zip(split.histories, split.history_times) if len(h) >= 2]
        best, best_state, bad = -1.0, None, 0
        for epoch in range(1, self.epochs + 1):
            self.model_.train()
            start, total = time.time(), 0.0
            for idx in self._length_batches(seqs, rng):
                width = min(n + 1, max(len(seqs[i]) for i in idx))
                items = torch.from_numpy(_pad_left([seqs[i] for i in idx], width))
                times = torch.from_numpy(_pad_left([tss[i] for i in idx], width))
                inp, tgt, t_in = items[:, :-1], items[:, 1:], times[:, :-1]
                out = self.model_(inp, t_in)
                valid_pos = (tgt > 0) & (inp > 0)
                h = out[valid_pos]
                y = tgt[valid_pos]
                loss = self._loss(h, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            record = {"epoch": epoch, "loss": total / len(seqs), "seconds": time.time() - start}
            if valid is not None and (epoch % self.eval_every == 0 or epoch == self.epochs):
                record["valid_ndcg10"] = self.validate(valid)
                if record["valid_ndcg10"] > best:
                    best, bad = record["valid_ndcg10"], 0
                    best_state = copy.deepcopy(self.model_.state_dict())
                else:
                    bad += 1
            self.history_.append(record)
            if self.verbose:
                print(f"[{self.name}] epoch {epoch} " + " ".join(f"{k}={v:.4f}" for k, v in record.items() if k != "epoch"), flush=True)
            if bad >= self.patience:
                break
        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def _loss(self, h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        table = self.model_.item_table()
        if self.negatives <= 0:
            logits = h @ table[1:].T / self.temperature
            return F.cross_entropy(logits, y - 1)
        neg = torch.randint(1, self.n_items_ + 1, (len(y), self.negatives))
        pos_logit = (h * table[y]).sum(-1, keepdim=True)
        neg_logit = torch.einsum("nd,nkd->nk", h, table[neg])
        neg_logit = neg_logit.masked_fill(neg == y[:, None], -1e4)
        logits = torch.cat([pos_logit, neg_logit], dim=1) / self.temperature
        return F.cross_entropy(logits, torch.zeros(len(y), dtype=torch.long))

    def _length_batches(self, seqs, rng) -> list[np.ndarray]:
        order = rng.permutation(len(seqs))
        chunk = self.batch_size * 20
        batches = []
        for c in range(0, len(order), chunk):
            part = order[c:c + chunk]
            part = part[np.argsort([len(seqs[i]) for i in part], kind="stable")]
            batches.extend(part[b:b + self.batch_size] for b in range(0, len(part), self.batch_size))
        return [batches[i] for i in rng.permutation(len(batches))]

    def validate(self, valid: Split) -> float:
        ranks = []
        for b in range(0, len(valid.targets), 1024):
            sl = slice(b, b + 1024)
            s = mask_seen(self.score(valid.histories[sl], valid.history_times[sl]), valid.histories[sl])
            ranks.append(metrics.target_ranks(s, valid.targets[sl]))
        return metrics.ndcg(np.concatenate(ranks), 10)

    @torch.no_grad()
    def user_vectors(self, histories, times=None) -> torch.Tensor:
        self.model_.eval()
        if times is None:
            times = [np.arange(len(h), dtype=np.int64) * 3600 for h in histories]
        items, ts = self._batch(histories, times)
        return self.model_(items, ts)[:, -1]

    @torch.no_grad()
    def score(self, histories, times=None, ratings=None, users=None):
        h = self.user_vectors(histories, times)
        s = (h @ self.model_.item_table().T).numpy().astype(np.float32)
        s[:, 0] = -np.inf
        return s

    @torch.no_grad()
    def similar(self, item: int, k: int) -> list[tuple[int, float]]:
        table = self.model_.item_table()
        sims = (table @ table[item]).numpy()
        sims[[0, item]] = -np.inf
        idx = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in idx]
