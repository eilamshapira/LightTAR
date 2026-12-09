"""Attention part: a small attention head over the frozen token states of one encoder layer (two thirds deep: 8 of 12).

Per text column c: s_t = v_c . tanh(W_c h_t), a = softmax over the cell's tokens, z_c = sum_t a_t h_t; then a linear
layer on [z_c for all columns]. Cross-fitted on the part folds; early stopping on an inner split of each fold's
training rows; new rows get the mean of the fold heads. The fold heads train together (their batches run through
one stacked product per column), each as it would train alone (up to float rounding)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch
import torch.nn as nn

from .._targets import class_columns, oof_metric, targets

# Columns batched together: those whose longest cell falls in one bucket, when there are at least MIN_GROUP of them.
# Short columns (up to 32 tokens) share one bucket: padding them to 32 tokens costs little next to the per-column GPU
# operations a separate product per column takes.
LENGTH_BUCKETS = (32, 64, 128, 256)
MIN_GROUP = 2


@dataclasses.dataclass(frozen=True)
class AttnSpec:
    hidden: int = 64
    max_tokens: int = 256
    epochs: int = 40
    patience: int = 2
    lr: float = 2e-3
    weight_decay: float = 1e-2
    dropout: float = 0.1
    batch_size: int = 128
    inner_val: float = 0.1


class AttnHead(nn.Module):
    """One head's weights: per text column the token scoring v . tanh(W h + b), then the dropout and the output layer
    on [z_c for all columns]. Heads run stacked, several at once (_stacked_pools)."""

    def __init__(self, n_cols: int, width: int, n_out: int, spec: AttnSpec):
        super().__init__()
        self.score = nn.ModuleList(
            [nn.Sequential(nn.Linear(width, spec.hidden), nn.Tanh(), nn.Linear(spec.hidden, 1)) for _ in range(n_cols)]
        )
        self.drop = nn.Dropout(spec.dropout)
        self.out = nn.Linear(n_cols * width, n_out)


def new_head(
    n_cols: int, width: int, n_out: int, spec: AttnSpec, device, generator: torch.Generator | None = None
) -> AttnHead:
    """An AttnHead on the device, made without torch's global random state (so that other threads' use of it changes
    nothing here, and nothing here changes theirs): built on the meta device, then its layers initialised from
    `generator` exactly as nn.Linear initialises them from the global state (in the order the layers are made); without
    a generator its weights are left for load_state_dict."""
    with torch.device("meta"):
        head = AttnHead(n_cols, width, n_out, spec)
    head = head.to_empty(device="cpu")
    if generator is not None:
        for m in head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5), generator=generator)
                fan_in = m.weight.shape[1]
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                nn.init.uniform_(m.bias, -bound, bound, generator=generator)
    return head.to(device)


def dropout(x: torch.Tensor, p: float, generator: torch.Generator) -> torch.Tensor:
    """F.dropout in training mode with its mask drawn from `generator`: the same output as F.dropout drawing from the
    global random state when that state equals the generator's."""
    if x.is_cuda and hasattr(torch, "_fused_dropout"):
        return torch._fused_dropout(x, 1.0 - p, generator)[0]
    return x * torch.empty_like(x).bernoulli_(1.0 - p, generator=generator).div_(1.0 - p)


# ---------------------------------------------------------------------------------------- batches


def token_bank(states: dict, columns: list[str], device: torch.device) -> dict:
    """{col: (float16 token states as a tensor, offsets, row -> cell id)}; on the GPU when they fit in half of it."""
    bank = {}
    for col in columns:
        flat, off, uid = states[col]
        t = torch.from_numpy(np.ascontiguousarray(flat))
        if device.type == "cuda" and t.numel() * t.element_size() < 0.5 * free_bytes(device):
            t = t.to(device)
        bank[col] = (
            t,
            torch.as_tensor(np.asarray(off), dtype=torch.long).to(t.device),
            torch.as_tensor(uid).to(t.device),
        )
    return bank


def _group_banks(bank: dict, columns: list[str], states: dict) -> list:
    """The columns batched together: those of one length bucket when there are at least MIN_GROUP of them, with
    their token states in one flat tensor (padded at the end) and their offsets and row -> cell ids stacked; built
    once per bank and set of columns."""
    key = ("_groups", tuple(columns))
    if key not in bank:
        longest = {c: int(np.max(np.diff(states[c][1]))) if len(states[c][1]) > 1 else 1 for c in columns}
        bucket = {c: next((b for b in LENGTH_BUCKETS if longest[c] <= b), LENGTH_BUCKETS[-1]) for c in columns}
        groups = []
        for b in sorted(set(bucket.values())):
            gcols = [c for c in columns if bucket[c] == b]
            if len(gcols) < MIN_GROUP:
                continue
            flats = [bank[c][0] for c in gcols]
            dev = torch.device("cpu") if any(f.device.type == "cpu" for f in flats) else flats[0].device
            flats = [f.to(dev) for f in flats]
            width = flats[0].shape[1]
            pad = torch.zeros((max(LENGTH_BUCKETS[-1], b), width), dtype=flats[0].dtype, device=dev)
            base = np.cumsum([0] + [int(f.shape[0]) for f in flats[:-1]])
            offs = [np.asarray(states[c][1], dtype=np.int64) + base[i] for i, c in enumerate(gcols)]
            n_off = max(len(o) for o in offs)
            off = np.stack([np.pad(o, (0, n_off - len(o)), constant_values=o[-1]) for o in offs])
            luts = [np.asarray(states[c][2], dtype=np.int64) for c in gcols]
            n_lut = max(len(u) for u in luts)
            lut = np.stack([np.pad(u, (0, n_lut - len(u))) for u in luts])
            groups.append(
                {
                    "cols": gcols,
                    "ids": [columns.index(c) for c in gcols],
                    "flat": torch.cat(flats + [pad]),
                    "off": torch.as_tensor(off, device=dev),
                    "lut": torch.as_tensor(lut, device=dev),
                    "arange": torch.arange(max(LENGTH_BUCKETS[-1], b) + 1, device=dev),
                }
            )
        bank[key] = groups
    return bank[key]


STATS_CHUNK = 1 << 16  # tokens per chunk of the token statistics (float32: about 100 MB): bounded memory on any device


def token_stats(
    bank: dict,
    states: dict,
    columns: list[str],
    rows: np.ndarray,
    device: torch.device,
    seed: int,
    max_rows: int = 4000,
) -> dict:
    """Per-dimension mean and population std (+1e-6) of the tokens of (a sample of) the given training rows, over
    chunks of STATS_CHUNK tokens (each summed in float32, the chunks' sums added in float64; two passes: the mean,
    then the squared deviations)."""
    rng = np.random.RandomState(seed)
    rows = rows if len(rows) <= max_rows else rng.choice(rows, max_rows, replace=False)
    dev = device if device.type == "cuda" else torch.device("cpu")
    out = {}
    for col in columns:
        flat, off, uid = states[col]
        u = np.asarray(uid)[rows]
        starts, n = np.asarray(off)[u], np.diff(np.asarray(off))[u]
        if n.sum() == 0:
            out[col] = (np.zeros(flat.shape[1], np.float32), np.zeros(flat.shape[1], np.float32) + 1e-6)
            continue
        idx = np.repeat(starts - np.concatenate([[0], np.cumsum(n)[:-1]]), n) + np.arange(int(n.sum()))
        t = bank[col][0]
        chunks = [torch.as_tensor(idx[i : i + STATS_CHUNK], device=t.device) for i in range(0, len(idx), STATS_CHUNK)]
        mean = (sum(t[c].to(dev).float().sum(dim=0).double() for c in chunks) / len(idx)).float()
        var = sum(((t[c].to(dev).float() - mean) ** 2).sum(dim=0).double() for c in chunks) / len(idx)
        out[col] = (mean.cpu().numpy(), (var.sqrt().float() + 1e-6).cpu().numpy())
    return out


# ---------------------------------------------------------------------------------------- training


STACK_BYTES = 1 << 31  # token states of one step of a stack of heads trained together (float32): at most this, and
# on a GPU at most a quarter of its free memory


@dataclasses.dataclass
class FoldData:
    """One part fold's material for its head: its seed, its token statistics, its inner train / validation split and
    its held-out rows."""

    seed: int
    mu_sd: dict
    rows_tr: np.ndarray
    t_tr: np.ndarray
    rows_va: np.ndarray
    t_va: np.ndarray
    rows_te: np.ndarray  # the fold's held-out rows: the head's out-of-fold predictions


class FoldBatcher:
    """Padded, standardised token states of one batch of rows per head, stacked on a leading head axis, each head's
    rows standardised with its own fold's statistics; the columns of a length bucket come as one block (_group_banks).
    Items (column ids, x, mask): x (len(ids) * heads, B, L, width) float32, column-major (column ids[0] for every
    head, then ids[1], ...), zero at the padding; mask (len(ids) * heads, B, L)."""

    def __init__(self, states: dict, columns: list[str], mu_sds: list[dict], device: torch.device, bank: dict):
        self.cols, self.device, self.bank, self.n_heads = columns, device, bank, len(mu_sds)
        self.lens = {
            col: (np.asarray(states[col][2], dtype=np.int64), np.diff(np.asarray(states[col][1]))) for col in columns
        }
        self.groups = _group_banks(bank, columns, states)
        in_groups = {i for g in self.groups for i in g["ids"]}
        self.single = [i for i in range(len(columns)) if i not in in_groups]
        stats = {}
        for col in columns:
            for i in (0, 1):
                v = np.stack([np.asarray(m[col][i], dtype=np.float32) for m in mu_sds])
                stats[(col, i)] = torch.as_tensor(v, device=device)[:, None, None, :]  # (heads, 1, 1, width)
        self.mu = {c: stats[(self.cols[c], 0)] for c in self.single}
        self.sd = {c: stats[(self.cols[c], 1)] for c in self.single}
        for k, g in enumerate(self.groups):  # (columns, heads, 1, 1, width)
            self.mu[("group", k)] = torch.stack([stats[(c, 0)] for c in g["cols"]])
            self.sd[("group", k)] = torch.stack([stats[(c, 1)] for c in g["cols"]])
        self._picked: dict = {}

    def _stats(self, key, heads: tuple) -> tuple[torch.Tensor, torch.Tensor]:
        if heads == tuple(range(self.n_heads)):
            return self.mu[key], self.sd[key]
        if (key, heads) not in self._picked:  # once per set of heads still training
            pick = torch.as_tensor(heads, device=self.device)
            axis = 1 if isinstance(key, tuple) else 0
            self._picked[(key, heads)] = (
                self.mu[key].index_select(axis, pick),
                self.sd[key].index_select(axis, pick),
            )
        return self._picked[(key, heads)]

    def _longest(self, col: str, rows_np: np.ndarray) -> int:
        uid, lens = self.lens[col]
        return max(1, int(lens[uid[rows_np]].max())) if rows_np.size and len(lens) else 1

    def __call__(self, rows_t: torch.Tensor, rows_np: np.ndarray, heads: tuple) -> list:
        """rows_t / rows_np: the same (len(heads), B) row positions on the device and in memory, one line per head;
        heads: the heads' positions in mu_sds."""
        out = []
        for c in self.single:
            flat, off, lut = self.bank[self.cols[c]]
            u = lut[rows_t.to(lut.device)]
            start = off[u]
            n = off[u + 1] - start
            ar = torch.arange(self._longest(self.cols[c], rows_np), device=u.device)
            valid = ar < n[..., None]
            if len(flat):
                idx = (start[..., None] + ar).clamp_(max=len(flat) - 1)
                x = flat[idx].to(self.device).float()  # a new tensor; its padding masked below
            else:
                x = torch.zeros((*rows_np.shape, len(ar), flat.shape[1]), dtype=torch.float32, device=self.device)
            valid[..., 0] = True
            m = valid.to(self.device).float()
            mu, sd = self._stats(c, heads)
            out.append(([c], x.sub_(mu).div_(sd).mul_(m[..., None]), m))
        for k, g in enumerate(self.groups):
            u = g["lut"][:, rows_t.to(g["lut"].device)]  # (columns, heads, B)
            start = torch.gather(g["off"], 1, u.flatten(1)).view_as(u)
            n = torch.gather(g["off"], 1, u.flatten(1) + 1).view_as(u) - start
            ar = g["arange"][: max(self._longest(c, rows_np) for c in g["cols"])]
            valid = ar < n[..., None]
            x = g["flat"][start[..., None] + ar].to(self.device).float()
            valid[..., 0] = True
            m = valid.to(self.device).float()
            mu, sd = self._stats(("group", k), heads)
            x = x.sub_(mu).div_(sd).mul_(m[..., None])
            out.append((g["ids"], x.flatten(0, 1), m.flatten(0, 1)))
        return out


class _TokenProjection(torch.autograd.Function):
    """x @ W' per (column, head) slice, (slices, B, L, hidden), for token states x that take no gradient. The weight
    gradient sums the tokens of each row first (one small product per row and slice, all in one batched call), then
    the rows: summed in one product over all B x L tokens of a slice, cuBLAS runs it on a handful of thread blocks."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return torch.einsum("gblw,ghw->gblh", x, W)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (x,) = ctx.saved_tensors
        G, B, L, width = x.shape
        per_row = torch.bmm(grad.reshape(G * B, L, -1).transpose(1, 2), x.reshape(G * B, L, width))
        return None, per_row.view(G, B, -1, width).sum(dim=1)


def _stacked_pools(heads: list[AttnHead], batch: list) -> torch.Tensor:
    """[z_c for all columns] of every head on its own rows, (heads, B, n_cols * width): each item of the batch (a
    column, or a block of columns) is scored for all its (column, head) pairs in one batched product of their stacked
    weights."""
    G, zs = len(heads), [None] * len(heads[0].score)
    for ids, x, m in batch:
        sc = [h.score[c] for c in ids for h in heads]  # column-major, as the batch
        W1 = torch.stack([s[0].weight for s in sc])
        b1 = torch.stack([s[0].bias for s in sc])
        w2 = torch.stack([s[2].weight[0] for s in sc])
        b2 = torch.stack([s[2].bias for s in sc])
        a = torch.tanh(_TokenProjection.apply(x, W1) + b1[:, None, None, :])
        s = (torch.einsum("gblh,gh->gbl", a, w2) + b2[:, None, :]).masked_fill(m == 0, float("-inf"))
        z = torch.einsum("gbl,gblw->gbw", torch.softmax(s, dim=2), x)
        for i, c in enumerate(ids):
            zs[c] = z[i * G : (i + 1) * G]
    return torch.cat(zs, dim=2)


def _padded(rows: list[np.ndarray]) -> np.ndarray:
    """The heads' row lists as one (heads, n) array, the shorter ones padded with their last row (never read)."""
    n = max(len(r) for r in rows)
    return np.stack([np.pad(r, (0, n - len(r)), mode="edge") for r in rows])


def _val_losses(heads, batcher: FoldBatcher, live: list[int], rows_va: list, T_va: list, loss_fn, device) -> dict:
    """Each live head's mean loss on its inner validation rows, summed over chunks of 512 rows as for one head."""
    chunk, key = 512, tuple(live)
    order = _padded([rows_va[g] for g in live])
    order_t = torch.as_tensor(order, device=device)
    sums = [torch.zeros((), dtype=torch.float64, device=device) for _ in live]
    with torch.no_grad():
        for i in range(0, order.shape[1], chunk):
            z = _stacked_pools(
                [heads[g] for g in live], batcher(order_t[:, i : i + chunk], order[:, i : i + chunk], key)
            )
            for j, g in enumerate(live):
                k = min(chunk, len(rows_va[g]) - i)
                if k > 0:
                    out = heads[g].out(heads[g].drop(z[j, :k]))
                    sums[j] += loss_fn(out.float(), T_va[g][i : i + k]).double() * k
    return {g: float(sums[j]) / max(len(rows_va[g]), 1) for j, g in enumerate(live)}


def _train_heads(
    batcher: FoldBatcher,
    folds: list[FoldData],
    n_cols: int,
    width: int,
    n_out: int,
    is_cls: bool,
    spec: AttnSpec,
    device,
) -> list[AttnHead]:
    """One head per fold, trained together: at each step every head takes the next batch of its own shuffled rows (the
    columns of all heads scored in one stacked product), and its own optimiser steps on its own loss; each head draws
    its init, its shuffles and its dropout masks from its own seed and stops on its own inner validation. So every head
    is the one training it alone gives, up to float rounding. The rows and targets of an epoch go to the device once.
    The init and the dropout masks come from each head's own generators, not from torch's global random state: they
    are the ones torch.manual_seed(seed) would give, and other threads drawing random numbers meanwhile change
    nothing."""
    loss_fn = nn.CrossEntropyLoss() if is_cls else nn.MSELoss()

    def to_t(a):
        if is_cls:
            return torch.as_tensor(a, dtype=torch.long, device=device)
        return torch.as_tensor(a, dtype=torch.float32, device=device).view(-1, 1)

    heads, streams, gens = [], [], []
    for f in folds:
        init = torch.Generator().manual_seed(f.seed)
        heads.append(new_head(n_cols, width, n_out, spec, device, init))
        # dropout masks: on the CPU the init's generator goes on, on a GPU the device's own (manual_seed seeds both)
        streams.append(init if device.type != "cuda" else torch.Generator(device).manual_seed(f.seed))
        gens.append(np.random.RandomState(f.seed))
    # one optimiser for every head: AdamW updates each parameter on its own, and skips a parameter without a gradient,
    # so a head that takes no step (its epoch is over) keeps its weights and moments as with an optimiser of its own
    opt = torch.optim.AdamW([p for h in heads for p in h.parameters()], lr=spec.lr, weight_decay=spec.weight_decay)
    rows_tr = [np.asarray(f.rows_tr, dtype=np.int64) for f in folds]
    rows_va = [np.asarray(f.rows_va, dtype=np.int64) for f in folds]
    T_va = [to_t(f.t_va) for f in folds]
    best, bad, best_state = [np.inf] * len(folds), [0] * len(folds), [None] * len(folds)
    live, bs = list(range(len(folds))), spec.batch_size
    for _ in range(spec.epochs):
        if not live:
            break
        key, perms = tuple(live), [gens[g].permutation(len(rows_tr[g])) for g in live]
        order = _padded([rows_tr[g][p] for g, p in zip(live, perms)])
        order_t = torch.as_tensor(order, device=device)
        T_ep = [to_t(np.asarray(folds[g].t_tr)[p]) for g, p in zip(live, perms)]
        for g in live:
            heads[g].train()
        for i in range(0, order.shape[1], bs):
            z = _stacked_pools([heads[g] for g in live], batcher(order_t[:, i : i + bs], order[:, i : i + bs], key))
            loss, stepped = 0.0, []
            for j, g in enumerate(live):
                k = min(bs, len(rows_tr[g]) - i)
                if k <= 0:  # this head's epoch has ended
                    continue
                out = heads[g].out(dropout(z[j, :k], spec.dropout, streams[g]))
                loss = loss + loss_fn(out.float(), T_ep[j][i : i + k])
                stepped.append(g)
            opt.zero_grad()
            loss.backward()
            for g in set(live) - set(stepped):  # in the stacked product but not in the loss: zero gradients, no step
                for p in heads[g].parameters():
                    p.grad = None
            opt.step()
        for g in live:
            heads[g].eval()
        vl = _val_losses(heads, batcher, live, rows_va, T_va, loss_fn, device)
        for g in list(live):
            if vl[g] < best[g] - 1e-5:
                best[g], bad[g] = vl[g], 0
                best_state[g] = {k: v.detach().clone() for k, v in heads[g].state_dict().items()}
            else:
                bad[g] += 1
                if bad[g] >= spec.patience:
                    live.remove(g)
    for g, state in enumerate(best_state):
        if state is not None:  # no finite validation loss: the last epoch's weights
            heads[g].load_state_dict(state)
    return heads


def _predict_heads(heads: list[AttnHead], batcher: FoldBatcher, rows: list[np.ndarray], is_cls: bool) -> list:
    """Each head's outputs (class probabilities, or values) on its own rows, all heads at once, 512 rows at a time."""
    chunk, key = 512, tuple(range(len(heads)))
    order = _padded([np.asarray(r, dtype=np.int64) for r in rows])
    order_t = torch.as_tensor(order, device=batcher.device)
    outs: list = [[] for _ in heads]
    for h in heads:
        h.eval()
    with torch.no_grad():
        for i in range(0, order.shape[1], chunk):
            z = _stacked_pools(heads, batcher(order_t[:, i : i + chunk], order[:, i : i + chunk], key))
            for j, h in enumerate(heads):
                k = min(chunk, len(rows[j]) - i)
                if k > 0:
                    o = h.out(h.drop(z[j, :k])).float()
                    outs[j].append((torch.softmax(o, dim=1) if is_cls else o).cpu().numpy())
    return [np.concatenate(o) if o else np.zeros((0, h.out.out_features)) for o, h in zip(outs, heads)]


def _by_stacks(stack: list[int], run) -> list:
    """run(stack): one result per head of the stack; a stack the device has no memory for is run in two halves (and
    so on): any stack gives every head the same result, so only the speed changes."""
    try:
        return run(stack)
    except torch.OutOfMemoryError:
        if len(stack) == 1:
            raise
    torch.cuda.empty_cache()
    return _by_stacks(stack[: len(stack) // 2], run) + _by_stacks(stack[len(stack) // 2 :], run)


def free_bytes(device: torch.device) -> int:
    """Memory of a CUDA device this process can use now: the device's free memory and the blocks this process's
    allocator holds unused."""
    return torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def _stacks(n_heads: int, states: dict, columns: list[str], width: int, spec: AttnSpec, device: torch.device):
    """The heads run together (trained, or predicting), in order, one stack after the other: as many per stack as keep
    one step's token states under the budget (STACK_BYTES, and on a GPU a quarter of the memory free when the stack
    starts, so a stack uses the memory that other work freed meanwhile). A stack's size changes only the speed: every
    head trains and predicts the same in any stack."""
    longest = [int(np.max(np.diff(states[c][1]))) if len(states[c][1]) > 1 else 1 for c in columns]
    tokens = sum(min(spec.max_tokens, next((b for b in LENGTH_BUCKETS if n <= b), n)) for n in longest)
    per_head = 4 * width * max(tokens, 1) * max(512, 3 * spec.batch_size)
    i = 0
    while i < n_heads:
        budget = STACK_BYTES if device.type != "cuda" else min(STACK_BYTES, free_bytes(device) // 4)
        size = int(np.clip(budget // per_head, 1, n_heads - i))
        yield list(range(i, i + size))
        i += size


class Attention:
    name = "attention"
    block = "attn:__all__"

    def __init__(self, spec: AttnSpec | None = None):
        self.spec = AttnSpec() if spec is None else spec

    def fit_transform(self, states: dict, columns: list[str], layer: int, ctx) -> dict:
        return fit_many([AttnJob(self, np.arange(len(ctx.y)), ctx)], states, columns, layer, ctx.device)[0][0]

    def transform(self, states: dict, device: torch.device) -> dict:
        """The mean of the fold heads' outputs on new rows (the heads run stacked)."""
        rows = np.arange(len(next(iter(states.values()))[2]))
        return self.apply(states, rows, device, token_bank(states, self.columns, device))

    def apply(self, states: dict, rows: np.ndarray, device: torch.device, bank: dict) -> dict:
        """transform's blocks for some rows of the states (positions), from a token bank of those states."""
        heads = []
        for state, _ in self.heads:
            heads.append(new_head(len(self.columns), self.width, self.n_out, self.spec, device))
            heads[-1].load_state_dict(state)

        def predict_stack(stack: list[int]) -> list:
            batcher = FoldBatcher(states, self.columns, [self.heads[i][1] for i in stack], device, bank)
            return _predict_heads([heads[i] for i in stack], batcher, [rows] * len(stack), self.task.is_cls)

        P = np.zeros((len(rows), self.n_out))
        for stack in _stacks(len(heads), states, self.columns, self.width, self.spec, device):
            for pred in _by_stacks(stack, predict_stack):
                P += pred / len(heads)
        return {self.block: class_columns(P, self.task, self.top)}


@dataclasses.dataclass
class AttnJob:
    """One fit's attention among several that read the same token states: the fit's rows as positions in those states,
    its context (the labels and part folds of its rows, relative to its rows) and the rows its heads are applied to
    after the fit (positions in the states, or None)."""

    attention: Attention
    positions: np.ndarray
    ctx: object
    apply: np.ndarray | None = None


def fit_many(jobs: list[AttnJob], states: dict, columns: list[str], layer: int, device: torch.device) -> list:
    """The attention of several fits that read the same token states, their heads trained together (in stacks, as the
    heads of one fit are): every head is the one its fit alone trains, up to float rounding. Fills each job's Attention
    as Attention.fit_transform does and returns, per job, (its out-of-fold blocks, its blocks of the `apply` rows (as
    transform gives them) or None)."""
    from sklearn.model_selection import train_test_split

    width = next(iter(states.values()))[0].shape[1]
    bank = token_bank(states, columns, device)
    folds, owned = [], []
    for job in jobs:
        att, ctx, pool = job.attention, job.ctx, np.asarray(job.positions)
        spec, y, task = att.spec, ctx.y, ctx.task
        att.layer, att.task, att.top, att.columns = layer, task, ctx.top, columns
        att.width, att.n_out = width, (task.n_classes if task.is_cls else 1)
        owned.append([])
        for k, (tr, te) in enumerate(ctx.folds):
            t_all = y[tr] if task.is_cls else targets(y[tr], task, ctx.seed)[:, 0]
            mu_sd = token_stats(bank, states, columns, pool[tr], device, ctx.seed + k)
            strat = y[tr] if task.is_cls and np.bincount(y[tr]).min() >= 2 else None
            try:
                i_tr, i_va = train_test_split(
                    np.arange(len(tr)), test_size=spec.inner_val, random_state=ctx.seed + k, stratify=strat
                )
            except ValueError:
                i_tr, i_va = train_test_split(np.arange(len(tr)), test_size=spec.inner_val, random_state=ctx.seed + k)
            owned[-1].append(len(folds))
            folds.append(
                FoldData(ctx.seed + k, mu_sd, pool[tr][i_tr], t_all[i_tr], pool[tr][i_va], t_all[i_va], pool[te])
            )
    groups: dict = {}  # heads that can share a stack: the same settings and outputs
    for job, mine in zip(jobs, owned):
        a = job.attention
        groups.setdefault((a.spec, a.n_out, a.task.is_cls), []).extend(mine)
    fitted: list = [None] * len(folds)
    for (spec, n_out, is_cls), members in groups.items():

        def fit_stack(stack: list[int], members=members, spec=spec, n_out=n_out, is_cls=is_cls) -> list:
            part = [folds[members[k]] for k in stack]  # the stack's heads trained together, then their held-out rows
            batcher = FoldBatcher(states, columns, [f.mu_sd for f in part], device, bank)
            heads = _train_heads(batcher, part, len(columns), width, n_out, is_cls, spec, device)
            return list(zip(heads, _predict_heads(heads, batcher, [f.rows_te for f in part], is_cls)))

        for stack in _stacks(len(members), states, columns, width, spec, device):
            for k, result in zip(stack, _by_stacks(stack, fit_stack)):
                fitted[members[k]] = result
    out = []
    for job, mine in zip(jobs, owned):
        att, ctx = job.attention, job.ctx
        oof = np.zeros((len(ctx.y), att.n_out))
        att.heads = []
        for (_, te), f in zip(ctx.folds, mine):
            model, pred = fitted[f]
            oof[te] = pred
            att.heads.append(({n: t.detach().cpu() for n, t in model.state_dict().items()}, folds[f].mu_sd))
        att.oof_metric = oof_metric(oof, ctx.y, ctx.task)
        applied = None if job.apply is None else att.apply(states, np.asarray(job.apply), device, bank)
        out.append(({att.block: class_columns(oof, ctx.task, ctx.top)}, applied))
    return out
