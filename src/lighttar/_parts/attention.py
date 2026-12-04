"""Attention part: a small attention head over the frozen token states of one encoder layer (8 by default).

Per text column c: s_t = v_c . tanh(W_c h_t), a = softmax over the cell's tokens, z_c = sum_t a_t h_t; then a linear
layer on [z_c for all columns]. Cross-fitted on the part folds; early stopping on an inner split of each fold's
training rows; new rows get the mean of the fold heads. The fold heads train together (their batches run through
one stacked product per column), each as it would train alone (up to float rounding)."""

from __future__ import annotations

import dataclasses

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


# ---------------------------------------------------------------------------------------- batches


def token_bank(states: dict, columns: list[str], device: torch.device) -> dict:
    """{col: (float16 token states as a tensor, offsets, row -> cell id)}; on the GPU when they fit in half of it."""
    bank = {}
    for col in columns:
        flat, off, uid = states[col]
        t = torch.from_numpy(np.ascontiguousarray(flat))
        if device.type == "cuda" and t.numel() * t.element_size() < 0.5 * torch.cuda.mem_get_info(device)[0]:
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


def _rng_state(device: torch.device) -> torch.Tensor:
    return torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()


def _set_rng_state(state: torch.Tensor, device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.set_rng_state(state, device)
    else:
        torch.set_rng_state(state)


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
    is the one training it alone gives, up to float rounding. The rows and targets of an epoch go to the device once."""
    loss_fn = nn.CrossEntropyLoss() if is_cls else nn.MSELoss()

    def to_t(a):
        if is_cls:
            return torch.as_tensor(a, dtype=torch.long, device=device)
        return torch.as_tensor(a, dtype=torch.float32, device=device).view(-1, 1)

    heads, streams, gens = [], [], []
    for f in folds:
        torch.manual_seed(f.seed)
        heads.append(AttnHead(n_cols, width, n_out, spec).to(device))
        streams.append(_rng_state(device))  # the head's dropout stream, where its seed left it
        gens.append(np.random.RandomState(f.seed))
    cpu_state = torch.get_rng_state()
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
                _set_rng_state(streams[g], device)
                out = heads[g].out(heads[g].drop(z[j, :k]))
                streams[g] = _rng_state(device)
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
    # the global random state as training the heads one after the other leaves it: the last head's
    torch.set_rng_state(cpu_state)
    _set_rng_state(streams[-1], device)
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


def _stacks(
    n_heads: int, states: dict, columns: list[str], width: int, spec: AttnSpec, device: torch.device
) -> list[list[int]]:
    """The heads run together (trained, or predicting), in order: as many per stack as keep one step's token states
    under the budget (STACK_BYTES, and a quarter of the free memory on a GPU). A stack's size changes only the speed:
    every head trains and predicts the same in any stack."""
    budget = STACK_BYTES
    if device.type == "cuda":
        budget = min(budget, torch.cuda.mem_get_info(device)[0] // 4)
    longest = [int(np.max(np.diff(states[c][1]))) if len(states[c][1]) > 1 else 1 for c in columns]
    tokens = sum(min(spec.max_tokens, next((b for b in LENGTH_BUCKETS if n <= b), n)) for n in longest)
    per_head = 4 * width * max(tokens, 1) * max(512, 3 * spec.batch_size)
    size = int(np.clip(budget // per_head, 1, n_heads))
    return [list(range(i, min(i + size, n_heads))) for i in range(0, n_heads, size)]


class Attention:
    name = "attention"
    block = "attn:__all__"

    def __init__(self, spec: AttnSpec | None = None):
        self.spec = AttnSpec() if spec is None else spec

    def fit_transform(self, states: dict, columns: list[str], layer: int, ctx) -> dict:
        from sklearn.model_selection import train_test_split

        spec, y, task, device = self.spec, ctx.y, ctx.task, ctx.device
        self.layer, self.task, self.top, self.columns = layer, task, ctx.top, columns
        width = next(iter(states.values()))[0].shape[1]
        self.width, self.n_out = width, (task.n_classes if task.is_cls else 1)
        pool = np.arange(len(y))
        oof = np.zeros((len(y), self.n_out))
        bank = token_bank(states, columns, device)
        folds = []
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
            folds.append(
                FoldData(ctx.seed + k, mu_sd, pool[tr][i_tr], t_all[i_tr], pool[tr][i_va], t_all[i_va], pool[te])
            )

        def fit_stack(stack: list[int]) -> list:  # the stack's heads trained together, then their held-out rows
            part = [folds[k] for k in stack]
            batcher = FoldBatcher(states, columns, [f.mu_sd for f in part], device, bank)
            heads = _train_heads(batcher, part, len(columns), width, self.n_out, task.is_cls, spec, device)
            return list(zip(heads, _predict_heads(heads, batcher, [f.rows_te for f in part], task.is_cls)))

        fitted = []
        for stack in _stacks(len(folds), states, columns, width, spec, device):
            fitted += _by_stacks(stack, fit_stack)
        self.heads = []
        for (_, te), f, (model, pred) in zip(ctx.folds, folds, fitted):
            oof[te] = pred
            self.heads.append(({n: t.detach().cpu() for n, t in model.state_dict().items()}, f.mu_sd))
        self.oof_metric = oof_metric(oof, y, task)
        return {self.block: class_columns(oof, task, ctx.top)}

    def transform(self, states: dict, device: torch.device) -> dict:
        """The mean of the fold heads' outputs on new rows (the heads run stacked)."""
        rows = np.arange(len(next(iter(states.values()))[2]))
        bank = token_bank(states, self.columns, device)
        heads = []
        for state, _ in self.heads:
            heads.append(AttnHead(len(self.columns), self.width, self.n_out, self.spec).to(device))
            heads[-1].load_state_dict(state)

        def predict_stack(stack: list[int]) -> list:
            batcher = FoldBatcher(states, self.columns, [self.heads[i][1] for i in stack], device, bank)
            return _predict_heads([heads[i] for i in stack], batcher, [rows] * len(stack), self.task.is_cls)

        P = np.zeros((len(rows), self.n_out))
        for stack in _stacks(len(heads), states, self.columns, self.width, self.spec, device):
            for pred in _by_stacks(stack, predict_stack):
                P += pred / len(heads)
        return {self.block: class_columns(P, self.task, self.top)}
