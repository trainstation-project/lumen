"""Data-parallel training of a small decoder-only transformer on arithmetic sequences.

Each process trains on its own batch and averages parameter gradients inside the compiled
step with ``lumen.distributed.all_reduce``.

Run with 2 processes (e.g. CPU or 2 CUDA GPUs):
    MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 WORLD_SIZE=2 RANK=0 LOCAL_RANK=0 \\
        python examples/training/ddp-example.py cuda &
    MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 WORLD_SIZE=2 RANK=1 LOCAL_RANK=1 \\
        python examples/training/ddp-example.py cuda &
    wait
"""

import os
import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from optim import AdamW  # noqa: E402

import lumen
import lumen.distributed as dist
import lumen.functional as F
from lumen.profiler import ProfilerActivity, profile, record_function, supported_activities


VOCAB, SEQ, DIM, HEADS, HIDDEN, LAYERS = 1984, 32, 640, 5, 256, 2
BATCH, DROPOUT = 32, 0
ACCUM = 1
LOG_EVERY = 50
PROFILED_STEPS = 10

DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cuda"
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 300

config = lumen.config.compiler
settings = dict(
    use_triton_backend=True,
    deterministic=True,
    split_k=False,
    fuse=True,
    fused_linear_cross_entropy_num_chunks=8,
    fused_linear_cross_entropy=True,
)
for name, value in settings.items():
    if hasattr(config, name):
        setattr(config, name, value)

dist.init_process_group()
RANK = dist.get_rank()
WORLD_SIZE = dist.get_world_size()
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", RANK))
TARGET_DEVICE = f"{DEVICE}:{LOCAL_RANK}" if DEVICE == "cuda" else DEVICE


class Embedding(lumen.nn.Module):
    """Token lookup plus learned position embeddings, flattened to ``[batch * seq, dim]``."""

    tokens: lumen.Tensor
    positions: lumen.Tensor

    def __call__(self, ids):
        batch, seq = ids.shape
        return (self.tokens[ids] + self.positions).reshape(batch * seq, self.tokens.shape[1])


class Attention(lumen.nn.Module):
    """Multi-head self-attention on ``[batch * seq, dim]``."""

    norm: lumen.Tensor
    wq: lumen.Tensor
    wk: lumen.Tensor
    wv: lumen.Tensor
    wo: lumen.Tensor

    def __call__(self, x, batch, dropout_p):
        tokens, dim = x.shape
        q, k, v = (
            F.matmul(x.bfloat16(), w.t().bfloat16(), accum_dtype="float32", output_dtype="bfloat16").reshape(
                batch, tokens // batch, HEADS, dim // HEADS
            )
            for w in (self.wq, self.wk, self.wv)
        )
        q = q.transpose(-2, -3)
        k = k.transpose(-2, -3)
        v = v.transpose(-2, -3)
        x = F.matmul(q, k.transpose(-1, -2), accum_dtype="float32", output_dtype="float32")
        x = F.softmax(x, dim=-1).to("bfloat16")
        x = F.matmul(x, v, accum_dtype="float32", output_dtype="bfloat16").transpose(-2, -3)
        return F.matmul(x.reshape(tokens, dim), self.wo.t().bfloat16(), "float32", "float32")


class MLP(lumen.nn.Module):
    """SwiGLU-style gated MLP on ``[batch * seq, dim]``."""

    norm: lumen.Tensor
    wg: lumen.Tensor
    wu: lumen.Tensor
    wd: lumen.Tensor

    def __call__(self, x):
        g = F.sigmoid(F.matmul(x, self.wg.t().bfloat16(), accum_dtype="float32", output_dtype="float32"))
        u = F.matmul(x, self.wu.t().bfloat16(), accum_dtype="float32", output_dtype="float32")
        return F.matmul((g * u).bfloat16(), self.wd.t().bfloat16(), "float32", "float32")


class Block(lumen.nn.Module):
    """Pre-norm attention and MLP blocks with residuals."""

    attn: Attention
    mlp: MLP

    def __call__(self, x, batch, dropout_p):
        r = x
        x = F.rms_norm(x.float(), x.size(-1), self.attn.norm).bfloat16()
        x = (r.float() + self.attn(x, batch, dropout_p)).bfloat16()
        r = x
        x = F.rms_norm(x.float(), x.size(-1), self.mlp.norm).bfloat16()
        x = (r.float() + self.mlp(x)).bfloat16()
        return x


class Transformer(lumen.nn.Module):
    """Embedding, stack of ``Block`` layers, final RMSNorm, and output head."""

    embed: Embedding
    layers: list
    norm: lumen.Tensor
    head: lumen.Tensor

    def __call__(self, ids, dropout_p=0.0):
        h = self.embed(ids).bfloat16()
        for layer in self.layers:
            h = layer(h, ids.shape[0], dropout_p)
        return F.rms_norm(h.float(), DIM, self.norm).bfloat16()


def cross_entropy(h, head, targets):
    """Mean cross-entropy of ``h @ head.t()`` against ``targets`` in float32."""
    logits = F.matmul(h, head.bfloat16().t(), "float32", "float32")
    return F.mean(F.cross_entropy(logits, targets.reshape(-1)))


def train_step(model, opt, x, y):
    """Forward, backward, DDP gradient all-reduce across all ranks, and AdamW update."""
    opt.zero_grad()
    for i in range(ACCUM):
        loss = cross_entropy(model(x[i], dropout_p=DROPOUT), model.head, y[i])
        loss.backward()

    for p in model.parameters():
        if p.grad is not None:
            p.grad = dist.all_reduce(p.grad) / WORLD_SIZE

    opt.step()
    return loss


def meta(*shape, dtype):
    return lumen.empty(list(shape), dtype, device="meta")


model = Transformer(
    embed=Embedding(meta(VOCAB, DIM, dtype=lumen.float32), meta(SEQ, DIM, dtype=lumen.float32)),
    layers=[
        Block(
            Attention(
                meta(DIM, dtype=lumen.float32),
                meta(DIM, DIM, dtype=lumen.float32),
                meta(DIM, DIM, dtype=lumen.float32),
                meta(DIM, DIM, dtype=lumen.float32),
                meta(DIM, DIM, dtype=lumen.float32),
            ),
            MLP(
                meta(DIM, dtype=lumen.float32),
                meta(HIDDEN, DIM, dtype=lumen.float32),
                meta(HIDDEN, DIM, dtype=lumen.float32),
                meta(DIM, HIDDEN, dtype=lumen.float32),
            ),
        )
        for _ in range(LAYERS)
    ],
    norm=meta(DIM, dtype=lumen.float32),
    head=meta(VOCAB, DIM, dtype=lumen.float32),
)
opt = AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

train_step = lumen.compile(train_step, device=TARGET_DEVICE)
train_step(model, opt, *[meta(ACCUM, BATCH, SEQ, dtype="int32")] * 2)

# Same initial weights on every rank; distinct data stream per rank.
init_rng = np.random.default_rng(0)


def init(name, shape):
    if len(shape) == 1:
        return np.ones(shape, np.float32)
    return (init_rng.standard_normal(shape) / np.sqrt(shape[1])).astype(np.float32)


model.load_state_dict({name: lumen.from_numpy(init(name, w.shape)) for name, w in model.named_parameters()})

data_rng = np.random.default_rng(1000 + RANK)


def batch():
    start = data_rng.integers(0, VOCAB, (BATCH, 1))
    step = data_rng.integers(1, VOCAB, (BATCH, 1))
    seq = ((start + step * np.arange(SEQ + 1)) % VOCAB).astype(np.int32)
    x, y = np.ascontiguousarray(seq[:, :-1]), np.ascontiguousarray(seq[:, 1:])
    return lumen.from_numpy(x), lumen.from_numpy(y)


def microbatches():
    xs, ys = zip(*(batch() for _ in range(ACCUM)))
    return tuple(lumen.from_numpy(np.stack([lumen.to_numpy(t) for t in ts])) for ts in (xs, ys))


for step in range(STEPS + 1):
    loss = train_step(model, opt, *microbatches())
    if RANK == 0 and (step % LOG_EVERY == 0 or step == STEPS):
        print(f"step {step:4d} | loss {float(lumen.to_numpy(loss.to('cpu'))):.4f}", flush=True)

batches = [microbatches() for _ in range(PROFILED_STEPS)]
synchronize = getattr(lumen, DEVICE).synchronize
synchronize()
dist.barrier()
activities = [
    a for a in dict.fromkeys([ProfilerActivity.CPU, ProfilerActivity(DEVICE)]) if a in supported_activities()
]
with profile(activities=activities, record_shapes=True) as prof:
    for x, y in batches:
        with record_function("train step"):
            train_step(model, opt, x, y)
    synchronize()
if RANK == 0:
    print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=20), flush=True)
    prof.export_chrome_trace("ddp_trace.json")
    print("wrote ddp_trace.json", flush=True)
    train_step.dump_graph("ddp_graph.html")
    print("wrote ddp_graph.html", flush=True)

dist.destroy_process_group()
