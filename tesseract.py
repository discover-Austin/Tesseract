import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(rms + self.eps)
        return x * self.weight


class FeedForward(nn.Module):
    def __init__(self, d_model: int, expansion: int = 4):
        super().__init__()
        hidden = expansion * d_model
        self.in_proj = nn.Linear(d_model, 2 * hidden)
        self.out_proj = nn.Linear(hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.in_proj(x).chunk(2, dim=-1)
        return self.out_proj(F.silu(a) * b)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool))
        scores = scores.float().masked_fill(~mask.view(1, 1, seq_len, seq_len), float("-inf"))
        attn = torch.softmax(scores, dim=-1).to(q.dtype)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)


class LocalSlidingAttention(nn.Module):
    """
    Correctness-first causal sliding-window attention.
    This still materializes an O(T^2) score tensor.
    Production should replace this with a FlashAttention-backed local kernel.
    """

    def __init__(self, d_model: int, n_heads: int, window: int):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _build_local_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        i = torch.arange(seq_len, device=device).unsqueeze(1)
        j = torch.arange(seq_len, device=device).unsqueeze(0)
        causal = j <= i
        local = (i - j) < self.window
        return causal & local

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = self._build_local_causal_mask(seq_len, x.device)
        scores = scores.float().masked_fill(~mask.view(1, 1, seq_len, seq_len), float("-inf"))
        attn = torch.softmax(scores, dim=-1).to(q.dtype)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)


class TesseractSSMBranch(nn.Module):
    """
    Correctness-first selective SSM branch.

    Recurrence per token:
        h_t = Abar_t * h_{t-1} + Bbar_t * x_in_t
        y_t = sum_n c_t * h_t + skip * x_in_t

    Shapes:
        x/u:   [B, T, D]
        h:     [B, D, N]
        lam:   [D, N]
        c_t:   [B, D, N]
    """

    def __init__(self, d_model: int, state_dim: int):
        super().__init__()
        self.d_model = d_model
        self.state_dim = state_dim

        self.x_proj = nn.Linear(d_model, d_model, bias=False)
        self.delta_proj = nn.Linear(d_model, d_model, bias=True)
        self.c_proj = nn.Linear(d_model, d_model * state_dim, bias=False)

        # Continuous-time decay: lam = -softplus(theta) < 0
        self.theta = nn.Parameter(torch.randn(d_model, state_dim) * 0.02)
        self.beta = nn.Parameter(torch.ones(d_model, state_dim))
        self.skip = nn.Parameter(torch.ones(d_model))

    def initial_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(batch_size, self.d_model, self.state_dim, device=device, dtype=dtype)

    def forward(
        self,
        u: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model = u.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {d_model}")

        if state is None:
            state = self.initial_state(bsz, u.device, u.dtype)
        if state.shape != (bsz, self.d_model, self.state_dim):
            raise ValueError(
                f"Expected state shape {(bsz, self.d_model, self.state_dim)}, got {tuple(state.shape)}"
            )

        lam = -F.softplus(self.theta) - 1e-4  # [D, N], strictly negative
        beta = self.beta  # [D, N]

        outputs: List[torch.Tensor] = []
        for t in range(seq_len):
            u_t = u[:, t, :]  # [B, D]
            x_in = self.x_proj(u_t)  # [B, D]
            delta = F.softplus(self.delta_proj(u_t)) + 1e-4  # [B, D]

            # Stable exponential discretization.
            Abar = torch.exp(delta.unsqueeze(-1) * lam.unsqueeze(0))  # [B, D, N]
            Bbar = beta.unsqueeze(0) * (1.0 - Abar) / (-lam.unsqueeze(0) + 1e-6)  # [B, D, N]
            q_t = Bbar * x_in.unsqueeze(-1)  # [B, D, N]

            # Affine recurrence. This is the scan-friendly core.
            state = Abar * state + q_t

            c_t = self.c_proj(u_t).view(bsz, self.d_model, self.state_dim)  # [B, D, N]
            y_t = torch.sum(c_t * state, dim=-1) + self.skip.unsqueeze(0) * x_in  # [B, D]
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)  # [B, T, D]
        return y, state


class TesseractBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        state_dim: int,
        local_window: int,
        attn_heads: int,
        mlp_expansion: int = 4,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.ssm = TesseractSSMBranch(d_model=d_model, state_dim=state_dim)
        self.local_attn = LocalSlidingAttention(d_model=d_model, n_heads=attn_heads, window=local_window)
        self.gate = nn.Linear(d_model, d_model)
        self.mix_out = nn.Linear(2 * d_model, d_model)

        self.norm2 = RMSNorm(d_model)
        self.mlp = FeedForward(d_model=d_model, expansion=mlp_expansion)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        u = self.norm1(x)
        y_ssm, new_state = self.ssm(u, state=state)
        y_attn = self.local_attn(u)

        g = torch.sigmoid(self.gate(u))
        mixed = self.mix_out(torch.cat([g * y_ssm, (1.0 - g) * y_attn], dim=-1))

        x = x + mixed
        x = x + self.mlp(self.norm2(x))
        return x, new_state


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_expansion: int = 4):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads)
        self.norm2 = RMSNorm(d_model)
        self.mlp = FeedForward(d_model=d_model, expansion=mlp_expansion)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TinyTesseractLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        state_dim: int,
        local_window: int,
        attn_heads: int,
        max_seq_len: int,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [
                TesseractBlock(
                    d_model=d_model,
                    state_dim=state_dim,
                    local_window=local_window,
                    attn_heads=attn_heads,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        states: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        bsz, seq_len = input_ids.shape
        if seq_len > self.max_seq_len:
            raise ValueError(f"seq_len {seq_len} exceeds max_seq_len {self.max_seq_len}")

        pos = torch.arange(seq_len, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos).unsqueeze(0)

        if states is None:
            states = [None] * len(self.blocks)
        if len(states) != len(self.blocks):
            raise ValueError("states must match number of blocks")

        new_states: List[torch.Tensor] = []
        for block, layer_state in zip(self.blocks, states):
            x, layer_state = block(x, state=layer_state)
            new_states.append(layer_state)

        logits = self.lm_head(self.norm_f(x))
        return logits, new_states


class TinyTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        max_seq_len: int,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model=d_model, n_heads=n_heads) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if seq_len > self.max_seq_len:
            raise ValueError(f"seq_len {seq_len} exceeds max_seq_len {self.max_seq_len}")

        pos = torch.arange(seq_len, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos).unsqueeze(0)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.norm_f(x))
        return logits


@dataclass
class BenchmarkResult:
    name: str
    params_millions: float
    avg_step_ms: float
    tokens_per_s: float
    peak_memory_mb: Optional[float]
    final_loss: float


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def next_token_loss(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
        target_ids[:, 1:].contiguous().view(-1),
    )


@torch.no_grad()
def smoke_forward_shapes() -> Dict[str, Tuple[int, ...]]:
    device = torch.device("cpu")
    vocab_size = 128
    batch = 2
    seq_len = 16
    d_model = 32
    n_layers = 2
    state_dim = 8
    heads = 4
    window = 8

    tesseract = TinyTesseractLM(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        state_dim=state_dim,
        local_window=window,
        attn_heads=heads,
        max_seq_len=64,
    ).to(device)

    transformer = TinyTransformerLM(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=heads,
        max_seq_len=64,
    ).to(device)

    input_ids = torch.randint(0, vocab_size, (batch, seq_len), device=device)
    t_logits, t_states = tesseract(input_ids)
    x_logits = transformer(input_ids)

    return {
        "tesseract_logits": tuple(t_logits.shape),
        "transformer_logits": tuple(x_logits.shape),
        "tesseract_state_layer0": tuple(t_states[0].shape),
    }


def smoke_backward() -> None:
    device = torch.device("cpu")
    vocab_size = 256
    batch = 2
    seq_len = 12

    model = TinyTesseractLM(
        vocab_size=vocab_size,
        d_model=48,
        n_layers=2,
        state_dim=8,
        local_window=8,
        attn_heads=4,
        max_seq_len=64,
    ).to(device)

    input_ids = torch.randint(0, vocab_size, (batch, seq_len), device=device)
    logits, _ = model(input_ids)
    loss = next_token_loss(logits, input_ids)
    loss.backward()

    for name, param in model.named_parameters():
        if param.grad is None:
            raise RuntimeError(f"Missing gradient for {name}")
        if not torch.isfinite(param.grad).all():
            raise RuntimeError(f"Non-finite gradient detected for {name}")


def benchmark_model(
    model: nn.Module,
    name: str,
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    steps: int = 10,
    warmup: int = 3,
    device: Optional[torch.device] = None,
) -> BenchmarkResult:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.train()

    inputs = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def one_step() -> float:
        optimizer.zero_grad(set_to_none=True)
        out = model(inputs)
        logits = out[0] if isinstance(out, tuple) else out
        loss = next_token_loss(logits, targets)
        loss.backward()
        optimizer.step()
        return float(loss.item())

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    for _ in range(warmup):
        one_step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    last_loss = 0.0
    for _ in range(steps):
        last_loss = one_step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    peak_memory_mb = None
    if device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    total_tokens = batch_size * seq_len * steps
    return BenchmarkResult(
        name=name,
        params_millions=count_parameters(model) / 1e6,
        avg_step_ms=(elapsed / steps) * 1000.0,
        tokens_per_s=total_tokens / elapsed,
        peak_memory_mb=peak_memory_mb,
        final_loss=last_loss,
    )


def example_benchmark_suite(device: Optional[torch.device] = None) -> List[BenchmarkResult]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab_size = 4096
    d_model = 128
    n_layers = 4
    heads = 4
    max_seq_len = 256

    tesseract = TinyTesseractLM(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        state_dim=16,
        local_window=64,
        attn_heads=heads,
        max_seq_len=max_seq_len,
    )
    transformer = TinyTransformerLM(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=heads,
        max_seq_len=max_seq_len,
    )

    results = [
        benchmark_model(
            tesseract,
            name="Tesseract-v0-ref",
            vocab_size=vocab_size,
            batch_size=8,
            seq_len=128,
            steps=8,
            warmup=2,
            device=device,
        ),
        benchmark_model(
            transformer,
            name="Transformer-ref",
            vocab_size=vocab_size,
            batch_size=8,
            seq_len=128,
            steps=8,
            warmup=2,
            device=device,
        ),
    ]
    return results


if __name__ == "__main__":
    print("Smoke forward shapes:", smoke_forward_shapes())
    smoke_backward()
    print("Backward smoke test: OK")
    for result in example_benchmark_suite():
        print(result)
