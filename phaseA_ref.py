"""
Tesseract V0 Phase A Reference

PyTorch install:

CPU-only:
    pip install torch --index-url https://download.pytorch.org/whl/cpu

CUDA 12.1:
    pip install torch --index-url https://download.pytorch.org/whl/cu121

CUDA 12.4:
    pip install torch --index-url https://download.pytorch.org/whl/cu124

Verify:
    python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
"""

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:
    raise ImportError(
        "PyTorch is not installed. Install it with one of:\n"
        "  CPU-only:  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
        "  CUDA 12.1: pip install torch --index-url https://download.pytorch.org/whl/cu121\n"
        "  CUDA 12.4: pip install torch --index-url https://download.pytorch.org/whl/cu124"
    ) from exc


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

    Full forward still materializes an O(T^2) score tensor.
    Step mode uses an append-and-truncate sliding KV cache.
    Production should replace full forward with a FlashAttention-backed local kernel.
    """

    def __init__(self, d_model: int, n_heads: int, window: int):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if window <= 0:
            raise ValueError("window must be > 0")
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

    def _project_qkv(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.dim() != 3:
            raise ValueError("Expected x with shape [B, T, D]")
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        return q, k, v

    def init_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        shape = (batch_size, self.n_heads, 0, self.head_dim)
        return {
            "k": torch.empty(shape, device=device, dtype=dtype),
            "v": torch.empty(shape, device=device, dtype=dtype),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q, k, v = self._project_qkv(x)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = self._build_local_causal_mask(seq_len, x.device)
        scores = scores.float().masked_fill(~mask.view(1, 1, seq_len, seq_len), float("-inf"))
        attn = torch.softmax(scores, dim=-1).to(q.dtype)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)

    def step(
        self,
        x_t: torch.Tensor,
        cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if x_t.dim() != 2:
            raise ValueError("Expected x_t with shape [B, D]")
        bsz, d_model = x_t.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {d_model}")

        if cache is None:
            cache = self.init_cache(bsz, x_t.device, x_t.dtype)

        q, k_new, v_new = self._project_qkv(x_t.unsqueeze(1))
        k_cache = torch.cat([cache["k"], k_new], dim=2)
        v_cache = torch.cat([cache["v"], v_new], dim=2)
        k_cache = k_cache[:, :, -self.window :, :]
        v_cache = v_cache[:, :, -self.window :, :]

        scores = torch.matmul(q, k_cache.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.matmul(attn, v_cache)
        out = out.transpose(1, 2).contiguous().view(bsz, self.d_model)
        out = self.out_proj(out)

        new_cache = {"k": k_cache, "v": v_cache}
        return out, new_cache


class TesseractSSMBranch(nn.Module):
    """
    Correctness-first selective SSM branch.

    Token recurrence:
        h_t = Abar_t * h_{t-1} + q_t
        y_t = sum_n c_t * h_t + skip * x_in_t

    Shapes:
        u/x:   [B, T, D]
        h:     [B, D, N]
        lam:   [D, N]
        c_t:   [B, D, N]

    The key Phase-B contract is emit_affine(), which exposes the scan-friendly
    affine recurrence terms explicitly for the full sequence.
    """

    def __init__(self, d_model: int, state_dim: int):
        super().__init__()
        self.d_model = d_model
        self.state_dim = state_dim

        self.x_proj = nn.Linear(d_model, d_model, bias=False)
        self.delta_proj = nn.Linear(d_model, d_model, bias=True)
        self.c_proj = nn.Linear(d_model, d_model * state_dim, bias=False)

        self.theta = nn.Parameter(torch.randn(d_model, state_dim) * 0.02)
        self.beta = nn.Parameter(torch.ones(d_model, state_dim))
        self.skip = nn.Parameter(torch.ones(d_model))

    def initial_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(batch_size, self.d_model, self.state_dim, device=device, dtype=dtype)

    @staticmethod
    def compose_affine(
        A2: torch.Tensor,
        q2: torch.Tensor,
        A1: torch.Tensor,
        q1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return A2 * A1, q2 + A2 * q1

    def emit_affine(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if u.dim() != 3:
            raise ValueError("Expected u with shape [B, T, D]")
        bsz, seq_len, d_model = u.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {d_model}")

        lam = -F.softplus(self.theta) - 1e-4
        beta = self.beta

        x_in = self.x_proj(u)
        delta = F.softplus(self.delta_proj(u)) + 1e-4
        Abar = torch.exp(delta.unsqueeze(-1) * lam.unsqueeze(0).unsqueeze(0))
        Bbar = beta.unsqueeze(0).unsqueeze(0) * (1.0 - Abar) / (-lam.unsqueeze(0).unsqueeze(0) + 1e-6)
        q = Bbar * x_in.unsqueeze(-1)
        c = self.c_proj(u).view(bsz, seq_len, self.d_model, self.state_dim)
        return Abar, q, c, x_in

    def reduce_affine_sequence(self, A_seq: torch.Tensor, q_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if A_seq.dim() != 4 or q_seq.dim() != 4:
            raise ValueError("Expected A_seq and q_seq with shape [B, T, D, N]")
        A_acc = torch.ones_like(A_seq[:, 0])
        q_acc = torch.zeros_like(q_seq[:, 0])
        for t in range(A_seq.size(1)):
            A_acc, q_acc = self.compose_affine(A_seq[:, t], q_seq[:, t], A_acc, q_acc)
        return A_acc, q_acc

    def summarize_chunks(
        self,
        Abar: torch.Tensor,
        q: torch.Tensor,
        chunk_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        A_chunks: List[torch.Tensor] = []
        q_chunks: List[torch.Tensor] = []
        seq_len = Abar.size(1)
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            A_chunk, q_chunk = self.reduce_affine_sequence(Abar[:, start:end], q[:, start:end])
            A_chunks.append(A_chunk)
            q_chunks.append(q_chunk)
        return torch.stack(A_chunks, dim=1), torch.stack(q_chunks, dim=1)

    def forward_from_affine(
        self,
        Abar: torch.Tensor,
        q: torch.Tensor,
        c: torch.Tensor,
        x_in: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model, state_dim = Abar.shape
        if d_model != self.d_model or state_dim != self.state_dim:
            raise ValueError("Affine tensors do not match module geometry")

        if state is None:
            state = self.initial_state(bsz, Abar.device, Abar.dtype)
        if state.shape != (bsz, self.d_model, self.state_dim):
            raise ValueError(
                f"Expected state shape {(bsz, self.d_model, self.state_dim)}, got {tuple(state.shape)}"
            )

        outputs: List[torch.Tensor] = []
        for t in range(seq_len):
            state = Abar[:, t] * state + q[:, t]
            y_t = torch.sum(c[:, t] * state, dim=-1) + self.skip.unsqueeze(0) * x_in[:, t]
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)
        return y, state

    def forward_from_prefix_scan(
        self,
        Abar: torch.Tensor,
        q: torch.Tensor,
        c: torch.Tensor,
        x_in: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model, state_dim = Abar.shape
        if d_model != self.d_model or state_dim != self.state_dim:
            raise ValueError("Affine tensors do not match module geometry")

        if state is None:
            state0 = self.initial_state(bsz, Abar.device, Abar.dtype)
        else:
            state0 = state
        if state0.shape != (bsz, self.d_model, self.state_dim):
            raise ValueError(
                f"Expected state shape {(bsz, self.d_model, self.state_dim)}, got {tuple(state0.shape)}"
            )

        A_prefix = torch.ones_like(state0)
        q_prefix = torch.zeros_like(state0)
        outputs: List[torch.Tensor] = []
        for t in range(seq_len):
            A_prefix, q_prefix = self.compose_affine(Abar[:, t], q[:, t], A_prefix, q_prefix)
            state_t = A_prefix * state0 + q_prefix
            y_t = torch.sum(c[:, t] * state_t, dim=-1) + self.skip.unsqueeze(0) * x_in[:, t]
            outputs.append(y_t)

        final_state = A_prefix * state0 + q_prefix
        y = torch.stack(outputs, dim=1)
        return y, final_state

    def forward_from_chunked_affine(
        self,
        Abar: torch.Tensor,
        q: torch.Tensor,
        c: torch.Tensor,
        x_in: torch.Tensor,
        chunk_size: int,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")

        bsz, seq_len, d_model, state_dim = Abar.shape
        if d_model != self.d_model or state_dim != self.state_dim:
            raise ValueError("Affine tensors do not match module geometry")

        if state is None:
            carry_state = self.initial_state(bsz, Abar.device, Abar.dtype)
        else:
            carry_state = state
        if carry_state.shape != (bsz, self.d_model, self.state_dim):
            raise ValueError(
                f"Expected state shape {(bsz, self.d_model, self.state_dim)}, got {tuple(carry_state.shape)}"
            )

        outputs: List[torch.Tensor] = []
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            A_local = torch.ones_like(carry_state)
            q_local = torch.zeros_like(carry_state)
            for t in range(start, end):
                A_local, q_local = self.compose_affine(Abar[:, t], q[:, t], A_local, q_local)
                state_t = A_local * carry_state + q_local
                y_t = torch.sum(c[:, t] * state_t, dim=-1) + self.skip.unsqueeze(0) * x_in[:, t]
                outputs.append(y_t)
            carry_state = A_local * carry_state + q_local

        y = torch.stack(outputs, dim=1)
        return y, carry_state

    def step(
        self,
        u_t: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if u_t.dim() != 2:
            raise ValueError("Expected u_t with shape [B, D]")
        bsz, d_model = u_t.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {d_model}")

        if state is None:
            state = self.initial_state(bsz, u_t.device, u_t.dtype)
        if state.shape != (bsz, self.d_model, self.state_dim):
            raise ValueError(
                f"Expected state shape {(bsz, self.d_model, self.state_dim)}, got {tuple(state.shape)}"
            )

        lam = -F.softplus(self.theta) - 1e-4
        beta = self.beta

        x_in = self.x_proj(u_t)
        delta = F.softplus(self.delta_proj(u_t)) + 1e-4
        Abar = torch.exp(delta.unsqueeze(-1) * lam.unsqueeze(0))
        Bbar = beta.unsqueeze(0) * (1.0 - Abar) / (-lam.unsqueeze(0) + 1e-6)
        q_t = Bbar * x_in.unsqueeze(-1)

        state = Abar * state + q_t
        c_t = self.c_proj(u_t).view(bsz, self.d_model, self.state_dim)
        y_t = torch.sum(c_t * state, dim=-1) + self.skip.unsqueeze(0) * x_in
        return y_t, state

    def forward(
        self,
        u: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        Abar, q, c, x_in = self.emit_affine(u)
        return self.forward_from_affine(Abar, q, c, x_in, state=state)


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.norm1(x)
        y_ssm, _ = self.ssm(u, state=None)
        y_attn = self.local_attn(u)

        g = torch.sigmoid(self.gate(u))
        mixed = self.mix_out(torch.cat([g * y_ssm, (1.0 - g) * y_attn], dim=-1))

        x = x + mixed
        x = x + self.mlp(self.norm2(x))
        return x

    def forward_chunked(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        attn_cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if x.dim() != 3:
            raise ValueError("Expected x with shape [B, T, D]")
        outputs: List[torch.Tensor] = []
        new_state = state
        new_cache = attn_cache
        for t in range(x.size(1)):
            x_t, new_state, new_cache = self.step(x[:, t], state=new_state, attn_cache=new_cache)
            outputs.append(x_t)
        return torch.stack(outputs, dim=1), new_state, new_cache

    def step(
        self,
        x_t: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        attn_cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if x_t.dim() != 2:
            raise ValueError("Expected x_t with shape [B, D]")
        u_t = self.norm1(x_t)
        y_ssm_t, new_state = self.ssm.step(u_t, state=state)
        y_attn_t, new_cache = self.local_attn.step(u_t, cache=attn_cache)

        g_t = torch.sigmoid(self.gate(u_t))
        mixed = self.mix_out(torch.cat([g_t * y_ssm_t, (1.0 - g_t) * y_attn_t], dim=-1))

        x_t = x_t + mixed
        x_t = x_t + self.mlp(self.norm2(x_t))
        return x_t, new_state, new_cache


class PureSSMBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        state_dim: int,
        mlp_expansion: int = 4,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.ssm = TesseractSSMBranch(d_model=d_model, state_dim=state_dim)
        self.norm2 = RMSNorm(d_model)
        self.mlp = FeedForward(d_model=d_model, expansion=mlp_expansion)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y_ssm, new_state = self.ssm(self.norm1(x), state=state)
        x = x + y_ssm
        x = x + self.mlp(self.norm2(x))
        return x, new_state

    def step(
        self,
        x_t: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y_ssm_t, new_state = self.ssm.step(self.norm1(x_t), state=state)
        x_t = x_t + y_ssm_t
        x_t = x_t + self.mlp(self.norm2(x_t))
        return x_t, new_state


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

    def _embed(self, input_ids: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        if input_ids.dim() != 2:
            raise ValueError("Expected input_ids with shape [B, T]")
        _, seq_len = input_ids.shape
        if position_offset + seq_len > self.max_seq_len:
            raise ValueError(
                f"Requested positions [{position_offset}, {position_offset + seq_len}) exceed max_seq_len {self.max_seq_len}"
            )
        pos = torch.arange(position_offset, position_offset + seq_len, device=input_ids.device)
        return self.tok_emb(input_ids) + self.pos_emb(pos).unsqueeze(0)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_offset: int = 0,
    ) -> torch.Tensor:
        _, seq_len = input_ids.shape
        if seq_len + position_offset > self.max_seq_len:
            raise ValueError(f"seq_len {seq_len} with offset {position_offset} exceeds max_seq_len {self.max_seq_len}")

        x = self._embed(input_ids, position_offset=position_offset)
        for block in self.blocks:
            x = block(x)

        logits = self.lm_head(self.norm_f(x))
        return logits

    def forward_chunked(
        self,
        input_ids: torch.Tensor,
        states: Optional[List[Optional[torch.Tensor]]] = None,
        attn_caches: Optional[List[Optional[Dict[str, torch.Tensor]]]] = None,
        position_offset: int = 0,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[Dict[str, torch.Tensor]]]:
        _, seq_len = input_ids.shape
        if seq_len + position_offset > self.max_seq_len:
            raise ValueError(f"seq_len {seq_len} with offset {position_offset} exceeds max_seq_len {self.max_seq_len}")

        x = self._embed(input_ids, position_offset=position_offset)

        if states is None:
            states = [None] * len(self.blocks)
        if attn_caches is None:
            attn_caches = [None] * len(self.blocks)
        if len(states) != len(self.blocks) or len(attn_caches) != len(self.blocks):
            raise ValueError("states and attn_caches must match number of blocks")

        new_states: List[torch.Tensor] = []
        new_caches: List[Dict[str, torch.Tensor]] = []
        for block, layer_state, layer_cache in zip(self.blocks, states, attn_caches):
            x, layer_state, layer_cache = block.forward_chunked(x, state=layer_state, attn_cache=layer_cache)
            new_states.append(layer_state)
            new_caches.append(layer_cache)

        logits = self.lm_head(self.norm_f(x))
        return logits, new_states, new_caches

    def step(
        self,
        input_ids_t: torch.Tensor,
        states: Optional[List[Optional[torch.Tensor]]] = None,
        attn_caches: Optional[List[Optional[Dict[str, torch.Tensor]]]] = None,
        position_offset: int = 0,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[Dict[str, torch.Tensor]]]:
        if input_ids_t.dim() == 2:
            if input_ids_t.size(1) != 1:
                raise ValueError("If input_ids_t is rank-2, expected shape [B, 1]")
            input_ids_t = input_ids_t[:, 0]
        if input_ids_t.dim() != 1:
            raise ValueError("Expected input_ids_t with shape [B] or [B, 1]")

        if position_offset >= self.max_seq_len:
            raise ValueError(f"position_offset {position_offset} exceeds max_seq_len {self.max_seq_len}")

        x_t = self.tok_emb(input_ids_t) + self.pos_emb.weight[position_offset].unsqueeze(0)

        if states is None:
            states = [None] * len(self.blocks)
        if attn_caches is None:
            attn_caches = [None] * len(self.blocks)
        if len(states) != len(self.blocks) or len(attn_caches) != len(self.blocks):
            raise ValueError("states and attn_caches must match number of blocks")

        new_states: List[torch.Tensor] = []
        new_caches: List[Dict[str, torch.Tensor]] = []
        for block, layer_state, layer_cache in zip(self.blocks, states, attn_caches):
            x_t, layer_state, layer_cache = block.step(x_t, state=layer_state, attn_cache=layer_cache)
            new_states.append(layer_state)
            new_caches.append(layer_cache)

        logits = self.lm_head(self.norm_f(x_t)).unsqueeze(1)
        return logits, new_states, new_caches


class TinyPureSSMLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        state_dim: int,
        max_seq_len: int,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([PureSSMBlock(d_model=d_model, state_dim=state_dim) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def _embed(self, input_ids: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        if input_ids.dim() != 2:
            raise ValueError("Expected input_ids with shape [B, T]")
        _, seq_len = input_ids.shape
        if position_offset + seq_len > self.max_seq_len:
            raise ValueError(
                f"Requested positions [{position_offset}, {position_offset + seq_len}) exceed max_seq_len {self.max_seq_len}"
            )
        pos = torch.arange(position_offset, position_offset + seq_len, device=input_ids.device)
        return self.tok_emb(input_ids) + self.pos_emb(pos).unsqueeze(0)

    def forward(
        self,
        input_ids: torch.Tensor,
        states: Optional[List[Optional[torch.Tensor]]] = None,
        position_offset: int = 0,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        _, seq_len = input_ids.shape
        if seq_len + position_offset > self.max_seq_len:
            raise ValueError(f"seq_len {seq_len} with offset {position_offset} exceeds max_seq_len {self.max_seq_len}")

        x = self._embed(input_ids, position_offset=position_offset)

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

    def step(
        self,
        input_ids_t: torch.Tensor,
        states: Optional[List[Optional[torch.Tensor]]] = None,
        position_offset: int = 0,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if input_ids_t.dim() == 2:
            if input_ids_t.size(1) != 1:
                raise ValueError("If input_ids_t is rank-2, expected shape [B, 1]")
            input_ids_t = input_ids_t[:, 0]
        if input_ids_t.dim() != 1:
            raise ValueError("Expected input_ids_t with shape [B] or [B, 1]")

        if position_offset >= self.max_seq_len:
            raise ValueError(f"position_offset {position_offset} exceeds max_seq_len {self.max_seq_len}")

        x_t = self.tok_emb(input_ids_t) + self.pos_emb.weight[position_offset].unsqueeze(0)

        if states is None:
            states = [None] * len(self.blocks)
        if len(states) != len(self.blocks):
            raise ValueError("states must match number of blocks")

        new_states: List[torch.Tensor] = []
        for block, layer_state in zip(self.blocks, states):
            x_t, layer_state = block.step(x_t, state=layer_state)
            new_states.append(layer_state)

        logits = self.lm_head(self.norm_f(x_t)).unsqueeze(1)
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

    def forward(self, input_ids: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        _, seq_len = input_ids.shape
        if seq_len + position_offset > self.max_seq_len:
            raise ValueError(f"seq_len {seq_len} with offset {position_offset} exceeds max_seq_len {self.max_seq_len}")

        pos = torch.arange(position_offset, position_offset + seq_len, device=input_ids.device)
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


@dataclass
class DecodeBenchmarkResult:
    name: str
    params_millions: float
    prompt_len: int
    gen_len: int
    prefill_ms: float
    decode_ms: float
    end_to_end_ms: float
    decode_tokens_per_s: float
    end_to_end_tokens_per_s: float
    peak_memory_mb: Optional[float]


@dataclass
class ValidationCheckResult:
    tier: str
    name: str
    passed: bool
    metric: Optional[float] = None
    detail: Optional[Any] = None
    error: Optional[str] = None


@dataclass
class ValidationReport:
    passed: bool
    phase_a_ready: bool
    by_tier: Dict[str, Dict[str, int]]
    checks: List[ValidationCheckResult]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def next_token_loss(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    if logits.size(1) < 2 or input_ids.size(1) < 2:
        raise ValueError("next_token_loss requires sequence length >= 2")
    return F.cross_entropy(
        logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
        input_ids[:, 1:].contiguous().view(-1),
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

    pure_ssm = TinyPureSSMLM(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        state_dim=state_dim,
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
    t_logits = tesseract(input_ids)
    s_logits, s_states = pure_ssm(input_ids)
    x_logits = transformer(input_ids)
    step_logits, step_states, step_caches = tesseract.step(input_ids[:, 0], position_offset=0)

    return {
        "tesseract_logits": tuple(t_logits.shape),
        "pure_ssm_logits": tuple(s_logits.shape),
        "transformer_logits": tuple(x_logits.shape),
        "tesseract_step_state_layer0": tuple(step_states[0].shape),
        "pure_ssm_state_layer0": tuple(s_states[0].shape),
        "tesseract_step_logits": tuple(step_logits.shape),
        "tesseract_step_cache_k_layer0": tuple(step_caches[0]["k"].shape),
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
    logits = model(input_ids)
    loss = next_token_loss(logits, input_ids)
    loss.backward()

    for name, param in model.named_parameters():
        if param.grad is None:
            raise RuntimeError(f"Missing gradient for {name}")
        if not torch.isfinite(param.grad).all():
            raise RuntimeError(f"Non-finite gradient detected for {name}")


@torch.no_grad()
def test_local_attention_full_vs_step() -> float:
    device = torch.device("cpu")
    attn = LocalSlidingAttention(d_model=32, n_heads=4, window=6).to(device)
    x = torch.randn(2, 13, 32, device=device)

    y_full = attn(x)
    cache = None
    outputs = []
    for t in range(x.size(1)):
        y_t, cache = attn.step(x[:, t], cache=cache)
        outputs.append(y_t)
    y_step = torch.stack(outputs, dim=1)

    max_diff = float((y_full - y_step).abs().max().item())
    if max_diff > 1e-5:
        raise RuntimeError(f"Local attention full-vs-step equivalence failed, max_diff={max_diff}")
    return max_diff


@torch.no_grad()
def test_local_attention_invalid_window_guard() -> str:
    try:
        LocalSlidingAttention(d_model=32, n_heads=4, window=0)
    except ValueError as exc:
        return str(exc)
    raise RuntimeError("Expected LocalSlidingAttention(window=0) to raise ValueError")


@torch.no_grad()
def test_ssm_affine_equivalence() -> float:
    device = torch.device("cpu")
    branch = TesseractSSMBranch(d_model=24, state_dim=6).to(device)
    u = torch.randn(2, 11, 24, device=device)

    y_direct, state_direct = branch(u)
    Abar, q, c, x_in = branch.emit_affine(u)
    y_affine, state_affine = branch.forward_from_affine(Abar, q, c, x_in)

    max_diff = max(
        float((y_direct - y_affine).abs().max().item()),
        float((state_direct - state_affine).abs().max().item()),
    )
    if max_diff > 1e-5:
        raise RuntimeError(f"SSM affine equivalence failed, max_diff={max_diff}")
    return max_diff


@torch.no_grad()
def test_ssm_prefix_scan_equivalence() -> float:
    device = torch.device("cpu")
    branch = TesseractSSMBranch(d_model=24, state_dim=6).to(device)
    u = torch.randn(2, 11, 24, device=device)

    Abar, q, c, x_in = branch.emit_affine(u)
    y_ref, s_ref = branch.forward_from_affine(Abar, q, c, x_in)
    y_scan, s_scan = branch.forward_from_prefix_scan(Abar, q, c, x_in)

    max_diff = max(
        float((y_ref - y_scan).abs().max().item()),
        float((s_ref - s_scan).abs().max().item()),
    )
    if max_diff > 1e-5:
        raise RuntimeError(f"SSM prefix-scan equivalence failed, max_diff={max_diff}")
    return max_diff


@torch.no_grad()
def test_ssm_chunked_scan_equivalence(chunk_size: int = 4) -> float:
    device = torch.device("cpu")
    branch = TesseractSSMBranch(d_model=24, state_dim=6).to(device)
    u = torch.randn(2, 17, 24, device=device)

    Abar, q, c, x_in = branch.emit_affine(u)
    y_ref, s_ref = branch.forward_from_affine(Abar, q, c, x_in)
    y_chunk, s_chunk = branch.forward_from_chunked_affine(Abar, q, c, x_in, chunk_size=chunk_size)

    max_diff = max(
        float((y_ref - y_chunk).abs().max().item()),
        float((s_ref - s_chunk).abs().max().item()),
    )
    if max_diff > 1e-5:
        raise RuntimeError(f"SSM chunked-scan equivalence failed, max_diff={max_diff}")
    return max_diff


@torch.no_grad()
def test_ssm_chunk_summary_transition(chunk_size: int = 4) -> float:
    device = torch.device("cpu")
    branch = TesseractSSMBranch(d_model=16, state_dim=5).to(device)
    u = torch.randn(2, 15, 16, device=device)
    init_state = torch.randn(2, 16, 5, device=device)

    Abar, q, _, _ = branch.emit_affine(u)
    A_chunks, q_chunks = branch.summarize_chunks(Abar, q, chunk_size=chunk_size)

    carry = init_state.clone()
    max_diff = 0.0
    chunk_idx = 0
    for start in range(0, u.size(1), chunk_size):
        end = min(start + chunk_size, u.size(1))
        direct = carry.clone()
        for t in range(start, end):
            direct = Abar[:, t] * direct + q[:, t]
        summarized = A_chunks[:, chunk_idx] * carry + q_chunks[:, chunk_idx]
        max_diff = max(max_diff, float((direct - summarized).abs().max().item()))
        carry = direct
        chunk_idx += 1

    if max_diff > 1e-5:
        raise RuntimeError(f"SSM chunk-summary transition failed, max_diff={max_diff}")
    return max_diff


@torch.no_grad()
def test_ssm_full_vs_step() -> float:
    device = torch.device("cpu")
    branch = TesseractSSMBranch(d_model=20, state_dim=5).to(device)
    u = torch.randn(3, 9, 20, device=device)

    y_full, state_full = branch(u)
    state_step = None
    outputs = []
    for t in range(u.size(1)):
        y_t, state_step = branch.step(u[:, t], state=state_step)
        outputs.append(y_t)
    y_step = torch.stack(outputs, dim=1)

    max_diff = max(
        float((y_full - y_step).abs().max().item()),
        float((state_full - state_step).abs().max().item()),
    )
    if max_diff > 1e-5:
        raise RuntimeError(f"SSM full-vs-step equivalence failed, max_diff={max_diff}")
    return max_diff


@torch.no_grad()
def run_tesseract_chunked(
    model: TinyTesseractLM,
    input_ids: torch.Tensor,
    chunk_size: int,
) -> Tuple[torch.Tensor, List[torch.Tensor], List[Dict[str, torch.Tensor]]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    states: List[Optional[torch.Tensor]] = [None] * len(model.blocks)
    caches: List[Optional[Dict[str, torch.Tensor]]] = [None] * len(model.blocks)
    logits_out: List[torch.Tensor] = []
    position = 0

    for start in range(0, input_ids.size(1), chunk_size):
        chunk = input_ids[:, start : start + chunk_size]
        for t in range(chunk.size(1)):
            logits_t, states, caches = model.step(
                chunk[:, t],
                states=states,
                attn_caches=caches,
                position_offset=position,
            )
            logits_out.append(logits_t)
            position += 1

    return torch.cat(logits_out, dim=1), states, caches


@torch.no_grad()
def run_pure_ssm_chunked(
    model: TinyPureSSMLM,
    input_ids: torch.Tensor,
    chunk_size: int,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    states: List[Optional[torch.Tensor]] = [None] * len(model.blocks)
    logits_out: List[torch.Tensor] = []
    position = 0

    for start in range(0, input_ids.size(1), chunk_size):
        chunk = input_ids[:, start : start + chunk_size]
        for t in range(chunk.size(1)):
            logits_t, states = model.step(chunk[:, t], states=states, position_offset=position)
            logits_out.append(logits_t)
            position += 1

    return torch.cat(logits_out, dim=1), states


@torch.no_grad()
def test_tesseract_forward_chunked_vs_step_schedule_equivalence(
    chunk_size: int = 5,
    atol: float = 2e-5,
    rtol: float = 1e-5,
) -> float:
    device = torch.device("cpu")
    model = TinyTesseractLM(
        vocab_size=256,
        d_model=48,
        n_layers=2,
        state_dim=8,
        local_window=8,
        attn_heads=4,
        max_seq_len=64,
    ).to(device).eval()

    input_ids = torch.randint(0, 256, (2, 17), device=device)
    logits_chunked, states_chunked_ref, caches_chunked_ref = model.forward_chunked(input_ids, position_offset=0)
    logits_step, states_step, caches_step = run_tesseract_chunked(model, input_ids, chunk_size=chunk_size)

    cache_len = int(caches_step[0]["k"].size(2))
    expected_cache_len = min(model.blocks[0].local_attn.window, input_ids.size(1))
    if cache_len != expected_cache_len:
        raise RuntimeError(f"Unexpected cache length: got {cache_len}, expected {expected_cache_len}")

    max_diff = float((logits_chunked - logits_step).abs().max().item())
    if not torch.allclose(logits_chunked, logits_step, atol=atol, rtol=rtol):
        raise RuntimeError(
            f"Tesseract forward_chunked-vs-step schedule equivalence failed, max_diff={max_diff}, "
            f"atol={atol}, rtol={rtol}"
        )

    for idx, (s_ref, s_step) in enumerate(zip(states_chunked_ref, states_step)):
        if not torch.allclose(s_ref, s_step, atol=atol, rtol=rtol):
            state_diff = float((s_ref - s_step).abs().max().item())
            raise RuntimeError(
                f"Tesseract schedule state mismatch at layer {idx}, max_diff={state_diff}, atol={atol}, rtol={rtol}"
            )

    for idx, (c_ref, c_step) in enumerate(zip(caches_chunked_ref, caches_step)):
        for key in ("k", "v"):
            if not torch.allclose(c_ref[key], c_step[key], atol=atol, rtol=rtol):
                cache_diff = float((c_ref[key] - c_step[key]).abs().max().item())
                raise RuntimeError(
                    f"Tesseract schedule cache mismatch at layer {idx} key {key}, "
                    f"max_diff={cache_diff}, atol={atol}, rtol={rtol}"
                )

    return max_diff


@torch.no_grad()
def test_tesseract_stateful_forward_chunk_continuation(
    chunk_split: int = 10,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> float:
    device = torch.device("cpu")
    model = TinyTesseractLM(
        vocab_size=256,
        d_model=48,
        n_layers=2,
        state_dim=8,
        local_window=8,
        attn_heads=4,
        max_seq_len=64,
    ).to(device).eval()

    input_ids = torch.randint(0, 256, (2, 17), device=device)
    logits_full, states_full, caches_full = model.forward_chunked(input_ids, position_offset=0)

    logits1, states, caches = model.forward_chunked(input_ids[:, :chunk_split], position_offset=0)
    logits2, states, caches = model.forward_chunked(
        input_ids[:, chunk_split:],
        states=states,
        attn_caches=caches,
        position_offset=chunk_split,
    )
    logits_joined = torch.cat([logits1, logits2], dim=1)

    max_diff = float((logits_full - logits_joined).abs().max().item())
    if not torch.allclose(logits_full, logits_joined, atol=atol, rtol=rtol):
        raise RuntimeError(
            f"Tesseract stateful forward-chunk continuation failed, max_diff={max_diff}, atol={atol}, rtol={rtol}"
        )

    for idx, (s_full, s_joined) in enumerate(zip(states_full, states)):
        if not torch.allclose(s_full, s_joined, atol=atol, rtol=rtol):
            state_diff = float((s_full - s_joined).abs().max().item())
            raise RuntimeError(
                f"Tesseract continuation state mismatch at layer {idx}, max_diff={state_diff}, atol={atol}, rtol={rtol}"
            )

    for idx, (c_full, c_joined) in enumerate(zip(caches_full, caches)):
        for key in ("k", "v"):
            if not torch.allclose(c_full[key], c_joined[key], atol=atol, rtol=rtol):
                cache_diff = float((c_full[key] - c_joined[key]).abs().max().item())
                raise RuntimeError(
                    f"Tesseract continuation cache mismatch at layer {idx} key {key}, "
                    f"max_diff={cache_diff}, atol={atol}, rtol={rtol}"
                )

    return max_diff


@torch.no_grad()
def test_tesseract_forward_vs_streaming_equivalence(
    chunk_size: int = 5,
    atol: float = 2e-5,
    rtol: float = 1e-5,
) -> float:
    device = torch.device("cpu")
    model = TinyTesseractLM(
        vocab_size=256,
        d_model=48,
        n_layers=2,
        state_dim=8,
        local_window=8,
        attn_heads=4,
        max_seq_len=64,
    ).to(device).eval()

    input_ids = torch.randint(0, 256, (2, 17), device=device)
    logits_ref = model(input_ids, position_offset=0)
    logits_stream, states_stream, caches_stream = run_tesseract_chunked(model, input_ids, chunk_size=chunk_size)

    max_diff = float((logits_ref - logits_stream).abs().max().item())
    if not torch.allclose(logits_ref, logits_stream, atol=atol, rtol=rtol):
        raise RuntimeError(
            f"Tesseract forward-vs-streaming failed, max_diff={max_diff}, atol={atol}, rtol={rtol}"
        )

    state_shapes_ok = all(tuple(s.shape) == (input_ids.size(0), model.d_model, model.blocks[0].ssm.state_dim) for s in states_stream)
    if not state_shapes_ok:
        raise RuntimeError("Unexpected streaming Tesseract state geometry")

    cache_len = int(caches_stream[0]["k"].size(2))
    expected_cache_len = min(model.blocks[0].local_attn.window, input_ids.size(1))
    if cache_len != expected_cache_len:
        raise RuntimeError(f"Unexpected streaming cache length: got {cache_len}, expected {expected_cache_len}")

    return max_diff


@torch.no_grad()
def test_pure_ssm_full_vs_chunked_equivalence(chunk_size: int = 5) -> float:
    device = torch.device("cpu")
    model = TinyPureSSMLM(
        vocab_size=256,
        d_model=48,
        n_layers=2,
        state_dim=8,
        max_seq_len=64,
    ).to(device)

    input_ids = torch.randint(0, 256, (2, 17), device=device)
    logits_full, states_full = model(input_ids, position_offset=0)
    logits_chunked, states_chunked = run_pure_ssm_chunked(model, input_ids, chunk_size=chunk_size)

    state_max_diff = 0.0
    for s_full, s_chunk in zip(states_full, states_chunked):
        state_max_diff = max(state_max_diff, float((s_full - s_chunk).abs().max().item()))

    max_diff = max(
        float((logits_full - logits_chunked).abs().max().item()),
        state_max_diff,
    )
    if max_diff > 1e-5:
        raise RuntimeError(f"Pure-SSM full-vs-chunked equivalence failed, max_diff={max_diff}")
    return max_diff


@torch.no_grad()
def state_norm_diagnostics() -> Dict[str, float]:
    device = torch.device("cpu")
    model = TinyTesseractLM(
        vocab_size=128,
        d_model=32,
        n_layers=2,
        state_dim=8,
        local_window=8,
        attn_heads=4,
        max_seq_len=128,
    ).to(device)
    input_ids = torch.randint(0, 128, (2, 64), device=device)

    logits, states, _ = model.forward_chunked(input_ids)
    _ = logits
    flat_norms = [float(s.norm().item()) for s in states]
    if not all(math.isfinite(v) for v in flat_norms):
        raise RuntimeError(f"Non-finite state norm detected: {flat_norms}")

    return {
        "layer0_norm": flat_norms[0],
        "layer1_norm": flat_norms[1],
        "max_norm": max(flat_norms),
    }


def _run_check(tier: str, name: str, fn: Callable[[], Any]) -> ValidationCheckResult:
    try:
        value = fn()
        metric = float(value) if isinstance(value, (int, float)) else None
        detail = None if metric is not None else value
        return ValidationCheckResult(
            tier=tier,
            name=name,
            passed=True,
            metric=metric,
            detail=detail,
            error=None,
        )
    except Exception as exc:
        return ValidationCheckResult(
            tier=tier,
            name=name,
            passed=False,
            metric=None,
            detail=None,
            error=f"{type(exc).__name__}: {exc}",
        )


def run_validation_report() -> ValidationReport:
    checks = [
        _run_check("smoke", "smoke_forward_shapes", smoke_forward_shapes),
        _run_check("smoke", "smoke_backward", smoke_backward),
        _run_check("local_attention", "local_attention_invalid_window_guard", test_local_attention_invalid_window_guard),
        _run_check("local_attention", "local_attention_full_vs_step", test_local_attention_full_vs_step),
        _run_check("ssm_algebra", "ssm_affine_equivalence", test_ssm_affine_equivalence),
        _run_check("ssm_algebra", "ssm_prefix_scan_equivalence", test_ssm_prefix_scan_equivalence),
        _run_check("ssm_algebra", "ssm_chunked_scan_equivalence", lambda: test_ssm_chunked_scan_equivalence(chunk_size=4)),
        _run_check("ssm_algebra", "ssm_chunk_summary_transition", lambda: test_ssm_chunk_summary_transition(chunk_size=4)),
        _run_check("ssm_algebra", "ssm_full_vs_step", test_ssm_full_vs_step),
        _run_check(
            "hybrid_resumable",
            "tesseract_forward_chunked_vs_step_schedule",
            lambda: test_tesseract_forward_chunked_vs_step_schedule_equivalence(chunk_size=5),
        ),
        _run_check(
            "hybrid_resumable",
            "tesseract_stateful_forward_chunk_continuation",
            lambda: test_tesseract_stateful_forward_chunk_continuation(chunk_split=10),
        ),
        _run_check(
            "hybrid_stateless_vs_streaming",
            "tesseract_forward_vs_streaming",
            lambda: test_tesseract_forward_vs_streaming_equivalence(chunk_size=5),
        ),
        _run_check(
            "pure_ssm_reference",
            "pure_ssm_full_vs_chunked",
            lambda: test_pure_ssm_full_vs_chunked_equivalence(chunk_size=5),
        ),
        _run_check("diagnostics", "state_norms", state_norm_diagnostics),
    ]

    by_tier: Dict[str, Dict[str, int]] = {}
    for check in checks:
        if check.tier not in by_tier:
            by_tier[check.tier] = {"passed": 0, "failed": 0}
        by_tier[check.tier]["passed" if check.passed else "failed"] += 1

    passed = all(check.passed for check in checks)
    required_tiers = {
        "smoke",
        "local_attention",
        "ssm_algebra",
        "hybrid_resumable",
        "hybrid_stateless_vs_streaming",
        "pure_ssm_reference",
    }
    phase_a_ready = all(
        all(check.passed for check in checks if check.tier == tier)
        for tier in required_tiers
    )

    return ValidationReport(
        passed=passed,
        phase_a_ready=phase_a_ready,
        by_tier=by_tier,
        checks=checks,
    )


def print_validation_report(report: ValidationReport) -> None:
    print(f"ALL_CHECKS_PASSED={report.passed}")
    print(f"PHASE_A_READY={report.phase_a_ready}")
    print("TIERS:")
    for tier, stats in report.by_tier.items():
        print(f"  - {tier}: passed={stats['passed']} failed={stats['failed']}")

    print("CHECKS:")
    for check in report.checks:
        if check.passed:
            if check.metric is not None:
                print(f"  [PASS] {check.tier} :: {check.name} :: metric={check.metric:.8g}")
            elif check.detail is not None:
                print(f"  [PASS] {check.tier} :: {check.name} :: detail={check.detail}")
            else:
                print(f"  [PASS] {check.tier} :: {check.name}")
        else:
            print(f"  [FAIL] {check.tier} :: {check.name} :: {check.error}")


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
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def one_step() -> float:
        optimizer.zero_grad(set_to_none=True)
        out = model(inputs)
        logits = out[0] if isinstance(out, tuple) else out
        loss = next_token_loss(logits, inputs)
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


@torch.no_grad()
def benchmark_streaming_decode(
    model: nn.Module,
    name: str,
    vocab_size: int,
    batch_size: int,
    prompt_len: int,
    gen_len: int,
    device: Optional[torch.device] = None,
) -> DecodeBenchmarkResult:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    if prompt_len <= 0:
        raise ValueError("prompt_len must be > 0")
    if gen_len <= 0:
        raise ValueError("gen_len must be > 0")
    if prompt_len + gen_len > getattr(model, "max_seq_len", prompt_len + gen_len):
        raise ValueError("prompt_len + gen_len exceeds model.max_seq_len")

    prompt = torch.randint(0, vocab_size, (batch_size, prompt_len), device=device)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    if isinstance(model, TinyTesseractLM):
        states: List[Optional[torch.Tensor]] = [None] * len(model.blocks)
        caches: List[Optional[Dict[str, torch.Tensor]]] = [None] * len(model.blocks)
        logits = None

        prefill_start = time.perf_counter()
        for pos in range(prompt_len):
            logits, states, caches = model.step(prompt[:, pos], states=states, attn_caches=caches, position_offset=pos)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        prefill_elapsed = time.perf_counter() - prefill_start

        assert logits is not None
        decode_start = time.perf_counter()
        for step_idx in range(gen_len):
            next_token = torch.argmax(logits[:, -1, :], dim=-1)
            logits, states, caches = model.step(
                next_token,
                states=states,
                attn_caches=caches,
                position_offset=prompt_len + step_idx,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        decode_elapsed = time.perf_counter() - decode_start
    elif isinstance(model, TinyPureSSMLM):
        states = [None] * len(model.blocks)
        logits = None

        prefill_start = time.perf_counter()
        for pos in range(prompt_len):
            logits, states = model.step(prompt[:, pos], states=states, position_offset=pos)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        prefill_elapsed = time.perf_counter() - prefill_start

        assert logits is not None
        decode_start = time.perf_counter()
        for step_idx in range(gen_len):
            next_token = torch.argmax(logits[:, -1, :], dim=-1)
            logits, states = model.step(next_token, states=states, position_offset=prompt_len + step_idx)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        decode_elapsed = time.perf_counter() - decode_start
    elif isinstance(model, TinyTransformerLM):
        prefill_start = time.perf_counter()
        context = prompt
        logits = model(context)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        prefill_elapsed = time.perf_counter() - prefill_start

        decode_start = time.perf_counter()
        for _ in range(gen_len):
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            context = torch.cat([context, next_token], dim=1)
            logits = model(context)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        decode_elapsed = time.perf_counter() - decode_start
    else:
        raise TypeError(f"Unsupported model type for streaming benchmark: {type(model)}")

    peak_memory_mb = None
    if device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    total_elapsed = prefill_elapsed + decode_elapsed
    return DecodeBenchmarkResult(
        name=name,
        params_millions=count_parameters(model) / 1e6,
        prompt_len=prompt_len,
        gen_len=gen_len,
        prefill_ms=prefill_elapsed * 1000.0,
        decode_ms=decode_elapsed * 1000.0,
        end_to_end_ms=total_elapsed * 1000.0,
        decode_tokens_per_s=(batch_size * gen_len) / decode_elapsed,
        end_to_end_tokens_per_s=(batch_size * (prompt_len + gen_len)) / total_elapsed,
        peak_memory_mb=peak_memory_mb,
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
    pure_ssm = TinyPureSSMLM(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        state_dim=16,
        max_seq_len=max_seq_len,
    )
    transformer = TinyTransformerLM(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=heads,
        max_seq_len=max_seq_len,
    )

    return [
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
            pure_ssm,
            name="Pure-SSM-ref",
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


def example_decode_suite(device: Optional[torch.device] = None) -> List[DecodeBenchmarkResult]:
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
    pure_ssm = TinyPureSSMLM(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        state_dim=16,
        max_seq_len=max_seq_len,
    )
    transformer = TinyTransformerLM(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=heads,
        max_seq_len=max_seq_len,
    )

    return [
        benchmark_streaming_decode(
            tesseract,
            name="Tesseract-v0-stream",
            vocab_size=vocab_size,
            batch_size=4,
            prompt_len=64,
            gen_len=64,
            device=device,
        ),
        benchmark_streaming_decode(
            pure_ssm,
            name="Pure-SSM-stream",
            vocab_size=vocab_size,
            batch_size=4,
            prompt_len=64,
            gen_len=64,
            device=device,
        ),
        benchmark_streaming_decode(
            transformer,
            name="Transformer-naive-stream",
            vocab_size=vocab_size,
            batch_size=4,
            prompt_len=64,
            gen_len=64,
            device=device,
        ),
    ]


if __name__ == "__main__":
    report = run_validation_report()
    print_validation_report(report)

    if not report.phase_a_ready:
        raise SystemExit("Phase A gate failed")

    print("Training benchmarks:")
    for result in example_benchmark_suite():
        print(result)

    print("Decode benchmarks:")
    for result in example_decode_suite():
        print(result)

