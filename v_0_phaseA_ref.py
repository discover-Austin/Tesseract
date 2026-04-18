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

    Full forward still materializes an O(T^2) score tensor.
    Step mode is true windowed streaming with a KV ring buffer.
    Production should replace full forward with a FlashAttention-backed local kernel.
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

        # Continuous-time decay: lam = -softplus(theta) < 0
        self.theta = nn.Parameter(torch.randn(d_model, state_dim) * 0.02)
        self.beta = nn.Parameter(torch.ones(d_model, state_dim))
        self.skip = nn.Parameter(torch.ones(d_model))

    def initial_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(batch_size, self.d_model, self.state_dim, device=device, dtype=dtype)

    def emit_affine(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if u.dim() != 3:
            raise ValueError("Expected u with shape [B, T, D]")
        bsz, seq_len, d_model = u.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {d_model}")

        lam = -F.softplus(self.theta) - 1e-4  # [D, N], strictly negative
        beta = self.beta  # [D, N]

        x_in = self.x_proj(u)  # [B, T, D]
        delta = F.softplus(self.delta_proj(u)) + 1e-4  # [B, T, D]
        Abar = torch.exp(delta.unsqueeze(-1) * lam.unsqueeze(0).unsqueeze(0))  # [B, T, D, N]
        Bbar = beta.unsqueeze(0).unsqueeze(0) * (1.0 - Abar) / (-lam.unsqueeze(0).unsqueeze(0) + 1e-6)
        q = Bbar * x_in.unsqueeze(-1)  # [B, T, D, N]
        c = self.c_proj(u).view(bsz, seq_len, self.d_model, self.state_dim)  # [B, T, D, N]
        return Abar, q, c, x_in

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

        x_in = self.x_proj(u_t)  # [B, D]
        delta = F.softplus(self.delta_proj(u_t)) + 1e-4  # [B, D]
        Abar = torch.exp(delta.unsqueeze(-1) * lam.unsqueeze(0))  # [B, D, N]
        Bbar = beta.unsqueeze(0) * (1.0 - Abar) / (-lam.unsqueeze(0) + 1e-6)  # [B, D, N]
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
        bsz, seq_len = input_ids.shape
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
        bsz, seq_len = input_ids.shape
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
        bsz, seq_len = input_ids.shape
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


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def next_token_loss(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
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
    t_logits, t_states = tesseract(input_ids)
    s_logits, s_states = pure_ssm(input_ids)
    x_logits = transformer(input_ids)
    step_logits, step_states, step_caches = tesseract.step(input_ids[:, 0], position_offset=0)

    return {
        "tesseract_logits": tuple(t_logits.shape),
        "pure_ssm_logits": tuple(s_logits.shape),
        "transformer_logits": tuple(x_logits.shape),
        "tesseract_state_layer0": tuple(t_states[0].shape),
        "pure_ssm_state_layer0": tuple(s_states[0].shape),
        "tesseract_step_logits": tuple(step_logits.shape),
        "tesseract_step_state_layer0": tuple(step_states[0].shape),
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
    logits, _ = model(input_ids)
    loss = next_token_loss(logits, input_ids)
    loss.backward()

    for name, param in model.named_parameters():
        if param.grad is None:
            raise RuntimeError(f"Missing gradient for {name}")
        if not torch.isfinite(param.grad).all():
            raise RuntimeError(f"Non-finite gradient detected for {name}")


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
def test_tesseract_full_vs_chunked_equivalence(chunk_size: int = 5) -> float:
    device = torch.device("cpu")
    model = TinyTesseractLM(
        vocab_size=256,
        d_model=48,
        n_layers=2,
        state_dim=8,
        local_window=8,
        attn_heads=4,
        max_seq_len=64,
    ).to(device)

    input_ids = torch.randint(0, 256, (2, 17), device=device)
    logits_full, states_full = model(input_ids, position_offset=0)
    logits_chunked, states_chunked, caches_chunked = run_tesseract_chunked(model, input_ids, chunk_size=chunk_size)

    state_max_diff = 0.0
    for s_full, s_chunk in zip(states_full, states_chunked):
        state_max_diff = max(state_max_diff, float((s_full - s_chunk).abs().max().item()))

    cache_len = int(caches_chunked[0]["k"].size(2))
    expected_cache_len = min(model.blocks[0].local_attn.window, input_ids.size(1))
    if cache_len != expected_cache_len:
        raise RuntimeError(f"Unexpected cache length: got {cache_len}, expected {expected_cache_len}")

    max_diff = max(
        float((logits_full - logits_chunked).abs().max().item()),
        state_max_diff,
    )
    if max_diff > 1e-5:
        raise RuntimeError(f"Tesseract full-vs-chunked equivalence failed, max_diff={max_diff}")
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

    _, states = model(input_ids)
    flat_norms = [float(s.norm().item()) for s in states]
    if not all(math.isfinite(v) for v in flat_norms):
        raise RuntimeError(f"Non-finite state norm detected: {flat_norms}")

    return {
        "layer0_norm": flat_norms[0],
        "layer1_norm": flat_norms[1],
        "max_norm": max(flat_norms),
    }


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
    return results


if __name__ == "__main__":
    print("Smoke forward shapes:", smoke_forward_shapes())
    smoke_backward()
    print("Backward smoke test: OK")
    print("SSM affine equivalence max diff:", test_ssm_affine_equivalence())
    print("SSM full-vs-step max diff:", test_ssm_full_vs_step())
    print("Tesseract full-vs-chunked max diff:", test_tesseract_full_vs_chunked_equivalence(chunk_size=5))
    print("State norm diagnostics:", state_norm_diagnostics())
    for result in example_benchmark_suite():
        print(result)
